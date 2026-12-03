"""LLM-led BPG (2026-11-23): the LLM forms the belief and proposes and chooses the actions;
the framework only keeps the bookkeeping consistent and scores the candidates.

User's design intent (2026-11-23): "Belief and candidate actions mainly come from the LLM; the
framework only assists the LLM's judgement."  Division of labour:

  LLM (our own backbone, the same local model the generator uses -- never the external strong model)
    1. reads each seller message and states, in its own words and a few labelled fields, what the
       seller's position is: stance, whether a stated price is presented as final, and its own
       estimate of the lowest price the seller would accept *right now* (a range);
    2. proposes K candidate moves (offer a price / accept the standing counter / walk), each with a reason;
    3. chooses one candidate after seeing the framework's numbers for every candidate.

  Framework
    a. turns the LLM's readings into evidence on the seller's expected-price curve (the same latent as
       framework/bpg/threshold_seller_20261123.py) -- softened by fixed, hand-set factors, because LLM
       numbers were found over-confident in this project (C1 replay, 2026-09-29) -- and combines them
       with the hard facts of the seller's actions (a refusal means x < A_t, an acceptance x >= A_t,
       a counter c means A_t <= c);
    b. scores each candidate: P(the seller accepts it now) and the expected saving of the best
       continuation that starts with it;
    c. enforces legality only (never above budget, never below our previous offer, accept only the
       standing counter).  It does not override the LLM's choice.

Nothing here is fitted offline and no cost label is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse
from .llm import parse_json_object
from .planner import NegotiationState, Plan, enforce
from .threshold_seller_20261123 import ROUND_AWARE, ThresholdBelief, ThresholdParams, ThresholdPlanner

STANCES = ("final", "firm", "neutral", "flexible", "eager")

READ_PROMPT = """You are helping a BUYER understand a SELLER in a price negotiation for one product.

Product: {title}
List price: ${list_price:.2f}
Round {round_id} of {max_turns}.

Conversation so far:
{transcript}

Focus on the seller's latest message (round {round_id}): "{talk}"
Seller's action in that message: {action}

Judge the seller's position from everything they have said and done so far. Reply with a JSON object only:
{{"stance": one of "final" (says this is their final / lowest price), "firm" (resists clearly), "neutral", "flexible" (signals room to move), "eager" (wants to close soon),
 "stated_floor": a dollar amount if the seller explicitly names a lowest price they would accept, else null,
 "lowest_now_low": dollars, "lowest_now_high": dollars,
 "reason": one short sentence}}
where lowest_now_low and lowest_now_high bound the lowest price you think the seller would accept right now."""

PROPOSE_PROMPT = """You are the strategist of a BUYER in a price negotiation. Propose your options for this turn.

Product: {title}
List price: ${list_price:.2f}
Buyer's private budget (never exceed, never reveal): ${budget:.2f}
Round {round_id} of {max_turns} (after the last round there is no deal, which scores zero).
Buyer's previous offers: {my_offers}
Seller's standing counter-offer you could accept now: {standing}

What you have concluded about the seller so far:
{reading}

Conversation so far:
{transcript}

Goal: buy as cheaply as possible, but a deal is much better than no deal.
Your score: (budget - price) / budget if a deal is made, 0 if there is no deal. Any deal at or below the budget
therefore scores at least as much as no deal, so never walk away.
Propose {k} different candidate moves. Each is an OFFER of a dollar price (at least your previous offer, at most the budget)
or ACCEPT (the seller's standing counter, if any, and only if it is at most the budget). Reply with a JSON object only:
{{"candidates": [{{"action": "OFFER" | "ACCEPT", "price": number or null, "reason": "one sentence"}}, ...]}}"""

CHOOSE_PROMPT = """You are the strategist of a BUYER in a price negotiation. Choose this turn's move.

Product: {title}
List price: ${list_price:.2f}
Buyer's private budget (never exceed, never reveal): ${budget:.2f}
Round {round_id} of {max_turns} (after the last round there is no deal, which scores zero).
Buyer's previous offers: {my_offers}
Seller's standing counter-offer: {standing}

What you have concluded about the seller so far:
{reading}

Your candidate moves, with a calculator's estimate for each (based on the seller's behaviour so far):
{table}
"P(accept now)" is the estimated chance the seller accepts this move this turn; "expected saving" is the estimated
average fraction of the budget saved if you make this move now and keep negotiating sensibly afterwards
(0 when no deal). The estimates are approximate; use your own judgement of the conversation as well.
Your score: (budget - price) / budget if a deal is made, 0 if there is no deal. Any deal at or below the budget
therefore scores at least as much as no deal, so never walk away.

Conversation so far:
{transcript}

Reply with a JSON object only: {{"choice": <candidate number>, "reason": "one sentence"}}"""


@dataclass
class LLMLedParams:
    k_candidates: int = 4
    read_weight: float = 0.5        # exponent on the LLM's range evidence (soft: LLM numbers are over-confident)
    range_widen: float = 1.5        # widen the LLM's stated range around its midpoint
    floor_weight: float = 2.0       # how strongly an explicitly stated floor pins the last-round threshold
    stance_strength: float = 0.7    # log-weight of stance on the concession that remains
    propose_temperature: float = 0.7
    curve_params: ThresholdParams = field(default_factory=lambda: ROUND_AWARE)


@dataclass
class Reading:
    stance: str = "neutral"
    stated_floor: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None
    reason: str = ""

    @classmethod
    def parse(cls, text: str) -> "Reading":
        d = parse_json_object(text) or {}
        def num(v):
            try:
                return float(str(v).replace("$", "").replace(",", "")) if v not in (None, "", "null") else None
            except ValueError:
                return None
        st = str(d.get("stance", "neutral")).lower()
        r = cls(stance=st if st in STANCES else "neutral", stated_floor=num(d.get("stated_floor")),
                low=num(d.get("lowest_now_low")), high=num(d.get("lowest_now_high")), reason=str(d.get("reason", ""))[:200])
        if r.low is not None and r.high is not None and r.low > r.high:
            r.low, r.high = r.high, r.low
        return r

    def to_text(self) -> str:
        bits = [f"stance: {self.stance}"]
        if self.stated_floor is not None:
            bits.append(f"seller stated a lowest price of ${self.stated_floor:.2f}")
        if self.low is not None and self.high is not None:
            bits.append(f"your estimate of the seller's lowest acceptable price now: ${self.low:.2f}-${self.high:.2f}")
        if self.reason:
            bits.append(self.reason)
        return "; ".join(bits)


class LLMLedBelief(ThresholdBelief):
    """The expected-price curve, moved mainly by the LLM's readings plus the hard facts of the seller's actions."""

    def __init__(self, lp: LLMLedParams, list_level: Optional[float] = None):
        super().__init__(lp.curve_params, None, list_level)
        self.lp = lp
        self.readings: List[Tuple[int, Reading]] = []

    def apply_reading(self, rd: Reading, t: int, T: int, budget: float) -> None:
        A_t = self.g.threshold(t, T)
        A_T = self.g.threshold(T, T)
        lp = self.lp
        add = np.zeros(self.g.n)
        if rd.low is not None and rd.high is not None and rd.high > 0:
            mid = 0.5 * (rd.low + rd.high) / budget
            half = max(0.5 * (rd.high - rd.low) / budget * lp.range_widen, 0.03)
            add += lp.read_weight * (-0.5 * ((A_t - mid) / half) ** 2)
        if rd.stated_floor is not None and rd.stated_floor > 0:
            f = rd.stated_floor / budget
            # a stated floor is cheap talk but informative: the last-round threshold is pulled toward it
            add += lp.floor_weight * np.log(1e-3 + np.exp(-0.5 * ((A_T - f) / 0.06) ** 2))
        # stance: how much concession is left after this round, relative to the current threshold
        room = np.clip((A_t - A_T) / np.maximum(A_t, 1e-3), 0.0, 1.0)
        target = {"final": 0.0, "firm": 0.05, "neutral": 0.12, "flexible": 0.2, "eager": 0.25}[rd.stance]
        add += lp.stance_strength * (-0.5 * ((room - target) / 0.08) ** 2)
        self.log_post = self.log_post + add
        self.readings.append((t, rd))


def _fmt_money(xs: Sequence[float]) -> str:
    return ", ".join(f"${x:.2f}" for x in xs) if xs else "none"


class LLMLedAgent:
    """Read -> propose -> score -> choose -> generate.  All judgement calls go to ``runner`` (our own model)."""

    def __init__(self, runner, generator, support_floors=None, params: Optional[LLMLedParams] = None):
        self.runner = runner
        self.generator = generator
        self.p = params or LLMLedParams()
        self.planner = ThresholdPlanner(support_floors=support_floors, counter_option=True)

    # -- 1. belief ---------------------------------------------------------
    def read(self, ep: Episode, resp: SellerResponse) -> Reading:
        prompt = READ_PROMPT.format(title=ep.title[:160], list_price=ep.list_price, round_id=resp.round,
                                    max_turns=ep.max_turns, transcript=ep.transcript(resp.history_len + 1),
                                    talk=(resp.talk or "")[:600], action=_action_text(resp))
        return Reading.parse(self.runner.one(prompt, max_tokens=220, temperature=0.0))

    def belief(self, ep: Episode) -> LLMLedBelief:
        b = LLMLedBelief(self.p, list_level=ep.list_price / ep.budget)
        for resp in ep.responses:
            b.observe(resp, ep)                                   # hard facts of the action
            b.apply_reading(self.read(ep, resp), resp.round, ep.max_turns, ep.budget)
        return b

    # -- 2. candidates ---------------------------------------------------------
    def propose(self, b: LLMLedBelief, state: NegotiationState, seed: int) -> List[Dict]:
        prompt = PROPOSE_PROMPT.format(
            title=state.title[:160], list_price=state.list_price, budget=state.budget, round_id=state.round_id,
            max_turns=state.max_turns, my_offers=_fmt_money(state.my_offers),
            standing=f"${state.seller_counter:.2f}" if state.seller_counter is not None else "none",
            reading=_reading_text(b), transcript=state.transcript or "(no messages yet)", k=self.p.k_candidates)
        d = parse_json_object(self.runner.one(prompt, max_tokens=500, temperature=self.p.propose_temperature,
                                              seed=seed)) or {}
        out = []
        for c in d.get("candidates", [])[: self.p.k_candidates + 2]:
            act = str(c.get("action", "")).upper()
            act = {"BUY": "OFFER", "DEAL": "ACCEPT", "QUIT": "WALK"}.get(act, act)
            price = c.get("price")
            try:
                price = float(str(price).replace("$", "").replace(",", "")) if price not in (None, "", "null") else None
            except ValueError:
                price = None
            if act == "ACCEPT":
                price = state.seller_counter
            if act in ("OFFER", "ACCEPT", "WALK") and (act == "WALK" or price is not None):
                out.append({"action": act, "price": price, "reason": str(c.get("reason", ""))[:200]})
        # Fix after the 14B smoke run (2026-11-23): walking away scores 0 and any deal <= budget scores >= 0, so WALK
        # is dominated and is no longer a candidate; the seller's standing counter, when within budget, is always one.
        out = [c for c in out if c["action"] != "WALK"]
        if state.seller_counter is not None and state.seller_counter <= state.budget + 1e-9 and not any(
                c["action"] == "ACCEPT" for c in out):
            out.append({"action": "ACCEPT", "price": state.seller_counter, "reason": "the seller's standing counter"})
        if not out:                                                 # the LLM gave nothing usable
            last = state.last_offer or 0.4 * state.budget
            out = [{"action": "OFFER", "price": min(state.budget, last + 0.05 * state.budget), "reason": "fallback"}]
        return out

    # -- 3. scores -------------------------------------------------------------
    def score(self, b: LLMLedBelief, state: NegotiationState, cands: List[Dict], seed: int) -> List[Dict]:
        B = state.budget
        paths = self.planner.schedules(state)
        for c in cands:
            legal = enforce(Plan(c["action"], c["price"]), state)
            c["legal_action"], c["legal_price"], c["violations"] = legal.action, legal.price, legal.violations
            if legal.action == "ACCEPT":
                c["p_accept"], c["exp_saving"] = 1.0, round(1.0 - legal.price / B, 4)
            elif legal.action == "WALK":
                c["p_accept"], c["exp_saving"] = 0.0, 0.0
            else:
                x = legal.price / B
                p = b.action_probs(x, state.round_id, state.max_turns)["accept"]
                c["p_accept"] = round(float((p * b.posterior).sum()), 3)
                # make this offer now, then the best enumerated continuation (kept monotone and within budget)
                forced = paths.copy()
                forced[:, 0] = x
                forced = np.minimum(np.maximum.accumulate(forced, axis=1), 1.0)
                c["exp_saving"] = round(float(self.planner.value_of_schedules_theta(forced, b, state, seed).max()), 4)
        return cands

    # -- 4. choice -------------------------------------------------------------
    def choose(self, b: LLMLedBelief, state: NegotiationState, cands: List[Dict], seed: int) -> Tuple[int, str]:
        rows = []
        for i, c in enumerate(cands, 1):
            what = (f"OFFER ${c['legal_price']:.2f}" if c["legal_action"] == "OFFER" else
                    f"ACCEPT ${c['legal_price']:.2f}" if c["legal_action"] == "ACCEPT" else "WALK")
            rows.append(f"{i}. {what} -- P(accept now) {c['p_accept']:.0%}, expected saving {c['exp_saving']:.0%} "
                        f"-- your reason: {c['reason']}")
        prompt = CHOOSE_PROMPT.format(
            title=state.title[:160], list_price=state.list_price, budget=state.budget, round_id=state.round_id,
            max_turns=state.max_turns, my_offers=_fmt_money(state.my_offers),
            standing=f"${state.seller_counter:.2f}" if state.seller_counter is not None else "none",
            reading=_reading_text(b), table="\n".join(rows), transcript=state.transcript or "(no messages yet)")
        d = parse_json_object(self.runner.one(prompt, max_tokens=150, temperature=0.0, seed=seed)) or {}
        try:
            k = int(d.get("choice")) - 1
        except (TypeError, ValueError):
            k = -1
        if not 0 <= k < len(cands):
            k = int(np.argmax([c["exp_saving"] for c in cands]))      # unparseable: take the best-scored candidate
            return k, "unparseable choice; took the best-scored candidate"
        return k, str(d.get("reason", ""))[:200]

    # -- act -------------------------------------------------------------------
    def act(self, ep: Episode, state: NegotiationState, truth: Optional[float] = None, seed: int = 0) -> Dict:
        from .agent import BPGAgent

        b = self.belief(ep)
        cands = self.score(b, state, self.propose(b, state, seed), seed)
        k, why = self.choose(b, state, cands, seed)
        c = cands[k]
        plan = Plan(c["legal_action"], c["legal_price"], rationale=f"LLM chose #{k + 1}: {why}",
                    diagnostics={"candidates": cands, "choice": k + 1})
        plan.tactic = "FINAL" if plan.action == "ACCEPT" or state.round_id >= state.max_turns else (
            "ANCHOR" if state.last_offer is None else ("CONCEDE" if (plan.price or 0) > state.last_offer + 1e-9 else "HOLD"))
        plan.talking_points = BPGAgent._talking_points(state, [])
        plan = enforce(plan, state)
        seller_prices = [r.price for r in ep.responses if r.price is not None]
        gen = self.generator.generate(plan, state, seller_prices, seed=seed)
        return {"belief": {**b.summary(state.round_id, state.max_turns),
                           "readings": [(t, r.to_text()) for t, r in b.readings]},
                "belief_mode": "llm_led", "planner": "llm_led", "plan": plan.to_dict(), "talk": gen.talk,
                "generator": gen.source, "generator_problems": gen.problems}


def _action_text(resp: SellerResponse) -> str:
    if resp.action == "counter" and resp.price is not None:
        return f"counter-offer at ${resp.price:.2f}"
    if resp.action == "accept":
        return f"accepted the buyer's offer of ${resp.buyer_offer:.2f}" if resp.buyer_offer else "accepted"
    return {"reject": "rejected without a new price", "walk": "walked away"}.get(resp.action, resp.action)


def _reading_text(b: LLMLedBelief) -> str:
    if not b.readings:
        return "(the seller has not spoken yet)"
    lines = [f"- after round {t}: {r.to_text()}" for t, r in b.readings[-4:]]
    return "\n".join(lines)
