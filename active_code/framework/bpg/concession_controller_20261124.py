"""Concession skeleton + bounded adjustment (2026-11-24).

Design: docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md.

User's request (2026-11-24): the buyer should depend less on the seller response model -- open with an
aggressive anchor, concede step by step, and decide when to speed up or stop from how the seller is
actually behaving, with the belief as support, not as the optimiser.

Per turn (prices as fractions of the buyer budget B):

    skeleton   s_t = x1 + (1 - x1) * u_t ** beta,  u_t = (t - 1) / (T - 1)
               x1  = clip(k_open * c50, open_lo, open_hi), c50 = strong model's cost median / B
    signals    a_t  seller action  (-1 seller conceded >= concede_step; +1 seller did not move and u >= 0.5)
               l_t  our LLM's zero-shot reading of the seller's public message (+1 final/firm, -1 flexible/eager,
                    +1 more if the seller says it will leave); only counts if it does not contradict a_t
               h_t  walk risk of the skeleton offer from the belief's walk model (fitted arm only)
    adjust     z_t = w_a a_t + w_l l_t + w_h (h_t - h_ref);  Delta_t = delta * clip(z_t / 2, -1, 1)
    bounds     lower = our previous offer; upper = min(1, S_t) before the last round, where S_t is the
               stop_q quantile of the seller's last-round expected price (belief), not below the strong
               model's cost q10; in the last round upper = min(last_cap, last_q quantile of that price)
    offer      p_t = clip(s_t + Delta_t, lower, upper)
    accept     the seller's standing ask if it is at or below p_t (OG's rule); in the last round any ask
               within budget

Change from the design doc, found while implementing: the doc let the skeleton end at the budget in the
last round, but a deal at the budget scores 0, the same as no deal, so that offer can never help.  The
last-round offer is capped instead (``last_cap``, ``last_q``).

Revision v2 (2026-11-25, after the persona test runs/simple/concession_20261124/persona_r0; design doc §10-§11).
All new behaviour is behind new fields whose defaults keep v1 (bpgCZ / bpgCF) unchanged:
  M1 language_mode="change"   l_t = clip(score_t - score_{t-1}, -1, 1): softer than last turn = -1, harder = +1.
                               The level was almost always "firm" (75-95% of readings), so it only sped up
                               concession, also against insulting sellers.
  M2 hazard_mode="excess"     walk signal = walk risk of the skeleton offer minus the walk risk of meeting the
                               seller's ask (the part of the risk our low offer causes), counted only above
                               h_ref (dead band, never slows concession); walk_cap_tol raises the
                               stop cap to the lowest price whose excess risk is <= walk_cap_tol.
  M3 k_open                   (Z: 0.4 by hand; F: already searched over [0.2, 0.9])
  M4 min_step                 every offer is at least min_step B above our previous one (any round), never above
                               1.0 before the last round or last_cap in it.

Revision v3 (2026-11-25, design doc §11.4-§12): walk risk is used where it matters -- closing earlier.
  M2b accept_early_from   from that round on (before the last), accept the seller's standing ask c if
                               1 - c >= S * (1 - min(c, q_fut)),
                          q_fut = accept_q quantile of the seller's last-round expected price (belief), S = chance the
                          seller does not walk over the next accept_horizon replies at our planned offers
                          (this round's offer, then the skeleton).  The walk model is the belief's (v3 features:
                          round, buyer did not move, offer vs the strong model's cost estimate).

Nothing here reads a hidden cost or the seller's private reasoning.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse
from .llm import parse_json_object
from .planner import NegotiationState, Plan, enforce

STANCES = ("final", "firm", "neutral", "flexible", "eager")
STANCE_SCORE = {"final": 1.0, "firm": 1.0, "neutral": 0.0, "flexible": -1.0, "eager": -1.0}


@dataclass
class ControllerParams:
    k_open: float = 0.5          # opening = k_open x strong-model cost median
    open_lo: float = 0.20
    open_hi: float = 0.60
    open_default: float = 0.37   # only if the strong model has no estimate for the item
    beta: float = 1.5            # skeleton shape (> 1: slow first, faster near the deadline)
    delta: float = 0.10          # the most the signals can move the offer away from the skeleton
    w_a: float = 1.0
    w_l: float = 1.0
    w_h: float = 0.0
    h_ref: float = 0.04
    stop_q: float = 0.7
    last_q: float = 0.9
    last_cap: float = 0.97
    concede_step: float = 0.02
    use_language: bool = True
    # v2 (2026-11-25); defaults = v1
    language_mode: str = "level"     # "level" | "change"
    hazard_mode: str = "absolute"    # "absolute" | "excess"
    walk_cap_tol: Optional[float] = None
    min_step: float = 0.0
    # v3 (2026-11-25); default None = off
    accept_early_from: Optional[int] = None
    accept_horizon: int = 1
    accept_q: float = 0.5

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# reading the seller (zero-shot, our own local model)
# ---------------------------------------------------------------------------

READ_PROMPT = """You are helping a BUYER read a SELLER in a price negotiation for one product.

Product: {title}
Round {round_id} of {max_turns}.

Conversation so far (public messages only):
{transcript}

The seller's latest message: "{talk}"
The seller's action in it: {action}

How willing is the seller to give way? Reply with a JSON object only:
{{"stance": one of "final" (presents a price as final / lowest), "firm" (resists clearly), "neutral", "flexible" (signals room to move), "eager" (wants to close soon),
 "leaving": true if the seller says or clearly hints it will end the negotiation, else false,
 "stated_floor": a dollar amount if the seller explicitly names a lowest acceptable price, else null}}"""


@dataclass
class Reading:
    stance: str = "neutral"
    leaving: bool = False
    stated_floor: Optional[float] = None

    @classmethod
    def parse(cls, text: str) -> "Reading":
        d = parse_json_object(text) or {}
        st = str(d.get("stance", "neutral")).lower().strip()
        lv = d.get("leaving", False)
        leaving = lv is True or str(lv).lower() in ("true", "yes", "1")
        try:
            fl = d.get("stated_floor")
            floor = float(str(fl).replace("$", "").replace(",", "")) if fl not in (None, "", "null") else None
        except ValueError:
            floor = None
        return cls(stance=st if st in STANCES else "neutral", leaving=leaving, stated_floor=floor)

    def score(self) -> float:
        return STANCE_SCORE[self.stance] + (1.0 if self.leaving else 0.0)


def _action_text(resp: SellerResponse) -> str:
    if resp.action == "counter" and resp.price is not None:
        return f"counter-offer at ${resp.price:.2f}"
    return {"reject": "rejected the buyer's offer without a new price", "accept": "accepted",
            "walk": "walked away"}.get(resp.action, resp.action)


# ---------------------------------------------------------------------------
# the pieces, as plain functions (shared with the simulator)
# ---------------------------------------------------------------------------

def opening(c50: Optional[float], p: ControllerParams) -> float:
    if c50 is None or not np.isfinite(c50):
        return p.open_default
    return float(np.clip(p.k_open * c50, p.open_lo, p.open_hi))


def skeleton(t: int, T: int, x1: float, p: ControllerParams) -> float:
    u = min(1.0, max(0.0, (t - 1) / max(1, T - 1)))
    return float(x1 + (1.0 - x1) * u ** p.beta)


def action_signal(counters_b: Tuple[float, ...], last_action: Optional[str], t: int, T: int,
                  p: ControllerParams) -> float:
    """+1 = concede more, -1 = concede less.  ``counters_b``: the seller's counters so far / B."""
    if last_action is None:
        return 0.0
    u = (t - 1) / max(1, T - 1)
    if last_action == "counter" and len(counters_b) >= 2:
        if counters_b[-2] - counters_b[-1] >= p.concede_step:
            return -1.0
        return 1.0 if u >= 0.5 else 0.0
    if last_action == "reject":
        return 1.0 if u >= 0.5 else 0.0
    return 0.0


def combine(a: float, l: float, h: Optional[float], p: ControllerParams) -> Tuple[float, Dict]:
    gate = (a == 0.0) or (l == 0.0) or (np.sign(l) == np.sign(a))
    z = p.w_a * a + (p.w_l * l if (gate and p.use_language) else 0.0)
    if h is not None:
        # v1: signed around h_ref.  v2 "excess": a dead band -- only extra risk above h_ref speeds concession; no
        # extra risk is not a reason to concede less (otherwise round 1, with no ask yet, would push offers down)
        z += p.w_h * (max(0.0, h - p.h_ref) if p.hazard_mode == "excess" else (h - p.h_ref))
    d = p.delta * float(np.clip(z / 2.0, -1.0, 1.0))
    return d, {"a": a, "l": l, "language_used": bool(gate and p.use_language and l != 0.0), "h": h, "z": round(z, 4),
               "delta": round(d, 4)}


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cdf = np.cumsum(weights[order]) / max(weights.sum(), 1e-300)
    return float(values[order][min(int(np.searchsorted(cdf, q)), len(cdf) - 1)])


def bounds(t: int, T: int, last_b: Optional[float], final_q_stop: float, final_q_last: float,
           c10: Optional[float], p: ControllerParams) -> Tuple[float, float]:
    lo = last_b if last_b is not None else 0.0
    if t < T:
        stop = final_q_stop if c10 is None else max(final_q_stop, c10)
        hi = min(1.0, stop)
    else:
        last = final_q_last if c10 is None else max(final_q_last, c10)
        hi = min(p.last_cap, last)
    return lo, hi


def offer_price(s: float, d: float, lo: float, hi: float) -> float:
    return float(max(min(s + d, hi), lo))


def language_signal(score_now: float, score_prev: Optional[float], p: ControllerParams) -> float:
    if p.language_mode == "level":
        return score_now
    if score_prev is None:
        return 0.0
    return float(np.clip(score_now - score_prev, -1.0, 1.0))


def ask_level(counter_b: Optional[float]) -> float:
    """The price at which we would meet the seller (its last counter, else the budget)."""
    return 1.0 if counter_b is None or not np.isfinite(counter_b) else float(min(counter_b, 1.0))


def walk_signal(risk: Callable[[np.ndarray], np.ndarray], s: float, counter_b: Optional[float],
                p: ControllerParams) -> float:
    h = float(np.asarray(risk(np.asarray([s])))[0])
    if p.hazard_mode == "excess":
        h -= float(np.asarray(risk(np.asarray([ask_level(counter_b)])))[0])
    return h


def walk_cap(hi: float, t: int, T: int, risk: Callable[[np.ndarray], np.ndarray], counter_b: Optional[float],
             p: ControllerParams) -> float:
    """Raise the stop cap (before the last round) to the lowest price whose excess walk risk <= walk_cap_tol."""
    if p.walk_cap_tol is None or t >= T:
        return hi
    top = ask_level(counter_b)
    if top <= hi:
        return hi
    xs = np.linspace(hi, top, 41)
    ex = np.asarray(risk(xs)) - float(np.asarray(risk(np.asarray([top])))[0])
    ok = np.nonzero(ex <= p.walk_cap_tol)[0]
    return float(xs[ok[0]]) if len(ok) else top


def early_accept(c_b: float, t: int, T: int, x: float, last_b: Optional[float], x1: float, q_fut: float,
                 risk_at: Callable[[np.ndarray, int, Optional[float]], np.ndarray], p: ControllerParams
                 ) -> Tuple[bool, Dict]:
    """M2b.  risk_at(xs, round, prev_offer) -> P(walk) of the seller's reply to offer xs in that round."""
    if p.accept_early_from is None or t >= T or t < p.accept_early_from or c_b > 1.0:
        return False, {}
    surv, prev, xk = 1.0, last_b, x
    for k in range(t, min(T, t + max(1, int(round(p.accept_horizon))) - 1) + 1):
        if k > t:
            xk = max(xk, skeleton(k, T, x1, p))
        surv *= 1.0 - float(np.asarray(risk_at(np.asarray([xk]), k, prev))[0])
        prev = xk
    now, later = 1.0 - c_b, surv * (1.0 - min(c_b, q_fut))
    return now >= later, {"save_now": round(now, 4), "save_continue": round(later, 4), "survival": round(surv, 4),
                          "q_fut": round(q_fut, 4)}


def min_step_floor(x: float, t: int, T: int, last_b: Optional[float], p: ControllerParams) -> float:
    if p.min_step <= 0.0 or last_b is None:
        return x
    ceil = 1.0 if t < T else p.last_cap
    return float(max(x, min(last_b + p.min_step, ceil)))


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------

class ConcessionAgent:
    """Skeleton + signals -> offer; the usual generator writes the message."""

    def __init__(self, generator, belief_factory: Callable[[Episode], object],
                 cost_quantiles: Dict[str, Tuple[float, float, float]], params: Optional[ControllerParams] = None,
                 runner=None, name: str = "concession"):
        self.generator = generator
        self.belief_factory = belief_factory
        self.cost_q = cost_quantiles
        self.p = params or ControllerParams()
        self.runner = runner if self.p.use_language else None
        self.name = name
        self._read_cache: Dict[str, Reading] = {}

    def read(self, ep: Episode, resp: SellerResponse) -> Reading:
        prompt = READ_PROMPT.format(title=ep.title, round_id=resp.round, max_turns=ep.max_turns,
                                    transcript=ep.transcript(resp.history_len + 1), talk=resp.talk.replace('"', "'"),
                                    action=_action_text(resp))
        if prompt not in self._read_cache:          # temperature 0: re-reading the same message gives the same answer
            if len(self._read_cache) > 20000:
                self._read_cache.clear()
            self._read_cache[prompt] = Reading.parse(self.runner.one(prompt, max_tokens=120, temperature=0.0))
        return self._read_cache[prompt]

    def decide(self, ep: Episode, state: NegotiationState) -> Tuple[Plan, Dict]:
        from .agent import BPGAgent

        p, B = self.p, state.budget
        t, T = state.round_id, state.max_turns
        q = self.cost_q.get(ep.item_id)
        c10, c50 = (q[0], q[1]) if q else (None, None)
        x1 = opening(c50, p)
        s = skeleton(t, T, x1, p)

        belief = self.belief_factory(ep)
        post = belief.posterior
        aT = belief.g.aT
        q_stop = weighted_quantile(aT, post, p.stop_q)
        q_last = weighted_quantile(aT, post, p.last_q)

        counters_b = tuple(r.price / B for r in ep.responses if r.action == "counter" and r.price is not None)
        last = ep.responses[-1] if ep.responses else None
        a = action_signal(counters_b, last.action if last else None, t, T, p)
        reading = None
        l = 0.0
        if self.runner is not None and last is not None:
            reading = self.read(ep, last)
            prev_score = None
            if p.language_mode == "change" and len(ep.responses) >= 2:
                prev_score = self.read(ep, ep.responses[-2]).score()
            l = language_signal(reading.score(), prev_score, p)
        counter_b = state.seller_counter / B if state.seller_counter is not None else None
        risk = (lambda xs: belief.walk_prob(xs, t, T)) if hasattr(belief, "walk_prob") else None
        h = None
        if p.w_h != 0.0 and risk is not None:
            h = walk_signal(risk, s, counter_b, p) if p.hazard_mode == "excess" else float(belief.walk_prob(s, t, T))
        d, sig = combine(a, l, h, p)

        last_b = state.last_offer / B if state.last_offer is not None else None
        lo, hi = bounds(t, T, last_b, q_stop, q_last, c10, p)
        hi0 = hi
        if risk is not None:
            hi = max(hi, walk_cap(hi, t, T, risk, counter_b, p))
        x = min_step_floor(offer_price(s, d, lo, hi), t, T, last_b, p)
        diag = {"x1": round(x1, 4), "skeleton": round(s, 4), "signals": sig, "lower": round(lo, 4),
                "upper": round(hi, 4), "upper_before_walk_cap": round(hi0, 4), "stop_q_price": round(q_stop, 4), "last_q_price": round(q_last, 4),
                "cost_q10": c10, "cost_q50": c50, "offer_over_B": round(x, 4),
                "reading": asdict(reading) if reading else None}
        c = state.seller_counter
        early, ediag = False, {}
        if c is not None and p.accept_early_from is not None and hasattr(belief, "walk_prob"):
            q_fut = weighted_quantile(aT, post, p.accept_q)
            risk_at = lambda xs, k, prev: belief.walk_prob(xs, k, T, prev_x=np.nan if prev is None else prev)  # noqa: E731
            early, ediag = early_accept(c / B, t, T, x, last_b, x1, q_fut, risk_at, p)
            diag["early_accept"] = ediag
        if t >= T and c is not None and c <= B + 1e-9:
            plan = Plan("ACCEPT", c, rationale="last round: accept any standing ask within budget", diagnostics=diag)
        elif early:
            plan = Plan("ACCEPT", c, rationale="walk risk: accepting now beats continuing", diagnostics=diag)
        else:
            plan = Plan("OFFER", x * B, rationale=f"skeleton {s:.3f} {d:+.3f} -> {x:.3f} B", diagnostics=diag)
        plan.talking_points = BPGAgent._talking_points(state, [])
        plan = enforce(plan, state)              # an offer at/above the seller's ask becomes ACCEPT (OG's rule)
        return plan, {"belief": belief.summary(t, T)}

    def act(self, ep: Episode, state: NegotiationState, truth: Optional[float] = None, seed: int = 0) -> Dict:
        plan, extra = self.decide(ep, state)
        seller_prices = [r.price for r in ep.responses if r.price is not None]
        gen = self.generator.generate(plan, state, seller_prices, seed=seed)
        return {**extra, "belief_mode": self.name, "planner": "concession_skeleton", "plan": plan.to_dict(),
                "talk": gen.talk, "generator": gen.source, "generator_problems": gen.problems}
