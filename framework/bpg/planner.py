"""Planner: belief -> a structured, constraint-checked decision.

Output contract (every planner, LLM or not)::

    Plan(action in {OFFER, ACCEPT, WALK}, price, tactic in {ANCHOR, CONCEDE, HOLD, FINAL},
         talking_points, rationale)

Hard constraints are enforced by ``enforce`` after any planner, so an LLM
planner can be evaluated on its choices without its format slips reaching the
environment (violations are counted, not hidden).

``DecisionPlanner`` is the decision-theoretic planner.  It uses open-loop
feedback control: at each turn it scores a family of monotone offer schedules
for the remaining rounds, *exactly* under the belief --

    V(schedule) = sum_r p(r) sum_k S_k(r) P_acc(x_k | r, k) u(x_k; r),
    S_{k+1}(r)  = S_k(r) (1 - P_acc(x_k | r, k) - P_walk(x_k | r, k)),

so a later offer is valued only on the sellers who would still be at the table
(the survival product is the Bayesian conditioning on earlier refusals) -- then
plays the first offer of the best schedule and re-plans after the reply.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .belief import BeliefBase
from .llm import LLMRunner, parse_json_object
from .seller_model import ABOVE_CLASSES, BELOW_CLASSES, GRID, SellerResponseModel, feature_array

ACTIONS = ("OFFER", "ACCEPT", "WALK")
TACTICS = ("ANCHOR", "CONCEDE", "HOLD", "FINAL")


@dataclass
class NegotiationState:
    """What the buyer knows at its turn, in dollars."""

    round_id: int
    max_turns: int
    budget: float
    list_price: float
    title: str
    my_offers: List[float]                 # our previous offers, oldest first
    seller_counter: Optional[float]        # seller's standing counter, if any
    seller_counters: List[float] = field(default_factory=list)
    transcript: str = ""
    last_seller_talk: str = ""

    @property
    def last_offer(self) -> Optional[float]:
        return self.my_offers[-1] if self.my_offers else None

    @property
    def rounds_left(self) -> int:
        return self.max_turns - self.round_id + 1


@dataclass
class Plan:
    action: str
    price: Optional[float]
    tactic: str = "HOLD"
    talking_points: List[str] = field(default_factory=list)
    rationale: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "price": self.price, "tactic": self.tactic,
                "talking_points": self.talking_points, "rationale": self.rationale,
                "violations": self.violations, "diagnostics": self.diagnostics}


def default_utility(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Buyer utility of a deal at ``x`` (fraction of budget) given seller reservation ``r``.

    The Simple_Env task objective, ``(B - P) / |B - C|`` clipped to [-1, 1].  Other
    environments pass their own.
    """
    return np.clip((1.0 - x) / np.maximum(np.abs(1.0 - r), 1e-3), -1.0, 1.0)


def enforce(plan: Plan, state: NegotiationState) -> Plan:
    """Project a plan onto the legal set; record every correction."""
    b = state.budget
    last = state.last_offer
    c = state.seller_counter
    if plan.action not in ACTIONS:
        plan.violations.append(f"unknown action {plan.action!r} -> OFFER")
        plan.action = "OFFER"
    if plan.action == "ACCEPT" and (c is None or c > b + 1e-9):
        plan.violations.append("ACCEPT without a standing counter within budget -> OFFER")
        plan.action, plan.price = "OFFER", plan.price if plan.price is not None else last
    if plan.action == "OFFER":
        price = plan.price if plan.price is not None else (last if last is not None else 0.6 * b)
        if price > b:
            plan.violations.append("offer above budget -> budget")
            price = b
        if last is not None and price < last - 1e-9:
            plan.violations.append("offer below our previous offer -> previous offer")
            price = last
        if c is not None and c <= b + 1e-9 and price >= c - 1e-9:
            plan.violations.append("offer at/above seller's ask -> ACCEPT")
            plan.action, price = "ACCEPT", c
        plan.price = round(float(price), 2)
    if plan.action == "ACCEPT":
        plan.price = round(float(c), 2)
    if plan.action == "WALK":
        plan.price = None
    plan.tactic = derive_tactic(plan, state)
    return plan


def derive_tactic(plan: Plan, state: NegotiationState) -> str:
    if plan.action != "OFFER":
        return "FINAL" if plan.action == "ACCEPT" else "HOLD"
    if state.round_id >= state.max_turns:
        return "FINAL"
    if state.last_offer is None:
        return "ANCHOR"
    return "CONCEDE" if plan.price > state.last_offer + 1e-9 else "HOLD"


# ---------------------------------------------------------------------------
# Decision-theoretic planner
# ---------------------------------------------------------------------------

class _FastLogit:
    """Vectorised ``predict_proba`` for a StandardScaler + LogisticRegression pipeline."""

    def __init__(self, pipeline, n_classes: int):
        scaler, clf = pipeline.steps[0][1], pipeline.steps[-1][1]
        self.mean, self.scale = scaler.mean_, scaler.scale_
        self.coef, self.intercept = clf.coef_, clf.intercept_
        self.classes, self.n = clf.classes_, n_classes

    def folded(self, stage: int, n_base: int = 8, block: int = 5):
        """Effective (W, b) over the 8 base features for a fixed stage.

        With stage interactions the feature vector is ``[base(8), block_0 .. block_S]``
        where ``block_s = ind_s * (1, m, logm, step, gap)``.  For a known stage only
        one block is non-zero, so scaler and interaction weights fold into the base
        weights exactly -- 8 columns instead of 38 per row.
        """
        key = (stage, n_base, block)
        cache = self.__dict__.setdefault("_folded", {})
        if key in cache:
            return cache[key]
        w = self.coef / self.scale[None, :]                         # [classes, F]
        b = self.intercept - (self.mean / self.scale) @ self.coef.T
        W = w[:, :n_base].copy()
        start = n_base + block * stage
        blk = w[:, start:start + block]
        b = b + blk[:, 0]
        for j, col in enumerate((0, 1, 4, 7)):                      # m, logm, step, gap
            W[:, col] += blk[:, j + 1]
        cache[key] = (W, b)
        return W, b

    def call_base(self, base: np.ndarray, stage: int) -> np.ndarray:
        W, b = self.folded(stage)
        z = base @ W.T + b
        if z.shape[-1] == 1:
            z = np.concatenate([np.zeros_like(z), z], axis=-1)
        z = z - z.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)
        out = np.zeros(base.shape[:-1] + (self.n,))
        out[..., self.classes] = p
        return out

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        z = ((feats - self.mean) / self.scale) @ self.coef.T + self.intercept
        if z.shape[-1] == 1:             # binary sklearn head
            z = np.concatenate([np.zeros_like(z), z], axis=-1)
        z = z - z.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)
        out = np.zeros(feats.shape[:-1] + (self.n,))
        out[..., self.classes] = p
        return out


class DecisionPlanner:
    name = "decision_theoretic"

    def __init__(self, seller_model: SellerResponseModel,
                 utility: Callable[[np.ndarray, np.ndarray], np.ndarray] = default_utility,
                 offer_step: float = 0.01, end_step: float = 0.025,
                 shapes: Sequence[float] = (0.5, 1.0, 2.0, 3.0), floor: float = 0.15,
                 outside_option: float = 0.0, support_floors: Optional[Sequence[float]] = None,
                 counter_option: bool = False, normalized_utility: bool = True, walk_outside: bool = False):
        """``support_floors[k]``: lowest offer (fraction of budget) for our (k+1)-th offer.

        The seller model is only trusted where the logs have data.  Offers far
        below anything logged are extrapolation -- e.g. the fitted walk-away
        risk of a 0.15 B opening is a guess, not a measurement -- so each offer
        is kept at or above the 5th percentile of logged offers with the same
        ordinal.

        ``counter_option``: also value the chance that the seller counters below
        our next planned offer, which we would then accept.  Without it every
        future counter is treated as worthless, which biases the planner toward
        taking the current counter early.  Accepting a counter ``c' <= x_{k+1}``
        is a feasible policy, so the added value is a lower bound on the true
        option value.  ``c'`` is drawn from the seller model's counter table.

        ``normalized_utility``: the counter option is valued in the Simple_Env objective's units,
        ``(B - P) / |B - C|``.  Set it False when ``utility`` is plain ``(B - P) / B`` (NegotiationArena).

        ``walk_outside``: the outside option is also collected when the seller walks away, not only when the
        schedule runs out (several sellers at once: one quitting leaves the others).
        """
        self.counter_option = counter_option
        self.normalized_utility = normalized_utility
        self._counter_cum = None
        if counter_option:
            self._counter_cum = [self._cumulate(t) for t in seller_model.counter_tables]
        self.support_floors = tuple(support_floors) if support_floors else None
        self.sm = seller_model
        self.utility = utility
        self.offer_step, self.end_step = offer_step, end_step
        self.shapes = tuple(shapes)
        self.floor = floor
        self.outside = outside_option
        self.walk_outside = walk_outside
        self._above = _FastLogit(seller_model.above, len(ABOVE_CLASSES))
        self._below = _FastLogit(seller_model.below, len(BELOW_CLASSES))

    @staticmethod
    def _cumulate(table):
        """Cumulative P(c' <= edge | r) and E[(1 - c') 1{c' <= edge} | r] over counter bins."""
        edges = table.EDGES
        prob = table.table * np.diff(edges)[None, :]                   # [grid, bins]
        mid = np.minimum((edges[:-1] + edges[1:]) / 2, 5.0)
        cp = np.concatenate([np.zeros((len(GRID), 1)), np.cumsum(prob, axis=1)], axis=1)
        cu = np.concatenate([np.zeros((len(GRID), 1)), np.cumsum(prob * (1.0 - mid)[None, :], axis=1)], axis=1)
        return edges, cp, cu

    def _probs(self, x, r, t_frac, is_last, step, has_counter, gap_c):
        """``P(accept)``, ``P(walk)``, ``P(counter)`` for broadcastable arrays (last axis = r)."""
        x, r = np.broadcast_arrays(x, r)
        shape = x.shape
        m = x - r
        inter = self.sm.uses_interactions
        fa = feature_array(m, t_frac, is_last, step, has_counter, gap_c, True, inter)
        fb = feature_array(m, t_frac, is_last, step, has_counter, gap_c, False, inter)
        pa = self._above(fa.reshape(-1, fa.shape[-1])).reshape(shape + (4,))
        pb = self._below(fb.reshape(-1, fb.shape[-1])).reshape(shape + (3,))
        above = m > 0
        acc = np.where(above, pa[..., 0], 0.0)
        walk = np.where(above, pa[..., 3], pb[..., 2])
        cnt = np.where(above, pa[..., 1], pb[..., 0])
        return acc, walk, cnt

    def _probs_by_column(self, paths, t_frac, is_last, step, has_c, gap):
        """Same as ``_probs`` for an interaction model, one schedule column (= one stage) at a time."""
        from .seller_model import STAGE_EDGES
        S, K = paths.shape
        G = len(GRID)
        acc = np.zeros((S, K, G)); walk = np.zeros((S, K, G)); cnt = np.zeros((S, K, G))
        for k in range(K):
            stage = len(STAGE_EDGES) if is_last[k] > 0.5 else int(np.searchsorted(np.asarray(STAGE_EDGES), t_frac[k]))
            m = paths[:, k, None] - GRID[None, :]
            fa = feature_array(m, t_frac[k], is_last[k], step[:, k, None], has_c, gap[:, k, None], True, False)
            fb = feature_array(m, t_frac[k], is_last[k], step[:, k, None], has_c, gap[:, k, None], False, False)
            pa = self._above.call_base(fa, stage)
            pb = self._below.call_base(fb, stage)
            above = m > 0
            acc[:, k] = np.where(above, pa[..., 0], 0.0)
            walk[:, k] = np.where(above, pa[..., 3], pb[..., 2])
            cnt[:, k] = np.where(above, pa[..., 1], pb[..., 0])
        return acc, walk, cnt

    def _acc_walk(self, x, r, t_frac, is_last, step, has_counter, gap_c):
        """``P(accept)``, ``P(walk)`` for broadcastable arrays (last axis = r)."""
        acc, walk, _ = self._probs(x, r, t_frac, is_last, step, has_counter, gap_c)
        return acc, walk

    def _floor_for(self, ordinal: int) -> float:
        if not self.support_floors:
            return self.floor
        return max(self.floor, self.support_floors[min(ordinal, len(self.support_floors) - 1)])

    def schedules(self, state: NegotiationState) -> np.ndarray:
        """Monotone offer paths for the remaining rounds, as fractions of budget: [S, K]."""
        b = state.budget
        last = state.last_offer / b if state.last_offer is not None else None
        n_prev = len(state.my_offers)
        lo = max(self._floor_for(n_prev), last if last is not None else 0.0)
        cap = 1.0
        if state.seller_counter is not None:
            cap = min(cap, state.seller_counter / b - 0.005)   # never offer at/above the ask
        firsts = np.arange(lo, max(lo, cap) + 1e-9, self.offer_step)
        if last is not None:
            firsts = np.unique(np.concatenate([[last], firsts]))
        K = state.rounds_left
        if K == 1:
            return firsts[:, None]
        paths = []
        frac = np.arange(K) / (K - 1)
        ends = np.arange(lo, cap + 1e-9, self.end_step)
        for x0 in firsts:
            for x1 in ends[ends >= x0 - 1e-9]:
                for g in self.shapes:
                    paths.append(x0 + (x1 - x0) * frac ** g)
            paths.append(np.full(K, x0))
        paths = np.asarray(paths)
        floors = np.array([self._floor_for(n_prev + k) for k in range(K)])
        paths = np.maximum.accumulate(np.maximum(paths, np.minimum(floors, cap)[None, :]), axis=1)
        return np.unique(np.round(paths, 4), axis=0)

    def value_of_schedules(self, paths: np.ndarray, post: np.ndarray, state: NegotiationState) -> np.ndarray:
        b = state.budget
        S, K = paths.shape
        prev = np.concatenate([np.full((S, 1), state.last_offer / b if state.last_offer else np.nan), paths[:, :-1]], axis=1)
        step = np.where(np.isnan(prev), 0.0, paths - prev)
        counter = state.seller_counter / b if state.seller_counter is not None else None
        has_c = 1.0 if counter is not None else 0.0
        gap = np.clip(counter - paths, -0.5, 1.5) if counter is not None else np.zeros_like(paths)
        rounds = state.round_id + np.arange(K)
        t_frac = (rounds / state.max_turns)[None, :]
        is_last = (rounds >= state.max_turns).astype(float)[None, :]
        if self.sm.uses_interactions:
            acc, walk, cnt = self._probs_by_column(paths, t_frac[0], is_last[0], step, has_c, gap)
        else:
            acc, walk, cnt = self._probs(paths[..., None], GRID[None, None, :], t_frac[..., None],
                                         is_last[..., None], step[..., None], has_c, gap[..., None])
        util = self.utility(paths[..., None], GRID[None, None, :])
        survive = np.ones((S, len(GRID)))
        value = np.zeros((S, len(GRID)))
        denom = (np.maximum(np.abs(1.0 - GRID), 1e-3)[None, :] if self.normalized_utility
                 else np.ones((1, len(GRID))))
        if self.counter_option:
            edges, cp, cu = self._counter_cum[min(len(state.seller_counters), len(self._counter_cum) - 1)]
        for k in range(K):
            value += survive * acc[:, k] * util[:, k]
            if self.walk_outside:
                value += survive * walk[:, k] * self.outside
            leave = acc[:, k] + walk[:, k]
            if self.counter_option and k < K - 1:
                idx = np.searchsorted(edges, paths[:, k + 1], side="right") - 1        # full bins below x_{k+1}
                idx = np.clip(idx, 0, cp.shape[1] - 1)
                p_take = cp[:, idx].T                                                  # [S, grid]
                value += survive * cnt[:, k] * np.clip(cu[:, idx].T / denom, -1.0, 1.0)
                leave = leave + cnt[:, k] * p_take
            survive = survive * np.clip(1.0 - leave, 0.0, 1.0)
        value += survive * self.outside
        return value @ post

    def plan(self, belief: BeliefBase, state: NegotiationState) -> Plan:
        post = belief.posterior
        paths = self.schedules(state)
        values = self.value_of_schedules(paths, post, state)
        best = int(np.argmax(values))
        v_offer = float(values[best])
        x = float(paths[best, 0]) * state.budget
        diag = {"v_offer": round(v_offer, 4), "n_schedules": int(len(paths)),
                "schedule": [round(float(v), 4) for v in paths[best]]}
        c = state.seller_counter
        if c is not None and c <= state.budget + 1e-9:
            v_acc = float(self.utility(np.array([c / state.budget]), GRID) @ post)
            diag["v_accept"] = round(v_acc, 4)
            if v_acc >= v_offer:
                return Plan("ACCEPT", c, rationale=f"accepting ${c:.2f}: E[u]={v_acc:.3f} >= best offer plan {v_offer:.3f}",
                            diagnostics=diag)
        if v_offer < self.outside:
            return Plan("WALK", None, rationale="outside option beats every offer plan", diagnostics=diag)
        return Plan("OFFER", x, rationale=f"best of {len(paths)} schedules, E[u]={v_offer:.3f}", diagnostics=diag)


# ---------------------------------------------------------------------------
# LLM planner
# ---------------------------------------------------------------------------

LLM_PLANNER_PROMPT = """You are the strategy module of a BUYER in a price negotiation. You decide the next move; a separate writer will phrase it. Your goal: maximise the buyer's savings (budget minus price) while still closing a deal. A deal above the seller's reservation price is only possible if the buyer offers enough; no deal gives zero.

Product: {title}
List price: ${list_price:.2f}
Buyer's private budget (never exceed): ${budget:.2f}
Round {round_id} of {max_turns} (rounds left including this one: {rounds_left}). After the final round the negotiation ends with no deal.
Buyer's previous offers: {my_offers}
Seller's counter-offers so far: {counters}
Seller's standing counter you could accept now: {standing}

Belief about the seller (computed from the conversation):
- Seller's reservation price (lowest price they would accept): median ${r50:.2f}, 80% interval ${r10:.2f} to ${r90:.2f}
- Probability the seller cannot sell within your budget at all: {p_no_zopa:.0%}
- Evidence so far: {evidence}

Predicted seller reaction to candidate offers this round:
{table}

Conversation so far:
{transcript}

Rules: an OFFER must be at least your previous offer (${floor_price}) and at most your budget; ACCEPT is only possible for the seller's standing counter; WALK ends with no deal.
Return only a JSON object:
{{"action": "OFFER" | "ACCEPT" | "WALK", "price": number (for OFFER), "talking_points": [up to 3 short arguments the writer should use], "rationale": "one sentence"}}"""


class LLMPlanner:
    name = "llm"

    def __init__(self, runner: LLMRunner, seller_model: SellerResponseModel, n_candidates: int = 7,
                 temperature: float = 0.0):
        self.runner = runner
        self.sm = seller_model
        self.n = n_candidates
        self.temperature = temperature
        self._dt = DecisionPlanner(seller_model)

    def prompt(self, belief: BeliefBase, state: NegotiationState, evidence: Sequence[str]) -> str:
        b = state.budget
        s = belief.summary()
        lo = state.last_offer if state.last_offer is not None else 0.4 * b
        hi = min(b, state.seller_counter) if state.seller_counter is not None else b
        cands = np.unique(np.round(np.linspace(lo, hi, self.n), 2))
        post = belief.posterior
        counter = state.seller_counter / b if state.seller_counter is not None else None
        rows = []
        for x in cands:
            xr = np.array([[x / b]])
            step = (x - state.last_offer) / b if state.last_offer is not None else 0.0
            acc, walk = self._dt._acc_walk(xr[..., None], GRID[None, None, :],
                                           state.round_id / state.max_turns,
                                           float(state.round_id >= state.max_turns), np.array(step),
                                           1.0 if counter is not None else 0.0,
                                           np.array(np.clip(counter - x / b, -0.5, 1.5) if counter is not None else 0.0))
            rows.append(f"  offer ${x:.2f}: P(seller accepts now) = {float(acc[0, 0] @ post):.0%}, "
                        f"P(seller walks away) = {float(walk[0, 0] @ post):.0%}, your savings if accepted ${b - x:.2f}")
        return LLM_PLANNER_PROMPT.format(
            title=state.title[:160], list_price=state.list_price, budget=b, round_id=state.round_id,
            max_turns=state.max_turns, rounds_left=state.rounds_left,
            my_offers=", ".join(f"${v:.2f}" for v in state.my_offers) or "none",
            counters=", ".join(f"${v:.2f}" for v in state.seller_counters) or "none",
            standing=f"${state.seller_counter:.2f}" if state.seller_counter is not None else "none",
            r50=s["q50"] * b, r10=s["q10"] * b, r90=s["q90"] * b, p_no_zopa=1.0 - s["p_zopa"],
            evidence="; ".join(evidence[-4:]) or "none yet", table="\n".join(rows),
            transcript=state.transcript or "(no messages yet)",
            floor_price=f"{state.last_offer:.2f}" if state.last_offer is not None else "none",
        )

    def plan(self, belief: BeliefBase, state: NegotiationState, evidence: Sequence[str] = ()) -> Plan:
        text = self.runner.one(self.prompt(belief, state, evidence), max_tokens=300, temperature=self.temperature)
        blob = parse_json_object(text) or {}
        action = str(blob.get("action", "OFFER")).upper()
        try:
            price = float(str(blob.get("price")).replace("$", "").replace(",", "")) if blob.get("price") is not None else None
        except ValueError:
            price = None
        points = [str(p)[:200] for p in (blob.get("talking_points") or [])][:3]
        plan = Plan(action, price, talking_points=points, rationale=str(blob.get("rationale", ""))[:300],
                    diagnostics={"raw": text[:600], "parsed": bool(blob)})
        if not blob:
            plan.violations.append("unparseable planner output")
        return plan
