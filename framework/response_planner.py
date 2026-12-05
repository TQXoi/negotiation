"""Planner driven by a measured, action-conditional seller response model.

Iteration 1 of the Simple_Env architecture search showed that a flat concession
hold lowered the settlement price by only 0.010 of budget while raising
``seller_quit`` by 9.4 points, for a net paired loss of -0.0597 [-0.1197, 0.0000].
The diagnosis was that the seller exits on *absence of movement*, so the exit
hazard is endogenous to our own concession pattern and cannot be modelled as the
turn-indexed constant that earlier planners assumed.

This planner therefore scores candidates against a three-way response model

    P(accept, counter, quit | offer level, concession step, turn, seller ask)

fitted on 16,626 logged (our-offer -> seller-response) events from real
AmazonHistoryPrice runs (``checkpoints/simple/response_model_v1.npz``).
Held-out multiclass log loss 0.3539 against 0.5536 for the class base rate;
``P(quit)`` calibration 0.004 / 0.035 / 0.070 / 0.143 / 0.338 predicted against
0.003 / 0.043 / 0.088 / 0.147 / 0.329 actual.  The fitted coefficient on the
concession step is -0.415 for quit and +0.337 for counter, so the model recovers
the iteration-1 mechanism directly rather than being told about it.

Value is finite-horizon optimal stopping with the exit branch made explicit::

    V(T) = outside
    V(t) = max over feasible offers p of
             P(accept|p,t) * u(p) + P(quit|p,t) * outside + P(counter|p,t) * V(t+1)

Only observable features enter the model: our own offer level and step, the turn
index, and the seller's last public ask.  The seller's hidden cost is excluded.

Known limitation: the fit used a random event split, and events from one episode
are correlated, so the reported calibration may be optimistic.  The direction of
the step effect is also visible model-free in the raw cross-tab (quit 0.118 at
step < 0.005 falling to 0.059 at step 0.07-0.15).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from .schemas import CandidateAction, CanonicalState, OpponentBelief, ScoredCandidate


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "checkpoints" / "simple" / "response_model_v1.npz"


class SellerResponseModel:
    """Multinomial ``P(accept, counter, quit)`` over observable action features."""

    def __init__(self, path: str | Path = DEFAULT_MODEL):
        blob = np.load(Path(path), allow_pickle=True)
        self.W = np.asarray(blob["W"], dtype=float)
        self.mu = np.asarray(blob["mu"], dtype=float)
        self.sd = np.asarray(blob["sd"], dtype=float)

    @staticmethod
    def _features(level: float, step: float, turn: int, max_turns: int, ask: float) -> np.ndarray:
        t = turn / max(1, max_turns)
        return np.array([level, step, t, ask, level * t, step * t, level - ask], dtype=float)

    def predict(self, level: float, step: float, turn: int, max_turns: int, ask: float) -> np.ndarray:
        x = self._features(level, step, turn, max_turns, ask)
        z = np.concatenate([(x - self.mu) / np.maximum(self.sd, 1e-9), [1.0]]) @ self.W
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()


class ResponseModelPlanner:
    """Optimal stopping against the measured action-conditional response model."""

    def __init__(self, model: Optional[SellerResponseModel] = None, model_path: Optional[str] = None):
        self.model = model or SellerResponseModel(model_path or DEFAULT_MODEL)

    @staticmethod
    def _ctx(state: CanonicalState) -> tuple:
        """Seller's last public ask and our own last offer, as budget fractions."""
        ask = 1.0
        mine = None
        scale = max(1e-9, state.own_value_scale)
        for obs in state.observations:
            off = obs.offer
            if obs.actor_id != state.self_id and off is not None and off.price is not None:
                ask = float(off.price) / scale
            resp = obs.response_to_offer
            if resp is not None and resp.price is not None:
                mine = float(resp.price) / scale
        return ask, mine

    def _probs(self, state: CanonicalState, candidate: CandidateAction, turn: int,
               ask: float, last_mine: Optional[float]) -> np.ndarray:
        ratio = candidate.metadata.get("price_ratio")
        if ratio is None:
            ratio = candidate.opponent_value_proxy
        level = float(ratio)
        step = 0.0 if last_mine is None else max(0.0, level - last_mine)
        return self.model.predict(level, step, turn, int(state.max_turns), ask)

    def rank(self, state: CanonicalState, belief: OpponentBelief,
             candidates: Iterable[CandidateAction]) -> List[ScoredCandidate]:
        del belief
        items = list(candidates)
        if not items:
            raise ValueError("Environment adapter produced no candidate actions.")
        outside = state.own_outside_option / max(1e-9, state.own_value_scale)
        ask, last_mine = self._ctx(state)
        offers = [c for c in items if c.action_type == "offer"]

        remaining = max(0, int(state.max_turns) - int(state.turn))
        values = [outside]
        for k in range(1, remaining + 1):
            future_turn = int(state.max_turns) - k + 1
            best = outside
            for c in offers:
                pa, pc, pq = self._probs(state, c, future_turn, ask, last_mine)
                val = pa * c.own_utility_normalized + pq * outside + pc * values[-1]
                if val > best:
                    best = val
            values.append(best)
        v_next = values[-1] if len(values) > 1 else outside

        scored: List[ScoredCandidate] = []
        for c in items:
            if c.action_type == "accept":
                pa, pc, pq = 1.0, 0.0, 0.0
                score = c.own_utility_normalized
            elif c.action_type == "quit":
                pa, pc, pq = 0.0, 0.0, 1.0
                score = outside
            else:
                pa, pc, pq = self._probs(state, c, int(state.turn), ask, last_mine)
                score = pa * c.own_utility_normalized + pq * outside + pc * v_next
            scored.append(ScoredCandidate(
                candidate=c,
                p_accept=float(pa),
                p_quit=float(pq),
                exploitation_value=float(pa * c.own_utility_normalized),
                exploration_value=0.0,
                risk_penalty=float(pq * max(0.0, c.own_utility_normalized - outside)),
                score=float(score),
                diagnostics={
                    "planner": "response_model_optimal_stopping",
                    "p_accept": float(pa),
                    "p_counter": float(pc),
                    "p_quit": float(pq),
                    "continuation_value": float(v_next),
                    "seller_last_ask_ratio": float(ask),
                    "our_last_offer_ratio": float(last_mine) if last_mine is not None else float("nan"),
                    "turns_remaining": remaining,
                },
            ))
        return sorted(scored, key=lambda s: (s.score, s.candidate.own_utility), reverse=True)
