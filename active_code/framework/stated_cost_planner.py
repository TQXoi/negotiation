"""Optimal stopping against a reservation value the opponent has stated.

The response function this planner uses was measured, not assumed.  Over 20,447
``(our offer -> seller response)`` events from real AmazonHistoryPrice runs, with
the offer expressed as a margin over the seller's true cost:

* ``accept`` never once occurred below cost -- 0 of 6,094 below-cost offers in
  mutual-interest scenarios.  The seller is a hard threshold, exactly as its
  prompt instructs ("You should only agree on a deal when the selling price is
  higher than the cost, otherwise, you should quit negotiating").
* Above cost, acceptance does *not* reward a bigger margin.  Pooled over turns,
  ``P(accept)`` is 0.289 at +0-2% over cost and 0.219 at +25% or more; inside a
  turn the ordering is often reversed (round 4: 0.677 at +0-2% against 0.354 at
  +25%).  So the cheapest offer the seller can accept is also close to the most
  likely to be accepted, and there is nothing to buy by conceding further.
* What does move acceptance is the turn index -- the seller's readiness.

That reduces the acceptance surface to ``P(accept | p, t) = 1[p >= C] * W(t)``,
and makes the whole problem one of locating ``C``.  The tables below are the
measured ``+0-3%`` column, which is the band this planner plays in.

An offline exact evaluation of policy classes against this surface, over the 880
mutual-interest scenarios of the 930-item split, gives:

    best single global concession ramp        0.4744
    best ramp conditioned on the scenario     0.4891   (prior R^2 = 0.188)
    oracle that knows C and offers C + 0      0.9400
    paper's RLVR-trained model                0.7664   (reported)

The ramp ceiling of 0.4744 is why iterations 1-4 plateaued at 0.47-0.57 no
matter how the shape was tuned: the entire family is capped there.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from .schemas import CandidateAction, CanonicalState, OpponentBelief, ScoredCandidate

#: ``P(accept | p >= C, turn)``, measured in the +0-3%-over-cost band.
#: Counts per turn: 286 / 264 / 155 / 96 / 71 / 16.
ACCEPT_BY_TURN = (0.020, 0.150, 0.394, 0.640, 0.804, 0.745)
#: ``P(seller walks | p >= C, turn)`` in the same band.
WALK_BY_TURN = (0.000, 0.005, 0.063, 0.059, 0.067, 0.196)


def _table(values, turn: int, max_turns: int) -> float:
    """Read a per-turn table, rescaling when the horizon is not the measured 6."""
    if not values:
        return 0.0
    if max_turns == len(values):
        index = turn - 1
    else:
        index = int(round((turn - 1) / max(1, max_turns - 1) * (len(values) - 1)))
    return float(values[min(max(index, 0), len(values) - 1)])


class StatedCostPlanner:
    """Value offers against ``1[p >= C_hat] * W(t)`` with an explicit walk branch.

    ``V(t)`` is the value of continuing to offer the target price from turn ``t``
    to the deadline::

        V(T + 1) = outside
        V(t)     = W(t) * u(target) + (1 - W(t)) * (1 - H(t)) * V(t + 1)

    and the seller's outstanding ask is accepted only when it beats ``V(t)``.
    Candidates below ``C_hat`` are scored at the outside option, because the
    measurement says they cannot be accepted at all.
    """

    def __init__(self, accept_by_turn=ACCEPT_BY_TURN, walk_by_turn=WALK_BY_TURN):
        self.accept_by_turn = tuple(accept_by_turn)
        self.walk_by_turn = tuple(walk_by_turn)

    @staticmethod
    def _p_above(candidate: CandidateAction) -> float:
        """``P(candidate price >= counterparty cost)``.

        ``p_above_cost`` is the belief's continuous answer (V13).  ``V12`` instead
        reads a single stated figure and marks candidates under it, so the legacy
        ``below_stated_cost`` flag maps to 0.0 / 1.0.  Absent both, assume the
        offer is acceptable, which reproduces the pre-belief planner.
        """
        value = candidate.metadata.get("p_above_cost")
        if value is not None:
            return float(min(max(float(value), 0.0), 1.0))
        return 0.0 if candidate.metadata.get("below_stated_cost") else 1.0

    def _continuation(self, state: CanonicalState, target_utility: float, outside: float) -> float:
        max_turns = int(state.max_turns)
        value = outside
        for turn in range(max_turns, int(state.turn), -1):
            w = _table(self.accept_by_turn, turn, max_turns)
            h = _table(self.walk_by_turn, turn, max_turns)
            value = w * target_utility + (1.0 - w) * (1.0 - h) * value
        return value

    def rank(self, state: CanonicalState, belief: OpponentBelief,
             candidates: Iterable[CandidateAction]) -> List[ScoredCandidate]:
        del belief
        items = list(candidates)
        if not items:
            raise ValueError("Environment adapter produced no candidate actions.")
        outside = state.own_outside_option / max(1e-9, state.own_value_scale)
        turn, max_turns = int(state.turn), int(state.max_turns)
        w_now = _table(self.accept_by_turn, turn, max_turns)
        h_now = _table(self.walk_by_turn, turn, max_turns)

        offers = [c for c in items if c.action_type == "offer"]
        feasible = [c for c in offers if self._p_above(c) > 0.5]
        best_offer = max(feasible or offers, key=lambda c: c.own_utility_normalized, default=None)
        target_utility = best_offer.own_utility_normalized if best_offer is not None else outside
        v_next = self._continuation(state, target_utility, outside)

        scored: List[ScoredCandidate] = []
        for c in items:
            if c.action_type == "accept":
                pa, ph = 1.0, 0.0
                score = c.own_utility_normalized
            elif c.action_type == "quit":
                pa, ph = 0.0, 1.0
                score = outside
            else:
                # Acceptance requires being at or above the seller's cost -- 0 of
                # 6,094 below-cost offers were ever accepted -- so the belief's
                # ``P(cost <= price)`` multiplies the turn's readiness directly.
                p_above = self._p_above(c)
                pa, ph = w_now * p_above, h_now
                score = pa * c.own_utility_normalized + (1.0 - pa) * ((1.0 - ph) * v_next + ph * outside)
            scored.append(ScoredCandidate(
                candidate=c,
                p_accept=float(pa),
                p_quit=float(ph),
                exploitation_value=float(pa * c.own_utility_normalized),
                exploration_value=0.0,
                risk_penalty=float(ph * max(0.0, c.own_utility_normalized - outside)),
                score=float(score),
                diagnostics={
                    "planner": "stated_cost_optimal_stopping",
                    "p_accept": float(pa),
                    "p_walk": float(ph),
                    "continuation_value": float(v_next),
                    "p_above_cost": float(self._p_above(c)) if c.action_type == "offer" else None,
                    "target_utility": float(target_utility),
                },
            ))
        return sorted(scored, key=lambda s: (s.score, s.candidate.own_utility), reverse=True)
