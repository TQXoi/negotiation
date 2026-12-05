"""Optimal stopping over (turn, our own last offer) against the measured surface.

Why the extra state dimension
-----------------------------
Iteration 2 diagnosed V9's failure as a missing state: its finite-horizon DP
recursed on the turn index alone, with our previous offer frozen, so it could not
see that offering low now preserves the ability to make a large concession later.
Iteration 5 made that omission expensive in the other direction.  V12, which reads
the seller's stated cost and offers a hair above it, reached a bargained ratio of
0.9186 -- above the 0.8385 the paper's trained model reports -- and still scored
only 0.5885 reward, because its deal rate on mutual-interest scenarios fell to
0.683 and 34.4% of episodes ended in a walk-away.  14 of 15 of those walk-aways
had our last offer *above* the seller's cost: the seller exits on absence of
movement, and 32.9% of V12's consecutive offers were bit-identical.

The exit hazard therefore depends on the step, the step depends on where we were,
and the value of where we are depends on what steps remain.  That is a DP over
``(turn, last offer level)``, which is what this planner solves.  On the measured
surface, solving it with the cost known scores **0.8883** against 0.5337 for the
best possible single concession ramp.

The DP is small enough to solve per decision: 39 levels x 6 turns.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np

from .schemas import CandidateAction, CanonicalState, OpponentBelief, ScoredCandidate
from .step_response_surface import StepResponseSurface

#: Offer levels the DP plans over, as fractions of budget.
DEFAULT_LEVELS = tuple(round(x, 3) for x in np.arange(0.05, 1.0001, 0.025))


class CostDPPlanner:
    """Plan the whole concession path, given a point estimate of the cost.

    ``cost_ratio`` is read from candidate metadata (``stated_cost_ratio``) so the
    belief stays the buyer's responsibility.  When it is absent the planner falls
    back to scoring each candidate on the surface alone, which is the behaviour a
    policy without a cost estimate should have.
    """

    def __init__(self, surface: Optional[StepResponseSurface] = None,
                 levels: Sequence[float] = DEFAULT_LEVELS):
        self.surface = surface or StepResponseSurface()
        self.levels = np.asarray(levels, dtype=float)

    def solve(self, cost_ratio: float, turn: int, max_turns: int) -> np.ndarray:
        """``V[t, i]`` = value at turn ``t`` having last offered ``levels[i]``.

        Utility is ``(1 - level) / (1 - cost_ratio)``, the environment's reward for
        a mutual-interest deal, so the planner optimises the reported metric rather
        than a proxy.
        """
        n = len(self.levels)
        utility = np.clip((1.0 - self.levels) / max(1e-9, 1.0 - cost_ratio), -1.0, 1.0)
        above = self.levels >= cost_ratio
        V = np.zeros((max_turns + 2, n))
        for t in range(max_turns, turn - 1, -1):
            for i in range(n):
                best = 0.0
                for j in range(i, n):
                    step = float(self.levels[j] - self.levels[i])
                    pa, ph = self.surface.probabilities(t, max_turns, step, bool(above[j]))
                    nxt = V[t + 1, j] if t < max_turns else 0.0
                    value = pa * utility[j] + (1.0 - pa) * (1.0 - ph) * nxt
                    if value > best:
                        best = value
                V[t, i] = best
        return V

    def _best_next(self, cost_ratio: float, turn: int, max_turns: int,
                   last_level: Optional[float]) -> float:
        V = self.solve(cost_ratio, turn, max_turns)
        utility = np.clip((1.0 - self.levels) / max(1e-9, 1.0 - cost_ratio), -1.0, 1.0)
        above = self.levels >= cost_ratio
        i = 0 if last_level is None else int(np.searchsorted(self.levels, last_level - 1e-9))
        i = min(max(i, 0), len(self.levels) - 1)
        best_value, best_level = -np.inf, float(self.levels[i])
        for j in range(i, len(self.levels)):
            step = 0.0 if last_level is None else float(self.levels[j] - last_level)
            pa, ph = self.surface.probabilities(turn, max_turns, step, bool(above[j]))
            nxt = V[turn + 1, j] if turn < max_turns else 0.0
            value = pa * utility[j] + (1.0 - pa) * (1.0 - ph) * nxt
            if value > best_value:
                best_value, best_level = value, float(self.levels[j])
        return best_level

    def rank(self, state: CanonicalState, belief: OpponentBelief,
             candidates: Iterable[CandidateAction]) -> List[ScoredCandidate]:
        del belief
        items = list(candidates)
        if not items:
            raise ValueError("Environment adapter produced no candidate actions.")
        outside = state.own_outside_option / max(1e-9, state.own_value_scale)
        turn, max_turns = int(state.turn), int(state.max_turns)
        offers = [c for c in items if c.action_type == "offer"]
        cost_ratio = None
        last_level = None
        for c in offers:
            if c.metadata.get("stated_cost_ratio") is not None:
                cost_ratio = float(c.metadata["stated_cost_ratio"])
            if c.metadata.get("last_own_level") is not None:
                last_level = float(c.metadata["last_own_level"])

        if cost_ratio is None:
            target = None
            continuation = outside
        else:
            target = self._best_next(cost_ratio, turn, max_turns, last_level)
            V = self.solve(cost_ratio, turn, max_turns)
            i = 0 if last_level is None else min(int(np.searchsorted(self.levels, last_level - 1e-9)),
                                                 len(self.levels) - 1)
            continuation = float(V[turn + 1, i]) if turn < max_turns else outside

        scored: List[ScoredCandidate] = []
        for c in items:
            ratio = float(c.metadata.get("price_ratio") or 0.0)
            if c.action_type == "accept":
                pa, ph, score = 1.0, 0.0, c.own_utility_normalized
            elif c.action_type == "quit":
                pa, ph, score = 0.0, 1.0, outside
            else:
                step = 0.0 if last_level is None else max(0.0, ratio - last_level)
                above = cost_ratio is None or ratio >= cost_ratio
                pa, ph = self.surface.probabilities(turn, max_turns, step, above)
                score = pa * c.own_utility_normalized + (1.0 - pa) * ((1.0 - ph) * continuation + ph * outside)
                if target is not None:
                    # Break ties toward the level the DP actually chose; candidate
                    # grids are coarser than the DP's, so the nearest one wins.
                    score -= 1e-4 * abs(ratio - target)
            scored.append(ScoredCandidate(
                candidate=c,
                p_accept=float(pa),
                p_quit=float(ph),
                exploitation_value=float(pa * c.own_utility_normalized),
                exploration_value=0.0,
                risk_penalty=float(ph * max(0.0, c.own_utility_normalized - outside)),
                score=float(score),
                diagnostics={
                    "planner": "cost_dp_step_surface",
                    "p_accept": float(pa),
                    "p_walk": float(ph),
                    "dp_target_level": target,
                    "continuation_value": float(continuation),
                    "cost_ratio_used": cost_ratio,
                    "last_own_level": last_level,
                },
            ))
        return sorted(scored, key=lambda s: (s.score, s.candidate.own_utility), reverse=True)
