"""Optimal stopping over (turn, our last offer) with the cost only known as a posterior.

This unifies the two things iteration 5 and 6 established separately.

*The path matters.*  V12, which knew the cost exactly and offered a hair above it,
reached a bargained ratio of 0.9186 -- above the 0.8385 the paper reports -- and a
reward of only 0.5885, because 34.4% of episodes ended in a walk-away and 14 of
the 15 mutual-interest walk-aways had our last offer already *above* the seller's
cost.  The seller exits on absence of movement, so the exit hazard depends on our
concession step, the step depends on where we were, and the value of where we are
depends on which steps remain.  ``CostDPPlanner`` solves that DP for a known cost
and is worth 0.8883 offline against 0.5337 for the best possible single ramp.

*The cost is not known, only believed.*  ``ReservationBelief`` maintains a
posterior from a scenario prior (grouped CV R^2 0.165) and a classifier reading the
seller's ``Talk`` (item-grouped, digit-masked CV AUC 0.9540).  V13 consumed that
posterior through a hand-tuned quantile schedule, which throws away everything
about the distribution except one order statistic.

Here the posterior enters the DP directly.  Because acceptance is impossible below
cost -- 0 of 6,094 measured below-cost offers were accepted -- the expectation over
the posterior collapses into closed form for each candidate level ``L``::

    P(accept)  = P(c <= L) * W(turn, step, above)
    P(walk)    = P(c <= L) * H(turn, step, above) + P(c > L) * H(turn, step, below)
    E[utility | accept] = E[ (1 - L) / (1 - c) | c <= L ]

The recursion is the QMDP approximation: the continuation value is computed under
the *current* posterior, so the planner prices the risk it already knows about but
not the value of the information the next reply will bring.  That understates the
worth of a probe, which is the conservative direction -- it never over-probes on
the promise of information it has not yet received.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np

from .schemas import CandidateAction, CanonicalState, OpponentBelief, ScoredCandidate
from .step_response_surface import StepResponseSurface

DEFAULT_LEVELS = tuple(round(x, 3) for x in np.arange(0.05, 1.0001, 0.025))


class BeliefDPPlanner:
    """Plan the concession path against a posterior over the counterparty's cost.

    The buyer supplies the posterior on candidate metadata as ``cost_grid`` and
    ``cost_posterior`` (and ``last_own_level``).  Without them the planner scores
    candidates on the surface alone, which is the behaviour of a policy with no
    cost belief.
    """

    def __init__(self, surface: Optional[StepResponseSurface] = None,
                 levels: Sequence[float] = DEFAULT_LEVELS):
        self.surface = surface or StepResponseSurface()
        self.levels = np.asarray(levels, dtype=float)

    # -- expectations over the posterior, precomputed once per decision ---------
    def _moments(self, grid: np.ndarray, post: np.ndarray):
        """``P(c <= L)`` and ``E[(1-L)/(1-c) | c <= L]`` for every planning level."""
        mass = np.empty(len(self.levels))
        utility = np.empty(len(self.levels))
        # 1/(1-c) blows up as c -> 1; clip at the environment's own scale, where a
        # budget-equal cost means zero achievable surplus.
        inv = 1.0 / np.maximum(1e-3, 1.0 - grid)
        for i, L in enumerate(self.levels):
            below = grid <= L
            m = float(post[below].sum())
            mass[i] = m
            if m > 1e-12:
                utility[i] = float(np.clip((1.0 - L) * (post[below] @ inv[below]) / m, -1.0, 1.0))
            else:
                utility[i] = 0.0
        return mass, utility

    def _transition(self, turn: int, max_turns: int, mass: np.ndarray):
        """``(P(accept), P(walk))`` for every ``(from level i, to level j)`` pair.

        Vectorised because the recursion is solved on every decision -- once per
        turn live, and once per simulated turn offline.  The loop version took
        long enough that the offline sweep was the bottleneck.
        """
        n = len(self.levels)
        steps = self.levels[None, :] - self.levels[:, None]          # (i, j)
        buckets = np.searchsorted(self.surface.step_edges, steps, side="right") - 1
        np.clip(buckets, 0, self.surface.W.shape[1] - 1, out=buckets)
        t = self.surface._turn_index(turn, max_turns)
        pa_up = self.surface.W[t, :, 1][buckets]
        ph_up = self.surface.H[t, :, 1][buckets]
        ph_dn = self.surface.H[t, :, 0][buckets]
        pa = mass[None, :] * pa_up
        ph = mass[None, :] * ph_up + (1.0 - mass[None, :]) * ph_dn
        return pa, ph, np.tril(np.ones((n, n), dtype=bool)).T        # j >= i

    def backward(self, mass: np.ndarray, utility: np.ndarray, turn: int,
                 max_turns: int, outside: float = 0.0) -> np.ndarray:
        n = len(self.levels)
        V = np.full((max_turns + 2, n), outside, dtype=float)
        for t in range(max_turns, turn - 1, -1):
            pa, ph, allowed = self._transition(t, max_turns, mass)
            nxt = V[t + 1][None, :] if t < max_turns else np.full((1, n), outside)
            value = pa * utility[None, :] + (1.0 - pa) * ((1.0 - ph) * nxt + ph * outside)
            value = np.where(allowed, value, -np.inf)
            V[t] = np.maximum(value.max(axis=1), outside)
        return V

    def plan(self, grid: np.ndarray, post: np.ndarray, turn: int, max_turns: int,
             last_level: Optional[float], outside: float = 0.0):
        """Return ``(best next level, continuation value, its value)``."""
        mass, utility = self._moments(grid, post)
        n = len(self.levels)
        V = self.backward(mass, utility, turn, max_turns, outside)
        i0 = 0 if last_level is None else min(int(np.searchsorted(self.levels, last_level - 1e-9)), n - 1)
        steps = self.levels - (0.0 if last_level is None else last_level)
        if last_level is None:
            steps = np.zeros(n)
        buckets = np.clip(np.searchsorted(self.surface.step_edges, steps, side="right") - 1,
                          0, self.surface.W.shape[1] - 1)
        t = self.surface._turn_index(turn, max_turns)
        pa = mass * self.surface.W[t, :, 1][buckets]
        ph = mass * self.surface.H[t, :, 1][buckets] + (1.0 - mass) * self.surface.H[t, :, 0][buckets]
        nxt = V[turn + 1] if turn < max_turns else np.full(n, outside)
        value = pa * utility + (1.0 - pa) * ((1.0 - ph) * nxt + ph * outside)
        value[:i0] = -np.inf
        j = int(np.argmax(value))
        continuation = float(V[turn + 1, i0]) if turn < max_turns else outside
        return float(self.levels[j]), continuation, float(value[j])

    def rank(self, state: CanonicalState, belief: OpponentBelief,
             candidates: Iterable[CandidateAction]) -> List[ScoredCandidate]:
        del belief
        items = list(candidates)
        if not items:
            raise ValueError("Environment adapter produced no candidate actions.")
        outside = state.own_outside_option / max(1e-9, state.own_value_scale)
        turn, max_turns = int(state.turn), int(state.max_turns)
        grid = post = None
        last_level = None
        for c in items:
            if c.metadata.get("cost_grid") is not None and grid is None:
                grid = np.asarray(c.metadata["cost_grid"], dtype=float)
                post = np.asarray(c.metadata["cost_posterior"], dtype=float)
            if c.metadata.get("last_own_level") is not None:
                last_level = float(c.metadata["last_own_level"])

        target = None
        continuation = outside
        mass = None
        if grid is not None and post is not None and post.sum() > 0:
            post = post / post.sum()
            target, continuation, _ = self.plan(grid, post, turn, max_turns, last_level, outside)
            mass = lambda L: float(post[grid <= L].sum())  # noqa: E731

        scored: List[ScoredCandidate] = []
        for c in items:
            ratio = float(c.metadata.get("price_ratio") or 0.0)
            if c.action_type == "accept":
                pa, ph, score = 1.0, 0.0, c.own_utility_normalized
            elif c.action_type == "quit":
                pa, ph, score = 0.0, 1.0, outside
            else:
                step = 0.0 if last_level is None else max(0.0, ratio - last_level)
                pa_up, ph_up = self.surface.probabilities(turn, max_turns, step, True)
                _, ph_dn = self.surface.probabilities(turn, max_turns, step, False)
                m = 1.0 if mass is None else mass(ratio)
                pa = m * pa_up
                ph = m * ph_up + (1.0 - m) * ph_dn
                score = pa * c.own_utility_normalized + (1.0 - pa) * ((1.0 - ph) * continuation + ph * outside)
                if target is not None:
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
                    "planner": "belief_dp_step_surface",
                    "p_accept": float(pa),
                    "p_walk": float(ph),
                    "p_above_cost": None if mass is None else float(mass(ratio)),
                    "dp_target_level": target,
                    "continuation_value": float(continuation),
                    "last_own_level": last_level,
                },
            ))
        return sorted(scored, key=lambda s: (s.score, s.candidate.own_utility), reverse=True)
