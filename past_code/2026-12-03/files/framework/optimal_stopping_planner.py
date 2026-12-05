"""Finite-horizon optimal-stopping planner for feasibility x willingness belief.

The deployed ``BeliefUsablePlanner`` scores candidates with eight additive
terms whose weights (``agreement_bonus``, ``information_weight``,
``quit_risk_weight``, ``uncertainty_risk_weight``, ``continuation_weight``,
``early_accept_regret_weight``, ``minimum_probe_utility``,
``max_information_share``) are hand-chosen.  Once the belief supplies a
calibrated ``P(accept | offer, turn)``, none of those terms are needed: the
buyer's problem is exactly optimal stopping under a deadline.

    V(T)  = outside option
    V(t)  = max over feasible offers p of
                pa(p, t) * u(p) + (1 - pa(p, t)) * V(t + 1)
    accept an outstanding offer a  <=>  u(a) >= V(t)

This planner has **no tunable weights**.  Everything it uses is the belief's
acceptance probability, the adapter's own utility, the deadline, and the
outside option.  Continuation value replaces the hand-written continuation,
agreement and accept-regret terms; the falling ``V(t + 1)`` near the deadline
reproduces end-game urgency without a progress heuristic.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Protocol

from .schemas import CandidateAction, CanonicalState, OpponentBelief, ScoredCandidate


class AcceptanceModel(Protocol):
    """Supplies a calibrated acceptance probability for a canonical offer."""

    def p_accept_at(self, own_utility_normalized: float, opponent_cost_ratio: float, turn: int) -> float: ...

    def p_quit_at(self, turn: int) -> float: ...


class OptimalStoppingPlanner:
    """Rank candidates by exact finite-horizon continuation value."""

    def __init__(self, acceptance: Optional[AcceptanceModel] = None):
        self.acceptance = acceptance

    # -- acceptance lookup -------------------------------------------
    def _p_accept(self, state: CanonicalState, candidate: CandidateAction, turn: int) -> float:
        model = self.acceptance or state.metadata.get("acceptance_model")
        if model is None:
            # Without a calibrated model, fall back to the adapter's own prior.
            return max(0.0, min(1.0, candidate.base_acceptance))
        ratio = candidate.metadata.get("price_ratio")
        if ratio is None:
            ratio = candidate.opponent_value_proxy
        return model.p_accept_at(candidate.own_utility_normalized, float(ratio), turn)

    def _p_quit(self, state: CanonicalState, turn: int) -> float:
        model = self.acceptance or state.metadata.get("acceptance_model")
        getter = getattr(model, "p_quit_at", None)
        if getter is None:
            return 0.0
        return max(0.0, min(1.0, float(getter(turn))))

    # -- backward induction ------------------------------------------
    def _continuation_values(
        self,
        state: CanonicalState,
        offers: List[CandidateAction],
    ) -> List[float]:
        """``V[k]`` = value of still negotiating with ``k`` turns remaining."""
        outside = state.own_outside_option / max(1e-9, state.own_value_scale)
        remaining = max(0, int(state.max_turns) - int(state.turn))
        values = [outside]
        for k in range(1, remaining + 1):
            future_turn = int(state.max_turns) - k + 1
            best = outside
            pq = self._p_quit(state, future_turn)
            for candidate in offers:
                pa = self._p_accept(state, candidate, future_turn)
                carry = max(0.0, 1.0 - pa - pq)
                value = pa * candidate.own_utility_normalized + pq * outside + carry * values[-1]
                if value > best:
                    best = value
            values.append(best)
        return values

    def rank(
        self,
        state: CanonicalState,
        belief: OpponentBelief,
        candidates: Iterable[CandidateAction],
    ) -> List[ScoredCandidate]:
        del belief  # the calibrated acceptance model carries the belief
        candidate_list = list(candidates)
        if not candidate_list:
            raise ValueError("Environment adapter produced no candidate actions.")
        offers = [c for c in candidate_list if c.action_type == "offer"]
        outside = state.own_outside_option / max(1e-9, state.own_value_scale)
        values = self._continuation_values(state, offers)
        # Value of reaching the next turn still undecided.
        v_next = values[-1] if len(values) > 1 else outside

        scored: List[ScoredCandidate] = []
        for candidate in candidate_list:
            if candidate.action_type == "accept":
                pa, score = 1.0, candidate.own_utility_normalized
            elif candidate.action_type == "quit":
                pa, score = 0.0, outside
            elif candidate.action_type == "offer":
                pa = self._p_accept(state, candidate, int(state.turn))
                pq = self._p_quit(state, int(state.turn))
                carry = max(0.0, 1.0 - pa - pq)
                score = pa * candidate.own_utility_normalized + pq * outside + carry * v_next
            else:
                pa = self._p_accept(state, candidate, int(state.turn))
                score = (1.0 - pa) * v_next + pa * candidate.own_utility_normalized
            scored.append(
                ScoredCandidate(
                    candidate=candidate,
                    p_accept=pa,
                    p_quit=self._p_quit(state, int(state.turn)) if candidate.action_type == "offer" else 0.0,
                    exploitation_value=pa * candidate.own_utility_normalized,
                    exploration_value=0.0,
                    risk_penalty=0.0,
                    score=score,
                    diagnostics={
                        "planner": "optimal_stopping",
                        "continuation_value": v_next,
                        "turns_remaining": max(0, int(state.max_turns) - int(state.turn)),
                        "outside_option": outside,
                        "calibrated_p_accept": pa,
                    },
                )
            )
        return sorted(scored, key=lambda item: (item.score, item.candidate.own_utility), reverse=True)
