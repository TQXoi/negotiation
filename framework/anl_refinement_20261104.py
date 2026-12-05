"""Isolated ANL revisions. No opponent utility or offline fitted parameters.

Import only after the local ANL platform paths have been configured.
Original archived ANL source files are never changed.
"""
from belief_planner_anl.anl2025.agent import BeliefGlobalPlannerANL2025Center
from belief_planner_anl.anl2025.belief import EdgePreferenceBelief
from belief_planner_anl.anl2025.planner import GlobalContinuationPlanner


class ShrunkPreferenceBelief(EdgePreferenceBelief):
    """Temper frequency extrema with five fixed pseudo-observations.

This is an explicit heuristic, not a calibrated posterior over true utility.
The original threshold learner is retained as a controlled intervention.
"""

    def preference_score(self, outcome):
        raw = super().preference_score(outcome)
        if outcome is None or self.mode != 'continuous':
            return raw
        evidence = sum(sum(max(0., c - 1.) for c in counts.values())
                       for counts in self.value_counts) / max(1, len(self.value_counts))
        confidence = evidence / (evidence + 5.)
        return .5 + confidence * (raw - .5)


class AnchoredContinuationPlanner(GlobalContinuationPlanner):
    """Rank with belief, but retain a separate own-value aspiration.

The aspiration uses the original static-prior time curve and the best certain
continuation value across ALL candidates. Both proposals and acceptance obey
it, so an opponent accepting our low-value proposal cannot bypass the guard.
"""
    version = '20261104-aspiration-v1'

    def _anchor(self, rows, time, belief):
        best = max(r.center_utility_if_accept for r in rows)
        reject = rows[0].center_utility_if_reject
        prior = EdgePreferenceBelief(outcomes=belief.outcomes, mode='static')
        p = prior.acceptance_probability(belief.outcomes[0], time)
        floor = max(reject, p * best + (1. - p) * reject)
        target = max(best, floor)
        return floor + (target - floor) * (1. - time ** 2) - .005 * time ** 4

    def choose(self, **kwargs):
        rows = self.rank(**kwargs)
        threshold = self._anchor(rows, kwargs['relative_time'],
                                 kwargs['beliefs'][kwargs['thread_index']])
        feasible = [r for r in rows if r.center_utility_if_accept + 1e-12 >= threshold]
        # If no deal beats the no-deal floor, propose the best own-value deal;
        # acceptance still uses the floor. No utility truth is accessed.
        chosen = feasible[0] if feasible else max(rows, key=lambda r: r.center_utility_if_accept)
        trace = [chosen] + [r for r in rows if r.outcome != chosen.outcome]
        return chosen, trace[:self.candidate_trace_k]

    def should_accept(self, *, received_offer, planned, **kwargs):
        rows = self.rank(**kwargs)
        threshold = self._anchor(rows, kwargs['relative_time'],
                                 kwargs['beliefs'][kwargs['thread_index']])
        args = {k: v for k, v in kwargs.items() if k != 'relative_time'}
        value = self._future_value(current_outcome=received_offer, **args)
        return value + 1e-12 >= threshold, {
            'offered_expected_final_utility': value,
            'accept_threshold': threshold,
            'best_certain_continuation': max(r.center_utility_if_accept for r in rows),
            'selected_certain_continuation': planned.center_utility_if_accept,
            'anchor_independent_of_current_preference': True,
        }


def center_class(*, static=False, shrink=False, guard=False):
    class RevisionCenter(BeliefGlobalPlannerANL2025Center):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, belief_mode='static' if static else 'continuous', **kwargs)

        def init(self):
            super().init()
            if shrink:
                self.beliefs = [ShrunkPreferenceBelief(outcomes=b.outcomes, mode=b.mode)
                                for b in self.beliefs]
            if guard:
                self.planner = AnchoredContinuationPlanner(
                    center_ufun=self.ufun, use_future_value=self.use_future_value,
                    information_gain_weight=self.information_gain_weight,
                    future_acceptance_time=self.future_acceptance_time,
                    future_state_beam=self.future_state_beam)
            self.framework_trace.append(dict(event='revision_init', static=static,
                shrink=shrink, guard=guard, version='anl_refinement_20261104', truth_access=False))
    return RevisionCenter


def install(runner):
    variants = {
        'anl_shrink_v1': dict(shrink=True),
        'anl_guard_static_v1': dict(static=True, guard=True),
        'anl_guard_continuous_v1': dict(guard=True),
        'anl_guard_shrink_v1': dict(shrink=True, guard=True),
    }
    for name, params in variants.items():
        runner.BASELINES[name] = center_class(**params)
    return list(variants)
