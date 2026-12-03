"""Second ANL revision: no harmful trades and exact small-state continuation.

Keep the first ANL revision unchanged. No offline fitting or opponent utilities.
"""
from functools import lru_cache
import math

from negmas import ResponseType
from framework.anl_refinement_20261104 import (
    AnchoredContinuationPlanner, center_class,
)


class AdaptiveContinuationPlanner(AnchoredContinuationPlanner):
    version = '20261104-adaptive-continuation-v2'
    max_joint_states = 200000

    def _future_value(self, *, thread_index, current_outcome, agreements,
                      completed, outcomes_by_thread, beliefs):
        args = dict(thread_index=thread_index, current_outcome=current_outcome,
                    agreements=agreements, completed=completed,
                    outcomes_by_thread=outcomes_by_thread, beliefs=beliefs)
        if not self.use_future_value:
            return super()._future_value(**args)
        # Decide the whole current candidate bank together, not by which
        # candidate happens to consume a running compute budget first.
        cardinality = math.prod(len(outcomes_by_thread[i]) + 1
                                for i in range(thread_index, len(agreements))
                                if not completed[i])
        if cardinality > self.max_joint_states:
            self.fallback_calls = getattr(self, 'fallback_calls', 0) + 1
            return super()._future_value(**args)
        self.exact_calls = getattr(self, 'exact_calls', 0) + 1
        future_signature = tuple(
            (b.mode, tuple(b.threshold_weights),
             tuple(tuple(sorted(c.items())) for c in b.value_counts))
            for b in beliefs[thread_index + 1:])
        key = (thread_index, tuple(agreements), tuple(completed),
               tuple(outcomes_by_thread), future_signature, self.future_acceptance_time)
        if key != getattr(self, '_dp_key', None):
            self._dp_key = key
            future_probs = {
                i: tuple((y, beliefs[i].acceptance_probability(y, self.future_acceptance_time))
                         for y in outcomes_by_thread[i])
                for i in range(thread_index + 1, len(agreements)) if not completed[i]}

            @lru_cache(maxsize=None)
            def value(index, state):
                if index == len(state):
                    return self.evaluate(list(state))
                if completed[index]:
                    return value(index + 1, state)
                none = state[:index] + (None,) + state[index + 1:]
                reject = value(index + 1, none)
                best = reject  # The option of not trading is explicit.
                for outcome, p in future_probs[index]:
                    accepted = state[:index] + (outcome,) + state[index + 1:]
                    expected = p * value(index + 1, accepted) + (1. - p) * reject
                    best = max(best, expected)
                return best
            self._dp_value = value
        initial = list(agreements)
        initial[thread_index] = current_outcome
        return self._dp_value(thread_index + 1, tuple(initial))

    def to_json(self):
        return dict(super().to_json(), max_joint_states=self.max_joint_states,
                    exact_calls=getattr(self, 'exact_calls', 0),
                    fallback_calls=getattr(self, 'fallback_calls', 0),
                    continuation='adaptive accept/reject Bellman under fixed future acceptance model')


def safe_center(*, dynamic=False, shrink=False):
    parent = center_class(static=not shrink, shrink=shrink, guard=True)

    class SafeCenter(parent):
        def init(self):
            super().init()
            if dynamic:
                self.planner = AdaptiveContinuationPlanner(
                    center_ufun=self.ufun, use_future_value=self.use_future_value,
                    information_gain_weight=self.information_gain_weight,
                    future_acceptance_time=self.future_acceptance_time,
                    future_state_beam=self.future_state_beam)
            self.framework_trace.append(dict(event='safe_continuation_init', dynamic=dynamic,
                                             shrink=shrink, truth_access=False))

        def _no_beneficial_deal(self, index, state):
            args = dict(thread_index=index, relative_time=self._relative_time(state),
                        agreements=self.agreements, completed=self.completed,
                        outcomes_by_thread=self.outcomes_by_thread, beliefs=self.beliefs)
            rows = self.planner.rank(**args)
            best = max(r.center_utility_if_accept for r in rows)
            reject = rows[0].center_utility_if_reject
            self._stop_values = dict(best_deal_continuation=best, no_deal_continuation=reject)
            return best <= reject + 1e-12

        def propose(self, negotiator_id, state, dest=None):
            index = self._thread_index[negotiator_id]
            if self._no_beneficial_deal(index, state):
                self.framework_trace.append(dict(event='abstain_proposal', thread_index=index,
                    step=int(state.step), **self._stop_values))
                return None
            return super().propose(negotiator_id, state, dest)

        def respond(self, negotiator_id, state, source=None):
            index = self._thread_index[negotiator_id]
            self._observe_received_offer(index, state)
            if self._no_beneficial_deal(index, state):
                self.framework_trace.append(dict(event='end_unprofitable_thread', thread_index=index,
                    step=int(state.step), **self._stop_values))
                return ResponseType.END_NEGOTIATION
            return super().respond(negotiator_id, state, source)
    return SafeCenter


def install(runner):
    variants = {
        'anl_stop_static_v2': dict(),
        'anl_dp_static_v2': dict(dynamic=True),
        'anl_dp_shrink_v2': dict(dynamic=True, shrink=True),
    }
    for name, params in variants.items():
        runner.BASELINES[name] = safe_center(**params)
    return list(variants)
