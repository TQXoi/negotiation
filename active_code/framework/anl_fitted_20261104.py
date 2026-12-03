"""Trainable ANL acceptance model and separate low-dimensional planner tuning.

Labels are observable responses, never hidden opponent utilities. Fixed v2
policy modules remain intact. The new planner uses no information-gain bonus.
"""
import math
import random

from framework.anl_refinement_20261104 import ShrunkPreferenceBelief, EdgePreferenceBelief
from framework.anl_continuation_20261104 import AdaptiveContinuationPlanner, safe_center

FEATURES = ['bias', 'time', 'time_squared', 'preference', 'preference_time',
            'log_offer_count', 'last_offer_match', 'has_seen_offer']


class CalibratedBelief(ShrunkPreferenceBelief):
    model = None
    last_offer = None

    def features(self, outcome, time):
        t = max(0., min(1., float(time)))
        score = self.preference_score(outcome)
        return [1., t, t*t, score, score*t, math.log1p(self.offer_observations)/4.,
                float(outcome is not None and self.last_offer == tuple(outcome)),
                float(self.offer_observations > 0)]

    def observe_edge_offer(self, outcome, relative_time):
        super().observe_edge_offer(outcome, relative_time)
        if outcome is not None:
            self.last_offer = tuple(outcome)

    def acceptance_probability(self, outcome, relative_time):
        if self.model is None:
            return super().acceptance_probability(outcome, relative_time)
        z = sum(w*x for w,x in zip(self.model['weights'], self.features(outcome, relative_time), strict=True))
        return 1. / (1. + math.exp(-max(-40., min(40., z))))

    def expected_information_gain(self, outcome, relative_time):
        # Threshold-posterior IG is not consistent with the logistic evaluator.
        # Disable it in ALL new controlled arms, including untrained controls.
        return 0.


class FittedPlanner(AdaptiveContinuationPlanner):
    version = '20261104-fitted-v3'

    def __init__(self, *args, concession_exponent=2., **kwargs):
        super().__init__(*args, **kwargs)
        self.concession_exponent = float(concession_exponent)

    def _anchor(self, rows, time, belief):
        best = max(r.center_utility_if_accept for r in rows)
        reject = rows[0].center_utility_if_reject
        # Keep acceptance target independent of learned current-opponent belief.
        prior = EdgePreferenceBelief(outcomes=belief.outcomes, mode='static')
        p = prior.acceptance_probability(belief.outcomes[0], time)
        floor = max(reject, p*best + (1.-p)*reject)
        return floor + (max(best, floor)-floor)*(1.-time**self.concession_exponent) - .005*time**4

    def to_json(self):
        return dict(super().to_json(), concession_exponent=self.concession_exponent)


def fitted_center(*, belief_kind='static', model=None, future_time=.8, exponent=2., collector=False):
    if belief_kind == 'calibrated' and model is None:
        raise ValueError('A frozen training model is required')
    if model is not None and model['features'] != FEATURES:
        raise ValueError('Model feature schema mismatch')
    parent = safe_center(dynamic=True, shrink=belief_kind != 'static')

    class FittedCenter(parent):
        def init(self):
            super().init()
            self.beliefs = [CalibratedBelief(outcomes=b.outcomes,
                           mode='static' if belief_kind == 'static' else 'continuous') for b in self.beliefs]
            for b in self.beliefs:
                b.model = model if belief_kind == 'calibrated' else None
            # Shadow observer is solely for training instrumentation. It never
            # changes the behavior policy and never receives utility truth.
            self.shadow_beliefs = [CalibratedBelief(outcomes=b.outcomes, mode='continuous') for b in self.beliefs]
            self.training_records = []
            self._explicit_counteroffer = False
            self.planner = FittedPlanner(center_ufun=self.ufun,
                future_acceptance_time=future_time, concession_exponent=exponent,
                information_gain_weight=0., future_state_beam=self.future_state_beam)
            if collector and belief_kind == 'shrink':
                regular_choose = self.planner.choose
                def exploratory_choose(**kwargs):
                    # Training behavior only: collect more than responses to
                    # maximal-own-value bids. No evaluation arm uses this.
                    if random.random() >= .5:
                        return regular_choose(**kwargs)
                    rows = self.planner.rank(**kwargs)
                    safe = [r for r in rows if r.center_utility_if_accept > r.center_utility_if_reject + 1e-12]
                    if not safe:
                        return regular_choose(**kwargs)
                    chosen = random.choice(safe)
                    trace = [chosen] + [r for r in rows if r.outcome != chosen.outcome]
                    return chosen, trace[:self.planner.candidate_trace_k]
                self.planner.choose = exploratory_choose
            self.framework_trace.append(dict(event='fitted_v3_init', belief_kind=belief_kind,
                future_time=future_time, exponent=exponent, collector=collector,
                training_exploration_probability=.5 if collector and belief_kind=='shrink' else 0.,
                model_id=None if model is None else model['model_id'], truth_access=False))

        def _observe_received_offer(self, index, state):
            signature = None if state.current_offer is None else (int(state.step), tuple(state.current_offer))
            fresh = signature is not None and self._last_seen_offer.get(index) != signature
            self._explicit_counteroffer = fresh
            try:
                super()._observe_received_offer(index, state)
            finally:
                self._explicit_counteroffer = False
            if fresh:
                self.shadow_beliefs[index].observe_edge_offer(state.current_offer, self._relative_time(state))

        def propose(self, negotiator_id, state, dest=None):
            outcome = super().propose(negotiator_id, state, dest)
            if collector and outcome is not None:
                index = self._thread_index[negotiator_id]
                pending = self._pending_proposals[index]
                pending['training_features'] = self.shadow_beliefs[index].features(outcome, self._relative_time(state))
                pending['proposal_step'] = int(state.step)
            return outcome

        def _record_pending_response(self, index, *, accepted, relative_time):
            pending = self._pending_proposals.get(index)
            if (collector and pending is not None and not pending['recorded']
                    and 'training_features' in pending and (accepted or self._explicit_counteroffer)):
                self.training_records.append(dict(thread_index=index,
                    proposal_step=pending['proposal_step'], features=pending['training_features'],
                    accepted=bool(accepted), label_source='accepted_our_offer' if accepted else 'explicit_counteroffer'))
            # Timeouts and unobserved fallback rejections are excluded from
            # fitting, although retained in inherited diagnostic bookkeeping.
            super()._record_pending_response(index, accepted=accepted, relative_time=relative_time)
    return FittedCenter
