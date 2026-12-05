import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from anl2025_revalidate_20261104 import EXTERNAL
for p in [EXTERNAL, EXTERNAL/'official/anl-2025-platform/src',
          EXTERNAL/'official/anl-platform-current/src', EXTERNAL/'official/negmas/src']:
    sys.path.insert(0, str(p))
from framework.anl_refinement_20261104 import EdgePreferenceBelief, GlobalContinuationPlanner
from framework.anl_continuation_20261104 import AdaptiveContinuationPlanner, safe_center


class Complementary:
    def eval(self, state):
        return 1. if state[1:] == (('a',), ('b',)) else 0.


def common():
    outcomes = [(('x',),), (('a',),), (('b',),)]
    return dict(thread_index=0, current_outcome=('x',), agreements=[None]*3,
                completed=[False]*3, outcomes_by_thread=outcomes,
                beliefs=[EdgePreferenceBelief(outcomes=x, mode='static') for x in outcomes])


def test_two_future_complements_are_not_discarded_for_zero_immediate_gain():
    args = common()
    old = GlobalContinuationPlanner(center_ufun=Complementary())
    new = AdaptiveContinuationPlanner(center_ufun=Complementary())
    assert old._future_value(**args) == 0.
    p = args['beliefs'][1].acceptance_probability(('a',), .8)
    assert abs(new._future_value(**args) - p*p) < 1e-12


def test_dp_cache_tracks_future_belief_changes_and_fallback_is_explicit():
    args = common()
    p = AdaptiveContinuationPlanner(center_ufun=Complementary())
    v = p._future_value(**args)
    args['beliefs'][1].threshold_weights = [1.] + [0.]*50
    assert p._future_value(**args) > v
    p.max_joint_states = 1
    assert p._future_value(**args) == 0.
    assert p.to_json()['fallback_calls'] == 1


def test_future_choice_adapts_to_whether_prior_deal_succeeded():
    class Substitutes:
        def eval(self, state):
            a, b = state[1], state[2]
            if a is not None and b is not None:
                return .2
            return 1. if a is not None else (.8 if b is not None else 0.)
    args = common()
    p = args['beliefs'][1].acceptance_probability(('a',), .8)
    planner = AdaptiveContinuationPlanner(center_ufun=Substitutes())
    # If a succeeds, skip b; if a fails, try b.
    expected = p + (1. - p) * p * .8
    assert abs(planner._future_value(**args) - expected) < 1e-12


def test_no_gain_causes_no_offer_and_end_response():
    from negmas import ResponseType
    cls = safe_center()
    # Isolate protocol behavior without invoking platform initialization.
    c = object.__new__(cls)
    c._thread_index = {'n': 0}; c.framework_trace = []
    def no_gain(index, state):
        c._stop_values = dict(best_deal_continuation=.7, no_deal_continuation=1.)
        return True
    c._no_beneficial_deal = no_gain
    c._observe_received_offer = lambda index, state: None
    state = SimpleNamespace(step=0)
    assert c.propose('n', state) is None
    assert c.respond('n', state) == ResponseType.END_NEGOTIATION
