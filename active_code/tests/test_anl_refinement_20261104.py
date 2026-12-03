import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from anl2025_revalidate_20261104 import setup
setup()
from framework.anl_refinement_20261104 import (
    EdgePreferenceBelief, ShrunkPreferenceBelief, GlobalContinuationPlanner,
    AnchoredContinuationPlanner,
)


class OwnUtility:
    def eval(self, agreements):
        return {None: 0., ('ours',): 1., ('theirs',): .3}[agreements[0]]


def scenario(belief):
    return dict(thread_index=0, relative_time=.05, agreements=[None], completed=[False],
                outcomes_by_thread=[belief.outcomes], beliefs=[belief])


def test_single_offer_not_extreme_and_prior_unchanged():
    b = ShrunkPreferenceBelief(outcomes=(('ours',), ('theirs',)))
    original = EdgePreferenceBelief(outcomes=b.outcomes)
    assert b.acceptance_probability(('ours',), .2) == original.acceptance_probability(('ours',), .2)
    b.observe_edge_offer(('theirs',), .05)
    assert .5 < b.preference_score(('theirs',)) < .7
    assert .3 < b.preference_score(('ours',)) < .5


def test_first_counteroffer_cannot_collapse_own_aspiration():
    b = EdgePreferenceBelief(outcomes=(('ours',), ('theirs',)))
    b.observe_edge_offer(('theirs',), .05)
    args = scenario(b)
    old = GlobalContinuationPlanner(center_ufun=OwnUtility())
    revised = AnchoredContinuationPlanner(center_ufun=OwnUtility())
    old_choice, _ = old.choose(**args)
    new_choice, _ = revised.choose(**args)
    assert old_choice.outcome == ('theirs',)
    assert old.should_accept(received_offer=('theirs',), planned=old_choice, **args)[0]
    assert new_choice.outcome == ('ours',)
    assert not revised.should_accept(received_offer=('theirs',), planned=new_choice, **args)[0]


def test_guard_still_accepts_own_best_and_concedes_over_time():
    b = EdgePreferenceBelief(outcomes=(('ours',), ('theirs',)))
    p = AnchoredContinuationPlanner(center_ufun=OwnUtility())
    args = scenario(b)
    chosen, _ = p.choose(**args)
    assert p.should_accept(received_offer=('ours',), planned=chosen, **args)[0]
    early = p.should_accept(received_offer=('theirs',), planned=chosen, **args)[1]['accept_threshold']
    args['relative_time'] = .9
    late = p.should_accept(received_offer=('theirs',), planned=chosen, **args)[1]['accept_threshold']
    assert late < early
