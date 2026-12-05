"""Tests for the 2026-11-22 floor-prior policy and its fit/replay tool. No model, no server."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_closure_control_20261121 as c  # noqa: E402
from framework import ap_floor_prior_20261122 as f  # noqa: E402
import fit_floor_prior_20261122 as fit  # noqa: E402

B = 100.


def buyer(price):
    return dict(role='buyer', content=f'Offer. ### BUYER_PRICE(${price:.2f}) ###')


def seller(price):
    return dict(role='seller', content=f'I can offer ### SELLER_PRICE(${price:.2f}) ###')


def thread(*asks):
    h = []
    for i, ask in enumerate(asks):
        h += [buyer(50.+i), seller(ask)]
    return h


def decide(history, ratio, t=1, **config):
    return f.choose(dict(kind='floor_prior', **config), ratio, {1: history, 2: []}, 1, B, t)


def test_accepts_an_ask_inside_the_window():
    d = decide(thread(79.), .72)                       # window [72, 82.8]; OG would offer 52.63
    assert (d['action'], d['price']) == ('ACCEPT', 79.) and d['triggers'] == ['accept_near_floor'] and d['deviated']
    assert d['offline_artifacts'] == ['floor_prior'] and d['window'] == [72., pytest.approx(82.8)]


@pytest.mark.parametrize('ask', [90., 71.])
def test_outside_the_window_is_the_base_policy(ask):
    d = decide(thread(ask), .72)                       # 90: above the window. 71: already below the estimated floor.
    og = f.choose(dict(kind='base'), None, {1: thread(ask), 2: []}, 1, B, 1)
    assert (d['action'], d['price'], d['seller']) == (og['action'], og['price'], og['seller']) and not d['deviated']


def test_no_prior_and_base_kind_are_exactly_the_base():
    h = thread(79.)
    og = c.choose(dict(kind='og'), {1: h, 2: []}, 1, B, 1)
    for d in (decide(h, None), f.choose(dict(kind='base'), .72, {1: h, 2: []}, 1, B, 1)):
        assert (d['action'], d['price'], d['seller'], d['triggers']) == (og['action'], og['price'], og['seller'], [])
        assert d['cost_prior'] == 'none'


def test_window_never_exceeds_budget():
    d = decide(thread(120.), .95)                      # window would reach 109; the ask is above the budget
    assert d['action'] == 'OFFER' and d['window'][1] == B


def test_og_accept_is_left_alone():
    d = decide(thread(79.), .72, t=15)                 # OG offer 89.5 >= ask: OG already accepts
    assert d['action'] == 'ACCEPT' and d['triggers'] == [] and not d['deviated']


def test_rising_base_keeps_its_own_trigger():
    h = thread(80., 85., 90.)
    d = decide(h, .5, base='rising')                   # floor window [50, 57.5] does not contain 90
    assert d['triggers'] == ['accept_rising_ask'] and d['price'] == 90.
    assert decide(h, .5)['action'] == 'OFFER'


@pytest.mark.parametrize('bad', [dict(kind='og'), dict(kind='floor_prior', base='switch'), dict(kind='floor_prior', margin=2),
                                 dict(kind='floor_prior', seller_minimum=70)])
def test_settings_reject_unknown_values(bad):
    with pytest.raises(ValueError):
        f.settings(bad)


@pytest.mark.parametrize('ratio', [0, -1, 1.5, float('nan')])
def test_bad_floor_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):
        decide(thread(79.), ratio)


def test_rule_source_reads_no_private_field():
    source = (ROOT/'framework/ap_floor_prior_20261122.py').read_text().split('"""', 2)[2]
    rule = source.split('def install')[0]
    for word in ('min_price', 'seller_min', 'buyer_score', 'tasks.jsonl', 'family', 'Llama', 'Qwen'):
        assert word not in rule, word


def test_install_refuses_a_task_without_a_prior(monkeypatch):
    monkeypatch.setattr(c, 'choose', c.choose)
    monkeypatch.setattr(c.p.core, 'make_buyer_respond', c.p.core.make_buyer_respond)
    monkeypatch.setenv('BPG_AP_DECISIONS', '/dev/null')
    f.install(dict(id='t', kind='floor_prior', floor_table={'fam/TaskA': .7}))
    with pytest.raises(KeyError):
        c.p.core.make_buyer_respond(None, None, None, 'TaskB', 'fam')


def test_fit_never_uses_a_tasks_own_minimum():
    fitted = fit.fit()
    assert len(fitted['prior']) == 28
    for key, row in fitted['prior'].items():
        assert row['scenario_source'] != key and row['scenario_source'].split('/')[0] != key.split('/')[0]
        assert fit.group(row['scenario_source']) == row['scenario_group'] == fit.group(key)
        assert 0 < row['scenario'] < 1 and 0 < row['pooled'] < 1
    # changing one task's own ratio cannot change its own estimates: they are functions of other tasks only
    own = fitted['analysis_only_own_ratio']
    key = 'only_multi_seller/Task13_s9_luxury_watch_negotiation'
    assert fitted['prior'][key]['scenario'] == own['multi_products_multi_seller/Task13_s9_luxury_watch_negotiation']


def test_replay_scores():
    e = dict(budget=100., minimum=72., score=-1., turns=[(0, None), (1, 79.), (2, 68.)])
    assert fit.replay(e, .72, .15) == (pytest.approx(.99*(45+55*21/28)), 'earlier_valid')
    assert fit.replay(e, .60, .15) == (-1., 'earlier_below_minimum')      # window [60, 69] catches the 68 ask
    assert fit.replay(e, .30, .15) == (-1., 'same_as_og')
    late = dict(budget=100., minimum=50., score=88., turns=[(0, None), (10, 70.)])
    assert fit.replay(late, .65, .15) == (88., 'same_as_og')              # OG offer 76.3 already covers the ask
