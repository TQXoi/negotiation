"""Tests for the 2026-11-22 late-escape policy and its fixed-state runner. No model, no server."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_closure_control_20261121 as c  # noqa: E402
from framework import ap_late_escape_20261122 as e  # noqa: E402
import run_late_escape_fixed_states_20261122 as runner  # noqa: E402

B = 200.


def buyer(price, accept=False):
    return dict(role='buyer', content=f'Fine. ### BUYER_PRICE(${price:.2f}) ###'+(' MAKE_DEAL' if accept else ''))


def seller(price):
    return dict(role='seller', content=f'I can offer ### SELLER_PRICE(${price:.2f}) ###')


def loop(n, low=90., high=92., tail=None):
    """n unconfirmed accepts: the buyer accepts the standing ask, the seller answers with the other price."""
    h = [buyer(60.), seller(high)]
    ask = high
    for _ in range(n):
        nxt = low if ask == high else high
        h += [buyer(ask, True), seller(nxt)]
        ask = nxt
    return h+(tail or [])


def test_loop_helper_counts_unconfirmed_accepts():
    assert c.thread_state(loop(5))['unconfirmed_accepts'] == 5


@pytest.mark.parametrize('action', e.ACTIONS)
def test_before_trigger_is_exactly_og(action):
    for n in range(5):
        h = loop(n)
        og = e.choose(dict(kind='og'), {1: h, 2: []}, 1, B, 12)
        d = e.choose(dict(kind='late_escape', action=action), {1: h, 2: []}, 1, B, 12)
        assert (d['action'], d['price'], d['seller']) == (og['action'], og['price'], og['seller'])
        assert not d['triggers'] and not d['plain_message'] and not d['deviated'] and not d['escape_state']


def test_og_kind_never_escapes():
    d = e.choose(dict(kind='og'), {1: loop(9), 2: []}, 1, B, 15)
    assert not d['triggers'] and not d['plain_message'] and d['seller'] == 1


def test_switch_leaves_stuck_thread_and_runs_og_schedule():
    d = e.choose(dict(kind='late_escape', action='switch'), {1: loop(5), 2: []}, 1, B, 12)
    assert d['seller'] == 2 and d['triggers'] == ['late_switch'] and d['action'] == 'OFFER'
    assert d['price'] == pytest.approx(B*(.5+.5*12/19), abs=.01)


def test_switch_does_nothing_with_one_seller():
    d = e.choose(dict(kind='late_escape', action='switch'), {None: loop(6)}, None, B, 12)
    assert d['seller'] is None and not d['triggers']


def test_hold_restates_own_price_when_ask_went_up():
    h = loop(6)                                    # the buyer accepted 90, the seller moved up to 92
    assert c.thread_state(h)['unconfirmed_accepts'] == 6 and c.thread_state(h)['ask'] == 92.
    d = e.choose(dict(kind='late_escape', action='hold'), {1: h, 2: []}, 1, B, 12)
    assert (d['action'], d['price'], d['seller']) == ('OFFER', 90., 1) and d['triggers'] == ['hold_own_price']


def test_hold_accepts_a_lower_ask_like_og():
    h = loop(5)                                    # the buyer accepted 92, the seller moved down to 90
    d = e.choose(dict(kind='late_escape', action='hold'), {1: h, 2: []}, 1, B, 12)
    assert (d['action'], d['price']) == ('ACCEPT', 90.) and d['triggers'] == [] and not d['deviated'] and d['escape_state']
    assert d['hold_rule'] == 'accept_lower_ask'


def test_hold_accepts_a_repeated_ask():
    h = loop(6)+[buyer(90.), seller(92.)]
    d = e.choose(dict(kind='late_escape', action='hold'), {1: h, 2: []}, 1, B, 12)
    assert (d['action'], d['price']) == ('ACCEPT', 92.) and d['hold_rule'] == 'accept_repeated_ask'


def test_hold_never_exceeds_budget():
    h = loop(6, low=190., high=250.)+[buyer(190.), seller(250.)]
    d = e.choose(dict(kind='late_escape', action='hold'), {1: h, 2: []}, 1, B, 12)
    assert d['price'] <= B and (d['action'], d['price']) == ('OFFER', 190.)


def test_plain_keeps_og_action_and_marks_message():
    h = loop(5)
    og = e.choose(dict(kind='og'), {1: h, 2: []}, 1, B, 12)
    d = e.choose(dict(kind='late_escape', action='plain'), {1: h, 2: []}, 1, B, 12)
    assert (d['action'], d['price'], d['seller']) == (og['action'], og['price'], 1)
    assert d['plain_message'] and d['triggers'] == ['plain_message']
    text = e.plain_text(d, 1)
    assert text.startswith('I want to negotiate with seller 1.') and 'MAKE_DEAL' in text
    assert c.p.core.msg_price(text) == d['price']


def test_settings_reject_unknown_values():
    for bad in (dict(kind='closure'), dict(kind='late_escape', action='wait'), dict(kind='late_escape', escape_after=0),
                dict(kind='late_escape', seller_minimum=3)):
        with pytest.raises(ValueError):
            e.settings(bad)


def test_policy_source_reads_no_private_field():
    source = (ROOT/'framework/ap_late_escape_20261122.py').read_text().split('"""', 2)[2]
    for word in ('min_price', 'seller_min', 'buyer_score', 'tasks.jsonl', 'Task', 'Llama', 'Qwen'):
        assert word not in source, word


def test_verdict_needs_every_check():
    good = {f't{i}': 40. for i in range(5)} | {'t5': 0., 't6': 0.}
    assert runner.verdict(good)['keep']
    one_task = {'t0': 200., 't1': 2., 't2': 2., 't3': 2., 't4': 0., 't5': 0., 't6': 0., 't7': 0., 't8': 0.}
    v = runner.verdict(one_task)
    assert v['checks']['mean_gain'] and v['checks']['improved_tasks'] and not v['checks']['leave_one_task_out'] and not v['keep']
    few = {'t0': 60., 't1': 60., 't2': 60., 't3': 0.}
    assert not runner.verdict(few)['keep']
    mixed = {'t0': 80., 't1': 80., 't2': 80., 't3': 80., 't4': -30., 't5': -30., 't6': -30.}
    v = runner.verdict(mixed)
    assert v['checks']['mean_gain'] and not v['checks']['improved_over_worsened'] and not v['keep']
    assert not runner.verdict({})['keep']


def test_summarise_uses_tasks_not_states():
    def state(i, task, arms=('og', 'hold', 'plain')):
        return dict(id=f's{i}', family='f', task=task, round=9, arms=list(arms))
    manifest = dict(states=[state(0, 'A'), state(1, 'A'), state(2, 'A'), state(3, 'B')], seeds=[1, 2], reading={})
    results = {}
    for s in manifest['states']:
        for arm in s['arms']:
            score = 60. if arm == 'hold' and s['task'] == 'A' else -3.
            results[(s['id'], arm)] = [dict(seed=k, score=score, outcome='valid_deal' if score > 0 else 'timeout', rounds=15) for k in (1, 2)]
    out = runner.summarise(manifest, results)
    hold = out['summary']['hold']
    assert out['complete'] and hold['states'] == 4 and hold['tasks'] == 2
    assert hold['by_task'] == {'f/A': 63., 'f/B': 0.} and hold['mean_task_difference'] == 31.5
    assert not hold['keep'] and out['goes_forward'] is None
    assert out['summary']['switch']['states'] == 0 and not out['summary']['switch']['keep']


def test_incomplete_run_sends_nothing_forward():
    manifest = dict(states=[dict(id='s0', family='f', task='A', round=9, arms=['og', 'hold'])], seeds=[1, 2], reading={})
    out = runner.summarise(manifest, {('s0', 'og'): [dict(seed=1, score=0., outcome='timeout', rounds=20)]})
    assert not out['complete'] and out['goes_forward'] is None


def test_install_does_not_recurse(monkeypatch):
    """r0 failed here: install() replaced c.choose with a rule that called c.choose."""
    monkeypatch.setattr(c, 'choose', c.choose)
    monkeypatch.setattr(c.p, 'narrate', c.p.narrate)
    monkeypatch.setattr(c.p.core, 'make_buyer_respond', c.p.core.make_buyer_respond)
    calls = []

    def wrap(choose):
        def checked(*args, **kwargs):
            calls.append(1)
            return choose(*args, **kwargs)
        return checked
    e.install(dict(id='t', kind='late_escape', action='hold'), wrap)
    d = c.choose(dict(id='t', kind='closure'), {1: loop(6), 2: []}, 1, B, 12)
    assert calls == [1] and d['triggers'] == ['hold_own_price']
    assert c.p.narrate(None, None, None, dict(d, plain_message=True), 1) == e.plain_text(d, 1)
