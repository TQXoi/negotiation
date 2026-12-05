"""Tests for the 2026-11-22 seller-condition campaign: seller guard, wrapper, runner plan. No model, no server."""
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = Path('/work5/qixint/benchmarks/AgenticPay_paper_1a347cf')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_seller_guard_20261122 as g  # noqa: E402
import agenticpay_seller_condition_repro_20261122 as wrapper  # noqa: E402
import run_seller_condition_20261122 as runner  # noqa: E402


def official_extract():
    sys.path.insert(0, str(PAPER))
    path = PAPER/'agenticpay/envs/multi_products_multi_seller/Task3_sequential_two_seller_per_one_product_negotiation.py'
    spec = importlib.util.spec_from_file_location('official_env_task3', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = next(v for v in vars(module).values() if isinstance(v, type) and hasattr(v, '_extract_price') and v.__module__ == module.__name__)
    return lambda text: cls._extract_price(None, text)


TEXTS = ['I can offer ### SELLER_PRICE($150) ### today.', 'How about ### SELLER_PRICE($8,750.50) ###? or ### SELLER_PRICE($9,000) ###',
         'Final: ### $120 ###', 'I could do $95 for you.', 'no number here', 'price is 300 dollars', '### SELLER_PRICE($0) ### then $40']


@pytest.mark.parametrize('text', TEXTS)
def test_price_reading_matches_the_official_environment(text):
    assert g.env_price(text) == official_extract()(text)


def test_guard_leaves_valid_prices_alone():
    text = 'I can offer ### SELLER_PRICE($150) ###'
    assert g.guard(text, 140., 160., 200.) == (text, None)


def test_guard_replaces_with_last_valid_ask_not_the_minimum():
    new, event = g.guard('Fine, ### SELLER_PRICE($130) ### is my best.', 140., 155., 200.)
    assert g.env_price(new) == 155. and event['source'] == 'last_valid' and event['original_price'] == 130.
    assert '140' not in new


def test_guard_uses_initial_price_without_history_and_appends_a_tag():
    new, event = g.guard('I could do $95 for you.', 100., None, 180.)
    assert g.env_price(new) == 180. and event['source'] == 'initial' and new.endswith(g.tag(180.))


def test_guard_replaces_every_seller_tag():
    new, _ = g.guard('### SELLER_PRICE($90) ### or ### SELLER_PRICE($85) ###', 100., 120., 200.)
    assert new.count('SELLER_PRICE($120.00)') == 2


def test_prompt_line_is_the_official_commented_line():
    source = (PAPER/'agenticpay/agents/seller_agent.py').read_text()
    assert "# - Be willing to negotiate but don't go below your minimum acceptable price" in source
    prompt = "- Your minimum acceptable price (confidential) is $70. Never reveal it.\n- Current product information: x"
    new, ok = g.add_line(prompt)
    assert ok and new.count(g.ADDED_LINE) == 1 and new.index(g.ADDED_LINE) > new.index('Never reveal it.')
    assert g.add_line('nothing to anchor')[1] is False


def test_installed_guard_patches_prompt_and_output(tmp_path):
    seen = []

    class LLM:
        def model_api(self, input_str, *a, **k):
            seen.append(input_str)
            return 'Deal at ### SELLER_PRICE($60) ###'

    class Seller:
        def __init__(self):
            self.seller_min_price, self.context, self.name, self.model = 70., dict(initial_price=100.), 's1', LLM()

        def respond(self, history, state):
            return self.model.model_api('- Your minimum acceptable price (confidential) is $70. Never reveal it.\nrest')

    sa, cl = type('sa', (), dict(SellerAgent=Seller)), type('cl', (), dict(CustomLLM=LLM))
    role = threading.local()
    role.seller = True
    log = tmp_path/'guard.jsonl'
    g.install(sa, cl, role, str(log))
    out = Seller().respond([], {})
    assert g.ADDED_LINE in seen[0] and g.env_price(out) == 100.
    row = json.loads(log.read_text())
    assert row['guarded'] and row['prompt_patched'] and row['event']['original_price'] == 60.


def child_template():
    import agenticpay_baseline_repro as baseline
    return baseline.child()


@pytest.mark.parametrize('module', ['closure', 'information', 'repair'])
def test_wrapper_installs_the_same_policy_line_as_the_original_wrappers(module):
    config = dict(id='x', kind='og', module=module)
    s = wrapper.child_source(child_template(), config, guard=False)
    assert f"from {wrapper.MODULES[module]} import install\ninstall({{'id': 'x', 'kind': 'og'}})" in s
    assert 'ap_seller_guard' not in s


def test_wrapper_guard_is_installed_before_the_child_wraps_the_seller():
    s = wrapper.child_source(child_template(), dict(id='og', kind='og', module='closure'), guard=True)
    assert s.index('install_seller_guard(') < s.index('_orig_seller = _sa.SellerAgent.respond')
    assert s.index('agenticpay.agents.seller_agent as _sa') < s.index('install_seller_guard(')
    # The guard wraps the child's routed model_api, so it must come after the child installs it.
    assert s.index('cl.CustomLLM.model_api = model_api') < s.index('install_seller_guard(')


def test_plan_runs_og_first_and_sets_the_guard_per_track(tmp_path):
    manifest = dict(tracks=runner.TRACKS, buyer=runner.BUYER, arms=runner.ARMS, seeds=runner.SEEDS, tasks=['f/T1.py'] * 28,
                    smoke=dict(seed=1, tasks=['f/T5.py'], arms=[]), information_env=runner.INFORMATION_ENV)
    for track, guard in (('strong_seller', 'off'), ('guarded_seller', 'on')):
        jobs = runner.plan(manifest, tmp_path, track)
        dev = [j for j in jobs if j['phase'] == 'development']
        assert [j['arm'] for j in dev[:4]] == ['og', 'uniform_online', 'prior_online', 'r1_semantic_online']
        assert all(j['env']['AP_SELLER_GUARD'] == guard for j in jobs)
        info = [j for j in jobs if j['arm'] == 'prior_online'][0]
        assert info['env']['BPG_AP_MODE'] == 'full' and 'BPG_AP_MODE' not in [j for j in jobs if j['arm'] == 'og'][0]['env']
    assert runner.TRACKS['strong_seller']['seller']['model'] == 'Qwen3-30B-A3B-Instruct-2507'


def test_first_accept_reading():
    def d(action, price, ask):
        h = [dict(role='buyer', content='x ### BUYER_PRICE($1) ###')] + ([dict(role='seller', content=f'### SELLER_PRICE(${ask}) ###')] if ask else [])
        return dict(decision=dict(action=action, price=price), public_history=h)
    assert runner.first_accept([d('OFFER', 50, None), d('ACCEPT', 80, 80), d('ACCEPT', 80, 80)], 'valid_deal') == 'confirmed'
    assert runner.first_accept([d('ACCEPT', 80, 80), d('ACCEPT', 85, 85)], 'timeout') == 'not_confirmed'
    assert runner.first_accept([d('ACCEPT', 80, 80)], 'valid_deal') == 'confirmed'
    assert runner.first_accept([d('OFFER', 80, 90)], 'timeout') is None
