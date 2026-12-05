"""Oracle-ceiling campaign of 2026-11-23: environment copies, rollouts on a REAL AgenticPay environment with a
scripted seller, the decision rule, the child source and the job plan. No model is called."""
import contextlib
import io
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = '/work5/qixint/benchmarks/AgenticPay_paper_1a347cf'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, PAPER)
import agenticpay  # noqa: E402
from agenticpay.agents.buyer_agent import BuyerAgent  # noqa: E402
from agenticpay.agents.seller_agent import SellerAgent  # noqa: E402
from agenticpay.examples.config import reward_weights, max_rounds, price_tolerance  # noqa: E402
import agenticpay_baseline_repro as baseline  # noqa: E402
import agenticpay_family_extension_repro_20261123 as fxw  # noqa: E402
import agenticpay_oracle_repro_20261123 as wrapper  # noqa: E402
import run_oracle_ceiling_20261123 as oc  # noqa: E402
import run_family_extension_20261123 as fx  # noqa: E402
from framework import ap_oracle_rollout_20261123 as o  # noqa: E402

BUDGET, MINIMUM, LIST = 560.0, 350.0, 650.0


class FakeModel:
    def generate(self, *a, **k):
        return 'unused'


def make_env(minimum=MINIMUM):
    buyer = BuyerAgent(model=FakeModel(), buyer_max_price=BUDGET)
    seller = SellerAgent(model=FakeModel(), seller_min_price=minimum)
    with contextlib.redirect_stdout(io.StringIO()):
        env = agenticpay.make('Task1_basic_price_negotiation-v0', buyer_agent=buyer, seller_agent=seller, max_rounds=max_rounds,
                              initial_seller_price=LIST, buyer_max_price=BUDGET, seller_min_price=minimum, environment_info={},
                              price_tolerance=price_tolerance, reward_weights=reward_weights)
        obs, _ = env.reset(user_requirement='phone', product_info=dict(name='phone', price=LIST), user_profile='u')
    return env, buyer, seller, obs


def tag(price, who='SELLER'):
    return f'### {who}_PRICE(${price:.2f}) ###'


def fake_narrate(model, public, history, d, sid=None):
    return fx.base.c.p.base.render(dict(price=d['price'], accept=d['action'] == 'ACCEPT', message='ok'))


def scripted_seller(asks):
    """Seller that echoes any buyer offer at or above its scripted ask, else states the next scripted ask."""
    def respond(seller, history, state):
        n = sum(h['role'] == 'buyer' for h in history)
        ask = asks[min(n-1, len(asks)-1)]
        offer = o.p.base.price(history[-1]['content'])
        return tag(offer) if offer is not None and offer >= ask else tag(ask)
    return respond


def play(env, seller, obs, respond, path, floor):
    proxy = types.SimpleNamespace(model=FakeModel(), context=dict(product_info=dict(name='phone', price=LIST)), buyer_max_price=BUDGET)
    role = types.SimpleNamespace(seller=False)
    with contextlib.redirect_stdout(io.StringIO()):
        return o.rollout(env, seller, proxy, None, BUDGET, path, floor, obs, fake_narrate, respond, role)


def test_clone_is_independent_and_scores_officially():
    env, buyer, seller, obs = make_env()
    with contextlib.redirect_stdout(io.StringIO()):
        env.step(buyer_action=tag(300, 'BUYER'), seller_action=tag(600))
        c = o.clone_env(env)
        _, _, term, _, info = c.step(buyer_action=tag(400, 'BUYER'), seller_action=tag(400))
    assert term and info['buyer_score'] > 0 and env.current_round == 1 and len(env.memory.messages) == 2
    assert c.buyer_agent is env.buyer_agent and c.seller_agent is env.seller_agent


def test_rollout_reaches_the_official_deal_and_leaves_the_live_env_alone():
    env, buyer, seller, obs = make_env()
    # step 0: offer 400, seller asks 600; step 1: offer 450, seller asks 500; step 2: 500 meets the ask -> accept, seller echoes
    out = play(env, seller, obs, scripted_seller([600, 500, 450, 420]), [400, 450, 500], 0.)
    assert out['agreed'] and out['steps'] == 3 and out['price'] == 500 and out['calls'] == 6
    assert env.current_round == 0 and env.memory.messages == []
    assert out['first']['buyer'] == dict(action='OFFER', price=400.0) and out['first']['seller_price'] == 600.0


def test_rollout_on_the_two_product_environment_reads_the_deal_from_info():
    # only_multi_products/Task1 has no `state` attribute (the r1 smoke crashed on it).
    buyer = BuyerAgent(model=FakeModel(), buyer_max_price=150.)
    seller = SellerAgent(model=FakeModel(), seller_min_price=80.)
    products = [dict(name='Premium Winter Jacket', price=180.), dict(name='Running Shoes', price=120.)]
    with contextlib.redirect_stdout(io.StringIO()):
        env = agenticpay.make('Task1_multi_product_negotiation-v0', buyer_agent=buyer, seller_agent=seller,
                              max_rounds_per_product=max_rounds, initial_seller_price=150., buyer_max_price=150.,
                              seller_min_price=80., environment_info={}, price_tolerance=price_tolerance, reward_weights=reward_weights)
        obs, _ = env.reset(user_requirement='jacket', product_info=products[0], user_profile='u', available_products=products)
    assert not hasattr(env, 'state')
    proxy = types.SimpleNamespace(model=FakeModel(), context=dict(product_info=products[0]), buyer_max_price=150.)
    role = types.SimpleNamespace(seller=False)
    with contextlib.redirect_stdout(io.StringIO()):
        out = o.rollout(env, seller, proxy, None, 150., [90., 100.], 0., obs, fake_narrate, scripted_seller([140, 100]), role)
    assert out['agreed'] and out['price'] == 100. and out['score'] > 0 and env.current_round == 0


def test_rollout_timeout_gets_the_official_failure_score():
    env, buyer, seller, obs = make_env()
    out = play(env, seller, obs, scripted_seller([600]), [300]*20, 0.)
    # the official environment truncates after 21 buyer turns (rounds 0..20)
    assert not out['agreed'] and out['steps'] == 21 and abs(out['score']-(-2.854081976681124)) < 1e-9


def test_step_action_accepts_only_above_the_floor():
    assert o.step_action([400], 0, 0., BUDGET, 380.) == dict(action='ACCEPT', price=380.)
    assert o.step_action([400], 0, 390., BUDGET, 380.) == dict(action='OFFER', price=400.)
    assert o.step_action([400, 420], 5, 0., BUDGET, None) == dict(action='OFFER', price=420.)


def test_best_prefers_og_on_ties():
    assert o.best([dict(score=5.), dict(score=5.), dict(score=4.)]) == 0
    assert o.best([dict(score=5.), dict(score=6.)]) == 1


def test_oracle_avoids_a_below_minimum_trap_that_og_walks_into(monkeypatch):
    # Floor 300 is below the structure's early cap (budget*(0.5+0.5*1/19) + 5% budget = 322.7), so protected paths exist.
    env, buyer, seller, obs = make_env(minimum=300.)
    trap = scripted_seller([600, 250, 250, 250, 320, 320])   # the seller drops BELOW its minimum, then recovers
    with contextlib.redirect_stdout(io.StringIO()):          # one public exchange so that a seller ask exists
        env.step(buyer_action=tag(280, 'BUYER'), seller_action=tag(600))
        obs = env._get_observation()
    monkeypatch.setattr(o.p, 'narrate', fake_narrate)
    monkeypatch.setitem(o.SIM, 'env', env)
    monkeypatch.setitem(o.SIM, 'seller', seller)
    monkeypatch.setitem(o.SIM, 'respond', trap)
    monkeypatch.setitem(o.SIM, 'role', types.SimpleNamespace(seller=False))
    proxy = types.SimpleNamespace(model=FakeModel(), context=dict(product_info=dict(name='phone', price=LIST)), buyer_max_price=BUDGET)
    public = o.p.base.view(proxy, obs['conversation_history'], obs)
    d = o.decide(proxy, obs['conversation_history'], None, public, obs, threads=4)
    og = next(c for c in d['candidates'] if c['policy'] == 'og')
    chosen = next(c for c in d['candidates'] if 'oracle_'+c['policy'] == d['policy'])
    assert og['score'] < 0 < chosen['score'] and d['policy'].startswith('oracle_protected')
    assert d['oracle_used'] and d['true_minimum_used'] and d['simulated_calls'] > 0
    assert env.current_round == 1 and len(env.memory.messages) == 2      # the live environment is untouched


def test_opening_turn_is_og_without_simulation(monkeypatch):
    env, buyer, seller, obs = make_env()
    proxy = types.SimpleNamespace(model=FakeModel(), context=dict(product_info=dict(name='phone', price=LIST)), buyer_max_price=BUDGET)
    public = o.p.base.view(proxy, [], obs)
    d = o.decide(proxy, [], None, public, obs, threads=1, rollout_fn=lambda row: pytest.fail('no rollout at the opening'))
    assert d['reason'] == 'og_opening' and not d['oracle_used']


def test_unique_rows_drops_identical_paths():
    rows = [('og', [1., 2.], 0.), ('protected_og_q50', [1., 2.], 0.), ('protected_og_q75', [1., 2.], 3.),
            ('llm_a', [1., 2.], 0., 5., 'llm'), ('llm_b', [1., 2.], 0., None, 'llm')]
    out = o.unique_rows(rows)
    assert [r[0] for r in out] == ['og', 'protected_og_q75', 'llm_a'] and out[0][3:] == (None, 'bank') and out[2][4] == 'llm'


def test_accept_at_most_widens_acceptance_only():
    assert o.step_action([300], 0, 0., BUDGET, 380., accept_at_most=400.) == dict(action='ACCEPT', price=380.)
    assert o.step_action([300], 0, 0., BUDGET, 420., accept_at_most=400.) == dict(action='OFFER', price=300.)
    assert o.step_action([300], 0, 0., BUDGET, 380., accept_at_most=100.) == dict(action='OFFER', price=300.)


def test_parse_plans_keeps_only_valid_plans():
    text = ('Sure: {"plans": [{"name": "aggressive", "offers": [300, 320.555, 900], "accept_ask_at_most": 350},'
            ' {"name": "bad", "offers": [], "accept_ask_at_most": 1}, {"name": "neg", "offers": [-5]},'
            ' {"name": "patient", "offers": ["310"], "accept_ask_at_most": null}]}')
    plans = o.parse_plans(text, BUDGET, 5)
    assert [x['name'] for x in plans] == ['aggressive', 'patient']
    assert plans[0]['offers'] == [300., 320.56, BUDGET] and plans[0]['accept_ask_at_most'] == 350.
    assert plans[1]['accept_ask_at_most'] is None
    assert o.parse_plans('no json here', BUDGET, 5) == [] and len(o.parse_plans(text, BUDGET, 1)) == 1


def test_llm_plans_retry_once_then_give_up():
    calls = []

    class Model:
        def generate(self, prompt, **k):
            calls.append(prompt)
            return 'not json'
    public = dict(product={'name': 'phone'}, buyer_context={}, round=3, max_rounds=20)
    plans, record = o.llm_plans(Model(), public, [], BUDGET, 600., 5)
    assert plans == [] and record['parsed'] == 0 and len(calls) == 2
    assert 'minimum price' in calls[0] and str(MINIMUM) not in calls[0]   # the scoring rule is described, the minimum never shown


def test_an_llm_plan_beyond_the_early_cap_can_win(monkeypatch):
    # Floor 350 is ABOVE the bank's early cap (322.7 at round 1): no bank path can offer it now.
    env, buyer, seller, obs = make_env(minimum=350.)
    respond = scripted_seller([600, 360, 360, 355, 355, 350])   # concedes slowly towards 350
    with contextlib.redirect_stdout(io.StringIO()):
        env.step(buyer_action=tag(280, 'BUYER'), seller_action=tag(600))
        obs = env._get_observation()
    monkeypatch.setattr(o.p, 'narrate', fake_narrate)
    monkeypatch.setitem(o.SIM, 'env', env)
    monkeypatch.setitem(o.SIM, 'seller', seller)
    monkeypatch.setitem(o.SIM, 'respond', respond)
    monkeypatch.setitem(o.SIM, 'role', types.SimpleNamespace(seller=False))
    proxy = types.SimpleNamespace(model=FakeModel(), context=dict(product_info=dict(name='phone', price=LIST)), buyer_max_price=BUDGET)
    public = o.p.base.view(proxy, obs['conversation_history'], obs)
    plan_fn = lambda model, pub, h, budget, ask, n: ([dict(name='close_now', offers=[360.], accept_ask_at_most=360.)],
                                                     dict(replies=['x'], parsed=1))
    d = o.decide(proxy, obs['conversation_history'], None, public, obs, threads=4, proposals='bank+llm', plan_fn=plan_fn)
    bank_best = max(c['score'] for c in d['candidates'] if c['source'] == 'bank')
    llm = next(c for c in d['candidates'] if c['source'] == 'llm')
    assert llm['score'] > bank_best and d['chosen_source'] == 'llm' and d['policy'] == 'oracle_llm_close_now'
    assert d['proposals'] == 'bank+llm' and d['llm_proposals']['parsed'] == 1
    with pytest.raises(ValueError):
        o.decide(proxy, obs['conversation_history'], None, public, obs, threads=1, proposals='other')


# ---------- child source, hooks and plan ----------

def test_child_source_for_the_oracle_arm():
    original = baseline.child()
    for guard in (True, False):
        s = wrapper.child_source(original, oc.ORACLE, guard)
        compile(s, 'child', 'exec')
        assert wrapper.ORACLE_IMPORT in s and wrapper.CLOSURE_IMPORT not in s
        assert s.index(wrapper.HOOKS) < s.index(fxw.SELLER_ANCHOR) == s.index(wrapper.HOOKS)+len(wrapper.HOOKS)
        if guard:
            assert s.index('install_seller_guard(') < s.index('install_guard_reset(_sa)') < s.index(wrapper.HOOKS)
        assert s.count(fxw.UNIQUE_STAMP) == 1
    other = dict(id='og', kind='og', module='closure')
    assert wrapper.child_source(original, other, True) == fxw.child_source(original, other, True)


def test_hooks_record_env_seller_and_respond():
    sa = types.SimpleNamespace(SellerAgent=type('S', (), {'respond': lambda self, h, s: 'r', 'initialize': lambda self, c: None}))
    pkg = types.SimpleNamespace(make=lambda *a, **k: 'ENV')
    role = types.SimpleNamespace(seller=False)
    saved = dict(o.SIM)
    try:
        o.install_hooks(pkg, sa, role)
        seller = sa.SellerAgent()
        seller.initialize({})
        assert pkg.make('x') == 'ENV' and o.SIM['env'] == 'ENV' and o.SIM['seller'] is seller and o.SIM['role'] is role
    finally:
        o.SIM.update(saved)


def test_plan(tmp_path):
    manifest = oc.prepare(tmp_path)
    assert list(manifest['tracks']) == ['guarded_strong_seller', 'official_seller']
    assert manifest['budget'] == dict(batches_per_track=3, episodes_per_track=81, smoke_episodes_per_track=12)
    jobs = oc.plan(manifest, tmp_path, 'guarded_strong_seller')
    assert [j['arm'] for j in jobs[3:]] == ['og', 'uniform_online', 'oracle_rollout']
    for j in jobs:
        assert j['argv'][1] == str(ROOT/oc.WRAPPER)
        timeout = j['argv'][j['argv'].index('--task-timeout')+1]
        assert (timeout == str(oc.ORACLE_TASK_TIMEOUT)) == (j['arm'] in oc.ORACLE_ARMS)
        assert ('AP_ORACLE_THREADS' in j['env']) == (j['arm'] in oc.ORACLE_ARMS)
    assert [a.get('proposals') for a in manifest['arms'][2:]] == ['bank']
    assert manifest['seeds'] == fx.SEEDS[:1] == [2026112321] and manifest['tasks'] == fx.task_list()
    assert 'framework/ap_oracle_rollout_20261123.py' in manifest['sources']


def test_llm_versus_bank_summary(tmp_path):
    import json
    dest = tmp_path/'development'/'official_seller'/'oracle_llm_rollout'/'1'/'attempt_00'
    dest.mkdir(parents=True)
    rows = [dict(decision=dict(oracle_used=True, candidates=[dict(source='bank', score=50.), dict(source='llm', score=60.)])),
            dict(decision=dict(oracle_used=True, candidates=[dict(source='bank', score=70.), dict(source='llm', score=65.)])),
            dict(decision=dict(oracle_used=True, candidates=[dict(source='bank', score=40.)])),
            dict(decision=dict(oracle_used=False, reason='og_opening'))]
    (dest/'decisions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    s = oc.llm_versus_bank(tmp_path, 'official_seller')
    assert s['decisions'] == 3 and s['decisions_with_llm_plans'] == 2 and (s['llm_better'], s['llm_worse']) == (1, 1)
    assert s['mean_gain_when_better'] == 10. and s['mean_gain_all'] == 5.
