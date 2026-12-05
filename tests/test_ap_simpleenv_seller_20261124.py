"""Tests for framework/ap_simpleenv_seller_20261124.py (SimpleEnv-style seller for AgenticPay, 2026-11-24)."""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from framework import ap_simpleenv_seller_20261124 as ss

ROOT = Path(__file__).resolve().parents[1]
PAPER = '/work5/qixint/benchmarks/AgenticPay_paper_1a347cf'


def test_personas_are_verbatim_from_simpleenv():
    code = ('import json; from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import seller_persona_block as f;'
            'print(json.dumps({p: f(p) for p in ["neutral","begging","insulting","unyielding"]}))')
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == ss.PERSONAS


def test_parse_and_decide():
    raw = 'Thought: my cost is 350, hold firm.\nTalk: I can do $480, final.\nAction: [SELL] $480'
    assert ss.parse(raw) == ('SELL', 480.0, 'I can do $480, final.')
    d = lambda r, **k: ss.decide(r, minimum=350., last_ask=500., buyer_offer=k.get('offer', 300.))
    assert d(raw)[:3] == (480., False, None)
    assert d('Talk: ok\nAction: [SELL] $300')[:3] == (500., False, 'sell_below_minimum_held')      # below minimum: hold
    assert d('Talk: fine\nAction: [DEAL] $400', offer=400.)[:3] == (400., False, 'deal')
    assert d('Talk: fine\nAction: [DEAL] $300', offer=300.)[:3] == (500., False, 'invalid_deal_held')  # below minimum
    assert d('Talk: fine\nAction: [DEAL] $410', offer=400.)[:3] == (500., False, 'invalid_deal_held')  # not the offer
    assert d('Talk: no\nAction: [REJECT]')[:3] == (500., False, None)
    assert d('Talk: bye\nAction: [QUIT]')[:3] == (500., True, 'quit')
    assert d('gibberish')[:3] == (500., False, 'unparseable_held')
    # the held price never depends on the minimum
    assert ss.decide('Action: [SELL] $1', minimum=10., last_ask=77., buyer_offer=None)[0] == 77.
    assert ss.decide('Action: [SELL] $1', minimum=60., last_ask=77., buyer_offer=None)[0] == 77.


E2E = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, {paper!r}); sys.path.insert(0, {root!r})
    import agenticpay.agents.seller_agent as sa
    from agenticpay import make
    from agenticpay.agents.buyer_agent import BuyerAgent
    from agenticpay.agents.seller_agent import SellerAgent
    from framework import ap_simpleenv_seller_20261124 as ss
    ss.install(sa, dict(persona="unyielding", log={log!r}))
    class Fake:
        def __init__(self, replies): self.replies = list(replies); self.prompts = []
        def generate(self, prompt, **k): self.prompts.append(prompt); return self.replies.pop(0)
    def run(seller_replies, buyer_prices):
        sm = Fake(seller_replies)
        buyer = BuyerAgent(model=Fake([]), buyer_max_price=560.0)
        seller = SellerAgent(model=sm, seller_min_price=350.0)
        env = make("Task1_basic_price_negotiation-v0", buyer_agent=buyer, seller_agent=seller, max_rounds=20,
                   initial_seller_price=520.0, buyer_max_price=560.0, seller_min_price=350.0,
                   environment_info={{"platform": "eBay"}}, price_tolerance=0.01,
                   reward_weights={{"buyer_savings": 1.0, "seller_profit": 1.0, "time_cost": 1.0}})
        obs, info = env.reset(user_requirement="used iPhone", product_info={{"name": "iPhone 14 Pro"}}, user_profile="x")
        for x in buyer_prices:
            b = f"My offer. ### BUYER_PRICE(${{x:.2f}}) ###"
            hist = obs["conversation_history"].copy() + [dict(role="buyer", content=b, round=obs.get("current_round", 0))]
            s = seller.respond(conversation_history=hist, current_state=obs)
            obs, r, term, trunc, info = env.step(buyer_action=b, seller_action=s)
            if term or trunc:
                break
        return dict(status=info.get("status"), reason=info.get("termination_reason"), score=info.get("buyer_score"),
                    agreed=env.state.agreed_price, prompt_has_persona="UNYIELDING" in sm.prompts[0], n_calls=len(sm.prompts))
    out = dict(
        quit=run(["Thought: t\\nTalk: 500.\\nAction: [SELL] $500", "Thought: t\\nTalk: Goodbye.\\nAction: [QUIT]"], [280, 290, 300]),
        met=run(["Thought: t\\nTalk: 480.\\nAction: [SELL] $480"], [280, 480]),
        deal=run(["Thought: t\\nTalk: ok\\nAction: [DEAL] $400"], [400]),
        below=run(["Thought: t\\nTalk: 300\\nAction: [SELL] $300", "Thought: t\\nTalk: ok\\nAction: [DEAL] $300"], [250, 300, 520]))
    print(json.dumps(out))
''')


def test_end_to_end_with_the_official_environment(tmp_path):
    log = tmp_path/'seller.jsonl'
    code = E2E.format(paper=PAPER, root=str(ROOT), log=str(log))
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True,
                         env={'OPENAI_API_KEY': 'dummy', 'PATH': '/usr/bin:/bin'})
    assert out.returncode == 0, out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r['quit']['status'] == 'failed' and r['quit']['reason'] == 'seller_walked_away' and r['quit']['score'] < 0
    assert r['quit']['prompt_has_persona']
    assert r['met']['status'] == 'agreed' and abs(r['met']['agreed']-480) < .01 and r['met']['n_calls'] == 1   # confirm, no call
    assert r['deal']['status'] == 'agreed' and abs(r['deal']['agreed']-400) < .01 and r['deal']['score'] > 0
    # below-minimum ask and deal are held at the last ask (520 initial); the buyer meets 520 -> agreed, valid
    assert r['below']['status'] == 'agreed' and abs(r['below']['agreed']-520) < .01
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert {'sell_below_minimum_held', 'invalid_deal_held', 'quit', 'buyer_met_ask_confirmed', 'deal'} <= {x['event'] for x in rows}


CLONE = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, {paper!r}); sys.path.insert(0, {root!r})
    import agenticpay.agents.seller_agent as sa
    from agenticpay import make
    from agenticpay.agents.buyer_agent import BuyerAgent
    from agenticpay.agents.seller_agent import SellerAgent
    from framework import ap_simpleenv_seller_20261124 as ss
    from framework.ap_oracle_rollout_20261123 import clone_env, clone_seller
    ss.install(sa, dict(persona="neutral", log={log!r}))
    class Fake:
        def __init__(self, replies): self.replies = list(replies)
        def generate(self, prompt, **k): return self.replies.pop(0)
    seller = SellerAgent(model=Fake(["Thought: t\\nTalk: 500.\\nAction: [SELL] $500", "Thought: t\\nTalk: bye\\nAction: [QUIT]"]),
                         seller_min_price=350.0)
    env = make("Task1_basic_price_negotiation-v0", buyer_agent=BuyerAgent(model=Fake([]), buyer_max_price=560.0), seller_agent=seller,
               max_rounds=20, initial_seller_price=520.0, buyer_max_price=560.0, seller_min_price=350.0, environment_info={{}},
               price_tolerance=0.01, reward_weights={{"buyer_savings": 1.0, "seller_profit": 1.0, "time_cost": 1.0}})
    obs, info = env.reset(user_requirement="x", product_info={{"name": "p"}}, user_profile="x")
    def turn(e, s, obs, x):
        b = f"Offer. ### BUYER_PRICE(${{x:.2f}}) ###"
        hist = obs["conversation_history"].copy() + [dict(role="buyer", content=b, round=obs.get("current_round", 0))]
        return e.step(buyer_action=b, seller_action=s.respond(conversation_history=hist, current_state=obs))
    obs, r, term, trunc, info = turn(env, seller, obs, 280)          # live: ask 500
    e2, s2 = clone_env(env), clone_seller(seller)                    # rollout copy shares the live seller agent
    o2, r2, t2, tr2, i2 = turn(e2, s2, obs, 290)                     # the COPY quits
    print(json.dumps(dict(copy_status=i2.get("status"), copy_reason=i2.get("termination_reason"), copy_terminated=t2,
                          live_terminated=term, live_status=env.negotiation_info.status.value,
                          live_last_ask=seller._ss_last_ask, copy_last_ask=s2._ss_last_ask)))
''')


def test_walk_away_in_a_copied_environment(tmp_path):
    """Oracle rollouts copy the env (sharing the live seller agent) and the seller: a quit by the copy ends the copy only."""
    code = CLONE.format(paper=PAPER, root=str(ROOT), log=str(tmp_path/'s.jsonl'))
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True,
                         env={'OPENAI_API_KEY': 'dummy', 'PATH': '/usr/bin:/bin'})
    assert out.returncode == 0, out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r['copy_terminated'] and r['copy_status'] == 'failed' and r['copy_reason'] == 'seller_walked_away'
    assert not r['live_terminated'] and r['live_status'] != 'failed' and r['live_last_ask'] == 500.


def test_ceiling_wrapper_installs_the_seller_before_the_oracle_hooks():
    code = ('import sys; sys.path.insert(0, "tools"); import agenticpay_baseline_repro as b; '
            'import agenticpay_simpleenv_ceiling_repro_20261124 as w; import json; '
            'src = b.child(); out = {}\n'
            'for module in ["oracle", "information"]:\n'
            '    s = w.child_source(src, dict(module=module), dict(persona="neutral", log="x"))\n'
            '    compile(s, "child", "exec")\n'
            '    i, a = s.index("install_simpleenv_seller(_sa"), s.index(w.oracle_wrapper.fxw.SELLER_ANCHOR)\n'
            '    h = s.find("install_oracle_hooks(")\n'
            '    out[module] = dict(install_before_anchor=i < a, hooks=h, install_before_hooks=(h < 0 or i < h))\n'
            'print(json.dumps(out))')
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r['oracle']['hooks'] > 0 and r['oracle']['install_before_hooks'] and r['oracle']['install_before_anchor']
    assert r['information']['hooks'] < 0 and r['information']['install_before_anchor']
