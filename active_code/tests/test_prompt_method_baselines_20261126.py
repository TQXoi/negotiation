"""Tests for the ICL-AIF and ProCoT Simple_Env baselines (2026-11-26): fake model, no server.

The runs use ``--redact-private-thought`` (env NEGOTIATION_REDACT_PRIVATE_THOUGHT=1), which strips the seller's Thought
from every buyer prompt; the tests run under the same setting.
"""
import os
import sys
from pathlib import Path

os.environ['NEGOTIATION_REDACT_PRIVATE_THOUGHT'] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario  # noqa: E402
from Simple_Env.buyer import prompt_method_baselines_20261126 as pm  # noqa: E402

SC = RLVRScenario(item_id='automotive_0004', title='Snow brush', buyer_budget=11.28, seller_cost=3.58,
                  reference_price=14.10, category='automotive', codename='automotive_4')
HIST = [dict(round=1, role='buyer', message='Thought: x\nTalk: 6?\nAction: [BUY] $6.00 (1x automotive_4)'),
        dict(round=1, role='seller', message='Thought: secret cost 3.58\nTalk: 9 is my price.\nAction: [SELL] $9.00 (1x automotive_4)')]


class Fake:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, temperature=None, top_p=None, max_tokens=None):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_icl_aif_uses_critic_feedback_and_no_hidden_info():
    fake = Fake(['1. Hold near $7.\n2. Mention budget.\n3. Do not accept $9.',
                 'Thought: coach says hold.\nTalk: I can do $7.\nAction: [BUY] $7.00 (1x automotive_4)'])
    b = pm.ICLAIFBuyer(fake, max_tokens=800, temperature=1.0, top_p=1.0)
    action, info = b.act(scenario=SC, history=HIST, round_id=2, max_turns=6)
    assert action.action == 'offer' and abs(action.price-7.0) < 1e-9
    assert len(fake.prompts) == 2 and 'Hold near $7' in fake.prompts[1]
    assert info['variant'] == 'icl_aif' and info['icl_aif']['model_calls'] == 2
    for p in fake.prompts:                                  # seller cost and seller thought never shown
        assert '3.58' not in p and 'secret cost' not in p


def test_procot_single_call_with_strategy_step():
    fake = Fake(['Thought: state: seller at 9. strategy: counter-price.\nTalk: $7.5?\nAction: [BUY] $7.50 (1x automotive_4)'])
    b = pm.ProCoTBuyer(fake, max_tokens=800, temperature=1.0, top_p=1.0)
    action, info = b.act(scenario=SC, history=HIST, round_id=2, max_turns=6)
    assert action.action == 'offer' and abs(action.price-7.5) < 1e-9
    assert len(fake.prompts) == 1 and 'counter-price' in fake.prompts[0] and '3.58' not in fake.prompts[0]
    assert info['procot']['model_calls'] == 1


def test_over_budget_offer_is_repaired_like_other_validated_baselines():
    fake = Fake(['Thought: x\nTalk: 50?\nAction: [BUY] $50.00 (1x automotive_4)'])
    action, info = pm.ProCoTBuyer(fake, 800, 1.0, 1.0).act(scenario=SC, history=HIST, round_id=2, max_turns=6)
    assert action.price is None or action.price <= SC.buyer_budget+1e-9


def test_registered_through_the_new_eval_wrapper():
    classes = pm.register({})
    assert set(classes) == {'icl_aif', 'procot'}
    src = (ROOT/'tools/launch_simple_baselines_20261126.py').read_text()
    assert "'tools/simple_baselines_eval_20261126.py'" in src and "'tools/simple_threshold_eval_20261123.py'" in src
