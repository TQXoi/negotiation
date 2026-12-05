import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from framework import ap_research_20261103 as r

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    commands = json.loads((ROOT / 'configs/wrapup_focus_20261102/commands.json').read_text())
    c = next(c for c in commands if c['arm'] == 'bpg')
    return r.core.SellerModel(json.loads((Path(c['env']['BPG_AP_ARTIFACTS']) / 'seller_model_heldout_basic.json').read_text()))


@pytest.mark.parametrize('t,last,ask', [(0, None, None), (1, 75., 120.), (18, 110., 105.)])
def test_vectorized_legacy_evaluator_matches_original(model, t, last, ask):
    old = r.ORIGINAL_PLAN(model, model.prior(), 180, 150, t, last, ask)
    new = r.optimized_plan(model, model.prior(), 180, 150, t, last, ask)
    assert old['action'] == new['action']
    assert old['price'] == pytest.approx(new['price'])
    assert old['value'] == pytest.approx(new['value'], abs=1e-9)


def test_extended_set_contains_full_og_trajectory_and_can_revise_high_anchor():
    offers, meets, reactive, names = r.candidate_bank(180, 150, 2, 130, 135, extended=True)
    idx = names.index('reactive_0.5_1.0_1.0')
    assert offers[idx, 0] == pytest.approx(150 * (.5 + .5 * 2/19))
    assert offers[idx, -1] == 150
    assert reactive[idx] and not meets[idx].any()


def test_parallel_context_uses_correct_seller_without_mutation():
    h1, h2 = [], []
    agent = SimpleNamespace(context={'seller1_product_info': {'price': 180}, 'seller2_product_info': {'price': 190}, 'seller_min_price': object()})
    proxy, history, sid = r.public_adapter(agent, h2, {'conversation_history_seller1': h1, 'conversation_history_seller2': h2})
    assert proxy.context['product_info']['price'] == 190
    assert history is h2 and sid is None
    assert 'product_info' not in agent.context


def test_sequential_history_cannot_mix_sellers():
    h1 = [{'role': 'seller', 'content': '### SELLER_PRICE($90) ###'}]
    h2 = [{'role': 'seller', 'content': '### SELLER_PRICE($110) ###'}]
    agent = SimpleNamespace(context={'seller1_product_info': {'price': 180}, 'seller2_product_info': {'price': 190}})
    proxy, history, sid = r.public_adapter(agent, h1+h2, {'instruction': 'choose one seller', 'conversation_history_seller1': h1, 'conversation_history_seller2': h2})
    assert sid == 1 and history is h1


def test_fitted_opening_never_replaces_observed_quote(model):
    args = (model, model.prior(), 180, 150, 1, 75, 110)
    old = r.optimized_plan(*args)
    new = r.optimized_plan(*args, opening={'coef': [100, 100, 100, 100], 'p_agree_valid': 1, 'p_agree_invalid': 1})
    assert old == new


def test_opening_artifacts_exclude_target_scenario():
    for path in (ROOT / 'runs/ap_research_20261103/opening_model').glob('heldout_*.json'):
        blob = json.loads(path.read_text())
        assert blob['heldout_group'] not in blob['training_groups']
