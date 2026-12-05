"""Floor-anchored seller model of 2026-11-24 (fitting level L1): likelihood normalisation, simulator vs
fitted category rates, train/test separation, OG offers, no hidden information. No model is called."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import seller_turns_20261124 as st  # noqa: E402
import check_floor_anchored_seller_20261124 as chk  # noqa: E402
from framework import ap_floor_anchored_seller_20261124 as fas  # noqa: E402

FIT = ROOT/'runs/ap_floor_anchored_seller_20261124/fit_r0'
O, G = FIT/'params_official14b.json', FIT/'params_guarded30b.json'


@pytest.fixture(scope='module')
def model():
    return fas.SellerModel.load(O)


def H(offers, asks):
    return chk.history(offers, asks)


@pytest.mark.parametrize('a0', [1300., 1000.4, 950.])          # previous ask above / at / below the minimum 1000
@pytest.mark.parametrize('j', [1, 4])
def test_likelihood_integrates_to_one(model, a0, j):
    m = np.array([1000.])
    grid = np.arange(400., 2400., .05)
    dens = np.exp(np.array([model.loglik(j, a0, a1, m)[0] for a1 in grid if abs(a1-a0) >= fas.TOL]))
    hold = float(np.exp(model.loglik(j, a0, a0, m)[0]))
    total = hold+dens.sum()*.05
    assert abs(total-1) < .03, total


def test_first_reply_integrates_to_one(model):
    grid = np.arange(300., 6000., .05)
    total = np.exp(np.array([model.loglik(0, None, a1, np.array([1000.]))[0] for a1 in grid])).sum()*.05
    assert abs(total-1) < .03, total


def test_simulator_matches_the_fitted_category_rates(model):
    rng = np.random.default_rng(1)
    m = np.full(200000, 1000.)
    for a0, probs, cats in [(1300., model.above[0], fas.ABOVE), (950., model.below, fas.BELOW)]:
        a1 = model.step(rng, 1, np.full(m.shape, a0), m)
        got = [np.mean([fas.category(1, a0, x, 1000.) == c for x in a1[:20000]]) for c in cats]
        assert np.allclose(got, probs, atol=.02), (a0, got, probs)


def test_training_uses_only_the_other_families():
    for path in [O, G]:
        blob = json.loads(path.read_text())
        assert blob['training']['families'] == sorted(st.TRAIN_FAMILIES)
        assert all(t.split('/')[0] in st.TRAIN_FAMILIES for t in blob['training']['tasks'])
        assert len(blob['training']['tasks']) == 28
        assert not set(blob['training']['families']) & st.TEST_FAMILIES
    assert not {p.split('/')[0] for p in st.TRAIN_OFFICIAL} & {p.split('/')[0] for p in st.TEST_OFFICIAL}


def test_the_policy_only_changes_when_to_accept(model):
    budget, scale = 18000., 18000/.8
    for asks in [[16000.], [16000., 15000., 14500.], [13000., 12500.], [17000., 17000., 17000., 17000.]]:
        t = len(asks)
        offers = [fas.p.og_offer(budget, k, 20) for k in range(t)]
        d = fas.choose(dict(min_obs=0), H(offers, asks), budget, t, 20, scale, model)
        og = fas.p.action(fas.p.og_offer(budget, t, 20), budget, asks[-1])
        if d['action'] == 'OFFER':
            assert d['price'] == (og['price'] if og['action'] == 'OFFER' else round(fas.p.og_offer(budget, t, 20), 2))
        else:
            assert d['price'] == asks[-1]


def test_choose_reads_no_hidden_information(model, monkeypatch):
    monkeypatch.setattr(fas.oracle, 'SIM', {})                        # no live seller object to read
    h = H([9000., 9473.68], [16000., 15000.])
    d = fas.choose(dict(min_obs=0), h, 18000., 2, 20, 18000/.8, model)
    assert d['reason'] == 'bounded_policy_search' and d['cost_prior'] == 'uniform'


def test_mixture_reduces_to_the_single_model(model):
    h = H([9000., 9473.68, 9947.37], [16000., 15000., 14500.])
    one = fas.choose(dict(min_obs=0), h, 18000., 3, 20, 18000/.8, model)
    mix = fas.choose(dict(min_obs=0), h, 18000., 3, 20, 18000/.8, fas.Mixture([model]))
    assert (one['action'], one['price'], one['policy']) == (mix['action'], mix['price'], mix['policy'])
    assert np.allclose([c['value'] for c in one['candidates']], [c['value'] for c in mix['candidates']])
    both = fas.Mixture.load([O, G])
    d = fas.choose(dict(min_obs=0), h, 18000., 3, 20, 18000/.8, both)
    assert set(d['belief']['type_posterior']) == {'official14b', 'guarded30b'}


def test_known_floor_never_accepts_a_dip_early(model):
    # truth 14000, the seller dipped to 13000 at its first reply (logged: single_buyer Task5 used car)
    h = H([9000.], [13000.])
    d = fas.choose(dict(min_obs=0), h, 18000., 1, 20, 18000/.8, model, truth=14000.)
    assert d['action'] == 'OFFER'


def test_replay_reproduces_logged_og():
    for name in ['official14b_on_test_official', 'guarded30b_on_test_guarded30']:
        v = json.loads((FIT/'checks'/f'{name}.json').read_text())['replay_validation_og_on_og']
        assert v['n'] > 50 and v['exact'] >= v['n']-1
