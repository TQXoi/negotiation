"""Tests for framework/ap_llm_floor_prior_20261124.py (option A, 2026-11-24)."""
import numpy as np

from framework import ap_llm_floor_prior_20261124 as lp
from framework import ap_floor_anchored_seller_20261124 as fas

Q = dict(q10=300., q25=340., q50=380., q75=430., q90=480.)


def hist(offers, asks):
    h = []
    for r, x in enumerate(offers):
        h.append(dict(role='buyer', content=f'### BUYER_PRICE(${x:.2f}) ###', round=r))
        if r < len(asks):
            h.append(dict(role='seller', content=f'### SELLER_PRICE(${asks[r]:.2f}) ###', round=r))
    return h


def test_prior_is_normalised_and_centred():
    grid = fas.hypotheses(700.)
    w = lp.prior_on_grid(grid, Q, .05)
    assert abs(w.sum()-1) < 1e-9 and (w > 0).all()
    c = np.cumsum(w)
    med = grid[np.searchsorted(c, .5)]
    assert abs(med-380) < 10
    # quantile masses approximately respected (eps mixes in a little uniform mass)
    assert abs(w[grid <= 300].sum()-.1) < .06 and abs(w[grid <= 480].sum()-.9) < .06


def test_eps_one_is_uniform_and_off_grid_answer_is_handled():
    grid = fas.hypotheses(700.)
    assert np.allclose(lp.prior_on_grid(grid, Q, 1.), 1/len(grid))
    far = dict(q10=1e6, q25=2e6, q50=3e6, q75=4e6, q90=5e6)
    w = lp.prior_on_grid(grid, far, .05)
    assert abs(w.sum()-1) < 1e-9 and (w > 0).all()          # lower tail reaches the grid: near-flat, still a prior


def test_equal_quantiles_do_not_break_the_cdf():
    grid = fas.hypotheses(700.)
    w = lp.prior_on_grid(grid, dict(q10=350., q25=350., q50=350., q75=350., q90=350.), .05)
    assert abs(w.sum()-1) < 1e-9 and abs(grid[np.argmax(w)]-350) < 3


def test_fas_choose_without_prior_matches_fas_and_restores_posterior():
    model = fas.SellerModel.load()
    h = hist([280., 300.], [520., 470.])
    a = fas.choose(dict(min_obs=0), h, 560., 2, 20, 700., model)
    b = lp.fas_choose(dict(min_obs=0), h, 560., 2, 20, 700., model, None)
    assert a['action'] == b['action'] and a['price'] == b['price']
    orig = fas.posterior_joint
    c = lp.fas_choose(dict(min_obs=0), h, 560., 2, 20, 700., model, lambda g: lp.prior_on_grid(g, Q, .05))
    assert fas.posterior_joint is orig and c['cost_prior'] == 'strong_model'


def test_prior_moves_the_fas_belief():
    model = fas.SellerModel.load()
    h = hist([280., 300.], [520., 470.])
    hi = dict(q10=440., q25=450., q50=460., q75=465., q90=470.)
    d = lp.fas_choose(dict(min_obs=0), h, 560., 2, 20, 700., model, lambda g: lp.prior_on_grid(g, hi, .05))
    u = fas.choose(dict(min_obs=0), h, 560., 2, 20, 700., model)
    assert d['belief']['cost_q25_q50_q75'][1] > u['belief']['cost_q25_q50_q75'][1]
