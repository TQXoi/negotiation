"""Tests for the concession controller and the public-data fit (2026-11-24)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from framework.bpg.concession_controller_20261124 import (ConcessionAgent, ControllerParams, Reading,  # noqa: E402
                                                          action_signal, bounds, combine, offer_price, opening,
                                                          skeleton)
from framework.bpg.ladder_20261123 import strip_labels  # noqa: E402
from framework.bpg.planner import NegotiationState  # noqa: E402
from framework.bpg.public_fit_20261124 import (BuyerModel, eb_prior, flat_belief, loglik_matrix,  # noqa: E402
                                               make_draws, simulate_episode)
from framework.bpg.threshold_seller_20261123 import ThetaGrid, ThresholdParams  # noqa: E402
from framework.bpg.walk_hazard_20261124 import CONST_4PCT  # noqa: E402
from test_threshold_20261123 import _ep  # noqa: E402

P = ControllerParams()


def test_opening_uses_strong_model_cost_and_is_clipped():
    assert opening(0.74, P) == pytest.approx(0.37)
    assert opening(2.0, P) == P.open_hi and opening(0.1, P) == P.open_lo
    assert opening(None, P) == P.open_default


def test_skeleton_rises_from_opening_to_budget():
    xs = [skeleton(t, 6, 0.35, P) for t in range(1, 7)]
    assert xs[0] == pytest.approx(0.35) and xs[-1] == pytest.approx(1.0)
    assert all(b > a for a, b in zip(xs, xs[1:]))


def test_signals_move_the_offer_by_at_most_delta():
    for a in (-1.0, 0.0, 1.0):
        for l in (-1.0, 0.0, 1.0, 2.0):
            d, _ = combine(a, l, 0.9, replace(P, w_h=50.0))
            assert abs(d) <= P.delta + 1e-12


def test_language_is_ignored_when_it_contradicts_the_seller_action():
    d, info = combine(-1.0, 1.0, None, P)          # seller conceded, but says "final"
    assert not info["language_used"] and d < 0
    d2, info2 = combine(1.0, 1.0, None, P)
    assert info2["language_used"] and d2 > 0


def test_action_signal():
    assert action_signal((1.0, 0.95), "counter", 3, 6, P) == -1.0      # seller conceded 0.05 B
    assert action_signal((1.0, 0.995), "counter", 4, 6, P) == 1.0      # did not move, past half-way
    assert action_signal((1.0, 0.995), "counter", 2, 6, P) == 0.0      # did not move, early
    assert action_signal((), "reject", 5, 6, P) == 1.0
    assert action_signal((), None, 1, 6, P) == 0.0


def test_offer_never_below_previous_and_within_upper_bound():
    lo, hi = bounds(3, 6, 0.55, 0.50, 0.70, None, P)
    assert offer_price(0.45, -0.1, lo, hi) == pytest.approx(0.55)      # no retreat
    lo, hi = bounds(3, 6, 0.40, 0.50, 0.70, None, P)
    assert offer_price(0.60, 0.1, lo, hi) == pytest.approx(0.50)       # stop point
    lo, hi = bounds(6, 6, 0.40, 0.50, 0.995, None, P)
    assert hi == pytest.approx(P.last_cap)                              # never offer the full budget


def test_reading_parse():
    r = Reading.parse('{"stance": "Final", "leaving": "true", "stated_floor": "$12.50"}')
    assert r.stance == "final" and r.leaving and r.stated_floor == 12.5 and r.score() == 2.0
    assert Reading.parse("garbage").score() == 0.0


class _FakeGen:
    def generate(self, plan, state, seller_prices, seed=0):
        class G:
            talk, source, problems = "ok", "fake", []
        return G()


def _state(ep, t, my, counter):
    return NegotiationState(round_id=t, max_turns=6, budget=ep.budget, list_price=125.0, title="t", my_offers=my,
                            seller_counter=counter, seller_counters=[] if counter is None else [counter])


def test_agent_opens_from_cost_estimate_and_accepts_last_round_ask():
    agent = ConcessionAgent(_FakeGen(), flat_belief, {"it": (0.55, 0.74, 0.90)}, replace(P, use_language=False))
    ep = _ep([])
    plan, _ = agent.decide(ep, _state(ep, 1, [], None))
    assert plan.action == "OFFER" and plan.price == pytest.approx(37.0, abs=0.01)
    ep = _ep([(1, "counter", 0.37, 1.0), (2, "counter", 0.45, 0.97), (3, "counter", 0.55, 0.95),
              (4, "counter", 0.65, 0.93), (5, "counter", 0.75, 0.92)])
    plan, _ = agent.decide(ep, _state(ep, 6, [37, 45, 55, 65, 75], 92.0))
    assert plan.action == "ACCEPT" and plan.price == pytest.approx(92.0)


def test_agent_offer_within_budget_and_monotone():
    agent = ConcessionAgent(_FakeGen(), flat_belief, {}, replace(P, use_language=False))
    ep = _ep([(1, "reject", 0.37, None), (2, "reject", 0.45, None), (3, "reject", 0.55, None)])
    plan, _ = agent.decide(ep, _state(ep, 4, [37, 45, 55], None))
    assert plan.action == "OFFER" and 55.0 <= plan.price <= 100.0


def test_public_fit_refuses_labels_and_ignores_cost():
    ep_a = _ep([(1, "counter", 0.40, 1.0), (2, "reject", 0.5, None), (3, "accept", 0.62, None)], r=0.3)
    ep_b = _ep([(1, "counter", 0.40, 1.0), (2, "reject", 0.5, None), (3, "accept", 0.62, None)], r=0.6)
    params = ThresholdParams()
    with pytest.raises(ValueError):
        loglik_matrix([ep_a], params)
    La, Lb = loglik_matrix(strip_labels([ep_a]), params), loglik_matrix(strip_labels([ep_b]), params)
    assert np.array_equal(La, Lb)
    pa, _ = eb_prior(np.concatenate([La, La]), iters=3)
    pb, _ = eb_prior(np.concatenate([Lb, Lb]), iters=3)
    assert np.array_equal(pa, pb)


def test_simulator_returns_a_saving_in_range():
    params = ThresholdParams()
    g = ThetaGrid.get(params)
    logpi = np.full(g.n, -np.log(g.n))
    bm = BuyerModel(params, logpi)
    draws = make_draws(logpi, [(0.5, 0.7)], 20, seed=1)
    for th, c10, c50, seed in draws:
        for buyer in ("controller", "og"):
            v = simulate_episode(P, params, CONST_4PCT, bm, th, c10, c50, np.random.default_rng(seed), buyer=buyer)
            assert 0.0 <= v <= 1.0
