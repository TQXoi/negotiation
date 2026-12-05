"""Tests for the walk-away model on top of the expected-price BPG (2026-11-24)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from framework.bpg.planner import NegotiationState  # noqa: E402
from framework.bpg.threshold_seller_20261123 import ROUND_AWARE, ThresholdBelief, ThresholdPlanner  # noqa: E402
from framework.bpg.walk_hazard_20261124 import (CONST_4PCT, FEATURES, PatienceParams, WalkAwareBelief,  # noqa: E402
                                                 WalkAwarePlanner, WalkHazard, features, response_features)
from test_threshold_20261123 import FLOORS, _ep  # noqa: E402

TURNS = [(1, "counter", 0.40, 1.0), (2, "counter", 0.48, 0.95), (3, "counter", 0.55, 0.90)]
# rising walk risk by round, more when the buyer does not move
STEEP = WalkHazard(tuple([-9.0, -7.0, -3.3, -2.5, -0.85, -0.2] + [0.5, 0.0, 0.9, 0.0]))


def _state(ep, rnd):
    offers = [r.buyer_offer for r in ep.responses]
    counters = [r.price for r in ep.responses if r.action == "counter"]
    return NegotiationState(round_id=rnd, max_turns=6, budget=ep.budget, list_price=ep.list_price, title="t",
                            my_offers=offers, seller_counter=counters[-1] if counters else None,
                            seller_counters=counters)


def test_features_public_only():
    f = features(5, 6, 0.6, 0.6, 0.9)
    d = dict(zip(FEATURES, f))
    assert d["r5"] == 1 and d["no_move"] == 1 and abs(d["gap"] - 0.3) < 1e-9 and d["has_counter"] == 1
    g = dict(zip(FEATURES, features(1, 6, 0.4, np.nan, np.nan)))
    assert g["r1"] == 1 and g["no_move"] == 0 and g["gap"] == 0 and g["has_counter"] == 0
    ep = _ep(TURNS, r=0.5)
    ep2 = _ep(TURNS, r=0.9)
    for a, b in zip(ep.responses, ep2.responses):                 # cost label never changes the features
        assert np.array_equal(response_features(a, ep), response_features(b, ep2))


def test_constant_hazard_reproduces_threshold_belief():
    ep = _ep(TURNS)
    old = ThresholdBelief(ROUND_AWARE, list_level=1.25)
    new = WalkAwareBelief(CONST_4PCT, ROUND_AWARE, list_level=1.25, patience=PatienceParams(enabled=False))
    for r in ep.responses:
        old.observe(r, ep); new.observe(r, ep)
    assert np.allclose(old.posterior, new.posterior)
    po, pn = old.predict(0.62, 4, 6), new.predict(0.62, 4, 6)
    assert all(abs(po[k] - pn[k]) < 1e-9 for k in po)


def test_constant_hazard_reproduces_threshold_planner_values():
    ep = _ep(TURNS)
    st = _state(ep, 4)
    old = ThresholdBelief.from_episode(ep, ROUND_AWARE)
    new = WalkAwareBelief(CONST_4PCT, ROUND_AWARE, list_level=1.25, patience=PatienceParams(enabled=False))
    new.log_post = old.log_post.copy()
    paths = ThresholdPlanner(FLOORS).schedules(st)
    v_old = ThresholdPlanner(FLOORS).value_of_schedules_theta(paths, old, st, seed=1)
    v_new = WalkAwarePlanner(FLOORS).value_of_schedules_theta(paths, new, st, seed=1)
    assert np.allclose(v_old, v_new, atol=1e-9)


def test_late_walk_risk_makes_the_planner_concede_sooner():
    ep = _ep(TURNS)
    st = _state(ep, 4)
    calm = WalkAwareBelief(CONST_4PCT, ROUND_AWARE, list_level=1.25, patience=PatienceParams(enabled=False))
    risky = WalkAwareBelief(STEEP, ROUND_AWARE, list_level=1.25, patience=PatienceParams(enabled=False))
    for r in ep.responses:
        calm.observe(r, ep); risky.observe(r, ep)
    x_calm = WalkAwarePlanner(FLOORS).plan(calm, st, seed=0).price
    x_risky = WalkAwarePlanner(FLOORS).plan(risky, st, seed=0).price
    assert x_risky > x_calm


def test_surviving_risky_turns_raises_patience():
    ep = _ep([(1, "counter", 0.40, 1.0), (2, "counter", 0.40, 1.0), (3, "counter", 0.40, 1.0),
              (4, "counter", 0.40, 1.0), (5, "counter", 0.40, 1.0)])
    b = WalkAwareBelief(STEEP, ROUND_AWARE, list_level=1.25)
    p0 = b.p_patience.copy()
    for r in ep.responses:
        b.observe(r, ep)
    assert b.p_patience[0] > p0[0] and b.p_patience[-1] < p0[-1]     # odds multiplier 0.5 = more patient
    assert b.summary(6, 6)["patience_mean"] < 1.0


def test_walk_is_uninformative_about_expected_price():
    ep_walk = _ep([(1, "counter", 0.40, 1.0), (2, "walk", 0.45, None)])
    ep_cut = _ep([(1, "counter", 0.40, 1.0)])
    a = WalkAwareBelief(STEEP, ROUND_AWARE, patience=PatienceParams(enabled=False))
    b = WalkAwareBelief(STEEP, ROUND_AWARE, patience=PatienceParams(enabled=False))
    for r in ep_walk.responses:
        a.observe(r, ep_walk)
    for r in ep_cut.responses:
        b.observe(r, ep_cut)
    assert np.allclose(a.posterior, b.posterior)
