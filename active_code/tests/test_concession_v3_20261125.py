"""Tests for the v3 walk model and early accept (2026-11-25)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from framework.bpg.concession_controller_20261124 import ConcessionAgent, ControllerParams, early_accept  # noqa: E402
from framework.bpg.concession_v3_20261125 import Z3_PARAMS, z3_belief_factory  # noqa: E402
from framework.bpg.public_fit_20261124 import BuyerModel, make_draws, simulate_episode  # noqa: E402
from framework.bpg.threshold_seller_20261123 import ThetaGrid, ThresholdParams  # noqa: E402
from framework.bpg.walk_hazard_v3_20261125 import HANDSET_V3, WalkHazardV3, features_v3  # noqa: E402
from test_concession_20261124 import _FakeGen, _state  # noqa: E402
from test_threshold_20261123 import _ep  # noqa: E402


def test_v3_features_and_handset_shape():
    f = features_v3(4, 6, 0.40, 0.35, 0.60)
    assert f[3] == 1 and f[6] == 0 and f[7] == pytest.approx(0.2) and f[9] == 0
    assert features_v3(4, 6, 0.40, 0.35, None)[7] == 0                 # no estimate -> no cost term
    below = HANDSET_V3.prob(5, 6, 0.40, 0.35, 0.70)
    above = HANDSET_V3.prob(5, 6, 0.90, 0.85, 0.70)
    stuck = HANDSET_V3.prob(5, 6, 0.70, 0.70, 0.70)
    moved = HANDSET_V3.prob(5, 6, 0.70, 0.60, 0.70)
    assert below > above and stuck > moved
    assert HANDSET_V3.prob(2, 6, 0.5, 0.4, 0.6) < HANDSET_V3.prob(6, 6, 0.5, 0.4, 0.6)


def test_v3_fit_refuses_labels():
    ep = _ep([(1, "counter", 0.4, 1.0), (2, "walk", 0.45, None)], r=0.3)
    with pytest.raises(ValueError):
        WalkHazardV3.fit([ep], lambda i: 0.6)


def test_early_accept_rule():
    p = replace(ControllerParams(), accept_early_from=3, accept_horizon=1)
    risk = lambda xs, k, prev: np.full_like(xs, 0.3)                  # noqa: E731
    ok, d = early_accept(0.80, 4, 6, 0.70, 0.65, 0.3, 0.75, risk, p)    # 0.20 now vs 0.7 * 0.25 = 0.175
    assert ok and d["save_continue"] == pytest.approx(0.175)
    ok, _ = early_accept(0.80, 4, 6, 0.70, 0.65, 0.3, 0.60, risk, p)    # 0.20 vs 0.7 * 0.40 = 0.28
    assert not ok
    assert not early_accept(0.80, 2, 6, 0.70, 0.65, 0.3, 0.75, risk, p)[0]   # too early
    assert not early_accept(0.80, 6, 6, 0.70, 0.65, 0.3, 0.75, risk, p)[0]   # last round has its own rule
    assert not early_accept(1.10, 4, 6, 0.70, 0.65, 0.3, 0.99, risk, p)[0]   # above budget


def test_z3_agent_accepts_when_seller_will_not_go_lower():
    agent = ConcessionAgent(_FakeGen(), z3_belief_factory({"it": (0.55, 0.74, 0.90)}), {"it": (0.55, 0.74, 0.90)},
                            replace(Z3_PARAMS, use_language=False))
    # seller holds at 0.80 B for four rounds -> belief puts its final price near 0.80, walk risk is high
    ep = _ep([(1, "counter", 0.30, 0.80), (2, "counter", 0.40, 0.80), (3, "counter", 0.50, 0.80), (4, "counter", 0.60, 0.80)])
    plan, _ = agent.decide(ep, _state(ep, 5, [30.0, 40.0, 50.0, 60.0], 80.0))
    assert plan.action == "ACCEPT" and plan.price == pytest.approx(80.0)
    assert "early_accept" in plan.diagnostics


def test_simulator_v3_in_range():
    params = ThresholdParams(); g = ThetaGrid.get(params); logpi = np.full(g.n, -np.log(g.n))
    bm = BuyerModel(params, logpi, HANDSET_V3)
    cp = replace(Z3_PARAMS, use_language=False)
    for th, c10, c50, seed in make_draws(logpi, [(0.5, 0.7)], 30, seed=4):
        v = simulate_episode(cp, params, HANDSET_V3, bm, th, c10, c50, np.random.default_rng(seed))
        assert 0.0 <= v <= 1.0
