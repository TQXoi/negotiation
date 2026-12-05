"""Tests for concession controller v2 (M1-M4, 2026-11-25)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

from fit_public_v2_20261125 import Z2_PARAMS  # noqa: E402
from framework.bpg.concession_controller_20261124 import (ConcessionAgent, ControllerParams,  # noqa: E402
                                                          language_signal, min_step_floor, walk_cap, walk_signal)
from framework.bpg.public_fit_20261124 import (HANDSET_RISING, BuyerModel, flat_walk_belief, make_draws,  # noqa: E402
                                               simulate_episode)
from framework.bpg.threshold_seller_20261123 import ThetaGrid, ThresholdParams, _sigmoid  # noqa: E402
from framework.bpg.walk_hazard_20261124 import CONST_4PCT, features  # noqa: E402
from test_concession_20261124 import _FakeGen, _state  # noqa: E402
from test_threshold_20261123 import _ep  # noqa: E402


def test_defaults_keep_v1():
    p = ControllerParams()
    assert (p.language_mode, p.hazard_mode, p.walk_cap_tol, p.min_step) == ("level", "absolute", None, 0.0)
    assert language_signal(1.0, -1.0, p) == 1.0                       # level mode ignores the previous reading
    assert min_step_floor(0.5, 3, 6, 0.5, p) == 0.5
    assert walk_cap(0.6, 3, 6, lambda xs: np.ones_like(xs), 0.9, p) == 0.6


def test_language_change():
    p = replace(ControllerParams(), language_mode="change")
    assert language_signal(1.0, None, p) == 0.0                       # first reading: no change
    assert language_signal(1.0, 1.0, p) == 0.0                        # still firm
    assert language_signal(-1.0, 1.0, p) == -1.0                      # softer
    assert language_signal(2.0, -1.0, p) == 1.0                       # harder, clipped


def test_handset_walk_risk_rises_with_round_and_gap():
    h = [float(_sigmoid(HANDSET_RISING.logit(features(t, 6, 0.6, 0.55, 0.8)))) for t in range(1, 7)]
    assert all(b > a for a, b in zip(h, h[1:])) and h[0] < 0.02 and h[-1] > 0.3
    near = float(_sigmoid(HANDSET_RISING.logit(features(5, 6, 0.78, 0.7, 0.8))))
    far = float(_sigmoid(HANDSET_RISING.logit(features(5, 6, 0.50, 0.45, 0.8))))
    assert far > near


def test_excess_signal_and_walk_cap():
    p = replace(ControllerParams(), hazard_mode="excess", walk_cap_tol=0.03)
    risk = lambda xs: _sigmoid(HANDSET_RISING.logit(features(5, 6, xs, 0.6, 0.85)))  # noqa: E731
    assert walk_signal(risk, 0.85, 0.85, p) == pytest.approx(0.0, abs=1e-12)  # meeting the ask adds no risk
    assert walk_signal(risk, 0.60, 0.85, p) > 0.0
    hi = walk_cap(0.62, 5, 6, risk, 0.85, p)
    assert 0.62 < hi <= 0.85 and float(risk(np.array([hi]))[0] - risk(np.array([0.85]))[0]) <= 0.03 + 1e-9
    assert walk_cap(0.62, 6, 6, risk, 0.85, p) == 0.62                  # not in the last round
    assert walk_cap(0.90, 5, 6, risk, 0.85, p) == 0.90                  # already above the ask


def test_min_step():
    p = replace(ControllerParams(), min_step=0.01)
    assert min_step_floor(0.50, 3, 6, 0.50, p) == pytest.approx(0.51)
    assert min_step_floor(0.60, 3, 6, 0.50, p) == pytest.approx(0.60)
    assert min_step_floor(0.97, 6, 6, 0.97, p) == pytest.approx(p.last_cap)
    assert min_step_floor(0.30, 1, 6, None, p) == 0.30


class _CountingRunner:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def one(self, prompt, max_tokens=0, temperature=0.0):
        self.calls += 1
        return self.answers[min(self.calls - 1, len(self.answers) - 1)]


def test_z2_agent_language_change_and_steps():
    runner = _CountingRunner(['{"stance": "firm"}', '{"stance": "flexible"}'])
    agent = ConcessionAgent(_FakeGen(), flat_walk_belief, {"it": (0.55, 0.74, 0.90)}, Z2_PARAMS, runner=runner)
    ep = _ep([(1, "counter", 0.30, 1.0)])
    plan1, _ = agent.decide(ep, _state(ep, 2, [30.0], 100.0))
    sig1 = plan1.diagnostics["signals"]
    assert sig1["l"] == 0.0 and runner.calls == 1                     # first reading: no change signal
    ep2 = _ep([(1, "counter", 0.30, 1.0), (2, "counter", plan1.price / 100.0, 0.99)])
    plan2, _ = agent.decide(ep2, _state(ep2, 3, [30.0, plan1.price], 99.0))
    assert runner.calls == 2                                          # the round-1 reading came from the cache
    assert plan2.diagnostics["signals"]["l"] == -1.0                  # firm -> flexible
    assert plan2.price >= plan1.price + 1.0 - 1e-6                    # at least 0.01 B more


def test_z2_opening_is_lower():
    agent = ConcessionAgent(_FakeGen(), flat_walk_belief, {"it": (0.55, 0.74, 0.90)},
                            replace(Z2_PARAMS, use_language=False))
    ep = _ep([])
    plan, _ = agent.decide(ep, _state(ep, 1, [], None))
    assert plan.price == pytest.approx(0.4 * 0.74 * 100, abs=0.01)


def test_simulator_v2_in_range():
    params = ThresholdParams()
    g = ThetaGrid.get(params)
    logpi = np.full(g.n, -np.log(g.n))
    bm = BuyerModel(params, logpi, HANDSET_RISING)
    cp = replace(Z2_PARAMS, use_language=False)
    for th, c10, c50, seed in make_draws(logpi, [(0.5, 0.7)], 30, seed=3):
        v = simulate_episode(cp, params, CONST_4PCT, bm, th, c10, c50, np.random.default_rng(seed))
        assert 0.0 <= v <= 1.0
