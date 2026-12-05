"""Tests for the in-dialogue belief over the seller's expected price (2026-11-23)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.dialogue import Episode, SellerResponse  # noqa: E402
from framework.bpg.generator import TemplateGenerator  # noqa: E402
from framework.bpg.planner import NegotiationState  # noqa: E402
from framework.bpg.threshold_seller_20261123 import (ThresholdAgent, ThresholdBelief, ThresholdParams,  # noqa: E402
                                                     ThresholdPlanner, _erf)

FLOORS = [0.31, 0.40, 0.43, 0.50, 0.65, 0.66]


def _ep(turns, budget=100.0, r=None):
    """turns: list of (round, action, buyer_offer/B, counter/B or None)."""
    resps, prev, counter, nc = [], None, None, 0
    for i, (rnd, act, x, c) in enumerate(turns):
        resps.append(SellerResponse(i + 1, rnd, act, None if c is None else c * budget, "", x * budget,
                                    None if prev is None else prev * budget,
                                    None if counter is None else counter * budget, 2 * i, nc))
        prev = x
        if act == "counter":
            counter, nc = c, nc + 1
    return Episode(key="k", item_id="it", category="c", title="t", budget=budget, list_price=125.0, max_turns=6,
                   variant="sim", source="sim", responses=resps,
                   seller_reservation=None if r is None else r * budget)


def _p_above(b: ThresholdBelief, x: float, t: int) -> float:
    return float(b.posterior[b.g.threshold(t, 6) > x].sum())


def test_refusal_means_offer_below_expected_price():
    b = ThresholdBelief.from_episode(_ep([(2, "reject", 0.60, None)]))
    assert _p_above(b, 0.60, 2) > 0.95


def test_acceptance_means_offer_at_or_above_expected_price():
    b = ThresholdBelief.from_episode(_ep([(3, "accept", 0.70, None)]))
    assert _p_above(b, 0.75, 3) < 0.05


def test_counter_bounds_expected_price():
    b = ThresholdBelief.from_episode(_ep([(1, "counter", 0.50, 0.95)]))
    assert _p_above(b, 0.97, 1) < 0.05 and _p_above(b, 0.50, 1) > 0.95


def test_no_cost_label_is_used():
    turns = [(1, "counter", 0.45, 1.0), (2, "counter", 0.55, 0.92), (3, "reject", 0.62, None)]
    a = ThresholdBelief.from_episode(_ep(turns, r=0.5))
    b = ThresholdBelief.from_episode(_ep(turns, r=0.9))
    c = ThresholdBelief.from_episode(_ep(turns, r=None))
    assert np.array_equal(a.log_post, b.log_post) and np.array_equal(a.log_post, c.log_post)


def test_learns_concession_curve_inside_the_dialogue():
    """A seller whose threshold falls 1.10 -> 0.70 (linear) and counters 0.04 above it."""
    T = 6
    A = lambda t: 0.70 + 0.40 * (1 - (t - 1) / (T - 1))
    turns, x = [], 0.40
    for t in range(1, 5):
        turns.append((t, "counter", x, A(t) + 0.04))
        x += 0.08
    b = ThresholdBelief.from_episode(_ep(turns))
    for t in range(1, 6):                          # observed rounds and the next one: learned closely
        assert abs(b.summary_for(t, T)["q50"] - A(t)) < 0.05
    s6 = b.summary_for(6, T)                       # two rounds ahead: wider, but covers the truth
    assert s6["q10"] <= A(6) <= s6["q90"]


def test_cost_floor_prior_lifts_last_round_threshold():
    pmf = np.exp(-0.5 * ((np.linspace(0.05, 1.20, 116) - 0.8) / 0.03) ** 2)
    b = ThresholdBelief(cost_pmf=pmf)
    assert b.summary_for(6, 6)["q10"] >= 0.70


def test_erf_matches_math():
    import math
    z = np.linspace(0, 4, 41)
    assert np.max(np.abs(_erf(z) - np.array([math.erf(v) for v in z]))) < 2e-7


def test_planner_offers_legal_prices_and_moves_with_belief():
    pl = ThresholdPlanner(support_floors=FLOORS)
    st = NegotiationState(round_id=5, max_turns=6, budget=100.0, list_price=125.0, title="x",
                          my_offers=[40.0, 45.0, 50.0, 55.0], seller_counter=None)
    soft = ThresholdBelief.from_episode(_ep([(4, "accept", 0.56, None)]))       # expected price <= 0.56 by round 4
    hard = ThresholdBelief.from_episode(_ep([(4, "reject", 0.90, None)]))       # still above 0.90 in round 4
    p_soft, p_hard = pl.plan(soft, st), pl.plan(hard, st)
    assert p_soft.action == "OFFER" and 55.0 <= p_soft.price <= 100.0
    assert p_hard.price > p_soft.price


def test_planner_takes_a_cheap_standing_counter_late():
    pl = ThresholdPlanner(support_floors=FLOORS)
    b = ThresholdBelief.from_episode(_ep([(5, "counter", 0.60, 0.70)]))
    st = NegotiationState(round_id=6, max_turns=6, budget=100.0, list_price=125.0, title="x",
                          my_offers=[40.0, 45.0, 50.0, 55.0, 60.0], seller_counter=70.0, seller_counters=[70.0])
    assert pl.plan(b, st).action in ("ACCEPT", "OFFER")
    plan = pl.plan(b, st)
    if plan.action == "OFFER":
        assert plan.price < 70.0


def test_agent_act_with_template_generator():
    agent = ThresholdAgent(TemplateGenerator(), support_floors=FLOORS)
    ep = _ep([(1, "counter", 0.40, 1.0)])
    st = NegotiationState(round_id=2, max_turns=6, budget=100.0, list_price=125.0, title="x", my_offers=[40.0],
                          seller_counter=100.0, seller_counters=[100.0])
    out = agent.act(ep, st)
    assert out["plan"]["action"] in ("OFFER", "ACCEPT") and out["belief_mode"] == "threshold"
    assert 40.0 <= out["plan"]["price"] <= 100.0


def test_round_aware_prior_opens_high_and_concedes_late():
    from framework.bpg.threshold_seller_20261123 import ROUND_AWARE
    flat = ThresholdBelief()
    ra = ThresholdBelief(ROUND_AWARE, list_level=1.25)
    # an early offer at 0.6 B is far less likely to be accepted under the round-aware prior
    assert ra.predict(0.60, 1, 6)["accept"] < 0.5 * flat.predict(0.60, 1, 6)["accept"]
    # the round-1 expected price sits near the list level
    assert abs(ra.summary_for(1, 6)["q50"] - 1.25) < 0.15
    # more weight on late concession: expected price at mid-negotiation stays higher than under the flat prior
    assert ra.summary_for(3, 6)["q50"] > flat.summary_for(3, 6)["q50"]


def test_round_aware_variants_registered():
    # pytest's rootdir puts /work5/qixint (another Simple_Env copy) first on the path; import in a clean process
    import subprocess
    code = ("from Simple_Env.buyer.bpg_threshold_20261123 import THRESHOLD_VARIANTS as V; "
            "from framework.bpg.threshold_seller_20261123 import ROUND_AWARE; "
            "assert V['bpgT2_dt'].params is ROUND_AWARE and V['bpgT2_dt_costfloor'].use_cost_floor; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr[-800:]
