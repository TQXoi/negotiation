"""Tests for the SimpleEnv de-fitting ladder (2026-11-23): structured seller model, label hygiene, EM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.belief import FixedBelief, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import Episode, SellerResponse  # noqa: E402
from framework.bpg.ladder_20261123 import (LLMQuantilePrior, UniformPrior, drop_rewritten, fit_em,  # noqa: E402
                                           fit_supervised, is_rewritten, strip_labels)
from framework.bpg.planner import DecisionPlanner, NegotiationState  # noqa: E402
from framework.bpg.seller_model import GRID, Context  # noqa: E402
from framework.bpg.structured_seller_20261123 import (SellerAnchors, anchors_from_llm_json,  # noqa: E402
                                                      average_anchor_blobs, build_structured_model)

sys.path.insert(0, str(ROOT / "tools"))
import llm_elicit_20261123 as elicit  # noqa: E402


@pytest.fixture(scope="module")
def l0a():
    return build_structured_model(SellerAnchors())


def test_structured_model_reproduces_anchors(l0a):
    a = SellerAnchors()
    for m, rnd, T, p in a.accept:
        ctx = Context.build(0.6 + m, None, None, rnd, T, 1.25)
        assert abs(float(l0a.action_probs(ctx, np.array([0.6]))["accept"][0]) - p) < 0.02
    for d, p in a.walk_below:
        ctx = Context.build(0.6 - d, None, None, 2, 6, 1.25)
        assert abs(float(l0a.action_probs(ctx, np.array([0.6]))["walk"][0]) - p) < 0.02
    assert l0a.meta["uses_dialogue_data"] is False and l0a.meta["uses_seller_cost_labels"] is False


def test_structured_model_hard_constraints(l0a):
    ctx = Context.build(0.5, None, None, 6, 6, 1.25)
    p = l0a.action_probs(ctx, GRID)
    assert np.all(p["accept"][GRID > 0.5] == 0.0)
    total = sum(p[k] for k in p)
    assert np.allclose(total, 1.0)
    resp = SellerResponse(1, 1, "counter", 70.0, "", 50.0, None, None, 0, 0)
    ep = _ep([resp], r=None)
    dens = l0a.counter_density(resp, 0.70, GRID)
    assert np.all(dens[GRID > 0.70 + 0.01] < 1e-6)


def test_structured_model_runs_in_planner(l0a):
    st = NegotiationState(round_id=1, max_turns=6, budget=100.0, list_price=125.0, title="x", my_offers=[],
                          seller_counter=None)
    plan = DecisionPlanner(l0a, support_floors=[0.31, 0.40, 0.43, 0.50, 0.65, 0.66]).plan(
        FixedBelief(gaussian_prior(0.66, 0.2)), st)
    assert plan.action == "OFFER" and 0 < plan.price <= 100.0


def test_llm_anchor_roundtrip():
    blob = {"accept": {"a": .02, "b": .6, "c": .3, "d": .5, "e": .35}, "reject_above": .05, "walk_above": .03,
            "reject_below": .1, "walk_below_0.02": .02, "walk_below_0.30": .2, "counter_fraction": [.7, .5, .3],
            "counter_noise_sd": .3}
    med = average_anchor_blobs([blob, blob, {**blob, "walk_above": .5}])
    assert med["walk_above"] == pytest.approx(.03)
    m = build_structured_model(anchors_from_llm_json(med))
    assert m.meta["anchors"]["accept"][1][3] == pytest.approx(.6)


def test_prompts_only_use_public_fields():
    row = {"item_id": "x_1", "title": "Widget", "category": "tools", "description": "A widget.",
           "reference_price": 200.0, "buyer_budget": 160.0, "seller_cost": 123.45, "current_price": "$123.45",
           "list_price": 151.17, "average_price": "$140.01", "highest_price": 222.22}
    for variant in ("full", "anon"):
        p = elicit.prior_prompt(row, variant)
        for secret in ("123.45", "151.17", "140.01", "222.22"):
            assert secret not in p
    assert "Widget" not in elicit.prior_prompt(row, "anon")
    assert set(elicit.public_view(row)) == set(elicit.PUBLIC_FIELDS)


def test_llm_prior_skips_tool_using_answers(tmp_path):
    p = tmp_path / "prior.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in [
        {"item_id": "a", "budget": 100.0, "used_tools": False, "parsed": {"q10": 50, "q50": 60, "q90": 70}},
        {"item_id": "b", "budget": 100.0, "used_tools": True, "parsed": {"q10": 50, "q50": 60, "q90": 70}},
        {"item_id": "c", "budget": 100.0, "used_tools": False, "parsed": None}]))
    pr = LLMQuantilePrior(p)
    assert pr.has("a") and not pr.has("b") and not pr.has("c")
    pmf = pr(_ep([], r=None, item="a"))
    assert abs(float((GRID * pmf).sum()) - 0.60) < 0.03


def test_rewrite_detection_and_drop():
    good = SellerResponse(1, 1, "counter", 90.0, "How about 90?", 50.0, None, None, 0, 0)
    bad = SellerResponse(2, 2, "counter", 88.0, "I need to keep the price above my cost.", 55.0, 50.0, 90.0, 1, 1)
    ep = _ep([good, bad], r=0.6)
    assert not is_rewritten(good) and is_rewritten(bad)
    assert [r.index for r in drop_rewritten(ep).responses] == [1]
    assert len(ep.responses) == 2          # original untouched


# ---------------------------------------------------------------------------
# EM on data simulated from a known structured seller
# ---------------------------------------------------------------------------

def _ep(responses, r, item="it", budget=100.0):
    return Episode(key=item, item_id=item, category="c", title="t", budget=budget, list_price=125.0, max_turns=6,
                   variant="sim", source="sim", responses=list(responses),
                   seller_reservation=None if r is None else r * budget)


def _simulate(model, n, seed=0):
    rng = np.random.default_rng(seed)
    eps = []
    for i in range(n):
        r = rng.uniform(0.4, 0.95)
        x, prev, counter, resps, nc = rng.uniform(0.3, 0.6), None, None, [], 0
        for rnd in range(1, 7):
            ctx = Context.build(x, prev, counter, rnd, 6, 1.25)
            p = model.action_probs(ctx, np.array([r]))
            acts = ["accept", "counter", "reject", "walk"]
            probs = np.array([float(p[a][0]) for a in acts]); probs /= probs.sum()
            a = acts[rng.choice(4, p=probs)]
            price = None
            if a == "counter":
                tab = model.counter_tables[min(nc, 2)]
                k = int(np.argmin(np.abs(GRID - r)))
                w = tab.table[k] * np.diff(tab.EDGES); w /= w.sum()
                b = rng.choice(len(w), p=w)
                price = max(r, float(rng.uniform(tab.EDGES[b], min(tab.EDGES[b + 1], 3.0)))) * 100.0
            resps.append(SellerResponse(len(resps) + 1, rnd, a, price if a != "accept" else x * 100, "",
                                        x * 100, None if prev is None else prev * 100,
                                        None if counter is None else counter * 100, 2 * len(resps), nc))
            if a in ("accept", "walk"):
                break
            if a == "counter":
                counter, nc = price / 100.0, nc + 1
            prev, x = x, min(x + rng.uniform(0.02, 0.08), 1.0)
        eps.append(_ep(resps, r, item=f"i{i}"))
    return eps


def test_em_refuses_labelled_data(l0a):
    eps = _simulate(l0a, 5)
    with pytest.raises(ValueError):
        fit_em(eps, UniformPrior(), l0a, iters=1, log=None)


def _truth():
    return build_structured_model(SellerAnchors(accept=[(0.02, 1, 6, 0.02), (0.02, 6, 6, 0.8), (0.2, 1, 6, 0.2),
                                                        (0.2, 3, 6, 0.7), (0.05, 4, 6, 0.5)]))


CTXS = [Context.build(0.62, 0.58, 0.9, 6, 6, 1.25), Context.build(0.70, 0.65, 0.9, 3, 6, 1.25),
        Context.build(0.65, 0.60, 0.9, 4, 6, 1.25)]


def _acc(m):
    return np.array([float(m.action_probs(c, np.array([0.6]))["accept"][0]) for c in CTXS])


def test_em_is_label_invariant_and_recovers_acceptance(l0a):
    truth = _truth()
    eps = _simulate(truth, 400, seed=1)
    right = lambda ep: np.where((GRID >= 0.4) & (GRID <= 0.95), 1.0, 1e-6)   # the simulator's cost range
    m1, h1 = fit_em(strip_labels(eps), right, l0a, iters=5, interactions=False, log=None)
    shuffled = [_ep(e.responses, r=0.123, item=e.item_id) for e in eps]       # different (wrong) labels
    m2, _ = fit_em(strip_labels(shuffled), right, l0a, iters=5, interactions=False, log=None)
    assert np.allclose(m1.above.steps[-1][1].coef_, m2.above.steps[-1][1].coef_)
    assert np.all(np.abs(_acc(m1) - _acc(truth)) < 0.15)
    assert h1[-1]["marginal_loglik_per_episode"] >= h1[0]["marginal_loglik_per_episode"] - 1e-6


def test_em_learned_population_prior_narrows_to_cost_range(l0a):
    eps = _simulate(_truth(), 400, seed=1)
    m, h = fit_em(strip_labels(eps), UniformPrior(), l0a, iters=5, interactions=False, log=None, learn_prior=True)
    pop = m.meta["population_r"]
    assert 0.35 <= pop["q10"] <= 0.55 and 0.85 <= pop["q90"] <= 1.05
    assert m.meta["learned_prior_weight"] is not None
