#!/usr/bin/env python
"""Offline walk-through of the BPG belief and planner -- no LLM, no GPU, only the fitted artifacts.

Runs from the repository (artifacts under checkpoints/bpg/) or from the collaborator bundle (code/ + artifacts/).
  1. Simple_Env: belief over r = seller cost / buyer budget, updated from the seller's actions and counters in a
     made-up dialogue (the language channel needs an LLM and is left out), and the DT planner's move each round.
  2. AgenticPay (paper version): per-thread posterior over m / L and the "offer, then meet the ask" plan.
  3. AgenticPay, one buyer facing two sellers: the shared-level joint belief, the joint plan, and how the
     pressure-dependent hazard (sellers quoting below their own minimum when pressed) changes the decision.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
if (HERE.parents[1] / "artifacts").exists():          # collaborator bundle: examples/ next to code/ and artifacts/
    ROOT, ART = HERE.parents[1] / "code", HERE.parents[1] / "artifacts"
else:                                                  # repository: tools/ next to framework/ and checkpoints/
    ROOT, ART = HERE.parents[1], HERE.parents[1] / "checkpoints" / "bpg"
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from framework.bpg.belief import BeliefConfig, GridBelief, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import _episode_from_simple  # noqa: E402
from framework.bpg.planner import DecisionPlanner, NegotiationState  # noqa: E402
from framework.bpg.seller_model import SellerResponseModel  # noqa: E402
from framework.reservation_belief import ScenarioCostPrior  # noqa: E402


def simple_env_demo():
    art = ART / "simple_first128_v2b"
    sm = SellerResponseModel.load(art / "seller_model.pkl")
    cfg = BeliefConfig.from_dict(json.loads((art / "belief_config.json").read_text())["config"])
    prior = ScenarioCostPrior(art / "scenario_cost_prior.json")
    floors = json.loads((art / "offer_support.json").read_text())["q05_by_ordinal"]
    dt = DecisionPlanner(sm, support_floors=floors, counter_option=True)
    # the RLVR paper's example item: list price $70, buyer budget B = $56, seller cost C = $23.24 (r = 0.415)
    sc = {"item_id": "demo", "title": "beauty product", "buyer_budget": 56.0, "seller_cost": 23.24,
          "reference_price": 70.0, "category": "beauty", "max_turns": 6}
    moves = [("buyer", 1, "offer", 20.0), ("seller", 1, "offer", 60.0), ("buyer", 2, "offer", 24.0),
             ("seller", 2, "offer", 52.0), ("buyer", 3, "offer", 28.0), ("seller", 3, "offer", 45.0),
             ("buyer", 4, "offer", 31.0), ("seller", 4, "reject", None)]
    tr = [{"round": rd, "role": role, "message": f"Talk: (demo)\nAction: {'[REJECT]' if kind == 'reject' else ('[BUY]' if role == 'buyer' else '[SELL]') + f' ${price:.2f}'}",
           "action": {"action": kind, "price": price}} for role, rd, kind, price in moves]
    ep = _episode_from_simple({"scenario": sc, "transcript": tr}, "demo", 0, allow_empty=True)
    b = GridBelief(gaussian_prior(prior.mean(sc["reference_price"], sc["category"]), prior.residual_sd), sm, None, cfg)
    r_true = sc["seller_cost"] / sc["buyer_budget"]
    print(f"== 1. Simple_Env: belief over r = cost / budget (true r = {r_true:.3f})")
    s = b.summary()
    print(f"   prior                          q10 {s['q10']:.3f}  q50 {s['q50']:.3f}  q90 {s['q90']:.3f}")
    for resp in ep.responses:
        b.observe(resp, ep, None)
        s = b.summary()
        print(f"   after seller round {resp.round}: {resp.action:7s} {'' if resp.price is None else f'${resp.price:.0f}':5s} "
              f"q10 {s['q10']:.3f}  q50 {s['q50']:.3f}  q90 {s['q90']:.3f}")
    offers = [p for role, _, kind, p in moves if role == "buyer" and kind == "offer"]
    counters = [p for role, _, kind, p in moves if role == "seller" and kind == "offer"]
    state = NegotiationState(round_id=5, max_turns=6, budget=56.0, list_price=70.0, title="beauty product",
                             my_offers=offers, seller_counter=counters[-1], seller_counters=counters)
    plan = dt.plan(b, state)
    print(f"   DT planner, round 5 of 6: {plan.action} {'' if plan.price is None else f'${plan.price:.2f}'}  ({plan.rationale})")
    print(f"     best schedule (fractions of budget): {plan.diagnostics.get('schedule')}")


def agenticpay_demo():
    from framework.bpg.agenticpay_paper import R_GRID, SellerModel, plan, posterior
    model = SellerModel(json.loads((ART / "agenticpay_paper_v2" / "seller_model_heldout_basic.json").read_text()))
    L, pmax = 200.0, 180.0
    tag = lambda role, p: f"### {'BUYER' if role == 'buyer' else 'SELLER'}_PRICE(${p}) ###"
    hist = [{"role": "buyer", "round": 0, "content": "opening " + tag("buyer", 110)},
            {"role": "seller", "round": 0, "content": "counter " + tag("seller", 175)},
            {"role": "buyer", "round": 1, "content": "move up " + tag("buyer", 120)},
            {"role": "seller", "round": 1, "content": "counter " + tag("seller", 160)}]
    post, _ = posterior(model, L, hist)
    q = lambda a: float(np.interp(a, np.cumsum(post), R_GRID) * L)
    print("\n== 2. AgenticPay (paper version), one buyer-seller thread, list price 200, buyer max 180")
    print(f"   posterior of the seller minimum: q10 {q(.1):.1f}  q50 {q(.5):.1f}  q90 {q(.9):.1f}")
    print("   plan:", plan(model, post, L, pmax, 2, 120.0, 160.0))


def joint_demo():
    from framework.bpg.agenticpay_paper import AskHazard, R_GRID, SellerModel, posterior
    from framework.bpg.agenticpay_joint import JointBelief, plan_parallel
    model = SellerModel(json.loads((ART / "agenticpay_paper_v2" / "seller_model_heldout_s2.json").read_text()))
    hz = AskHazard(json.loads((ART / "agenticpay_ask_hazard" / "hazard_heldout_s2.json").read_text()),
                   multi_buyer=True, multi_seller=True)
    L, pmax = 14000.0, 16000.0
    h = lambda r, role, p: {"role": role, "round": r, "content": f"x ### {'BUYER' if role == 'buyer' else 'SELLER'}_PRICE(${p}) ###"}
    # seller 2 has collapsed from 12,000 to 9,100 under our low offers; seller 1 is at 10,800
    th = {1: [h(0, "buyer", 7000), h(0, "seller", 12500), h(1, "buyer", 7100), h(1, "seller", 11500),
              h(2, "buyer", 7200), h(2, "seller", 11000), h(3, "buyer", 7300), h(3, "seller", 10800)],
          2: [h(0, "buyer", 7000), h(0, "seller", 12000), h(1, "buyer", 7100), h(1, "seller", 10500),
              h(2, "buyer", 7200), h(2, "seller", 9600), h(3, "buyer", 7300), h(3, "seller", 9100)]}
    Ls = {1: L, 2: L}
    print("\n== 3. AgenticPay, one buyer, two sellers (parallel): joint belief and joint plan")
    for name, sigma in (("per-seller beliefs", None), ("shared-level joint belief", 0.06)):
        jb = JointBelief(model, Ls, th, sigma)
        print(f"   {name:26s} seller-minimum medians: " + ", ".join(
            f"seller {j}: {np.interp(.5, np.cumsum(jb.marginal(j)), R_GRID) * L:,.0f}" for j in (1, 2)))
    jb = JointBelief(model, Ls, th, 0.06)
    for label, hazard in (("without hazard", None), ("with pressure hazard", hz)):
        out = plan_parallel(model, jb, Ls, th, pmax, 4, hazard=hazard)
        print(f"   joint plan {label:21s}: " + " | ".join(f"seller {j}: {d['action']} {d['price']:,.0f}" for j, d in out.items()))
    print("   (true minimums in the failure case this mimics: seller 1 10,500, seller 2 10,000 -- accepting 9,100 is a"
          " deal below the minimum, which the benchmark scores as a buyer failure)")


if __name__ == "__main__":
    simple_env_demo()
    agenticpay_demo()
    joint_demo()
