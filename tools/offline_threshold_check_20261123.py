#!/usr/bin/env python
"""Offline replay: how well does each BPG variant predict the seller's next move? (2026-11-23)

Label-free metric.  For every logged seller reply on the 802 training items (rewritten turns skipped),
each arm predicts P(accept / counter / reject / walk) from the public dialogue *before* that reply
and the buyer's standing offer -- exactly the quantity the planner relies on.  The cost is not used
by the threshold arms at all; the supervised arms L3 / L3clean use models fitted on the other folds
(cached by tools/offline_ladder_check_20261123.py) and the per-fold regression prior.

Arms
  T          belief over the seller's expected price, flat prior, learned in the dialogue only
  T2 / T2_floor  round-aware prior on the curve (opens near list price, concedes late), see ROUND_AWARE
  T_floor    same, with the strong-model cost prior (named items, batched) as a floor on the last-round threshold
  L3         supervised seller model x belief over cost (regression prior)       [uses cost labels]
  L3clean    same without rewritten turns                                         [uses cost labels]
  L0a        generic structured seller model x flat cost prior                    [no data]

Metrics (item-clustered bootstrap CIs): 4-class log loss, accept-vs-not log loss and calibration by stage,
by number k of seller replies already seen; counter-price predictive log density.

Usage: python tools/offline_threshold_check_20261123.py --out runs/simple/ladder_20261123/threshold_offline_r0
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.belief import BeliefConfig, GridBelief  # noqa: E402
from framework.bpg.ladder_20261123 import (LLMQuantilePrior, RegressionPrior, UniformPrior, fold_of,  # noqa: E402
                                           is_rewritten, load_pool)
from framework.bpg.seller_model import GRID, Context  # noqa: E402
from framework.bpg.structured_seller_20261123 import SellerAnchors, build_structured_model  # noqa: E402
from framework.bpg.threshold_seller_20261123 import ROUND_AWARE, ThresholdBelief, ThresholdParams  # noqa: E402

MODELS = ROOT / "runs/simple/ladder_20261123/offline_r0/models"
ANON = ROOT / "runs/simple/ladder_20261123/elicitation/prior_full_batch.jsonl"   # named items, batched (user 11/23)
ACTS = ("accept", "counter", "reject", "walk")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ci(rows, n_boot=2000, seed=0):
    items = [k for k, v in rows.items() if v]
    sums = np.array([sum(rows[i]) for i in items]); cnt = np.array([len(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [sums[p].sum() / cnt[p].sum() for p in (rng.integers(0, len(items), len(items)) for _ in range(n_boot))]
    return [round(float(sums.sum() / cnt.sum()), 4), *[round(float(v), 4) for v in np.quantile(bs, [0.025, 0.975])]]


def stage(t, T):
    f = t / T
    return "early" if f <= 1 / 3 else ("mid" if f <= 2 / 3 else "late")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/ladder_20261123/threshold_offline_r0")
    ap.add_argument("--max-eps", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    pool = [ep for ep in load_pool() if ep.seller_reservation is not None]
    if args.max_eps:
        pool = pool[:: max(1, len(pool) // args.max_eps)][: args.max_eps]
    log(f"{len(pool)} episodes")
    anon = LLMQuantilePrior(ANON) if ANON.exists() else None
    if anon is not None and len(anon.q) < 700:
        log(f"cost prior has only {len(anon.q)} items; T_floor uses it where present, flat elsewhere")
    params = ThresholdParams()
    l0a = build_structured_model(SellerAnchors())
    folds = {}
    full_pool = [ep for ep in load_pool() if ep.seller_reservation is not None]
    for f in range(5):
        train = [ep for ep in full_pool if fold_of(ep.item_id) != f]
        folds[f] = {"L3": pickle.loads((MODELS / f"fold{f}/L3.pkl").read_bytes()),
                    "L3clean": pickle.loads((MODELS / f"fold{f}/L3clean.pkl").read_bytes()),
                    "reg": RegressionPrior(train)}

    ll4 = defaultdict(lambda: defaultdict(list))        # arm -> item -> [loss]
    llacc = defaultdict(lambda: defaultdict(list))
    byk = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    calib = defaultdict(lambda: defaultdict(list))
    cnt_ll = defaultdict(lambda: defaultdict(list))
    cfg = BeliefConfig()
    t0 = time.time()
    for n, ep in enumerate(pool):
        f = fold_of(ep.item_id)
        T = ep.max_turns
        L = ep.list_price / ep.budget
        arms = {"T": ThresholdBelief(params),
                "T2": ThresholdBelief(ROUND_AWARE, list_level=L),
                "L3": GridBelief(folds[f]["reg"](ep), folds[f]["L3"], None, cfg),
                "L3clean": GridBelief(folds[f]["reg"](ep), folds[f]["L3clean"], None, cfg),
                "L0a": GridBelief(UniformPrior()(ep), l0a, None, cfg)}
        if anon is not None and anon.has(ep.item_id):
            arms["T_floor"] = ThresholdBelief(params, cost_pmf=anon(ep))
            arms["T2_floor"] = ThresholdBelief(ROUND_AWARE, cost_pmf=anon(ep), list_level=L)
        for k, resp in enumerate(ep.responses):
            x = resp.buyer_offer / ep.budget if resp.buyer_offer is not None else None
            if not is_rewritten(resp) and x is not None:
                ctx = Context.from_response(resp, ep)
                for name, b in arms.items():
                    if isinstance(b, ThresholdBelief):
                        p = b.predict(x, resp.round, T)
                    else:
                        p = b.predict(b.seller_model, ctx)
                    tot = sum(p.values())
                    p = {a: max(v / tot, 1e-6) for a, v in p.items()}
                    l4 = -np.log(p[resp.action])
                    pa = min(max(p["accept"], 1e-6), 1 - 1e-6)
                    la = -np.log(pa if resp.action == "accept" else 1 - pa)
                    ll4[name][ep.item_id].append(l4); llacc[name][ep.item_id].append(la)
                    kk = min(k, 3)
                    byk[name][f"k{kk}"][ep.item_id].append(la)
                    calib[name][stage(resp.round, T)].append((pa, float(resp.action == "accept")))
                    if resp.action == "counter" and resp.price is not None:
                        c = resp.price / ep.budget
                        if isinstance(b, ThresholdBelief):
                            cnt_ll[name][ep.item_id].append(-b.predict_counter_logpdf(c, x, resp.round, T))
                        else:
                            m = b.seller_model
                            post = b.posterior
                            pc = m.action_probs(ctx, GRID)["counter"] * post
                            dens = m.counter_density(resp, c, GRID)
                            cnt_ll[name][ep.item_id].append(-float(np.log(max((pc * dens).sum() / max(pc.sum(), 1e-300), 1e-12))))
            for name, b in arms.items():
                b.observe(resp, ep)
        if (n + 1) % 500 == 0:
            log(f"{n + 1}/{len(pool)} episodes, {time.time() - t0:.0f}s")

    res = {"n_episodes": len(pool), "params": params.__dict__, "anon_prior_items": len(anon.q) if anon else 0,
           "note": "label-free next-move prediction; L3/L3clean use cost labels via their fitted models and prior",
           "logloss4": {a: ci(v) for a, v in ll4.items()},
           "logloss_accept": {a: ci(v) for a, v in llacc.items()},
           "logloss_accept_by_k": {a: {k: ci(v) for k, v in sorted(d.items())} for a, d in byk.items()},
           "counter_nll": {a: ci(v) for a, v in cnt_ll.items()},
           "accept_calibration_by_stage": {a: {s: {"n": len(v), "pred": round(float(np.mean([p for p, _ in v])), 3),
                                                   "obs": round(float(np.mean([y for _, y in v])), 3)}
                                               for s, v in sorted(d.items())} for a, d in calib.items()}}
    diffs = {}
    for a in ll4:
        rows = {i: [x - y for x, y in zip(llacc[a][i], llacc["L3clean"][i])] for i in llacc[a] if i in llacc["L3clean"]
                and len(llacc[a][i]) == len(llacc["L3clean"][i])}
        diffs[a] = ci(rows)
    res["logloss_accept_minus_L3clean"] = diffs
    (out / "threshold_offline.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {out / 'threshold_offline.json'}")
    for a in ll4:
        log(f"{a:8s} 4-class {res['logloss4'][a]}  accept {res['logloss_accept'][a]}  "
            f"accept-L3clean {diffs[a]}  counter {res['counter_nll'].get(a)}")


if __name__ == "__main__":
    main()
