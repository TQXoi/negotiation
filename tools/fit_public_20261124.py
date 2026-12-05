#!/usr/bin/env python
"""Fit the full-fit baseline F from public dialogue only, and run its offline checks (2026-11-24).

Design: docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md §5.  CPU only.

Steps
  1. load the public pool (training items; cost removed; seller Thought never loaded; rewritten turns and the
     two leaky runs left out)
  2. F1  rho by maximum likelihood; s chosen from a few values by marginal likelihood on a subsample;
         population prior over theta by empirical Bayes on all episodes
  3. F2  walk-away model refitted on the pool
  4. F4  control parameters by the cross-entropy method on the simulated seller (F1 + F2); the zero-fit
         controller Z and OG are evaluated in the same simulator for reference; final numbers on fresh draws
  5. check 1: next-move log loss on held-out item folds, Z's belief vs F's belief (no labels needed)

Output: checkpoints/bpg/concession_F_20261124/ (fit) and <out>/fit_report.json.
Usage: python tools/fit_public_20261124.py --out runs/simple/concession_20261124/fit_r0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.concession_controller_20261124 import ControllerParams  # noqa: E402
from framework.bpg.ladder_20261123 import LLMQuantilePrior, fold_of  # noqa: E402
from framework.bpg.public_fit_20261124 import (PUBLIC_ROOTS, BuyerModel, PublicFit, cem_search, eb_prior,  # noqa: E402
                                               evaluate, load_public_pool, loglik_matrix, make_draws, rho_mle)
from framework.bpg.threshold_seller_20261123 import ThetaGrid, ThresholdParams  # noqa: E402
from framework.bpg.walk_hazard_20261124 import CONST_4PCT, PatienceParams, WalkAwareBelief, WalkHazard  # noqa: E402

PRIOR = ROOT / "runs/simple/ladder_20261123/elicitation/prior_full_batch.jsonl"
CKPT = ROOT / "checkpoints/bpg/concession_F_20261124"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ci(rows, n_boot=2000, seed=0):
    items = [k for k, v in rows.items() if v]
    sums = np.array([sum(rows[i]) for i in items]); cnt = np.array([len(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [sums[p].sum() / cnt[p].sum() for p in (rng.integers(0, len(items), len(items)) for _ in range(n_boot))]
    return [round(float(sums.sum() / cnt.sum()), 4), *[round(float(v), 4) for v in np.quantile(bs, [0.025, 0.975])]]


def check_next_move(eps, L, params_f, folds_logpi, folds_hazard, max_eps=0):
    """Held-out next-move log loss: Z (flat prior, s 0.03, rho 0.75, walk 4%) vs F (fold-fitted)."""
    lw, la, l4 = (defaultdict(lambda: defaultdict(list)) for _ in range(3))
    sel = eps if not max_eps else eps[:: max(1, len(eps) // max_eps)]
    for ep in sel:
        f = fold_of(ep.item_id)
        L_ = ep.list_price / ep.budget
        zb = WalkAwareBelief(CONST_4PCT, ThresholdParams(), list_level=L_, patience=PatienceParams(enabled=False))
        fb = WalkAwareBelief(folds_hazard[f], params_f, list_level=L_, patience=PatienceParams())
        fb.log_post = fb.log_post + folds_logpi[f]
        for r in ep.responses:
            if r.buyer_offer is not None:
                x = r.buyer_offer / ep.budget
                for name, b in (("Z", zb), ("F", fb)):
                    p = b.predict(x, r.round, ep.max_turns)
                    tot = sum(p.values()); p = {k: max(v / tot, 1e-6) for k, v in p.items()}
                    pw = min(max(p["walk"], 1e-6), 1 - 1e-6); pa = min(max(p["accept"], 1e-6), 1 - 1e-6)
                    lw[name][ep.item_id].append(-np.log(pw if r.action == "walk" else 1 - pw))
                    la[name][ep.item_id].append(-np.log(pa if r.action == "accept" else 1 - pa))
                    l4[name][ep.item_id].append(-np.log(p[r.action]))
            zb.observe(r, ep); fb.observe(r, ep)

    def diff(m):
        return ci({i: [a - b for a, b in zip(m["F"][i], m["Z"][i])] for i in m["F"]})

    return {"n_episodes": len(sel),
            "walk": {k: ci(v) for k, v in lw.items()}, "accept": {k: ci(v) for k, v in la.items()},
            "4class": {k: ci(v) for k, v in l4.items()},
            "F_minus_Z": {"walk": diff(lw), "accept": diff(la), "4class": diff(l4)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/concession_20261124/fit_r0")
    ap.add_argument("--s-grid", default="0.02,0.03,0.05,0.08")
    ap.add_argument("--subsample", type=int, default=3000)
    ap.add_argument("--eb-iters", type=int, default=40)
    ap.add_argument("--search-draws", type=int, default=1500)
    ap.add_argument("--eval-draws", type=int, default=6000)
    ap.add_argument("--cem-iters", type=int, default=15)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--check-eps", type=int, default=0, help="0 = all episodes for check 1")
    ap.add_argument("--quick", action="store_true", help="tiny run for debugging")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}

    eps = load_public_pool()
    if a.quick:
        eps = eps[::40]
    src = Counter(next((r for r in PUBLIC_ROOTS if f"/{r}/" in ep.source), "?") for ep in eps)
    rep["data"] = {"episodes": len(eps), "items": len({e.item_id for e in eps}),
                   "seller_replies": sum(len(e.responses) for e in eps), "by_root": dict(src),
                   "uses_cost_labels": False, "uses_seller_thought": False}
    log(f"pool: {rep['data']}")

    # F1: rho, s, prior
    rho = rho_mle(eps)
    rng = np.random.default_rng(0)
    sub = [eps[i] for i in rng.choice(len(eps), size=min(a.subsample, len(eps)), replace=False)]
    s_scores = {}
    for s in [float(v) for v in a.s_grid.split(",")]:
        Ls = loglik_matrix(sub, ThresholdParams(s=s, rho=rho))
        _, tr = eb_prior(Ls, iters=max(5, a.eb_iters // 2))
        s_scores[s] = tr[-1]
        log(f"s={s}: marginal log-lik/episode {tr[-1]:.4f}")
    s_best = max(s_scores, key=s_scores.get)
    params = ThresholdParams(s=s_best, rho=rho)
    log(f"rho={rho:.3f}, s={s_best}")
    L = loglik_matrix(eps, params)
    logpi, trace = eb_prior(L, iters=a.eb_iters, log=log)
    g = ThetaGrid.get(params)
    pi = np.exp(logpi - logpi.max()); pi /= pi.sum()
    rep["F1"] = {"rho": round(rho, 4), "s_scores": s_scores, "s": s_best, "eb_trace": [round(v, 4) for v in trace],
                 "prior_means": {k: round(float((getattr(g, k) * pi).sum()), 4) for k in ("a1", "aT", "gamma", "kappa")},
                 "prior_gamma_weights": {str(v): round(float(pi[g.gamma == v].sum()), 4) for v in params.gammas}}
    log(f"F1 prior means {rep['F1']['prior_means']}, gamma weights {rep['F1']['prior_gamma_weights']}")

    # F2
    hazard = WalkHazard.fit(eps)
    rep["F2"] = {"note": hazard.note, "coef": dict(zip(
        ("r1", "r2", "r3", "r4", "r5", "r6", "gap", "has_counter", "no_move", "gap_late"), [round(c, 3) for c in hazard.coef]))}
    log(f"F2 {hazard.note}")

    # F4
    cq = LLMQuantilePrior(PRIOR)
    train_items = sorted({e.item_id for e in eps})
    cost_q = [(cq.q[i][0], cq.q[i][1]) for i in train_items if i in cq.q]
    draws = make_draws(logpi, cost_q, a.search_draws if not a.quick else 100, seed=1)
    fresh = make_draws(logpi, cost_q, a.eval_draws if not a.quick else 200, seed=2)
    bm_f = BuyerModel(params, logpi, hazard)
    gz = ThetaGrid.get(ThresholdParams())
    bm_z = BuyerModel(ThresholdParams(), np.full(gz.n, -np.log(gz.n)), None)
    assert gz.n == g.n, "Z and F must share the theta grid for the simulator"
    z_params = ControllerParams(use_language=False)
    base = replace(z_params, w_h=1.0)
    best, hist = cem_search(base, params, hazard, bm_f, draws, iters=a.cem_iters if not a.quick else 2,
                            pop=32 if not a.quick else 8, procs=a.procs, log=log)
    f_params = replace(best, use_language=True)
    sim = {"OG": evaluate(z_params, params, hazard, bm_z, fresh, buyer="og", procs=a.procs),
           "Z": evaluate(z_params, params, hazard, bm_z, fresh, procs=a.procs),
           "F_before_search": evaluate(base, params, hazard, bm_f, fresh, procs=a.procs),
           "F": evaluate(replace(best, use_language=False), params, hazard, bm_f, fresh, procs=a.procs)}
    rep["F4"] = {"search_draws": len(draws), "eval_draws": len(fresh), "history": hist,
                 "best": {k: round(float(getattr(best, k)), 4) for k in ("k_open", "beta", "delta", "w_a", "w_h",
                                                                         "stop_q", "last_q")},
                 "simulated_mean_saving": {k: round(v, 4) for k, v in sim.items()}}
    log(f"F4 best {rep['F4']['best']}; simulated saving {rep['F4']['simulated_mean_saving']}")

    fit = PublicFit(params, logpi, hazard, f_params, {"data": rep["data"], "F1": rep["F1"], "F4_best": rep["F4"]["best"],
                                                     "simulated_mean_saving": rep["F4"]["simulated_mean_saving"]})
    if not a.quick:
        fit.save(CKPT)
        log(f"saved {CKPT}")

    # check 1: held-out next-move log loss
    folds_logpi, folds_hazard = {}, {}
    fo = np.array([fold_of(e.item_id) for e in eps])
    for f in range(5):
        keep = fo != f
        folds_logpi[f], _ = eb_prior(L[keep], iters=max(5, a.eb_iters // 2))
        folds_hazard[f] = WalkHazard.fit([e for e, k in zip(eps, keep) if k])
    rep["check_next_move"] = check_next_move(eps, L, params, folds_logpi, folds_hazard, a.check_eps or (300 if a.quick else 0))
    log(f"check 1: {json.dumps(rep['check_next_move']['F_minus_Z'])}")
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "fit_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    log(f"wrote {out / 'fit_report.json'}")


if __name__ == "__main__":
    main()
