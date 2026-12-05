#!/usr/bin/env python
"""Concession controller v2 (M1-M4, 2026-11-25): re-run F's control-parameter search, simulator comparison.

Design: docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md §10.5, §11.  CPU only.

Reuses F1 (theta prior, s, rho) and F2 (walk model) from checkpoints/bpg/concession_F_20261124/ unchanged --
both come from public dialogue + final outcomes only.  Only the controller is searched again (F4), now with the
v2 rules: language as change (not used in the simulator), excess walk signal, walk cap, minimum step 0.01 B.

Z v2 is hand-set (``Z2_PARAMS``) and is only evaluated here, never tuned.

Output: checkpoints/bpg/concession_F2_20261125/ and <out>/fit_v2_report.json.
Usage: python tools/fit_public_v2_20261125.py --out runs/simple/concession_20261125/fit_v2_r0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.concession_controller_20261124 import ControllerParams  # noqa: E402
from framework.bpg.ladder_20261123 import LLMQuantilePrior  # noqa: E402
from framework.bpg.public_fit_20261124 import (HANDSET_RISING, SEARCH_SPACE_V2, BuyerModel, PublicFit,  # noqa: E402
                                               cem_search, evaluate, load_public_pool, make_draws)
from framework.bpg.threshold_seller_20261123 import ThetaGrid, ThresholdParams  # noqa: E402

PRIOR = ROOT / "runs/simple/ladder_20261123/elicitation/prior_full_batch.jsonl"
F1_CKPT = ROOT / "checkpoints/bpg/concession_F_20261124"
CKPT = ROOT / "checkpoints/bpg/concession_F2_20261125"

# hand-set, not tuned (M1 change, M2 excess walk signal + cap, M3 opening 0.4, M4 min step)
V2_RULES = dict(language_mode="change", hazard_mode="excess", min_step=0.01)
Z2_PARAMS = ControllerParams(k_open=0.4, w_h=10.0, h_ref=0.03, walk_cap_tol=0.03, **V2_RULES)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/concession_20261125/fit_v2_r0")
    ap.add_argument("--search-draws", type=int, default=1500)
    ap.add_argument("--eval-draws", type=int, default=6000)
    ap.add_argument("--cem-iters", type=int, default=15)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "reuses": str(F1_CKPT.relative_to(ROOT)),
           "uses_cost_labels": False, "uses_seller_thought": False}

    f1 = PublicFit.load(F1_CKPT)
    params, logpi, hazard = f1.params, f1.logpi, f1.hazard
    eps = load_public_pool()                       # only for the list of training items (cost estimates per item)
    cq = LLMQuantilePrior(PRIOR)
    train_items = sorted({e.item_id for e in eps})
    cost_q = [(cq.q[i][0], cq.q[i][1]) for i in train_items if i in cq.q]
    n_s, n_e = (100, 200) if a.quick else (a.search_draws, a.eval_draws)
    draws = make_draws(logpi, cost_q, n_s, seed=1)
    fresh = make_draws(logpi, cost_q, n_e, seed=2)

    bm_f = BuyerModel(params, logpi, hazard)
    gz = ThetaGrid.get(ThresholdParams())
    flat = np.full(gz.n, -np.log(gz.n))
    bm_z = BuyerModel(ThresholdParams(), flat, None)
    bm_z2 = BuyerModel(ThresholdParams(), flat, HANDSET_RISING)

    base = replace(f1.controller, use_language=False, walk_cap_tol=0.03, **V2_RULES)
    best, hist = cem_search(base, params, hazard, bm_f, draws, iters=2 if a.quick else a.cem_iters,
                            pop=8 if a.quick else 32, procs=a.procs, log=log, space=SEARCH_SPACE_V2)
    f2 = replace(best, use_language=True)
    nolang = lambda cp: replace(cp, use_language=False)  # noqa: E731
    sim = {"OG": evaluate(nolang(ControllerParams()), params, hazard, bm_z, fresh, buyer="og", procs=a.procs),
           "Z": evaluate(nolang(ControllerParams()), params, hazard, bm_z, fresh, procs=a.procs),
           "Z2": evaluate(nolang(Z2_PARAMS), params, hazard, bm_z2, fresh, procs=a.procs),
           "F": evaluate(nolang(f1.controller), params, hazard, bm_f, fresh, procs=a.procs),
           "F2_before_search": evaluate(base, params, hazard, bm_f, fresh, procs=a.procs),
           "F2": evaluate(nolang(best), params, hazard, bm_f, fresh, procs=a.procs)}
    keys = list(SEARCH_SPACE_V2)
    rep["F4_v2"] = {"search_draws": len(draws), "eval_draws": len(fresh), "history": hist,
                    "best": {k: round(float(getattr(best, k)), 4) for k in keys},
                    "simulated_mean_saving": {k: round(v, 4) for k, v in sim.items()}}
    rep["Z2_params"] = Z2_PARAMS.to_dict()
    log(f"F2 best {rep['F4_v2']['best']}; simulated saving {rep['F4_v2']['simulated_mean_saving']}")
    if not a.quick:
        PublicFit(params, logpi, hazard, f2, {**f1.meta, "F4_v2_best": rep["F4_v2"]["best"],
                                             "simulated_mean_saving_v2": rep["F4_v2"]["simulated_mean_saving"]}).save(CKPT)
        log(f"saved {CKPT}")
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "fit_v2_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    log(f"wrote {out / 'fit_v2_report.json'}")


if __name__ == "__main__":
    main()
