#!/usr/bin/env python
"""F3 control search + simulator comparison for the v3 arms (2026-11-25).  CPU only.  Design doc §12.

Seller in the simulator: F's public-data prior / s / rho (checkpoints/bpg/concession_F_20261124) and the v3 walk
model fitted on training-item public dialogue (checkpoints/bpg/walk_v3_20261125).  Z3 is evaluated, not tuned.

Usage: python tools/fit_public_v3_20261125.py --out runs/simple/concession_20261125/fit_v3_r0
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
sys.path.insert(0, str(ROOT / "tools"))

from fit_public_v2_20261125 import Z2_PARAMS  # noqa: E402
from framework.bpg.concession_controller_20261124 import ControllerParams  # noqa: E402
from framework.bpg.concession_v3_20261125 import EARLY, Z3_PARAMS, save_f3  # noqa: E402
from framework.bpg.ladder_20261123 import LLMQuantilePrior, split_items, TRAIN_SPLIT  # noqa: E402
from framework.bpg.public_fit_20261124 import (HANDSET_RISING, SEARCH_SPACE_V3, BuyerModel, PublicFit,  # noqa: E402
                                               cem_search, evaluate, make_draws)
from framework.bpg.threshold_seller_20261123 import ThetaGrid, ThresholdParams  # noqa: E402
from framework.bpg.walk_hazard_v3_20261125 import HANDSET_V3, WalkHazardV3  # noqa: E402

PRIOR = ROOT / "runs/simple/ladder_20261123/elicitation/prior_full_batch.jsonl"
F1 = ROOT / "checkpoints/bpg/concession_F_20261124"
F2 = ROOT / "checkpoints/bpg/concession_F2_20261125"
V3 = ROOT / "checkpoints/bpg/walk_v3_20261125/walk_hazard_v3.json"
CKPT = ROOT / "checkpoints/bpg/concession_F3_20261125"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/concession_20261125/fit_v3_r0")
    ap.add_argument("--search-draws", type=int, default=1500)
    ap.add_argument("--eval-draws", type=int, default=6000)
    ap.add_argument("--cem-iters", type=int, default=15)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    f1, f2 = PublicFit.load(F1), PublicFit.load(F2)
    params, logpi = f1.params, f1.logpi
    seller_haz = WalkHazardV3.load(V3)
    cq = LLMQuantilePrior(PRIOR).q
    cost_q = [(cq[i][0], cq[i][1]) for i in sorted(split_items(TRAIN_SPLIT)) if i in cq]
    n_s, n_e = (100, 200) if a.quick else (a.search_draws, a.eval_draws)
    draws, fresh = make_draws(logpi, cost_q, n_s, seed=1), make_draws(logpi, cost_q, n_e, seed=2)
    gz = ThetaGrid.get(ThresholdParams()); flat = np.full(gz.n, -np.log(gz.n))
    bm = {"Z": BuyerModel(ThresholdParams(), flat, None), "Z2": BuyerModel(ThresholdParams(), flat, HANDSET_RISING),
          "Z3": BuyerModel(ThresholdParams(), flat, HANDSET_V3), "F": BuyerModel(params, logpi, f1.hazard),
          "F3": BuyerModel(params, logpi, seller_haz)}
    base = replace(f2.controller, use_language=False, **EARLY)
    best, hist = cem_search(base, params, seller_haz, bm["F3"], draws, iters=2 if a.quick else a.cem_iters,
                            pop=8 if a.quick else 32, procs=a.procs, log=log, space=SEARCH_SPACE_V3)
    best = replace(best, accept_horizon=int(round(best.accept_horizon)))
    nl = lambda cp: replace(cp, use_language=False)  # noqa: E731
    sim = {"OG": evaluate(nl(ControllerParams()), params, seller_haz, bm["Z"], fresh, buyer="og", procs=a.procs),
           "Z": evaluate(nl(ControllerParams()), params, seller_haz, bm["Z"], fresh, procs=a.procs),
           "Z2": evaluate(nl(Z2_PARAMS), params, seller_haz, bm["Z2"], fresh, procs=a.procs),
           "Z3": evaluate(nl(Z3_PARAMS), params, seller_haz, bm["Z3"], fresh, procs=a.procs),
           "Z3_no_early_accept": evaluate(nl(replace(Z3_PARAMS, accept_early_from=None)), params, seller_haz, bm["Z3"],
                                          fresh, procs=a.procs),
           "F": evaluate(nl(f1.controller), params, seller_haz, bm["F"], fresh, procs=a.procs),
           "F2": evaluate(nl(f2.controller), params, seller_haz, bm["F"], fresh, procs=a.procs),
           "F3_before_search": evaluate(base, params, seller_haz, bm["F3"], fresh, procs=a.procs),
           "F3": evaluate(nl(best), params, seller_haz, bm["F3"], fresh, procs=a.procs)}
    rep = {"seller_walk_model": "v3 fitted (training items, public actions + strong-model estimate)",
           "uses_cost_labels": False, "uses_seller_thought": False, "history": hist,
           "F3_best": {k: round(float(getattr(best, k)), 4) for k in SEARCH_SPACE_V3},
           "simulated_mean_saving": {k: round(v, 4) for k, v in sim.items()}, "Z3_params": Z3_PARAMS.to_dict()}
    log(f"F3 best {rep['F3_best']}; simulated {rep['simulated_mean_saving']}")
    if not a.quick:
        save_f3(CKPT, params, logpi, seller_haz, replace(best, use_language=True),
                {"F1": str(F1.relative_to(ROOT)), "walk_v3": str(V3.relative_to(ROOT)), "F3_best": rep["F3_best"],
                 "simulated_mean_saving": rep["simulated_mean_saving"]})
        log(f"saved {CKPT}")
    (out / "fit_v3_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
