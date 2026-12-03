#!/usr/bin/env python
"""Offline check of the walk-away model (2026-11-24): does it predict the seller's next walk-away?

Label-free in the cost sense: a walk-away is a public action.  Same replay as
tools/offline_threshold_check_20261123.py (802 training items, logged 30B-seller dialogues, rewritten
turns not scored); the walk model is fitted on the other 4 item folds and scored on the held-out fold.

Arms
  T2        expected-price belief, round-aware prior, walk fixed at 4%           (as run online 11/23)
  T2W       same + fitted walk model (round, gap to last counter, buyer did not move)
  T2Wp      T2W + seller patience learned in the dialogue
  L3        supervised cost-belief seller model (uses cost labels), reference

Metrics (item-clustered bootstrap): walk-vs-not log loss, 4-class log loss, accept-vs-not log loss,
walk calibration by round.  Also writes the walk model fitted on all 802 items for the online arms.

Usage: python tools/offline_walk_check_20261124.py --out runs/simple/ladder_20261124_walk/offline_r0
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
from framework.bpg.ladder_20261123 import RegressionPrior, fold_of, is_rewritten, load_pool  # noqa: E402
from framework.bpg.seller_model import Context  # noqa: E402
from framework.bpg.threshold_seller_20261123 import ROUND_AWARE, ThresholdBelief  # noqa: E402
from framework.bpg.walk_hazard_20261124 import PatienceParams, WalkAwareBelief, WalkHazard  # noqa: E402

MODELS = ROOT / "runs/simple/ladder_20261123/offline_r0/models"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ci(rows, n_boot=2000, seed=0):
    items = [k for k, v in rows.items() if v]
    sums = np.array([sum(rows[i]) for i in items]); cnt = np.array([len(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [sums[p].sum() / cnt[p].sum() for p in (rng.integers(0, len(items), len(items)) for _ in range(n_boot))]
    return [round(float(sums.sum() / cnt.sum()), 4), *[round(float(v), 4) for v in np.quantile(bs, [0.025, 0.975])]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/ladder_20261124_walk/offline_r0")
    ap.add_argument("--max-eps", type=int, default=0)
    ap.add_argument("--no-l3", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    full = [ep for ep in load_pool() if ep.seller_reservation is not None]
    pool = full if not a.max_eps else full[:: max(1, len(full) // a.max_eps)][: a.max_eps]
    log(f"{len(pool)} episodes")

    hz = {f: WalkHazard.fit([ep for ep in full if fold_of(ep.item_id) != f]) for f in range(5)}
    allfit = WalkHazard.fit(full)
    allfit.save(out / "walk_hazard_all802.json")
    log(f"walk model (all 802 items): {allfit.note}")
    l3 = {} if a.no_l3 else {f: (pickle.loads((MODELS / f"fold{f}/L3.pkl").read_bytes()),
                                 RegressionPrior([ep for ep in full if fold_of(ep.item_id) != f])) for f in range(5)}
    cfg = BeliefConfig()
    lw, l4, la = (defaultdict(lambda: defaultdict(list)) for _ in range(3))
    calib = defaultdict(lambda: defaultdict(list))
    t0 = time.time()
    for n, ep in enumerate(pool):
        f, T, L = fold_of(ep.item_id), ep.max_turns, ep.list_price / ep.budget
        arms = {"T2": ThresholdBelief(ROUND_AWARE, list_level=L),
                "T2W": WalkAwareBelief(hz[f], ROUND_AWARE, list_level=L, patience=PatienceParams(enabled=False)),
                "T2Wp": WalkAwareBelief(hz[f], ROUND_AWARE, list_level=L, patience=PatienceParams())}
        if l3:
            arms["L3"] = GridBelief(l3[f][1](ep), l3[f][0], None, cfg)
        for resp in ep.responses:
            x = resp.buyer_offer / ep.budget if resp.buyer_offer is not None else None
            if x is not None and not is_rewritten(resp):
                ctx = Context.from_response(resp, ep)
                for name, b in arms.items():
                    p = b.predict(x, resp.round, T) if not isinstance(b, GridBelief) else b.predict(b.seller_model, ctx)
                    tot = sum(p.values())
                    p = {k: max(v / tot, 1e-6) for k, v in p.items()}
                    y = resp.action
                    pw = min(max(p["walk"], 1e-6), 1 - 1e-6)
                    pa = min(max(p["accept"], 1e-6), 1 - 1e-6)
                    lw[name][ep.item_id].append(-np.log(pw if y == "walk" else 1 - pw))
                    l4[name][ep.item_id].append(-np.log(p[y]))
                    la[name][ep.item_id].append(-np.log(pa if y == "accept" else 1 - pa))
                    calib[name][f"r{resp.round}"].append((pw, float(y == "walk")))
            for b in arms.values():
                b.observe(resp, ep)
        if (n + 1) % 500 == 0:
            log(f"{n + 1}/{len(pool)} episodes, {time.time() - t0:.0f}s")

    def diff(m, a_, b_):
        return ci({i: [x - y for x, y in zip(m[a_][i], m[b_][i])] for i in m[a_] if i in m[b_]})

    res = {"n_episodes": len(pool), "walk_model_all802": {"coef": dict(zip(
               __import__("framework.bpg.walk_hazard_20261124", fromlist=["FEATURES"]).FEATURES, allfit.coef)),
               "note": allfit.note},
           "logloss_walk": {k: ci(v) for k, v in lw.items()},
           "logloss4": {k: ci(v) for k, v in l4.items()},
           "logloss_accept": {k: ci(v) for k, v in la.items()},
           "walk_calibration_by_round": {k: {r: {"n": len(v), "pred": round(float(np.mean([p for p, _ in v])), 3),
                                                 "obs": round(float(np.mean([y for _, y in v])), 3)}
                                             for r, v in sorted(d.items())} for k, d in calib.items()},
           "diff": {f"{x} - T2": {"walk": diff(lw, x, "T2"), "4class": diff(l4, x, "T2"), "accept": diff(la, x, "T2")}
                    for x in ("T2W", "T2Wp")}}
    if "L3" in lw:
        res["diff"]["T2Wp - L3"] = {"walk": diff(lw, "T2Wp", "L3"), "4class": diff(l4, "T2Wp", "L3"),
                                    "accept": diff(la, "T2Wp", "L3")}
    (out / "walk_offline.json").write_text(json.dumps(res, indent=1))
    log(json.dumps({k: res[k] for k in ("logloss_walk", "logloss4", "logloss_accept", "diff")}))


if __name__ == "__main__":
    main()
