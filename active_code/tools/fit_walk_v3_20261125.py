#!/usr/bin/env python
"""Fit walk model v3 on training-item public dialogue and compare with v2 on held-out item folds (2026-11-25).

Design doc §11.4 (M2a).  CPU only.  Uses public seller actions + the strong model's cost estimate; no cost label,
no seller Thought (load_public_pool strips both).  Check: walk log loss per seller reply, 5 item folds, item-
clustered bootstrap of the difference.

Output: checkpoints/bpg/walk_v3_20261125/walk_hazard_v3.json, <out>/walk_v3_report.json
Usage: python tools/fit_walk_v3_20261125.py --out runs/simple/concession_20261125/walk_v3_r0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.ladder_20261123 import LLMQuantilePrior, fold_of  # noqa: E402
from framework.bpg.public_fit_20261124 import HANDSET_RISING, load_public_pool  # noqa: E402
from framework.bpg.threshold_seller_20261123 import _sigmoid  # noqa: E402
from framework.bpg.walk_hazard_20261124 import CONST_4PCT, WalkHazard, response_features  # noqa: E402
from framework.bpg.walk_hazard_v3_20261125 import HANDSET_V3, WalkHazardV3, response_features_v3  # noqa: E402

PRIOR = ROOT / "runs/simple/ladder_20261123/elicitation/prior_full_batch.jsonl"
CKPT = ROOT / "checkpoints/bpg/walk_v3_20261125"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def boot(rows, n=2000, seed=0):
    items = [k for k, v in rows.items() if v]
    s = np.array([sum(rows[i]) for i in items]); c = np.array([len(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [s[p].sum() / c[p].sum() for p in (rng.integers(0, len(items), len(items)) for _ in range(n))]
    return [round(float(s.sum() / c.sum()), 5), *[round(float(v), 5) for v in np.quantile(bs, [0.025, 0.975])]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/concession_20261125/walk_v3_r0")
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    cq = LLMQuantilePrior(PRIOR).q
    c50_of = lambda i: cq[i][1] if i in cq else None  # noqa: E731
    eps = load_public_pool()
    log(f"pool {len(eps)} episodes; items with a cost estimate {np.mean([e.item_id in cq for e in eps]):.3f}")
    fo = np.array([fold_of(e.item_id) for e in eps])
    loss = defaultdict(lambda: defaultdict(list))
    for f in range(5):
        tr = [e for e, k in zip(eps, fo) if k != f]
        te = [e for e, k in zip(eps, fo) if k == f]
        v2 = WalkHazard.fit(tr)
        v3 = WalkHazardV3.fit(tr, c50_of)
        for ep in te:
            c50 = c50_of(ep.item_id)
            for r in ep.responses:
                f2 = response_features(r, ep)
                if f2 is None:
                    continue
                f3 = response_features_v3(r, ep, c50)
                y = r.action == "walk"
                for name, p in (("v2_fitted", _sigmoid(v2.logit(f2))), ("v3_fitted", _sigmoid(v3.logit(f3))),
                                ("v2_handset", _sigmoid(HANDSET_RISING.logit(f2))), ("v3_handset", _sigmoid(HANDSET_V3.logit(f3))),
                                ("const_4pct", _sigmoid(CONST_4PCT.logit(f2)))):
                    p = float(np.clip(p, 1e-6, 1 - 1e-6))
                    loss[name][ep.item_id].append(-np.log(p if y else 1 - p))
        log(f"fold {f} done")
    rep = {"pool_episodes": len(eps), "uses_cost_labels": False, "uses_seller_thought": False,
           "walk_logloss": {k: boot(v) for k, v in loss.items()},
           "diff": {d: boot({i: [x - z for x, z in zip(loss[d.split(' - ')[0]][i], loss[d.split(' - ')[1]][i])]
                             for i in loss["v3_fitted"]})
                    for d in ("v3_fitted - v2_fitted", "v3_handset - v2_handset", "v3_handset - const_4pct")}}
    full = WalkHazardV3.fit(eps, c50_of)
    CKPT.mkdir(parents=True, exist_ok=True)
    full.save(CKPT / "walk_hazard_v3.json")
    rep["v3_full_fit"] = {"note": full.note, "coef": dict(zip(("r1", "r2", "r3", "r4", "r5", "r6", "no_move", "below",
                                                                "below_late", "above"), [round(c, 3) for c in full.coef]))}
    rep["v3_handset"] = list(HANDSET_V3.coef)
    (out / "walk_v3_report.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps({k: rep[k] for k in ("walk_logloss", "diff", "v3_full_fit")}))


if __name__ == "__main__":
    main()
