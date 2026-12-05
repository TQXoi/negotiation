#!/usr/bin/env python
"""Choose the cross-episode discount of the BPG belief offline, on the logged repeated games (no new games).

For every logged episode t >= 1 of runs/os_repeated/bpg_R.jsonl (items 0-31 of first-128), the belief at the
start of episode t is rebuilt from the earlier episodes' public record with past episode k back weighted by
alpha * lam**(k-1), and scored against the item's true seller cost: CRPS, 80% coverage and log score.
The chosen (lam, alpha) is then tested online on fresh items (32-63), so the test items never inform it.
"""

import argparse
import itertools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("NEGOTIATION_BPG_MODEL", "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base")
os.environ.setdefault("NEGOTIATION_BPG_CACHE", "runs/os_repeated/bpg_llm_cache.jsonl")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from os_repeated_simple import BeliefTracker, RLVRScenario, _SC  # noqa: E402
from framework.bpg.seller_model import GRID  # noqa: E402


def score(post, r):
    cdf = np.cumsum(post)
    dx = GRID[1] - GRID[0]
    crps = float(np.sum((cdf - (GRID >= r)) ** 2) * dx)
    q10, q90 = np.interp(0.1, cdf, GRID), np.interp(0.9, cdf, GRID)
    i = int(np.clip(np.round((r - GRID[0]) / dx), 0, len(GRID) - 1))
    return crps, float(q10 <= r <= q90), float(np.log(max(post[i], 1e-12) / dx)), float(q90 - q10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="runs/os_repeated/bpg_R.jsonl")
    ap.add_argument("--lams", default="1.0,0.8,0.6,0.4,0.2")
    ap.add_argument("--alphas", default="1.0,0.5,0.25")
    ap.add_argument("--out", default="runs/os_repeated/decay_replay.json")
    args = ap.parse_args()
    from Simple_Env.buyer.factory import BUYER_CLASSES
    buyer = BUYER_CLASSES["bpgF_dt"]()
    by = defaultdict(list)
    for line in open(args.log):
        r = json.loads(line); by[r["item"]].append(r)
    combos = [(1.0, 0.0)] + list(itertools.product([float(x) for x in args.lams.split(",")],
                                                    [float(x) for x in args.alphas.split(",")]))
    res = {}
    for lam, alpha in combos:
        tr = BeliefTracker(buyer, decay=lam, alpha=alpha) if alpha > 0 else None
        rows = []
        for item, eps in by.items():
            eps = sorted(eps, key=lambda e: e["episode"])
            sc = RLVRScenario(**{k: v for k, v in eps[0]["scenario"].items() if k in _SC})
            truth = sc.seller_cost / sc.buyer_budget
            for t in range(1, len(eps)):
                if tr is None:      # no memory: the prior alone
                    tr0 = BeliefTracker(buyer)
                    post = tr0.belief(sc, [], [], 6).posterior
                else:
                    post = tr.belief(sc, [], eps[:t], 6).posterior
                rows.append(score(post, truth))
        a = np.array(rows)
        res[f"lam={lam},alpha={alpha}"] = {"crps": a[:, 0].mean(), "cover80": a[:, 1].mean(), "logscore": a[:, 2].mean(),
                                           "width80": a[:, 3].mean(), "n": len(a)}
        print(f"lam {lam:4.2f} alpha {alpha:4.2f}  CRPS {a[:,0].mean():.4f}  cover80 {a[:,1].mean():.2f}  "
              f"log {a[:,2].mean():+.3f}  width {a[:,3].mean():.3f}", flush=True)
    best = min((k for k in res if not k.endswith("alpha=0.0")), key=lambda k: res[k]["crps"])
    print("best by CRPS:", best, res[best])
    Path(args.out).write_text(json.dumps({"results": res, "best": best}, indent=1))


if __name__ == "__main__":
    main()
