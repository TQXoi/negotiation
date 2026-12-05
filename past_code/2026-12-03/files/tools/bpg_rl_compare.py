#!/usr/bin/env python
"""Paired (by test item) comparison of Simple_Env runs against the DT planner on first-128 x 4."""
import json, sys
import numpy as np

REF = "runs/bpg/paper_aligned_first128x4/bpgF_dt_episodes.jsonl"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def stats(E):
    r = np.array([e["reward"] for e in E])
    b = [e["buyer_bargained_ratio"] for e in E if e["buyer_bargained_ratio"] is not None]
    return r.mean(), np.mean([e["status"] == "deal" for e in E]), np.mean(b), np.mean([e["status"] == "walk_away" for e in E])


def by_item(E):
    out = {}
    for e in E:
        out.setdefault(e["scenario"]["item_id"], []).append(e["reward"])
    return {k: np.mean(v) for k, v in out.items()}


ref = load(REF)
print(f"{'run':52s} {'n':>4s} {'reward':>7s} {'deal':>6s} {'barg':>6s} {'walk':>6s} | paired vs DT")
print(f"{'DT planner (bpgF_dt)':52s} {len(ref):4d} " + " ".join(f"{v:6.4f}" for v in stats(ref)))
rng = np.random.default_rng(0)
for p in sys.argv[1:]:
    E = load(p)
    a, b = by_item(E), by_item(ref)
    d = np.array([a[i] - b[i] for i in a if i in b])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    print(f"{p.split('/')[-2][:52]:52s} {len(E):4d} " + " ".join(f"{v:6.4f}" for v in stats(E)) +
          f" | {d.mean():+.4f} [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]")
