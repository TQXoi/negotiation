#!/usr/bin/env python
"""Per-iteration RL progress, paired against the DT planner on the same training items.

Iterations rotate through items, so raw mean rollout reward mixes learning with item
difficulty.  Items 0-255 of the shuffled training file were also played by the DT
planner (distillation run, 2 rollouts each), so for those items the policy's reward
is compared item by item with DT's.
"""

import glob
import json
from collections import defaultdict

import numpy as np

dt = defaultdict(list)
for line in open("runs/bpg/rl/distill_train256x2/bpgF_dt_distill_episodes.jsonl"):
    e = json.loads(line)
    dt[e["scenario"]["item_id"]].append(e["reward"])
print(f"{'iter':>4s} {'eps':>4s} {'reward':>7s} {'deal':>5s} {'walk':>5s} {'viol%':>5s} | paired vs DT on shared items")
for path in sorted(glob.glob("runs/bpg/rl/grpo/it*_rollouts/bpgF_policy_episodes.jsonl"),
                   key=lambda p: int(p.split("/it")[1].split("_")[0])):
    k = int(path.split("/it")[1].split("_")[0])
    eps = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for e in eps:
        by[e["scenario"]["item_id"]].append(e["reward"])
    viol = [bool(t["bpg"]["plan"]["violations"]) for e in eps for t in e["framework_trace"] if "bpg" in t]
    shared = [i for i in by if i in dt]
    line = (f"{k:4d} {len(eps):4d} {np.mean([e['reward'] for e in eps]):7.4f} "
            f"{np.mean([e['status'] == 'deal' for e in eps]):5.3f} {np.mean([e['status'] == 'walk_away' for e in eps]):5.3f} "
            f"{100 * np.mean(viol):5.1f} |")
    if shared:
        d = np.array([np.mean(by[i]) - np.mean(dt[i]) for i in shared])
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        line += f" n={len(shared)} policy-DT {d.mean():+.4f} [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]"
    print(line)
