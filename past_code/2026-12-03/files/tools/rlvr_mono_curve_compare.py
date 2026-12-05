#!/usr/bin/env python
"""Equal-budget training curves: BPG planner RL vs monolithic (RLVR-style) RL on the same training items.

Iteration k of both runs samples 64 training items at offset 64k, 8 rollouts each, buyer T=1.0.
Prints per-iteration reward / deal / bargaining ratio and the item-paired difference (BPG - mono).
Note BPG rollouts include the sigma=0.08 price exploration, so they understate the greedy policy.
"""
import json
import sys
from pathlib import Path

import numpy as np

BPG = "runs/bpg/rl/grpo/it{k}_rollouts/bpgF_policy_episodes.jsonl"
MONO = "runs/rlvr_mono/grpo/it{k}_rollouts/rlvr_paper_untrained_novalidator_episodes.jsonl"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def summ(E):
    r = np.array([e["reward"] for e in E])
    b = [e["buyer_bargained_ratio"] for e in E if e["status"] == "deal" and e["buyer_bargained_ratio"] is not None]
    return r.mean(), np.mean([e["status"] == "deal" for e in E]), np.mean(b) if b else float("nan")


def by_item(E):
    out = {}
    for e in E:
        out.setdefault(e["scenario"]["item_id"], []).append(e["reward"])
    return {k: np.mean(v) for k, v in out.items()}


def main():
    rng = np.random.default_rng(0)
    print(f"{'it':>2s} | {'BPG n':>5s} {'reward':>7s} {'deal':>5s} {'barg':>5s} | {'mono n':>6s} {'reward':>7s} {'deal':>5s} {'barg':>5s} | BPG - mono (item-paired)")
    for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 9):
        B, M = load(BPG.format(k=k)), load(MONO.format(k=k))
        if not B and not M:
            continue
        cols = [f"{k:2d}"]
        cols.append(f"{len(B):5d} " + " ".join(f"{v:7.4f}"[-7 if i == 0 else -5:] for i, v in enumerate(summ(B))) if B else " " * 25)
        cols.append(f"{len(M):6d} " + " ".join(f"{v:7.4f}"[-7 if i == 0 else -5:] for i, v in enumerate(summ(M))) if M else " " * 26)
        if B and M:
            a, b = by_item(B), by_item(M)
            d = np.array([a[i] - b[i] for i in a if i in b])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            cols.append(f"{d.mean():+.3f} [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}] ({len(d)} items)")
        print(" | ".join(cols))


if __name__ == "__main__":
    main()
