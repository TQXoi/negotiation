#!/usr/bin/env python
"""Build planner training rows from Simple_Env rollouts.

distill: every decision of a DT run with its compact prompt -> target = DT action (weight 1).
grpo:    policy rollouts grouped by item; advantage A = (R - mean_group) / (std_group + eps),
         every planner decision of an episode gets that episode's A (groups with zero spread
         carry no signal and are dropped).  Rows: prompt -> sampled policy output, weight A.
"""

import argparse
import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def episodes(run_dir, variant):
    for p in glob.glob(f"{run_dir}/{variant}_episodes.jsonl"):
        for line in open(p):
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["distill", "grpo"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.0)
    args = ap.parse_args()
    rows, val, stats = [], [], defaultdict(float)
    if args.mode == "distill":
        for ep in episodes(args.run, args.variant):
            item = ep["scenario"]["item_id"]
            is_val = int(hashlib.md5(item.encode()).hexdigest(), 16) % 100 < 100 * args.val_frac
            for tr in ep.get("framework_trace", []):
                b = tr.get("bpg") or {}
                if b.get("policy_prompt") and b.get("dt_target"):
                    row = {"messages": [{"role": "user", "content": b["policy_prompt"]},
                                        {"role": "assistant", "content": b["dt_target"]}], "weight": 1.0, "item": item}
                    (val if is_val else rows).append(row)
    else:
        groups = defaultdict(list)
        for ep in episodes(args.run, args.variant):
            groups[ep["scenario"]["item_id"]].append(ep)
        for item, eps in groups.items():
            R = np.array([e["reward"] for e in eps], dtype=float)
            stats["groups"] += 1
            stats["reward_sum"] += R.sum(); stats["episodes"] += len(R)
            if len(R) < 2 or R.std() < 1e-6:
                stats["flat_groups"] += 1
                continue
            A = (R - R.mean()) / (R.std() + 1e-6)
            # Each episode contributes equally: a decision's weight is its episode's advantage
            # divided by the episode's number of decisions (times the group's mean count, to keep
            # the scale).  Without this, long episodes -- typically the failed, negative-advantage
            # ones -- contribute more rows, and the tokens every output shares (the JSON format)
            # get a net negative push; iteration 1 of the first run degraded exactly that way.
            decisions = [[tr["bpg"] for tr in e.get("framework_trace", [])
                          if (tr.get("bpg") or {}).get("policy_prompt") and (tr["bpg"].get("policy_output") or "")
                          and not tr["bpg"]["policy_output"].startswith("__ERROR__")] for e in eps]
            mean_n = np.mean([len(d) for d in decisions if d]) if any(decisions) else 1.0
            for dec, a in zip(decisions, A):
                for b in dec:
                    rows.append({"messages": [{"role": "user", "content": b["policy_prompt"]},
                                              {"role": "assistant", "content": b["policy_output"]}],
                                 "weight": float(a) * mean_n / len(dec), "item": item})
        stats["mean_reward"] = stats["reward_sum"] / max(1, stats["episodes"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if val:
        with open(args.out.replace(".jsonl", "_val.jsonl"), "w") as f:
            for r in val:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "val_rows": len(val), **{k: round(v, 4) for k, v in stats.items()}}))


if __name__ == "__main__":
    main()
