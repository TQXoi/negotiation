#!/usr/bin/env python
"""GRPO rows for the monolithic (RLVR-style) buyer: paper prompt -> full Thought/Talk/Action output.

The buyer prompt is deterministic given (scenario, history, round), so it is rebuilt from the
transcript with the same code the buyer used (redaction on, as in the rollouts).  Weights use
exactly the scheme of the BPG planner run: group-normalised episode advantage, divided by the
episode's number of buyer turns (times the group's mean count), so both runs are trained alike.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["NEGOTIATION_REDACT_PRIVATE_THOUGHT"] = "1"
os.environ.setdefault("OPENAI_API_KEY", "dummy")
from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario  # noqa: E402
from Simple_Env.buyer.rlvr_paper_baseline import RLVRPaperUntrainedNoValidatorBuyer  # noqa: E402

F = {f.name for f in fields(RLVRScenario)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--variant", default="rlvr_paper_untrained_novalidator")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-turns", type=int, default=6)
    args = ap.parse_args()
    builder = RLVRPaperUntrainedNoValidatorBuyer.__new__(RLVRPaperUntrainedNoValidatorBuyer)
    groups = defaultdict(list)
    for line in open(Path(args.run) / f"{args.variant}_episodes.jsonl"):
        if line.strip():
            e = json.loads(line)
            groups[e["scenario"]["item_id"]].append(e)
    rows, stats = [], defaultdict(float)
    for item, eps in groups.items():
        R = np.array([e["reward"] for e in eps], dtype=float)
        stats["groups"] += 1; stats["episodes"] += len(R); stats["reward_sum"] += R.sum()
        if len(R) < 2 or R.std() < 1e-6:
            stats["flat_groups"] += 1
            continue
        A = (R - R.mean()) / (R.std() + 1e-6)
        turns = []
        for e in eps:
            sc = RLVRScenario(**{k: v for k, v in e["scenario"].items() if k in F})
            tr = e["transcript"]
            turns.append([(builder._paper_buyer_prompt(sc, tr[:i], t["round"], args.max_turns), t["message"])
                          for i, t in enumerate(tr) if t["role"] == "buyer" and t.get("message")])
        mean_n = np.mean([len(t) for t in turns if t]) if any(turns) else 1.0
        for tlist, a in zip(turns, A):
            for prompt, out in tlist:
                rows.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": out}],
                             "weight": float(a) * mean_n / len(tlist), "item": item})
    stats["mean_reward"] = stats["reward_sum"] / max(1, stats["episodes"])
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), **{k: round(v, 4) for k, v in stats.items()}}))


if __name__ == "__main__":
    main()
