#!/usr/bin/env python
"""Analysis of tools/agenticpay_joint_run.py (pre-registered in docs/shared/2026-10-03_AgenticPay联合belief-planner_设计_CN.md).

Per task: BuyerScore averaged over the reps of each arm.  Paired by task, bootstrap 95% CI: joint - full (primary),
joint_nolever - full, joint - joint_nolever; split by parallel / sequential and by family.  Also deal rate, rounds,
whether the deal went to the seller with the lowest minimum, SellerScore and GlobalScore.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

EXAMPLES = Path("/work5/qixint/benchmarks/AgenticPay_paper_1a347cf/agenticpay/examples")


def task_mode(family: str, task: str) -> str:
    src = (EXAMPLES / family / f"{task}.py").read_text()
    m = re.search(r"^from agenticpay\.envs\.\S+ import (\w+)", src, re.M)
    return "parallel" if m and "Parallel" in m.group(1) else "sequential"


def lowest_min_chosen(s: dict):
    mins = {int(k[6]): v for k, v in s.items() if re.fullmatch(r"seller\d_min_price", k) and v is not None}
    sel = s.get("selected_seller")
    if not mins or sel is None or len(mins) < 2:
        return None
    return float(mins.get(int(sel), np.inf) <= min(mins.values()) + 1e-9)


def below_min_deal(s: dict) -> bool:
    """A deal under the chosen seller's minimum: the benchmark scores it as a failure for the buyer."""
    mins = {int(k[6]): v for k, v in s.items() if re.fullmatch(r"seller\d_min_price", k) and v is not None}
    sel, p = s.get("selected_seller"), s.get("final_deal_price")
    m = mins.get(int(sel)) if sel is not None else (s.get("seller_min_price") if len(mins) == 0 else None)
    return p is not None and m is not None and p < m - 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/agenticpay_paper/joint")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pairs", default="joint-full,joint_nolever-full,joint-joint_nolever,joint_indep-full,joint-joint_indep",
                    help="comma-separated x-y comparisons (arm names contain no '-')")
    a = ap.parse_args()
    data = defaultdict(lambda: defaultdict(list))          # arm -> (family, task) -> list of summaries
    for d in sorted(Path(a.root).glob("*_rep*")):
        if not (d / "tasks.jsonl").exists():
            continue
        arm = d.name.rsplit("_rep", 1)[0]
        for line in open(d / "tasks.jsonl"):
            r = json.loads(line)
            if r["returncode"] == 0 and r["summary"].get("buyer_score") is not None:
                data[arm][(r["family"], r["task"])].append(r["summary"])
    arms = sorted(data)
    tasks = sorted(set.intersection(*[set(data[x]) for x in arms])) if arms else []
    mode = {t: task_mode(*t) for t in tasks}
    print(f"arms {arms}; tasks with every arm: {len(tasks)}; reps per arm:",
          {x: round(float(np.mean([len(data[x][t]) for t in tasks])), 2) for x in arms})

    def stat(arm, key, t):
        vals = [s.get(key) for s in data[arm][t]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else np.nan

    rng = np.random.default_rng(0)
    rep = {"arms": arms, "n_tasks": len(tasks)}
    print("== mean per arm")
    for x in arms:
        row = {k: round(float(np.nanmean([stat(x, k, t) for t in tasks])), 2)
               for k in ("buyer_score", "seller_score", "global_score", "total_rounds")}
        row["deal_rate"] = round(float(np.mean([np.mean([s.get("status") == "agreed" for s in data[x][t]]) for t in tasks])), 3)
        below = [s for t in tasks for s in data[x][t] if s.get("status") == "agreed" and below_min_deal(s)]
        row["below_min_deals"] = f"{len(below)}/{sum(len(data[x][t]) for t in tasks)}"
        lm = [lowest_min_chosen(s) for t in tasks for s in data[x][t]]
        lm = [v for v in lm if v is not None]
        row["lowest_min_seller_chosen"] = round(float(np.mean(lm)), 3) if lm else None
        for md in ("parallel", "sequential"):
            ts = [t for t in tasks if mode[t] == md]
            row[f"buyer_score_{md}"] = round(float(np.mean([stat(x, "buyer_score", t) for t in ts])), 2) if ts else None
        rep[x] = row
        print(f"   {x:14s} {row}")
    print("== paired by task, BuyerScore, 95% bootstrap CI")
    for x, y in [tuple(pr.split("-")) for pr in a.pairs.split(",") if pr]:
        if x not in data or y not in data:
            continue
        for scope in ("all", "parallel", "sequential") + tuple(sorted({t[0] for t in tasks})):
            ts = [t for t in tasks if scope == "all" or mode[t] == scope or t[0] == scope]
            d = np.array([stat(x, "buyer_score", t) - stat(y, "buyer_score", t) for t in ts])
            if len(d) < 2:
                continue
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            res = [round(float(d.mean()), 2), round(float(np.quantile(bs, .025)), 2), round(float(np.quantile(bs, .975)), 2), len(d)]
            rep[f"{x}-{y}_{scope}"] = res
            print(f"   {x} - {y:14s} {scope:42s} {res[0]:+7.2f} [{res[1]:+7.2f}, {res[2]:+7.2f}] n={res[3]}")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
