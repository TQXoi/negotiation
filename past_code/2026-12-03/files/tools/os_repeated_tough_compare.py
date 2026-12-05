#!/usr/bin/env python
"""Online test of the toughness latent (pre-registered in docs/simple/2026-10-02_卖家强硬程度隐变量_belief结果_CN.md, section 5).

Primary: in R (same seller, 20 games, both sides remember), bpg_tough - bpg 20-game mean reward, both arms from the
same run (runs/os_repeated_tough), paired by item, bootstrap 95% CI.  Secondary: last 5 games, walk-away rate,
first-offer ratio, and a table with the 10-01 OS / LLM / BPG runs on items 0-31 (R and S; the OS numbers are from
another run).  Also prints new bpg - old bpg on the same items as a run-to-run noise reference.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OLD = {"R": ["runs/os_repeated", "runs/os_repeated_items32_63", "runs/os_repeated_items64_127"], "S": ["runs/os_repeated"]}


def load(paths, arm, setting):
    by_item = defaultdict(dict)
    for root in paths:
        f = Path(root) / f"{arm}_{setting}.jsonl"
        if f.exists():
            for line in open(f):
                r = json.loads(line)
                by_item[r["item"]][r["episode"]] = r
    return {k: [v[e] for e in sorted(v)] for k, v in by_item.items() if len(v) == 20}


def stats(recs):
    rw = np.array([r["reward"] for r in recs])
    fo = [r["first_turn_offer_ratio"] for r in recs if r.get("first_turn_offer_ratio") is not None]
    return {"mean": rw.mean(), "first5": rw[:5].mean(), "last5": rw[-5:].mean(),
            "walk": np.mean([r["status"] == "walk_away" for r in recs]),
            "deal": np.mean([r["status"] == "deal" for r in recs]),
            "first_offer": np.mean(fo) if fo else np.nan}


def paired(a, b, items, met, rng):
    d = np.array([stats(a[i])[met] - stats(b[i])[met] for i in items])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return d.mean(), np.quantile(bs, .025), np.quantile(bs, .975), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="runs/os_repeated_tough")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rep = {}
    tough_R, bpg_R = load([args.new], "bpg_tough", "R"), load([args.new], "bpg", "R")
    items = sorted(set(tough_R) & set(bpg_R))
    print(f"== primary: R, bpg_tough - bpg, same run, {len(items)} items x 20 games")
    for met in ["mean", "first5", "last5", "walk", "deal", "first_offer"]:
        m, lo, hi, n = paired(tough_R, bpg_R, items, met, rng)
        a = np.mean([stats(tough_R[i])[met] for i in items]); b = np.mean([stats(bpg_R[i])[met] for i in items])
        print(f"   {met:12s} bpg_tough {a:.3f}  bpg {b:.3f}  diff {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rep[f"R_tough-bpg_{met}"] = [round(float(x), 4) for x in (a, b, m, lo, hi)] + [n]
    tau = defaultdict(list)
    for i in items:
        for r in tough_R[i]:
            d = (r.get("framework_trace") or [{}])[0].get("bpg", {}).get("plan", {}).get("diagnostics", {})
            if "tau_mean" in d:
                tau[min(r["episode"] // 5, 3)].append(d["tau_mean"])
    if tau:
        print("   posterior mean toughness at the opening of games 0-4/5-9/10-14/15-19:",
              [round(float(np.mean(tau[k])), 3) for k in sorted(tau)])

    old_R = load(OLD["R"], "bpg", "R")
    common = sorted(set(old_R) & set(bpg_R))
    m, lo, hi, n = paired(bpg_R, old_R, common, "mean", rng)
    print(f"== noise reference: new bpg R - 10-01 bpg R, {n} items: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rep["R_bpg_new-old_mean"] = [round(float(x), 4) for x in (m, lo, hi)] + [n]

    print("== items 0-31 table (OS / LLM / old BPG: 10-01 run; bpg_tough S and R, new bpg R: this run)")
    first32 = sorted(load(OLD["S"], "os", "S"))[:32]
    arms = {"LLM": ("llm", OLD["S"]), "OS": ("os", OLD["S"]), "OS+our belief": ("os_bpg", OLD["S"]),
            "BPG (10-01)": ("bpg", OLD["S"]), "BPG (this run)": ("bpg", [args.new]),
            "BPG+toughness": ("bpg_tough", [args.new])}
    table = {}
    for name, (arm, roots) in arms.items():
        row = {}
        for s in ("R", "S"):
            d = load(roots, arm, s)
            got = [i for i in first32 if i in d]
            if got:
                st = [stats(d[i]) for i in got]
                row[s] = {k: round(float(np.mean([x[k] for x in st])), 3) for k in ("mean", "first5", "last5", "walk")}
                row[s]["n_items"] = len(got)
        table[name] = row
        print(f"   {name:16s}", "  ".join(f"{s}: mean {v['mean']:.3f} first5 {v['first5']:.3f} last5 {v['last5']:.3f} "
                                         f"walk {v['walk']:.3f} (n={v['n_items']})" for s, v in row.items()))
    rep["items0_31"] = table
    os_d = {s: load(OLD["S"], "os", s) for s in ("R", "S")}
    for s in ("R", "S"):
        t = load([args.new], "bpg_tough", s)
        got = [i for i in first32 if i in t and i in os_d[s]]
        if got:
            m, lo, hi, n = paired(t, os_d[s], got, "mean", rng)
            print(f"   bpg_tough - OS ({s}, {n} items): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            rep[f"{s}_tough-OS_mean"] = [round(float(x), 4) for x in (m, lo, hi)] + [n]
    t_R, t_S = load([args.new], "bpg_tough", "R"), load([args.new], "bpg_tough", "S")
    got = [i for i in first32 if i in t_R and i in t_S]
    if got:
        m, lo, hi, n = paired(t_R, t_S, got, "mean", rng)
        print(f"   bpg_tough R - S ({n} items): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  (10-01 bpg R - S was -0.036)")
        rep["tough_R-S_mean"] = [round(float(x), 4) for x in (m, lo, hi)] + [n]
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
