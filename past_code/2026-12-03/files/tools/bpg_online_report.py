#!/usr/bin/env python
"""Summarise an online BPG run: outcomes per arm, scenario-paired contrasts, mechanism diagnostics."""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

_MONEY = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")


def load(run: str):
    arms = {}
    for p in sorted(glob.glob(f"{run}/*_episodes.jsonl")):
        eps = [json.loads(l) for l in open(p) if l.strip()]
        if eps:
            arms[eps[0]["variant"]] = {e["scenario"]["item_id"]: e for e in eps}
    return arms


def paired(a: dict, b: dict, key="reward", n_boot=4000, seed=0):
    items = sorted(set(a) & set(b))
    d = np.array([a[i][key] - b[i][key] for i in items], dtype=float)
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return len(items), float(d.mean()), float(lo), float(hi)


def outcome_row(eps):
    r = np.array([e["reward"] for e in eps])
    deal = np.array([e["status"] == "deal" for e in eps])
    mi = [e for e in eps if e.get("mi")]
    barg = [e["buyer_bargained_ratio"] for e in mi if e["status"] == "deal" and e["buyer_bargained_ratio"] is not None]
    walk = np.mean([e["status"] == "walk_away" for e in eps])
    first = [e["first_turn_offer_ratio"] for e in eps if e.get("first_turn_offer_ratio")]
    return {"n": len(eps), "reward": float(r.mean()), "deal": float(deal.mean()),
            "deal_mi": float(np.mean([e["status"] == "deal" for e in mi])) if mi else None,
            "barg": float(np.mean(barg)) if barg else None, "walk": float(walk),
            "first_offer": float(np.mean(first)) if first else None,
            "rounds": float(np.mean([e["rounds"] for e in eps]))}


def diagnostics(eps):
    gen = defaultdict(int)
    viol = 0
    decisions = 0
    mono_mismatch = 0
    mono_n = 0
    slope_x, slope_y = [], []
    for e in eps:
        b = e["scenario"]["buyer_budget"]
        for tr in e.get("framework_trace", []):
            d = tr.get("bpg")
            if not d:
                continue
            decisions += 1
            gen[d.get("generator")] += 1
            plan = d.get("plan", {})
            viol += bool(plan.get("violations"))
            if d.get("generator") == "monolithic" and plan.get("action") == "OFFER":
                mono_n += 1
                said = [float(v.replace(",", "")) for v in _MONEY.findall(str(d.get("talk", "")))]
                if plan.get("price") is not None and said and not any(abs(v - plan["price"]) < 0.01 for v in said):
                    mono_mismatch += 1
            if plan.get("action") == "OFFER" and plan.get("price") is not None and d.get("belief"):
                slope_x.append(d["belief"]["mean"]); slope_y.append(plan["price"] / b)
    out = {"decisions": decisions, "generator_sources": dict(gen),
           "plans_with_violations": viol / max(1, decisions)}
    if mono_n:
        out["mono_talk_price_mismatch"] = mono_mismatch / mono_n
    if len(slope_x) > 10 and np.std(slope_x) > 1e-6:
        out["offer_on_belief_mean_slope"] = float(np.polyfit(slope_x, slope_y, 1)[0])
        out["offer_belief_corr"] = float(np.corrcoef(slope_x, slope_y)[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--contrasts", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    arms = load(args.run)
    report = {"arms": {}, "contrasts": {}, "diagnostics": {}}
    print(f"{'arm':36s} {'n':>4s} {'reward':>7s} {'deal':>6s} {'dealMI':>6s} {'barg':>6s} {'walk':>6s} {'open':>6s} {'rounds':>6s}")
    for name, eps in arms.items():
        row = outcome_row(list(eps.values()))
        report["arms"][name] = row
        report["diagnostics"][name] = diagnostics(list(eps.values()))
        f = lambda v: f"{v:6.3f}" if v is not None else "   -  "
        print(f"{name:36s} {row['n']:4d} {row['reward']:7.4f} {f(row['deal'])} {f(row['deal_mi'])} {f(row['barg'])} "
              f"{f(row['walk'])} {f(row['first_offer'])} {row['rounds']:6.2f}")
    print("\npaired by scenario (reward), 95% bootstrap CI:")
    for c in args.contrasts:
        a, b = c.split("-", 1) if "::" not in c else c.split("::")
        if a in arms and b in arms:
            n, m, lo, hi = paired(arms[a], arms[b])
            sig = "*" if lo > 0 or hi < 0 else " "
            report["contrasts"][f"{a} - {b}"] = {"n": n, "mean": m, "lo": lo, "hi": hi}
            print(f"  {a:28s} - {b:28s} n={n:3d} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] {sig}")
    print("\ndiagnostics:")
    for name, d in report["diagnostics"].items():
        print(f"  {name:34s} {json.dumps(d)}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
