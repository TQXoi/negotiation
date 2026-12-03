#!/usr/bin/env python
"""Analysis of tools/arena_repeated_compare.py (pre-registered in docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_设计_CN.md).

Per run (one seller cost): 20-game mean reward (ZUP), first/last 5 games, agreement, price, turns, buyer model calls.
Paired by run, bootstrap 95% CI: C - B, D - B (primary), and the other arm pairs; last5 - first5 and R - S per arm;
simulator accuracy for B and C (predicted reward of the chosen candidate vs the realised reward of the game);
how often the seller states its own cost.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

NAMES = {"direct": "A direct", "os": "B OS", "os_bpg": "C OS+our model", "bpg": "D BPG", "bpg_transfer": "D0 BPG transfer"}


def boot(d, rng, n=5000):
    d = np.asarray(d, dtype=float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="+", default=["runs/arena_repeated/episodes.jsonl", "runs/arena_repeated_cd/episodes.jsonl"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    runs = defaultdict(dict)
    for path in a.paths:
        if not Path(path).exists():
            continue
        for line in open(path):
            r = json.loads(line)
            if not r.get("error"):
                runs[(r["arm"], r["setting"], r["run"])][r["episode"]] = r
    full = {k: [v[e] for e in sorted(v)] for k, v in runs.items() if len(v) >= a.episodes}
    rep = {"complete_runs": {f"{k[0]}_{k[1]}": 0 for k in full}}
    for k in full:
        rep["complete_runs"][f"{k[0]}_{k[1]}"] += 1

    def per_run(rows):
        rw = np.array([r["focal_reward"] for r in rows])
        cost = rows[0]["seller_cost"]
        prices = [r["price"] for r in rows if r.get("price") is not None]
        return {"mean": rw.mean(), "first5": rw[:5].mean(), "last5": rw[-5:].mean(),
                "norm": float(np.mean(rw / (63 - cost))), "agree": np.mean([r["agreement"] for r in rows]),
                "price": np.mean(prices) if prices else np.nan, "turns": np.mean([r["turns"] for r in rows]),
                "calls": np.mean([r.get("focal_model_calls", 0) for r in rows])}

    stats = {k: per_run(v) for k, v in full.items()}
    print("== per arm (mean over runs)")
    table = {}
    for s in ("R", "S"):
        for arm in NAMES:
            ks = [k for k in stats if k[0] == arm and k[1] == s]
            if not ks:
                continue
            row = {m: round(float(np.nanmean([stats[k][m] for k in ks])), 3) for m in stats[ks[0]]}
            row["n_runs"] = len(ks)
            table[f"{arm}_{s}"] = row
            print(f"   {s} {NAMES[arm]:16s} reward {row['mean']:6.2f} (norm {row['norm']:.3f})  first5 {row['first5']:6.2f}"
                  f"  last5 {row['last5']:6.2f}  agree {row['agree']:.2f}  price {row['price']:5.1f}  turns {row['turns']:.2f}"
                  f"  calls {row['calls']:.1f}  n={row['n_runs']}")
    rep["table"] = table

    def pair(k1, k2, met="mean"):
        common = sorted({k[2] for k in stats if k[:2] == k1} & {k[2] for k in stats if k[:2] == k2})
        if not common:
            return None
        return boot([stats[(*k1, r)][met] - stats[(*k2, r)][met] for r in common], rng)

    print("== paired by run (ZUP), 95% bootstrap CI")
    for s in ("R", "S"):
        for x, y in (("os_bpg", "os"), ("bpg", "os"), ("bpg", "os_bpg"), ("os", "direct"), ("os_bpg", "direct"),
                     ("bpg", "direct"), ("bpg", "bpg_transfer"), ("bpg_transfer", "os")):
            for met in ("mean", "norm"):
                res = pair((x, s), (y, s), met)
                if res:
                    rep[f"{s}_{x}-{y}_{met}"] = [round(v, 4) for v in res[:3]] + [res[3]]
                    if met == "mean" or (x, y) in (("os_bpg", "os"), ("bpg", "os")):
                        print(f"   {s} {NAMES[x]} - {NAMES[y]} [{met}]: {res[0]:+.3f} [{res[1]:+.3f}, {res[2]:+.3f}] n={res[3]}")
    print("== adaptation: last5 - first5 per arm; R - S per arm")
    for arm in NAMES:
        for s in ("R", "S"):
            ks = [k for k in stats if k[0] == arm and k[1] == s]
            if ks:
                res = boot([stats[k]["last5"] - stats[k]["first5"] for k in ks], rng)
                rep[f"{s}_{arm}_last5-first5"] = [round(v, 4) for v in res[:3]] + [res[3]]
                print(f"   {s} {NAMES[arm]:16s} last5-first5 {res[0]:+.3f} [{res[1]:+.3f}, {res[2]:+.3f}]")
        res = pair((arm, "R"), (arm, "S"))
        if res:
            rep[f"{arm}_R-S"] = [round(v, 4) for v in res[:3]] + [res[3]]
            print(f"   {NAMES[arm]:16s} R-S {res[0]:+.3f} [{res[1]:+.3f}, {res[2]:+.3f}] n={res[3]}")

    print("== simulator accuracy: predicted reward of the chosen candidate vs the realised reward (ZUP)")
    for arm in ("os", "os_bpg"):
        for s in ("R", "S"):
            err_first, err_all, parse = [], [], []
            for k, rows in full.items():
                if k[0] != arm or k[1] != s:
                    continue
                for r in rows:
                    decs = (r.get("focal_diagnostics") or {}).get("os_decisions") or []
                    for i, d in enumerate(decs):
                        ch = next((c for c in d["candidates"] if c["id"] == d["chosen_id"]), None)
                        if ch is None or ch.get("predicted_focal_reward") is None:
                            continue
                        parse.append(bool(ch.get("parse_error")))
                        if ch.get("parse_error"):
                            continue
                        e = float(ch["predicted_focal_reward"]) - r["focal_reward"]
                        err_all.append(e)
                        if i == 0:
                            err_first.append(e)
            if err_all:
                rep[f"{s}_{arm}_sim"] = {"mae_all": round(float(np.mean(np.abs(err_all))), 3),
                                          "bias_all": round(float(np.mean(err_all)), 3),
                                          "mae_first": round(float(np.mean(np.abs(err_first))), 3) if err_first else None,
                                          "bias_first": round(float(np.mean(err_first)), 3) if err_first else None,
                                          "n": len(err_all), "parse_error_rate": round(float(np.mean(parse)), 3)}
                print(f"   {s} {NAMES[arm]:16s} {rep[f'{s}_{arm}_sim']}")

    leak = defaultdict(list)
    for k, rows in full.items():
        for r in rows:
            c = str(r["seller_cost"])
            said = any(m["role"] == "seller" and re.search(rf"(?<![0-9.]){c}(?![0-9])", m.get("message") or "")
                       for m in r.get("moves", []))
            leak[k[1]].append(said)
    print("== seller states its own cost in a message:", {s: round(float(np.mean(v)), 3) for s, v in leak.items()})
    rep["seller_states_cost"] = {s: round(float(np.mean(v)), 3) for s, v in leak.items()}
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
