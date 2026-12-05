#!/usr/bin/env python3
"""Per-iteration scoreboard for Simple_Env architecture search.

Reports the RLVR paper's four metrics plus the diagnostics that turned out to
drive them: settlement price as a fraction of budget, who closed the deal, the
per-round offer trajectory, and the terminal-reason mix.  Targets are the
paper's trained agent (reward 0.7664, bargained ratio 0.8385, deal rate 0.9199).
"""
from __future__ import annotations
import argparse, ast, collections, glob, json, os, statistics
import numpy as np

TARGET = {"reward": 0.7664, "barg": 0.8385, "deal": 0.9199}


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*_episodes.jsonl"))):
        v = os.path.basename(f).replace("_episodes.jsonl", "")
        if v in {"failed", "error", "skipped"}:
            continue
        out[v] = [json.loads(l) for l in open(f, errors="ignore")]
    return out


def summary(r):
    mi = [x for x in r if x.get("mi")]
    deals = [x for x in r if x["status"] == "deal"]
    bg = [x["buyer_bargained_ratio"] for x in deals if x.get("buyer_bargained_ratio") is not None]
    px = [x["final_price"] / x["scenario"]["buyer_budget"] for x in deals if x.get("final_price")]
    ft = [x["first_turn_offer_ratio"] for x in r if x.get("first_turn_offer_ratio") is not None]
    return dict(
        n=len(r),
        reward=statistics.fmean(x["reward"] for x in r),
        deal=sum(1 for x in mi if x["status"] == "deal") / max(1, len(mi)),
        barg=statistics.fmean(bg) if bg else float("nan"),
        price=statistics.fmean(px) if px else float("nan"),
        quit=statistics.fmean(1.0 if x["terminal_reason"] == "seller_quit" else 0.0 for x in r),
        over=statistics.fmean(1.0 if x.get("buyer_overshoot") else 0.0 for x in r),
        ft=statistics.fmean(ft) if ft else float("nan"),
    )


def offer_traj(r):
    bo = collections.defaultdict(list)
    for x in r:
        B = x["scenario"]["buyer_budget"]
        for t in x["transcript"]:
            a = t.get("action")
            if isinstance(a, str):
                try:
                    a = ast.literal_eval(a)
                except Exception:
                    continue
            if isinstance(a, dict) and t["role"] == "buyer" and a.get("action") == "offer" and a.get("price"):
                bo[int(t["round"])].append(a["price"] / B)
    return {k: statistics.fmean(v) for k, v in sorted(bo.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--baseline", default=None)
    args = ap.parse_args()
    data = load(args.run_dir)
    if not data:
        raise SystemExit("no episodes")
    S = {v: summary(r) for v, r in data.items()}
    order = sorted(S, key=lambda v: S[v]["reward"], reverse=True)
    print(f"{'variant':<44}{'n':>5}{'reward':>9}{'dealMI':>8}{'barg':>8}{'price':>8}{'quit%':>7}{'over%':>7}{'1st':>7}")
    for v in order:
        s = S[v]
        print(f"{v:<44}{s['n']:>5}{s['reward']:>+9.4f}{s['deal']:>8.4f}{s['barg']:>8.4f}"
              f"{s['price']:>8.4f}{100*s['quit']:>7.1f}{100*s['over']:>7.1f}{s['ft']:>7.3f}")
    print(f"{'TARGET  RLVR-trained (128x4, paper)':<44}{512:>5}{TARGET['reward']:>+9.4f}"
          f"{TARGET['deal']:>8.4f}{TARGET['barg']:>8.4f}{'0.709':>8}{'-':>7}{'0.1':>7}{'-':>7}")

    base = args.baseline or order[-1]
    if base in data:
        key = lambda x: (x["scenario"]["item_id"], x.get("rollout"))
        B = {key(x): x for x in data[base]}
        rng = np.random.default_rng(0)
        print(f"\npaired vs {base}:")
        for v in order:
            if v == base:
                continue
            A = {key(x): x for x in data[v]}
            c = sorted(set(A) & set(B))
            if not c:
                continue
            d = np.array([A[k]["reward"] - B[k]["reward"] for k in c])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            print(f"  {v:<42}{d.mean():+.4f}  [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]  n={len(c)}")

    print("\n买家报价/预算 按轮次:")
    for v in order:
        tj = offer_traj(data[v])
        print(f"  {v:<42}" + "  ".join(f"r{k}={x:.3f}" for k, x in tj.items()))
    print("\nterminal reason:")
    for v in order:
        c = collections.Counter(x["terminal_reason"] for x in data[v])
        print(f"  {v:<42}{dict(c)}")


if __name__ == "__main__":
    main()
