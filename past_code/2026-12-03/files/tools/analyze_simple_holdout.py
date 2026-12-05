#!/usr/bin/env python3
"""Compare buyer variants on a Simple/AmazonHistoryPrice held-out split.

Reports the official buyer reward with scenario-clustered paired bootstrap CIs,
the deal/quit/timeout decomposition, and -- for Opponent Simulation -- the
inference cost and the calibration of its own simulated reward predictions
against realized outcomes.  OS predicts a focal reward per candidate before
acting, so its rollout evaluator can be scored exactly like any other
probabilistic forecaster instead of being assumed accurate.
"""
from __future__ import annotations

import argparse, collections, glob, json, os, statistics
import numpy as np


def load(run_dirs):
    res = collections.defaultdict(dict)
    for d in run_dirs:
        for f in glob.glob(os.path.join(d, "*_episodes.jsonl")):
            v = os.path.basename(f).replace("_episodes.jsonl", "")
            for line in open(f, errors="ignore"):
                try:
                    ep = json.loads(line)
                except Exception:
                    continue
                sid = ep.get("scenario", {}).get("item_id")
                if sid:
                    res[v][sid] = ep
    return res


def paired_ci(res, a, b, common, n=4000, seed=0):
    d = np.array([res[a][s]["reward"] - res[b][s]["reward"] for s in common])
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def os_cost_and_calibration(res, variant, common):
    calls, lat, pred, actual = [], [], [], []
    for s in common:
        ep = res[variant][s]
        for tr in ep.get("framework_trace") or []:
            info = (tr or {}).get("opponent_simulation")
            if not info:
                continue
            calls.append(info.get("model_calls", 0))
            lat.append(info.get("latency_seconds", 0.0))
            best = max(
                (e for e in info.get("evaluations", [])),
                key=lambda e: e.get("predicted_buyer_reward", 0.0),
                default=None,
            )
            if best is not None:
                pred.append(float(best.get("predicted_buyer_reward", 0.0)))
                actual.append(float(ep.get("reward", 0.0)))
    return calls, lat, pred, actual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--reference", default=None, help="variant used as the comparison base")
    args = ap.parse_args()

    res = load(args.run_dirs)
    if not res:
        raise SystemExit("no episodes found")
    common = sorted(set.intersection(*(set(v) for v in res.values())))
    print(f"variants: {len(res)}   scenarios completed by all: {len(common)}\n")
    rows = []
    for v in sorted(res):
        r = [res[v][s]["reward"] for s in common]
        st = [res[v][s]["status"] for s in common]
        tr = [res[v][s]["terminal_reason"] for s in common]
        rows.append((statistics.fmean(r), v, st, tr))
    rows.sort(reverse=True)
    print(f"{'variant':<40}{'reward':>9}{'deal%':>8}{'quit%':>8}{'timeout%':>10}{'invalid%':>10}")
    for mean, v, st, tr in rows:
        n = len(st)
        print(f"{v:<40}{mean:>9.4f}"
              f"{100*sum(x=='deal' for x in st)/n:>8.1f}"
              f"{100*sum(x in ('seller_quit','buyer_quit') for x in tr)/n:>8.1f}"
              f"{100*sum(x=='max_turns' for x in tr)/n:>10.1f}"
              f"{100*sum(x=='invalid' for x in st)/n:>10.1f}")

    ref = args.reference or rows[0][1]
    print(f"\npaired scenario-clustered bootstrap vs {ref}:")
    for _, v, _, _ in rows:
        if v == ref:
            continue
        m, lo, hi = paired_ci(res, ref, v, common)
        print(f"  {ref} − {v:<34} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    for v in res:
        if "opponent_simulation" not in v:
            continue
        calls, lat, pred, actual = os_cost_and_calibration(res, v, common)
        if not calls:
            continue
        print(f"\n{v} inference cost: decisions={len(calls)} "
              f"mean model_calls/decision={statistics.fmean(calls):.2f} "
              f"mean latency={statistics.fmean(lat):.2f}s")
        if pred:
            p = np.array(pred); a = np.array(actual)
            print(f"  rollout evaluator calibration: n={len(p)} "
                  f"mean predicted focal reward={p.mean():.4f} vs realized={a.mean():.4f} "
                  f"(ratio {p.mean()/max(1e-9,a.mean()):.2f}x)  MAE={np.abs(p-a).mean():.4f}  "
                  f"corr={np.corrcoef(p,a)[0,1]:.3f}")


if __name__ == "__main__":
    main()
