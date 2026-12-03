#!/usr/bin/env python
"""Fit the paper-era AgenticPay seller model from native self-play traces, leave-one-scenario-out.

For every seller call in the traces we know: the seller's hidden minimum m, the
buyer's price x_t it is answering, its own previous price, its new price s_t,
and the round.  From these we fit
  * the prior over r = m / L (L = list price shown to the buyer),
  * P(seller repeats x_t | y = (x_t - m)/(s_prev - m), round) for x_t >= m,
  * the rate of agreeing below the minimum, and of asking below it.
One parameter file per held-out scenario group (s1..s10, basic): the evaluated
task's own scenario never contributes to the model used on it.
"""

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.agenticpay_paper import T_MAX, list_price, scenario_group  # noqa: E402

EDGES = np.concatenate([np.arange(0.0, 1.5001, 0.05), [3.0]])


def load(trace_dirs):
    rows, mins = [], {}
    paths = [p for d in (trace_dirs if isinstance(trace_dirs, (list, tuple)) else [trace_dirs])
             for p in glob.glob(f"{d}/*.jsonl")]
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r["role"] != "seller" or r["limit"] is None:
                continue
            L = r.get("list_price") or list_price(r["product_info"])
            if not L:
                continue
            m = float(r["limit"])
            mins[(path, r["task"], r["agent_id"])] = (m / L, scenario_group(r["task"]))
            hist = r.get("hist") or []
            buyer = [h for h in hist if h[0] == "buyer" and h[2] is not None]
            seller = [h for h in hist if h[0] == "seller" and h[2] is not None]
            if not buyer or not seller or r["price"] is None:
                continue
            x, ask, s = buyer[-1][2], seller[-1][2], r["price"]
            rows.append({"group": scenario_group(r["task"]), "task": r["task"], "m": m, "L": L, "x": x,
                         "ask": ask, "s": s, "t": int(r["round"] or 0), "agree": abs(s - x) < 1e-6})
    return rows, mins


def fit(rows, mins):
    from framework.bpg.agenticpay_paper import DELTA_EDGES, ROUND_BUCKETS, _bucket
    rate = lambda xs: float((sum(xs) + 0.5) / (len(xs) + 1))
    eq = [r["agree"] for r in rows if abs(r["x"] - r["ask"]) < 1e-6]
    above = [r["agree"] for r in rows if r["x"] > r["ask"] + 1e-6]
    below = [r for r in rows if r["x"] < r["ask"] - 1e-6]
    below_ok = [r for r in below if r["x"] >= r["m"] - 1e-6]
    below_min = [r["agree"] for r in below if r["x"] < r["m"] - 1e-6]
    p_below = [rate([r["agree"] for r in below_ok if _bucket(r["t"]) == b]) for b in range(len(ROUND_BUCKETS))]
    dens, means = [], []
    for b in range(len(ROUND_BUCKETS)):
        ds = [(r["ask"] - r["s"]) / max(r["ask"] - max(r["x"], r["m"]), 1e-6)
              for r in rows if not r["agree"] and _bucket(r["t"]) == b and r["x"] <= r["ask"] + 1e-6]
        ds = np.clip(ds, DELTA_EDGES[0], DELTA_EDGES[-1] - 1e-9)
        c, _ = np.histogram(ds, bins=DELTA_EDGES)
        pr = (c + 0.5) / (c.sum() + 0.5 * len(c))
        dens.append((pr / np.diff(DELTA_EDGES)).tolist())
        means.append(float(np.clip(np.mean(ds), 0, 1)) if len(ds) else 0.1)
    ratios = [v[0] for v in mins.values()]
    counts, _ = np.histogram(np.clip(ratios, EDGES[0], EDGES[-1] - 1e-9), bins=EDGES)
    pd = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))
    return {
        "prior_edges": EDGES.tolist(), "prior_density": pd.tolist(),
        "p_agree_equal": rate(eq), "p_agree_above": rate(above), "p_agree_below_by_round": p_below,
        "p_agree_below_min": rate(below_min), "delta_density_by_round": dens, "delta_mean_by_round": means,
        "ask_below_min_rate": rate([r["s"] < r["m"] - 1e-6 for r in rows]),
        "meta": {"seller_turns": len(rows), "equal": len(eq), "above": len(above), "below": len(below_ok),
                 "below_min": len(below_min), "sellers": len(mins),
                 "r_quantiles": np.quantile(ratios, [0.1, 0.5, 0.9]).round(3).tolist() if ratios else None},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", default=["runs/agenticpay_paper/native_14b_traced/traces"])
    ap.add_argument("--out", default="checkpoints/bpg/agenticpay_paper")
    args = ap.parse_args()
    rows, mins = load(args.traces)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    groups = sorted({r["group"] for r in rows} | {g for _, g in mins.values()})
    full = fit(rows, mins)
    (out / "seller_model_all.json").write_text(json.dumps(full, indent=1))
    print("all:", full["meta"], "p_equal %.2f p_above %.2f p_below %s p_below_min %.2f delta_mean %s ask<min %.3f" % (
        full["p_agree_equal"], full["p_agree_above"], np.round(full["p_agree_below_by_round"], 3),
        full["p_agree_below_min"], np.round(full["delta_mean_by_round"], 2), full["ask_below_min_rate"]))
    for g in groups:
        blob = fit([r for r in rows if r["group"] != g], {k: v for k, v in mins.items() if v[1] != g})
        blob["meta"]["held_out_group"] = g
        (out / f"seller_model_heldout_{g}.json").write_text(json.dumps(blob, indent=1))
        print(f"held out {g:6s}: turns {blob['meta']['seller_turns']:5d} p_equal {blob['p_agree_equal']:.2f} "
              f"delta_mean {np.round(blob['delta_mean_by_round'], 2)} r_q50 {blob['meta']['r_quantiles'][1]}")


if __name__ == "__main__":
    main()
