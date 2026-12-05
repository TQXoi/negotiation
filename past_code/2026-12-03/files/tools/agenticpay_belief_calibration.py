#!/usr/bin/env python
"""Per-turn calibration of the AgenticPay (paper version) belief, leave-one-scenario-group-out.

Design and pre-registered criteria: docs/shared/2026-10-09_读话模块与后期校准_设计_CN.md.
Every seller turn in the traced runs gives a snapshot of one buyer-seller thread with the seller's true minimum m.
The per-thread posterior over m / L (agenticpay_paper.posterior, v1 seller model of the held-out group) is tempered,
p_beta ∝ prior * (posterior / prior)^beta, with one beta per bucket of seller messages seen (1, 2, 3, 4-5, 6+).
For every scenario group, beta is chosen on the other groups (mean CRPS) and evaluated on the group itself.
Writes checkpoints/bpg/agenticpay_calibration/beta_heldout_{group}.json and report.json.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.agenticpay_paper import R_GRID, SellerModel, list_price, posterior, scenario_group, thread_pairs  # noqa: E402

TRACES = (["runs/agenticpay_paper/native_14b_traced/traces", "runs/agenticpay_paper/bpg_v0_14b/traces"]
          + sorted(glob.glob("runs/agenticpay_paper/joint/*_rep*/traces")) + sorted(glob.glob("runs/agenticpay_paper/joint2/*_rep*/traces"))
          + sorted(glob.glob("runs/agenticpay_paper/e4/*_rep*/traces")))
ART = Path("checkpoints/bpg/agenticpay_paper_v1")
OUT = Path("checkpoints/bpg/agenticpay_calibration")
BUCKETS = ["1", "2", "3", "4-5", "6+"]
BETAS = [round(b, 2) for b in np.arange(0.2, 1.51, 0.1)]
CELL = R_GRID[1] - R_GRID[0]


def bucket(k: int) -> str:
    return "1" if k <= 1 else "2" if k == 2 else "3" if k == 3 else "4-5" if k <= 5 else "6+"


def tag(role, p):
    return f"### {'BUYER' if role == 'buyer' else 'SELLER'}_PRICE(${p}) ###" if p is not None else ""


def snapshots():
    models = {}
    out = []
    for d in TRACES:
        for path in glob.glob(f"{d}/*.jsonl"):
            for line in open(path):
                r = json.loads(line)
                if r["role"] != "seller" or r["limit"] is None or r["price"] is None:
                    continue
                L = r.get("list_price") or list_price(r["product_info"])
                if not L:
                    continue
                hist = [{"role": h[0], "round": h[1], "content": tag(h[0], h[2])} for h in (r.get("hist") or [])]
                hist.append({"role": "seller", "round": int(r["round"] or 0), "content": tag("seller", r["price"])})
                k = len(thread_pairs(hist))
                if k == 0:
                    continue
                g = scenario_group(r["task"])
                if g not in models:
                    models[g] = SellerModel(json.loads((ART / f"seller_model_heldout_{g}.json").read_text()))
                p, _ = posterior(models[g], L, hist)
                out.append({"g": g, "b": bucket(k), "truth": r["limit"] / L, "lp0": np.log(models[g].prior()),
                            "lp": np.log(np.maximum(p, 1e-300))})
    return out


def temper(s, beta):
    lp = s["lp0"] + beta * (s["lp"] - s["lp0"])
    q = np.exp(lp - lp.max())
    return q / q.sum()


def scores(p, r):
    cdf = np.cumsum(p)
    q = lambda a: float(np.interp(a, cdf, R_GRID))
    return {"crps": float(np.sum((cdf - (R_GRID >= r)) ** 2) * CELL), "cover80": float(q(.1) <= r <= q(.9)),
            "pinball": float(np.mean([max(a * (r - q(a)), (a - 1) * (r - q(a))) for a in (.1, .5, .9)]))}


def main():
    S = snapshots()
    groups = sorted({s["g"] for s in S})
    print(json.dumps({"snapshots": len(S), "groups": groups, "by_bucket": {b: sum(s["b"] == b for s in S) for b in BUCKETS}}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    held = defaultdict(lambda: defaultdict(list))        # bucket -> metric -> values, for raw and calibrated
    for g in groups:
        betas = {}
        for b in BUCKETS:
            tr = [s for s in S if s["g"] != g and s["b"] == b]
            if len(tr) < 30:
                betas[b] = 1.0
                continue
            sc = {beta: np.mean([scores(temper(s, beta), s["truth"])["crps"] for s in tr]) for beta in BETAS}
            betas[b] = min(sc, key=sc.get)
        (OUT / f"beta_heldout_{g}.json").write_text(json.dumps({"held_out_group": g, "beta": betas, "grid": BETAS}, indent=1))
        for s in S:
            if s["g"] != g:
                continue
            raw, cal = scores(temper(s, 1.0), s["truth"]), scores(temper(s, betas[s["b"]]), s["truth"])
            for m in raw:
                held[s["b"]][f"raw_{m}"].append(raw[m]); held[s["b"]][f"cal_{m}"].append(cal[m])
    rep = {"snapshots": len(S), "held_out_by_bucket": {b: {m: round(float(np.mean(v)), 4) for m, v in held[b].items()} | {"n": len(held[b]["raw_crps"])}
                                                       for b in BUCKETS if held[b]}}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    for b in BUCKETS:
        h = rep["held_out_by_bucket"].get(b)
        if h:
            print(f"   {b:4s} n={h['n']:5d}  cover80 {h['raw_cover80']:.3f} -> {h['cal_cover80']:.3f}   crps {h['raw_crps']:.4f} -> {h['cal_crps']:.4f}"
                  f"   pinball {h['raw_pinball']:.4f} -> {h['cal_pinball']:.4f}")


if __name__ == "__main__":
    main()
