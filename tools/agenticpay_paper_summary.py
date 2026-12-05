#!/usr/bin/env python
"""Aggregate paper-era AgenticPay runs the way Table 1 / Table 11 of arXiv 2602.06008 report them."""

import argparse
import json
from collections import defaultdict

import numpy as np

PAPER = {  # Table 1 (all 111 tasks) and Table 11 (per task type) for the open-weight rows
    "Qwen3-14B": {"all": (63.9, 58.9, 47.6, 0.793, 0.207, 7.8)},
    "Llama-3.1-8B": {"all": (32.5, 26.3, 25.2, 0.514, 0.486, 15.0)},
}


def scores(summary):
    """(global, seller, buyer, status, rounds); multi-product Task1 reports per product -> mean."""
    if "buyer_score" not in summary and isinstance(summary.get("product_results"), list):
        pr = [x for x in summary["product_results"] if isinstance(x, dict)]
        m = lambda k: float(np.mean([x[k] for x in pr if x.get(k) is not None])) if any(x.get(k) is not None for x in pr) else None
        return m("global_score"), m("seller_score"), m("buyer_score"), summary.get("status"), m("total_rounds")
    return (summary.get("global_score"), summary.get("seller_score"), summary.get("buyer_score"),
            summary.get("status"), summary.get("total_rounds"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="tasks.jsonl files")
    args = ap.parse_args()
    for path in args.runs:
        rows = [json.loads(l) for l in open(path)]
        ok = [r for r in rows if r["returncode"] == 0 and r["summary"]]
        label = rows[0].get("label", path) if rows else path

        def agg(rs):
            sc = [scores(r["summary"]) for r in rs]
            g, s, b = [x[0] for x in sc], [x[1] for x in sc], [x[2] for x in sc]
            st = [str(x[3]) for x in sc]
            rd = [x[4] for x in sc]
            f = lambda v: float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else float("nan")
            return (f(g), f(s), f(b), np.mean([x == "agreed" for x in st]),
                    np.mean([x in ("timeout", "max_rounds_reached") for x in st]), f(rd), len(rs))

        a = agg(ok)
        print(f"== {label}: {len(ok)}/{len(rows)} tasks completed")
        print(f"   ours : Global {a[0]:.1f}  Seller {a[1]:.1f}  Buyer {a[2]:.1f}  deal {a[3]:.1%}  timeout {a[4]:.1%}  rounds {a[5]:.1f}")
        if label in PAPER:
            p = PAPER[label]["all"]
            print(f"   paper: Global {p[0]:.1f}  Seller {p[1]:.1f}  Buyer {p[2]:.1f}  deal {p[3]:.1%}  timeout {p[4]:.1%}  rounds {p[5]:.1f}")
        fam = defaultdict(list)
        for r in ok:
            fam[r["family"]].append(r)
        for k in sorted(fam):
            v = agg(fam[k])
            print(f"   {k:44s} n={v[6]:3d} G {v[0]:5.1f} S {v[1]:5.1f} B {v[2]:5.1f} deal {v[3]:.0%} rounds {v[5]:.1f}")
        print("   statuses:", dict(sorted(defaultdict(int, {s: sum(str(r['summary'].get('status')) == s for r in ok)
                                                          for s in {str(r['summary'].get('status')) for r in ok}}).items())))


if __name__ == "__main__":
    main()
