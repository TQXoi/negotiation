#!/usr/bin/env python
"""Compare the same arms with and without the private-reasoning leak.

The seller states its hidden cost in 97.7% of its messages and the harness used
to forward the whole message -- ``Thought`` included -- into the opponent's
prompt.  ``Simple_Env/eval.py --redact-private-thought`` closes that, so every
result now needs two columns: the leaky setting, which is the condition the
paper's number was produced under, and the redacted setting, which is the actual
negotiation problem.

Reports per variant and setting: reward, deal rate on mutual-interest scenarios,
bargained ratio, settlement price, walk-away rate, first-turn offer ratio, and
the scenario-paired bootstrap difference between the two settings.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

NON_VARIANT_FILES = {"failed", "error", "skipped"}


def load(run_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(run_dir.glob("*_episodes.jsonl")):
        name = path.name.replace("_episodes.jsonl", "")
        if name in NON_VARIANT_FILES:
            continue
        rows = []
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if rows:
            out[name] = rows
    return out


def summarise(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    mi = [r for r in rows if r.get("mi")]
    deals = [r for r in rows if r.get("status") == "deal"]
    budgets = [r["scenario"]["buyer_budget"] for r in deals]
    return {
        "n": len(rows),
        "reward": float(np.mean([r["reward"] for r in rows])) if rows else float("nan"),
        "deal_mi": float(np.mean([1.0 if r.get("status") == "deal" else 0.0 for r in mi])) if mi else float("nan"),
        "barg": float(np.mean([r["buyer_bargained_ratio"] for r in deals
                              if r.get("buyer_bargained_ratio") is not None])) if deals else float("nan"),
        "price": float(np.mean([r["final_price"] / b for r, b in zip(deals, budgets)])) if deals else float("nan"),
        "walk": float(np.mean([1.0 if r.get("terminal_reason") == "seller_quit" else 0.0 for r in rows])),
        "first": float(np.mean([r["first_turn_offer_ratio"] for r in rows
                               if r.get("first_turn_offer_ratio") is not None])),
        "rounds": float(np.mean([r["rounds"] for r in rows])),
    }


def paired_bootstrap(a: Sequence[Dict[str, Any]], b: Sequence[Dict[str, Any]],
                     draws: int = 4000, seed: int = 0) -> Dict[str, float]:
    """Difference in mean reward, resampling scenarios rather than episodes."""
    by_a = defaultdict(list)
    by_b = defaultdict(list)
    for r in a:
        by_a[r["scenario"]["item_id"]].append(r["reward"])
    for r in b:
        by_b[r["scenario"]["item_id"]].append(r["reward"])
    shared = sorted(set(by_a) & set(by_b))
    if not shared:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_shared": 0}
    diffs = np.array([np.mean(by_a[k]) - np.mean(by_b[k]) for k in shared])
    rng = np.random.default_rng(seed)
    boots = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(draws)])
    return {"delta": float(diffs.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "n_shared": len(shared)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leaky", required=True)
    ap.add_argument("--redacted", required=True)
    ap.add_argument("--reference", type=float, default=0.7664,
                    help="the paper's reported reward, for context only")
    args = ap.parse_args()

    leaky = load(Path(args.leaky))
    redacted = load(Path(args.redacted))
    header = f"{'variant':<44}{'setting':<10}{'n':>4}{'reward':>9}{'dealMI':>8}{'barg':>8}{'price':>8}{'walk%':>7}{'1st':>7}{'轮':>6}"
    print(header)
    print("-" * len(header))
    for name in sorted(set(leaky) | set(redacted)):
        for label, store in (("leaky", leaky), ("redacted", redacted)):
            rows = store.get(name)
            if not rows:
                continue
            s = summarise(rows)
            print(f"{name:<44}{label:<10}{s['n']:>4}{s['reward']:>9.4f}{s['deal_mi']:>8.3f}"
                  f"{s['barg']:>8.4f}{s['price']:>8.4f}{100*s['walk']:>7.1f}{s['first']:>7.3f}{s['rounds']:>6.2f}")
    print(f"\n{'参照：论文 RLVR-trained':<44}{'—':<10}{'—':>4}{args.reference:>9.4f}")

    print("\n配对 bootstrap（按场景重采样）：泄露 − 屏蔽，同一变体")
    for name in sorted(set(leaky) & set(redacted)):
        d = paired_bootstrap(leaky[name], redacted[name])
        print(f"  {name:<44} Δ={d['delta']:+.4f}  [{d['lo']:+.4f}, {d['hi']:+.4f}]  共享场景 {d['n_shared']}")

    print("\n同一 setting 内的两两配对（reward 差）")
    for label, store in (("leaky", leaky), ("redacted", redacted)):
        names = sorted(store)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d = paired_bootstrap(store[names[i]], store[names[j]])
                print(f"  [{label}] {names[i]} − {names[j]}: Δ={d['delta']:+.4f} "
                      f"[{d['lo']:+.4f}, {d['hi']:+.4f}] n={d['n_shared']}")


if __name__ == "__main__":
    main()
