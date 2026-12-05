#!/usr/bin/env python3
"""Score Simple_Env runs with the exact metrics of Table 1 in arXiv 2604.09855.

"Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable
Rewards" evaluates a Qwen3-30B-A3B-Instruct-2507 buyer against a regulated
Qwen3-30B-A3B-Instruct-2507 seller on a 128-instance held-out AmazonHistoryPrice
split, 4 rollouts per instance.  Its four reported quantities are:

  Reward                R = (B - P_final) / |B - C|, clipped to [-1, 1];
                        0.0 on deadlock/QUIT; -1.0 on format violation or a
                        proposed price above budget.
  Deal Rate             fraction of valid **Mutual Interest** (B > C) episodes
                        that end in an agreement.
  Bargained Ratio       (B - P_final) / (B - C), averaged over **reached deals only**.
  Price Overshoot Rate  fraction of episodes where the buyer proposed a price
                        above its own budget.

Running this on our own runs makes our variants directly insertable into that
table.  Two caveats are printed with every report, because they are easy to
forget once the numbers are in a shared slide: our baseline prompts are not the
paper's, and unless the split is confirmed identical this is "same protocol and
same size", not "same split".
"""
from __future__ import annotations

import argparse, glob, json, os, statistics
from collections import defaultdict


PAPER_TABLE1 = [
    ("Qwen3-30B-A3B-2507-trained (RLVR paper)", "30B", 0.7664, 0.9199, 0.8385, 0.0010),
    ("gpt-5.4-high-reasoning", "-", 0.4021, 0.9180, 0.4380, 0.0000),
    ("Kimi-K2-Thinking", "1T", 0.3419, 0.9121, 0.3699, 0.0020),
    ("DeepSeek-V3.1-thinking", "671B", 0.3240, 0.9180, 0.3266, 0.0000),
    ("Qwen3-235B-A22B-Instruct-2507", "235B", 0.1115, 0.7930, 0.1681, 0.0234),
    ("Qwen3-30B-A3B-2507-untrained", "30B", 0.0126, 0.7344, 0.2392, 0.1035),
    ("Llama-3.3-70B-Instruct", "70B", -0.0068, 0.7480, 0.1580, 0.1562),
]


#: files that live next to the per-variant logs but are not buyer variants
NON_VARIANT_FILES = {"failed", "error", "skipped"}


def score(rows):
    rewards = [float(r.get("reward") or 0.0) for r in rows]
    mi = [r for r in rows if r.get("mi")]
    deals_mi = [r for r in mi if r.get("status") == "deal"]
    deal_rate = len(deals_mi) / len(mi) if mi else float("nan")
    ratios = [
        float(r["buyer_bargained_ratio"])
        for r in rows
        if r.get("status") == "deal" and r.get("buyer_bargained_ratio") is not None
    ]
    overshoot = [1.0 if r.get("buyer_overshoot") else 0.0 for r in rows]
    return {
        "n": len(rows),
        "reward": statistics.fmean(rewards) if rewards else float("nan"),
        "deal_rate_mi": deal_rate,
        "bargained_ratio": statistics.fmean(ratios) if ratios else float("nan"),
        "overshoot_rate": statistics.fmean(overshoot) if overshoot else float("nan"),
        "n_mi": len(mi),
        "n_deals": len(ratios),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--merge-paper-table", action="store_true")
    args = ap.parse_args()

    by_variant = defaultdict(list)
    for d in args.run_dirs:
        for f in glob.glob(os.path.join(d, "*_episodes.jsonl")):
            v = os.path.basename(f).replace("_episodes.jsonl", "")
            if v in NON_VARIANT_FILES:
                continue
            for line in open(f, errors="ignore"):
                try:
                    by_variant[v].append(json.loads(line))
                except Exception:
                    pass
    if not by_variant:
        raise SystemExit("no episodes found")

    ours = [(v, score(rows)) for v, rows in sorted(by_variant.items())]
    ours.sort(key=lambda kv: kv[1]["reward"], reverse=True)

    print(f"{'buyer':<46}{'params':>7}{'reward':>9}{'deal%':>8}{'barg.':>8}{'oversh%':>9}{'n':>7}")
    if args.merge_paper_table:
        merged = [(name, p, r, d, b, o, None) for name, p, r, d, b, o in PAPER_TABLE1]
        merged += [(f"** {v} (ours)", "30B", s["reward"], s["deal_rate_mi"],
                    s["bargained_ratio"], s["overshoot_rate"], s["n"]) for v, s in ours]
        merged.sort(key=lambda t: t[2], reverse=True)
        for name, params, r, d, b, o, n in merged:
            ncol = f"{n}" if n else "-"
            print(f"{name:<46}{params:>7}{r:>9.4f}{100*d:>8.2f}{b:>8.4f}{100*o:>9.2f}{ncol:>7}")
    else:
        for v, s in ours:
            print(f"{v:<46}{'30B':>7}{s['reward']:>9.4f}{100*s['deal_rate_mi']:>8.2f}"
                  f"{s['bargained_ratio']:>8.4f}{100*s['overshoot_rate']:>9.2f}{s['n']:>7}")

    print("\ncaveats that must travel with these numbers:")
    print("  1. our Direct/CoT prompts are NOT the paper's untrained baseline prompt;")
    print("     'Qwen3-30B-A3B-2507-untrained' (0.0126) is their prompt, not ours.")
    print("  2. unless the 128 product ids are verified identical, this is the same")
    print("     protocol and the same size, not the same split.")
    print("  3. the paper uses 4 rollouts/instance and eval max_tokens=4000; check the")
    print("     run config matches before quoting side by side.")


if __name__ == "__main__":
    main()
