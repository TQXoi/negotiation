#!/usr/bin/env python
"""Analysis of the multi-seller test (tools/ms_run.py).

Per arm: reward, deal rate, savings ratio on deals, deal with the cheapest seller, deal tier, sellers engaged, messages
used, violations and their kinds.  Paired by item (mean over the rollouts), bootstrap 95% CI.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ORDER = ["ms_mono", "ms_og", "ms_cano", "ms_bpg_indep", "ms_bpg_joint"]
PRIMARY = [("ms_bpg_joint", "ms_bpg_indep"), ("ms_bpg_joint", "ms_og")]
SECONDARY = [("ms_bpg_joint", "ms_mono"), ("ms_bpg_joint", "ms_cano"), ("ms_bpg_indep", "ms_og"),
             ("ms_og", "ms_mono"), ("ms_cano", "ms_og")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/bpg/multi_seller/episodes")
    ap.add_argument("--out", default="runs/bpg/multi_seller/report.json")
    a = ap.parse_args()
    rew = defaultdict(lambda: defaultdict(list))
    st = defaultdict(lambda: defaultdict(list))
    reasons = defaultdict(Counter)
    for path in sorted(Path(a.dir).glob("*_episodes.jsonl")):
        if path.name.startswith("failed"):
            continue
        for line in open(path):
            e = json.loads(line)
            arm = e["arm"]
            rew[arm][e["scenario"]["item_id"]].append(e["reward"])
            s = st[arm]
            s["deal"].append(e["status"] == "deal")
            s["violation"].append(e["status"] == "violation")
            s["cheapest"].append(bool(e["deal_with_cheapest"]))
            s["engaged"].append(e["sellers_engaged"])
            s["msgs"].append(e["msgs_used"])
            if e["status"] == "deal":
                B = e["scenario"]["buyer_budget"]
                s["savings_on_deals"].append((B - e["final_price"]) / B)
                s["reward_on_deals"].append(e["reward"])
                s[f"tier{e['deal_tier']}_of_deals"].append(1)
            reasons[arm][e["terminal_reason"]] += 1
    arms = [x for x in ORDER if x in rew]
    items = sorted(set.intersection(*[set(rew[x]) for x in arms]))
    rng = np.random.default_rng(0)
    rep = {"items": len(items), "arms": {}, "contrasts": {}}

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]

    for x in arms:
        s = st[x]
        n_deals = max(1, sum(s["deal"]))
        row = {"reward": round(float(np.mean([np.mean(rew[x][i]) for i in items])), 4),
               "games": int(sum(len(rew[x][i]) for i in items))}
        for k in ("deal", "violation", "cheapest", "engaged", "msgs", "savings_on_deals", "reward_on_deals"):
            if s[k]:
                row[k] = round(float(np.mean(s[k])), 3)
        for t in range(3):
            row[f"deal_tier{t}"] = round(len(s[f"tier{t}_of_deals"]) / n_deals, 3)
        row["end"] = dict(reasons[x])
        rep["arms"][x] = row
        print(f"   {x:13s} " + "  ".join(f"{k} {v}" for k, v in row.items()))
    for tag, pairs in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for p, q in pairs:
            if p in rew and q in rew:
                d = np.array([np.mean(rew[p][i]) - np.mean(rew[q][i]) for i in items])
                rep["contrasts"][f"{p}-{q}"] = {"kind": tag, "reward": boot(d)}
                print(f"   [{tag}] {p} - {q}: {rep['contrasts'][f'{p}-{q}']['reward']}")
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
