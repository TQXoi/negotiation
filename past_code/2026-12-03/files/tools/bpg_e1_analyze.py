#!/usr/bin/env python
"""Analysis of E1 (tools/bpg_e1_dose_response.py; pre-registered in docs/shared/2026-10-07_E1E4_设计_CN.md).

Per arm: mean reward (first-128 x 4), walk-away rate, and belief accuracy at the buyer's decisions, measured the same
way for every arm: the mean pinball loss of the belief's 10/50/90% quantiles against the true r = cost / budget.
Primary: within the noisy-oracle family (sigma = 0.01 oracle, 0.05, 0.10, 0.20), the per-item slope of reward on
log2(sigma); bootstrap over items.  Secondary: where the real beliefs sit on that curve, and paired differences.
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SIGMA = {"bpgF_dt_oracle": 0.01, "bpgF_dt_noisy05": 0.05, "bpgF_dt_noisy10": 0.10, "bpgF_dt_noisy20": 0.20}
ORDER = ["bpgF_dt_frozen", "bpgF_dt_action_only", "bpgF_dt", "bpgF_dt_noisy20", "bpgF_dt_noisy10", "bpgF_dt_noisy05",
         "bpgF_dt_oracle"]


def pinball(qs, r):
    return float(np.mean([max(a * (r - q), (a - 1) * (r - q)) for a, q in qs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/bpg/e1_dose_response")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    reward = defaultdict(lambda: defaultdict(list))
    walk = defaultdict(list)
    acc = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(f"{a.dir}/*_episodes.jsonl"):
        arm = Path(path).name.replace("_episodes.jsonl", "")
        if arm == "failed":                     # failed attempts (retried); not a variant
            continue
        for line in open(path):
            e = json.loads(line)
            sc = e["scenario"]
            item, r_true = sc["item_id"], sc["seller_cost"] / sc["buyer_budget"]
            reward[arm][item].append(e["reward"])
            walk[arm].append(e["status"] == "walk_away")
            for tr in e.get("framework_trace") or []:
                b = ((tr or {}).get("bpg") or {}).get("belief") or {}
                if all(k in b for k in ("q10", "q50", "q90")):
                    acc[arm][item].append(pinball([(.1, b["q10"]), (.5, b["q50"]), (.9, b["q90"])], r_true))
    arms = [x for x in ORDER if x in reward]
    items = sorted(set.intersection(*[set(reward[x]) for x in arms]))
    rng = np.random.default_rng(0)
    rep = {"items": len(items), "arms": {}}
    print(f"{len(items)} items common to all arms")
    for x in arms:
        rw = np.mean([np.mean(reward[x][i]) for i in items])
        ql = np.mean([np.mean(acc[x][i]) for i in items if acc[x][i]]) if any(acc[x][i] for i in items) else float("nan")
        rep["arms"][x] = {"reward": round(float(rw), 4), "belief_pinball": round(float(ql), 4),
                          "walk_rate": round(float(np.mean(walk[x])), 3), "games": sum(len(reward[x][i]) for i in items)}
        print(f"   {x:22s} reward {rw:.3f}  belief pinball {ql:.4f}  walk {np.mean(walk[x]):.3f}")

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]

    fam = [x for x in SIGMA if x in reward]
    if len(fam) >= 3:
        ls = np.log2([SIGMA[x] for x in fam])
        slopes = []
        for i in items:
            y = np.array([np.mean(reward[x][i]) for x in fam])
            slopes.append(np.polyfit(ls, y, 1)[0])
        rep["primary_slope_per_doubling_sigma"] = boot(np.array(slopes))
        print("== primary: reward change per doubling of sigma (noisy-oracle family):", rep["primary_slope_per_doubling_sigma"])
    for x, y in (("bpgF_dt_oracle", "bpgF_dt_frozen"), ("bpgF_dt", "bpgF_dt_frozen"), ("bpgF_dt", "bpgF_dt_action_only"),
                 ("bpgF_dt_oracle", "bpgF_dt"), ("bpgF_dt_noisy05", "bpgF_dt"), ("bpgF_dt_noisy10", "bpgF_dt"),
                 ("bpgF_dt_noisy20", "bpgF_dt"), ("bpgF_dt_oracle", "bpgF_dt_noisy20")):
        if x in reward and y in reward:
            d = np.array([np.mean(reward[x][i]) - np.mean(reward[y][i]) for i in items])
            rep[f"{x}-{y}"] = boot(d)
            print(f"   {x} - {y}: {rep[f'{x}-{y}']}")
    # where the real beliefs sit on the noisy-oracle curve (interpolated in belief pinball loss)
    if len(fam) >= 3:
        cx = np.array([rep["arms"][x]["belief_pinball"] for x in fam]); cy = np.array([rep["arms"][x]["reward"] for x in fam])
        o = np.argsort(cx)
        for x in ("bpgF_dt_frozen", "bpgF_dt_action_only", "bpgF_dt"):
            if x in rep["arms"]:
                pred = float(np.interp(rep["arms"][x]["belief_pinball"], cx[o], cy[o]))
                rep["arms"][x]["curve_predicted_reward"] = round(pred, 4)
                print(f"   {x:22s} curve predicts {pred:.3f} at its belief accuracy; actual {rep['arms'][x]['reward']:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
