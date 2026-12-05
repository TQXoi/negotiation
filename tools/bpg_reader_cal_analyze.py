#!/usr/bin/env python
"""Analysis of the online reader + calibration test (tools/bpg_reader_cal_run.py).

Per arm: mean reward, belief pinball loss at the buyer's decisions (10/50/90% quantiles vs true r, as in E1),
80% coverage at decisions, walk-away rate.  Paired by item, bootstrap 95% CI, against bpgF_dt.  Each arm's reward is
also compared with what the E1 noisy-oracle line predicts at its belief accuracy (reward = 0.675 - 2.16 x pinball).
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = ["bpgF_dt", "bpgF_dt_reader", "bpgF_dt_cal", "bpgF_dt_reader_cal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/bpg/reader_cal/online")
    ap.add_argument("--out", default="runs/bpg/reader_cal/online_report.json")
    a = ap.parse_args()
    rew, pin, cov = (defaultdict(lambda: defaultdict(list)) for _ in range(3))
    walk = defaultdict(list)
    for path in glob.glob(f"{a.dir}/*_episodes.jsonl"):
        arm = Path(path).name.replace("_episodes.jsonl", "")
        if arm == "failed":
            continue
        for line in open(path):
            e = json.loads(line)
            sc = e["scenario"]; item, r = sc["item_id"], sc["seller_cost"] / sc["buyer_budget"]
            rew[arm][item].append(e["reward"]); walk[arm].append(e["status"] == "walk_away")
            for tr in e.get("framework_trace") or []:
                b = ((tr or {}).get("bpg") or {}).get("belief") or {}
                if all(k in b for k in ("q10", "q50", "q90")):
                    qs = [(.1, b["q10"]), (.5, b["q50"]), (.9, b["q90"])]
                    pin[arm][item].append(float(np.mean([max(al * (r - q), (al - 1) * (r - q)) for al, q in qs])))
                    cov[arm][item].append(float(b["q10"] <= r <= b["q90"]))
    arms = [x for x in ORDER if x in rew]
    items = sorted(set.intersection(*[set(rew[x]) for x in arms]))
    rng = np.random.default_rng(0)
    rep = {"items": len(items), "arms": {}}

    def boot(d):
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]

    for x in arms:
        rw = float(np.mean([np.mean(rew[x][i]) for i in items]))
        pb = float(np.mean([np.mean(pin[x][i]) for i in items if pin[x][i]]))
        cv = float(np.mean([np.mean(cov[x][i]) for i in items if cov[x][i]]))
        rep["arms"][x] = {"reward": round(rw, 4), "belief_pinball": round(pb, 4), "cover80": round(cv, 3),
                          "walk_rate": round(float(np.mean(walk[x])), 3), "e1_line_reward": round(0.675 - 2.16 * pb, 4)}
        print(f"   {x:20s} reward {rw:.3f}  pinball {pb:.4f}  cover80 {cv:.3f}  walk {np.mean(walk[x]):.3f}  E1 line predicts {0.675 - 2.16 * pb:.3f}")
    for x in arms[1:]:
        dp = np.array([np.mean(pin[x][i]) - np.mean(pin["bpgF_dt"][i]) for i in items if pin[x][i] and pin["bpgF_dt"][i]])
        dr = np.array([np.mean(rew[x][i]) - np.mean(rew["bpgF_dt"][i]) for i in items])
        rep[f"{x}-bpgF_dt"] = {"pinball": boot(dp), "reward": boot(dr)}
        print(f"   {x} - bpgF_dt: pinball {rep[f'{x}-bpgF_dt']['pinball']}  reward {rep[f'{x}-bpgF_dt']['reward']}")
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
