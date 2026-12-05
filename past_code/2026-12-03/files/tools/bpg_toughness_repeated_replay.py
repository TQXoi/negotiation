#!/usr/bin/env python
"""Toughness latent across repeated games: offline replay of the logged R runs (same seller, 20 games in a row).

The belief is carried across the 20 games against the same seller, as the BPG buyer does in R.  1D (r only) and
2D (r and toughness tau, framework/bpg/toughness.py, parameters fitted on training items in
tools/bpg_toughness_eval.py) accumulate the same action + counter evidence.  Scored at the start of each game
(r-marginal CRPS, 80% coverage, median bias) and on every seller reply (next-action log loss).
Logs: BPG in R on first-128 items 0-127 (runs/os_repeated*/bpg_R.jsonl).  Paired by item, bootstrap 95% CI.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.belief import BeliefConfig, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import _episode_from_simple  # noqa: E402
from framework.bpg.seller_model import ABOVE_CLASSES, GRID, Context, SellerResponseModel  # noqa: E402
from framework.bpg.toughness import TAU_GRID, ToughBelief, ToughnessModel  # noqa: E402
from framework.reservation_belief import ScenarioCostPrior  # noqa: E402

ART = Path("checkpoints/bpg/simple_first128_v2b")
LOGS = ["runs/os_repeated/bpg_R.jsonl", "runs/os_repeated_items32_63/bpg_R.jsonl", "runs/os_repeated_items64_127/bpg_R.jsonl"]


def main():
    params = json.loads(Path("runs/bpg/toughness_eval_v2/report.json").read_text())["fit"]["params"]
    base = SellerResponseModel.load(ART / "seller_model.pkl")
    cfg = BeliefConfig.from_dict(json.loads((ART / "belief_config.json").read_text())["config"])
    prior = ScenarioCostPrior(ART / "scenario_cost_prior.json")
    arms = {"1D": ToughnessModel(base, tau_grid=np.array([0.0])), "2D": ToughnessModel(base, params)}
    by_item = defaultdict(list)
    for path in LOGS:
        for i, line in enumerate(open(path)):
            rec = json.loads(line)
            by_item[rec["item"]].append(rec)
    res = {a: defaultdict(lambda: defaultdict(list)) for a in arms}
    tau_by_block = defaultdict(list)
    for item, recs in by_item.items():
        recs = sorted(recs, key=lambda r: r["episode"])
        eps = [_episode_from_simple(r, "replay", r["episode"]) for r in recs]
        r_true = eps[0].seller_reservation / eps[0].budget
        pr = gaussian_prior(prior.mean(eps[0].list_price, eps[0].category), prior.residual_sd)
        for name, model in arms.items():
            b = ToughBelief(pr, model, None, cfg)
            m = res[name][item]
            for t, e in enumerate(eps):
                post = b.posterior
                cdf = np.cumsum(post)
                if t >= 1:
                    blk = "early" if t < 5 else ("late" if t >= 15 else "mid")
                    m[f"crps_{blk}"].append(float(np.sum((cdf - (GRID >= r_true)) ** 2) * (GRID[1] - GRID[0])))
                    m[f"cover_{blk}"].append(float(np.interp(0.1, cdf, GRID) <= r_true <= np.interp(0.9, cdf, GRID)))
                    m[f"bias_{blk}"].append(float(np.interp(0.5, cdf, GRID) - r_true))
                    if name == "2D":
                        tau_by_block[blk].append(float(b.tau_posterior @ TAU_GRID))
                for resp in e.responses:
                    if t >= 1:
                        pred = b.predict_next(Context.from_response(resp, e))
                        m["logloss"].append(-np.log(max(pred[ABOVE_CLASSES.index(resp.action)], 1e-9)))
                    b.observe(resp, e)
    rng = np.random.default_rng(0)
    items = sorted(by_item)
    print(f"{len(items)} items, 20 games each")
    print("posterior mean toughness at game start (2D):", {k: round(float(np.mean(v)), 3) for k, v in tau_by_block.items()})
    for met in ["logloss", "crps_early", "crps_mid", "crps_late", "cover_early", "cover_mid", "cover_late",
                "bias_early", "bias_mid", "bias_late"]:
        a = np.array([np.mean(res["1D"][i][met]) for i in items])
        b2 = np.array([np.mean(res["2D"][i][met]) for i in items])
        d = b2 - a
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
        print(f"  {met:12s} 1D {a.mean():+.4f}  2D {b2.mean():+.4f}  2D-1D {d.mean():+.4f} [{np.quantile(bs,.025):+.4f}, {np.quantile(bs,.975):+.4f}]")


if __name__ == "__main__":
    main()
