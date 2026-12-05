#!/usr/bin/env python
"""Which seller-model refit for NegotiationArena?  Cross-validation on the training sellers only (never test runs).

Candidates: the Simple_Env fit data + Arena games with weight 20 (the 09-30 persona-refit default), with weight 100,
and Arena games alone.  The 64 training sellers are split into 4 folds by seller; each fold's games are scored with
models fitted without them: next seller action log loss, and the r-marginal (action + counter evidence, no language
channel) after the opening ask and at the end of the game: |median error|, CRPS, 80% coverage; by cost band.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.belief import BeliefConfig, GridBelief, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import iter_simple_env  # noqa: E402
from framework.bpg.seller_model import ABOVE_CLASSES, GRID, Context, SellerResponseModel  # noqa: E402
from framework.reservation_belief import ScenarioCostPrior  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
BASE = Path("checkpoints/bpg/simple_first128_v2b")


def main():
    test_items = {json.loads(l)["item_id"] for l in open(TEST) if l.strip()}
    base = [e for e in iter_simple_env() if e.item_id not in test_items]
    base += [e for e in iter_simple_env(["runs/bpg/onpolicy_fitpool256_v2a"]) if e.item_id not in test_items]
    arena = list(iter_simple_env(["runs/arena_repeated_collect/simple"]))
    seller = {e.item_id: int(e.item_id.split("|run")[1].split("|")[0]) for e in arena}
    fold = {e.item_id: seller[e.item_id] % 4 for e in arena}
    cfg = BeliefConfig.from_dict(json.loads((BASE / "belief_config.json").read_text())["config"])
    prior = ScenarioCostPrior(BASE / "scenario_cost_prior.json")
    inter = SellerResponseModel.load(BASE / "seller_model.pkl").uses_interactions
    configs = {"mixed_w20": (True, 20), "mixed_w100": (True, 100), "arena_only": (False, 1)}
    res = {c: defaultdict(list) for c in configs}
    for f in range(4):
        train = [e for e in arena if fold[e.item_id] != f]
        held = [e for e in arena if fold[e.item_id] == f]
        for name, (with_base, w) in configs.items():
            sm = SellerResponseModel(interactions=inter).fit((base if with_base else []) + train * w)
            for e in held:
                rt = e.seller_reservation / e.budget
                band = "low" if rt < 0.6 else ("mid" if rt < 0.8 else "high")
                b = GridBelief(gaussian_prior(prior.mean(e.list_price, e.category), prior.residual_sd), sm, None, config=cfg)
                for i, resp in enumerate(e.responses):
                    if i > 0:
                        p = b.posterior @ np.stack([sm.action_probs(Context.from_response(resp, e))[a] for a in ABOVE_CLASSES], 1)
                        res[name]["logloss"].append(-np.log(max(p[ABOVE_CLASSES.index(resp.action)], 1e-9)))
                    b.observe(resp, e, None)
                    cdf = np.cumsum(b.posterior)
                    q = lambda x: float(np.interp(x, cdf, GRID))
                    tag = "open" if i == 0 else None
                    if tag:
                        res[name][f"abs_{tag}_{band}"].append(abs(q(.5) - rt))
                res[name][f"abs_end_{band}"].append(abs(q(.5) - rt))
                res[name]["crps_end"].append(float(np.sum((cdf - (GRID >= rt)) ** 2) * (GRID[1] - GRID[0])))
                res[name]["cover_end"].append(q(.1) <= rt <= q(.9))
            print(f"fold {f} {name} done", flush=True)
    out = {c: {k: round(float(np.mean(v)), 4) for k, v in sorted(m.items())} for c, m in res.items()}
    print(json.dumps(out, indent=1))
    Path("runs/arena_repeated/refit_cv.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
