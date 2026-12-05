#!/usr/bin/env python
"""Does seller toughness as a second hidden variable improve the belief?  Offline replay, no new games.

Fit (training items only, true r known):
  * 2D: the toughness tilt (framework/bpg/toughness.py) on top of the current first-128 seller model,
        from the logs, the on-policy games, and the games against the three seller personas on training items;
  * 1D-refit: the same data refitted into the one-variable seller model (to tell "more data" from "new latent").
Score (first-128 test items, logged games against neutral / begging / insulting / unyielding sellers):
  next-seller-action log loss and Brier (accept, walk), and the r-marginal's CRPS and 80% coverage after each
  seller message.  Beliefs use action + counter evidence (the language channel is identical across arms and
  is left out so no LLM is needed).  Paired by item, bootstrap 95% CI.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.belief import BeliefConfig, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import iter_simple_env  # noqa: E402
from framework.bpg.seller_model import ABOVE_CLASSES, GRID, Context, SellerResponseModel  # noqa: E402
from framework.bpg.toughness import TAU_GRID, ToughBelief, ToughnessModel  # noqa: E402
from framework.reservation_belief import ScenarioCostPrior  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
ART = Path("checkpoints/bpg/simple_first128_v2b")
PERSONAS = ["neutral", "begging", "insulting", "unyielding"]


def crps(post, r):
    cdf = np.cumsum(post)
    return float(np.sum((cdf - (GRID >= r)) ** 2) * (GRID[1] - GRID[0]))


def cover(post, r):
    cdf = np.cumsum(post)
    return float(np.interp(0.1, cdf, GRID) <= r <= np.interp(0.9, cdf, GRID))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bpg/toughness_eval")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    test_items = {json.loads(l)["item_id"] for l in open(TEST) if l.strip()}
    base = SellerResponseModel.load(ART / "seller_model.pkl")
    cfg = BeliefConfig.from_dict(json.loads((ART / "belief_config.json").read_text())["config"])
    prior = ScenarioCostPrior(ART / "scenario_cost_prior.json")

    train = [e for e in iter_simple_env() if e.item_id not in test_items]
    train += [e for e in iter_simple_env(["runs/bpg/onpolicy_fitpool256_v2a"]) if e.item_id not in test_items]
    persona_train = [e for e in iter_simple_env([f"runs/bpg/seller_refit/{p}/collect" for p in PERSONAS[1:]])
                     if e.item_id not in test_items]
    print(json.dumps({"train_episodes": len(train), "persona_train_episodes": len(persona_train)}), flush=True)

    # delta = 0 is a stationary point of the marginal likelihood (the tau prior is symmetric), so the fit must
    # start away from it; tau > 0 is anchored as "tougher" (accepts less, rejects/walks more, counters higher).
    best = None
    for x0 in ([-0.5, 0.5, 0.5, 0.5, 0.5, 0.5], [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [-0.3, 0.3, 0.3, 0.3, 0.3, 0.0]):
        cand = ToughnessModel(base)
        info = cand.fit(train + persona_train, x0=x0)
        print("toughness fit from", x0, ":", json.dumps(info), flush=True)
        if best is None or info["nll_fit"] < best[1]["nll_fit"]:
            best = (cand, info)
    tm, fit_info = best
    print("toughness fit (best):", json.dumps(fit_info), flush=True)
    refit = SellerResponseModel(interactions=base.uses_interactions).fit(train + persona_train)
    arms = {"1D": ToughnessModel(base, tau_grid=np.array([0.0])),
            "1D-refit": ToughnessModel(refit, tau_grid=np.array([0.0])),
            "2D": tm}

    test = []
    for p in PERSONAS:
        roots = [f"runs/bpg/seller_shift/{p}"] + ([f"runs/bpg/seller_refit/{p}/test"] if p != "neutral" else [])
        for e in iter_simple_env(roots):
            if e.item_id in test_items and e.seller_reservation is not None:
                test.append((p, e))
    print(f"test episodes: {len(test)}", flush=True)

    acc = {a: defaultdict(lambda: defaultdict(list)) for a in arms}      # arm -> (persona, item) -> metric lists
    tau_post = defaultdict(list)
    for p, e in test:
        r_true = e.seller_reservation / e.budget
        pr = gaussian_prior(prior.mean(e.list_price, e.category), prior.residual_sd)
        for name, model in arms.items():
            b = ToughBelief(pr, model, None, cfg)
            m = acc[name][(p, e.item_id)]
            for resp in e.responses:
                ctx = Context.from_response(resp, e)
                pred = b.predict_next(ctx)
                k = ABOVE_CLASSES.index(resp.action)
                m["logloss"].append(-np.log(max(pred[k], 1e-9)))
                m["brier_accept"].append((pred[0] - (resp.action == "accept")) ** 2)
                m["brier_walk"].append((pred[3] - (resp.action == "walk")) ** 2)
                b.observe(resp, e)
                post = b.posterior
                m["crps"].append(crps(post, r_true)); m["cover80"].append(cover(post, r_true))
            if name == "2D":
                tau_post[p].append(float(b.tau_posterior @ TAU_GRID))

    metrics = ["logloss", "brier_accept", "brier_walk", "crps", "cover80"]
    rng = np.random.default_rng(0)
    report = {"fit": fit_info, "tau_mean_by_persona": {p: round(float(np.mean(v)), 3) for p, v in tau_post.items()}}
    print("posterior mean toughness by seller persona:", report["tau_mean_by_persona"])
    for scope in PERSONAS + ["pooled"]:
        keys = [k for k in acc["2D"] if scope == "pooled" or k[0] == scope]
        row = {}
        for met in metrics:
            vals = {a: np.array([np.mean(acc[a][k][met]) for k in keys]) for a in arms}
            row[met] = {a: round(float(v.mean()), 4) for a, v in vals.items()}
            for ref in ("1D", "1D-refit"):
                d = vals["2D"] - vals[ref]
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
                row[met][f"2D-{ref}"] = [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4),
                                         round(float(np.quantile(bs, .975)), 4)]
        report[scope] = row
        print(f"== {scope} ({len(keys)} item-persona cells)")
        for met in metrics:
            r = row[met]
            print(f"   {met:13s} 1D {r['1D']:.4f}  1D-refit {r['1D-refit']:.4f}  2D {r['2D']:.4f}  | 2D-1D {r['2D-1D']}  2D-1Drefit {r['2D-1D-refit']}")
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
