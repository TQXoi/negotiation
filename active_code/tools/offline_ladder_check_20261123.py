#!/usr/bin/env python
"""P1 offline checks C0-C4 of the SimpleEnv de-fitting ladder (2026-11-23).

Design: docs/shared/2026-11-23_SimpleEnv去拟合先验实验设计_CN.md, section 3 (P1) and 4.

CPU only, no model server.  Everything happens inside the 802 training items, split
into 5 item folds; the first-128 test items are never read.  The private cost is used
(a) to fit the supervised arms L3 / L3-clean and the supervised priors, and
(b) to *score* every arm.  It never reaches L0, L2 or their priors.

Arms (seller response models)
  L3        supervised fit (current method), all turns
  L3clean   supervised fit without rewritten turns
  L0a       structured model from generic written anchors (no data)
  L0b       structured model from anchors answered by OUR OWN backbone (never the strong model)          (if anchors.jsonl exists)
  L2u       EM without labels, flat base prior x population weight learned by EM, init L0a
  L2llm     EM without labels, LLM prior, init L0b or L0a     (if the LLM prior exists)

Checks
  C0  rewritten turns in the fit pool; how much L3 and L3clean counter tables differ
  C1  prior quality per item: MAE of the median, CRPS, 80% coverage, width
  C2  forward-model fidelity at the true cost on held-out folds: action log loss,
      P(accept) calibration by stage x margin, counter log density
  C3  belief replay on held-out folds, by number of seller turns seen: CRPS, |err|, coverage
      (track "same": every model with the supervised regression prior -> isolates the model;
       track "own":  each arm with its own prior)
  C4  first-round plan of DecisionPlanner per held-out item (descriptive only)

Frozen gate (section 4): an arm fails if its C2 log loss is worse than L3clean by > 0.10
nats/turn, or if its own-prior C3 CRPS at k=3 is worse than its prior alone.

Usage
  python tools/offline_ladder_check_20261123.py --out runs/simple/ladder_20261123/offline_r0
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.belief import BeliefConfig, FixedBelief, GridBelief  # noqa: E402
from framework.bpg.dialogue import Episode  # noqa: E402
from framework.bpg.ladder_20261123 import (N_FOLDS, ConstantPrior, LLMQuantilePrior, RegressionPrior,  # noqa: E402
                                           UniformPrior, fit_em, fit_supervised, fold_of, is_rewritten,
                                           learned_prior, load_pool, r_true, strip_labels)
from framework.bpg.metrics import score_belief  # noqa: E402
from framework.bpg.planner import DecisionPlanner, NegotiationState  # noqa: E402
from framework.bpg.seller_model import ABOVE_CLASSES, GRID, Context, SellerResponseModel  # noqa: E402
from framework.bpg.structured_seller_20261123 import (SellerAnchors, anchors_from_llm_json,  # noqa: E402
                                                      average_anchor_blobs, build_structured_model)

ELICIT = ROOT / "runs/simple/ladder_20261123/elicitation"
SUPPORT = json.loads((ROOT / "checkpoints/bpg/simple_first128_v2b/offer_support.json").read_text())["q05_by_ordinal"]
GATE_LOGLOSS = 0.10


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def cluster_mean_ci(rows: Dict[str, List[float]], n_boot: int = 2000, seed: int = 0):
    items = [k for k, v in rows.items() if v]
    if not items:
        return None
    sums = np.array([sum(rows[i]) for i in items]); cnt = np.array([len(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    pt = sums.sum() / cnt.sum()
    bs = []
    for _ in range(n_boot):
        p = rng.integers(0, len(items), len(items))
        bs.append(sums[p].sum() / cnt[p].sum())
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return [round(float(pt), 4), round(float(lo), 4), round(float(hi), 4)]


def load_llm_anchors() -> Optional[SellerAnchors]:
    # Seller behaviour must come from our own models, never from the strong model (user, 2026-11-23).
    # L0b reads anchors answered by our own backbone only (file own_model_anchors.jsonl), if present.
    p = ELICIT / "own_model_anchors.jsonl"
    if not p.exists():
        return None
    blobs, model = [], "LLM"
    for line in p.read_text().splitlines():
        d = json.loads(line) if line.strip() else {}
        if isinstance(d.get("parsed"), dict) and not d.get("used_tools"):
            blobs.append(d["parsed"])
            model = d.get("model", model)
    if not blobs:
        return None
    try:
        return anchors_from_llm_json(average_anchor_blobs(blobs), source=f"{model} median of {len(blobs)}")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        log(f"anchors.jsonl unusable: {exc!r}")
        return None


def llm_prior(variant: str) -> Optional[LLMQuantilePrior]:
    p = ELICIT / f"prior_{variant}.jsonl"
    if not p.exists():
        return None
    pr = LLMQuantilePrior(p)
    return pr if pr.q else None


# ---------------------------------------------------------------------------
# fitting per fold (cached)
# ---------------------------------------------------------------------------

def fit_arms(fold: int, train: List[Episode], out: Path, em_iters: int, anchors_b: Optional[SellerAnchors],
             prior_llm) -> Dict[str, SellerResponseModel]:
    cache = out / "models" / f"fold{fold}"
    cache.mkdir(parents=True, exist_ok=True)

    def cached(name: str, make: Callable[[], SellerResponseModel]) -> SellerResponseModel:
        p = cache / f"{name}.pkl"
        if p.exists():
            return pickle.loads(p.read_bytes())
        t0 = time.time()
        m = make()
        p.write_bytes(pickle.dumps(m))
        log(f"fold {fold}: fitted {name} in {time.time() - t0:.0f}s")
        return m

    arms: Dict[str, SellerResponseModel] = {}
    arms["L3"] = cached("L3", lambda: fit_supervised(train, clean=False))
    arms["L3clean"] = cached("L3clean", lambda: fit_supervised(train, clean=True))
    arms["L0a"] = build_structured_model(SellerAnchors())
    if anchors_b is not None:
        arms["L0b"] = build_structured_model(anchors_b)
    unlabelled = strip_labels(train)
    arms["L2u"] = cached("L2u", lambda: fit_em(unlabelled, UniformPrior(), arms["L0a"], iters=em_iters,
                                               learn_prior=True, log=lambda s: log(f"fold {fold} L2u{s}"))[0])
    if prior_llm is not None:
        init = arms.get("L0b", arms["L0a"])
        arms["L2llm"] = cached("L2llm", lambda: fit_em(unlabelled, prior_llm, init, iters=em_iters,
                                                       log=lambda s: log(f"fold {fold} L2llm{s}"))[0])
    return arms


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def c0(pool: List[Episode], arms_by_fold: Dict[int, Dict[str, SellerResponseModel]]) -> Dict:
    by_var = defaultdict(lambda: [0, 0, 0])
    for ep in pool:
        rw = [is_rewritten(r) for r in ep.responses]
        v = by_var[ep.variant]
        v[0] += 1; v[1] += int(any(rw)); v[2] += sum(rw)
    n_resp = sum(len(ep.responses) for ep in pool)
    n_rw = sum(is_rewritten(r) for ep in pool for r in ep.responses)
    diffs = []
    for f, arms in arms_by_fold.items():
        a, b = arms["L3"].counter_tables, arms["L3clean"].counter_tables
        for ta, tb in zip(a, b):
            pa, pb = ta.table * np.diff(ta.EDGES), tb.table * np.diff(tb.EDGES)
            diffs.append(float(0.5 * np.abs(pa - pb).sum(axis=1).mean()))   # mean total-variation over r
    top = sorted(by_var.items(), key=lambda kv: -kv[1][2])[:12]
    return {"episodes": len(pool), "seller_turns": n_resp, "rewritten_turns": n_rw,
            "episodes_with_rewrite": sum(v[1] for v in by_var.values()),
            "by_buyer_variant_top": {k: {"episodes": v[0], "eps_with_rewrite": v[1], "rewritten_turns": v[2]}
                                     for k, v in top},
            "counter_table_TV_L3_vs_L3clean_mean": round(float(np.mean(diffs)), 4),
            "counter_table_TV_L3_vs_L3clean_max": round(float(np.max(diffs)), 4)}


def c1(test_items: Dict[str, Episode], priors: Dict[str, Callable], acc: Dict) -> None:
    for item, ep in test_items.items():
        r = r_true(ep)
        for name, pr in priors.items():
            s = score_belief(pr(ep), r)
            for k in ("abs_err", "crps", "cover80", "width80"):
                acc[name][k][item].append(s[k])


def c2(test_eps: List[Episode], arms: Dict[str, SellerResponseModel], acc: Dict, calib: Dict) -> None:
    for ep in test_eps:
        r = np.array([r_true(ep)])
        for resp in ep.responses:
            if is_rewritten(resp):
                continue          # not the seller's own behaviour
            ctx = Context.from_response(resp, ep)
            if ctx.x is None:
                continue
            for name, m in arms.items():
                p = m.action_probs(ctx, r)
                ll = -np.log(max(float(p[resp.action][0]), 1e-6))
                acc[name]["logloss"][ep.item_id].append(ll)
                if resp.action == "counter" and resp.price is not None:
                    acc[name]["counter_nll"][ep.item_id].append(
                        -float(np.log(m.counter_density(resp, resp.price / ep.budget, r)[0])))
                if ctx.x > r[0]:
                    stage = "early" if ctx.t_frac <= 1 / 3 else ("mid" if ctx.t_frac <= 2 / 3 else "late")
                    mb = "m<.05" if ctx.x - r[0] < 0.05 else ("m.05-.15" if ctx.x - r[0] < 0.15 else "m>.15")
                    calib[name][f"{stage}|{mb}"].append((float(p["accept"][0]), float(resp.action == "accept")))


def c3(test_eps: List[Episode], tracks: Dict[str, tuple], acc: Dict, max_k: int = 6) -> None:
    """tracks: name -> (model or None for prior-only, prior callable)."""
    cfg = BeliefConfig()
    for ep in test_eps:
        r = r_true(ep)
        for name, (model, prior) in tracks.items():
            pmf = prior(ep)
            if model is None:
                s = score_belief(pmf, r)
                for k in range(0, min(len(ep.responses), max_k) + 1):
                    for key in ("crps", "abs_err", "cover80"):
                        acc[name][f"{key}@{k}"][ep.item_id].append(s[key])
                continue
            b = GridBelief(pmf, model, None, cfg)
            for k in range(0, min(len(ep.responses), max_k) + 1):
                if k > 0:
                    b.observe(ep.responses[k - 1], ep)
                s = score_belief(b.posterior, r)
                for key in ("crps", "abs_err", "cover80"):
                    acc[name][f"{key}@{k}"][ep.item_id].append(s[key])


def c4(test_items: Dict[str, Episode], tracks: Dict[str, tuple], out: Dict) -> None:
    for item, ep in test_items.items():
        st = NegotiationState(round_id=1, max_turns=ep.max_turns, budget=ep.budget, list_price=ep.list_price,
                              title=ep.title, my_offers=[], seller_counter=None)
        for name, (model, prior) in tracks.items():
            plan = DecisionPlanner(model, support_floors=SUPPORT).plan(FixedBelief(prior(ep)), st)
            out[name][item] = plan.diagnostics.get("schedule")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/simple/ladder_20261123/offline_r0")
    ap.add_argument("--em-iters", type=int, default=6)
    ap.add_argument("--folds", default=",".join(map(str, range(N_FOLDS))))
    ap.add_argument("--max-eval-eps", type=int, default=0, help="debug: cap held-out episodes per fold")
    ap.add_argument("--skip-c4", action="store_true")
    ap.add_argument("--c4-items", type=int, default=40, help="C4 planner runs on this many held-out items per fold")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    log("loading fit pool (runs/simple, 802 training items)")
    pool = [ep for ep in load_pool() if ep.seller_reservation is not None]
    log(f"{len(pool)} episodes on {len({e.item_id for e in pool})} items")
    anchors_b = load_llm_anchors()
    pr_full, pr_anon = llm_prior("full_batch"), None   # user 11/23: named items, batched; per-item anon run stopped
    log(f"L0b anchors: {'yes' if anchors_b else 'no'}; LLM prior full: {len(pr_full.q) if pr_full else 0} items, "
        f"anon: {len(pr_anon.q) if pr_anon else 0} items")
    prior_for_em = pr_full

    c1_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    c2_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    c2_cal = defaultdict(lambda: defaultdict(list))
    c3_acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    c4_out = defaultdict(dict)
    arms_by_fold = {}
    folds = [int(f) for f in args.folds.split(",")]
    for f in folds:
        train = [ep for ep in pool if fold_of(ep.item_id) != f]
        test = [ep for ep in pool if fold_of(ep.item_id) == f]
        if args.max_eval_eps:
            test = test[:args.max_eval_eps]
        log(f"fold {f}: train {len(train)} eps, held-out {len(test)} eps")
        arms = fit_arms(f, train, out, args.em_iters, anchors_b, prior_for_em)
        arms_by_fold[f] = arms
        test_items = {}
        for ep in test:
            test_items.setdefault(ep.item_id, ep)

        priors = {"constant": ConstantPrior(train), "regression": RegressionPrior(train), "uniform": UniformPrior()}
        if pr_full:
            priors["llm_full"] = pr_full
        if pr_anon:
            priors["llm_anon"] = pr_anon
        c1(test_items, priors, c1_acc)
        c2(test, arms, c2_acc, c2_cal)

        reg = priors["regression"]
        own_prior = {"L3": reg, "L3clean": reg, "L0a": prior_for_em or priors["uniform"],
                     "L0b": prior_for_em or priors["uniform"], "L2u": learned_prior(arms["L2u"], priors["uniform"]),
                     "L2llm": prior_for_em or priors["uniform"]}
        tracks = {}
        for name, m in arms.items():
            tracks[f"same:{name}"] = (m, reg)
            tracks[f"own:{name}"] = (m, own_prior[name])
        tracks["prior_only:regression"] = (None, reg)
        tracks["prior_only:uniform"] = (None, priors["uniform"])
        tracks["prior_only:L2u_learned"] = (None, own_prior["L2u"])
        if prior_for_em:
            tracks["prior_only:llm"] = (None, prior_for_em)
        c3(test, tracks, c3_acc)
        log(f"fold {f}: C1-C3 done")
        if not args.skip_c4:
            c4_sub = dict(sorted(test_items.items())[:args.c4_items])
            c4(c4_sub, {k: v for k, v in tracks.items() if k.startswith("own:")}, c4_out)
            log(f"fold {f}: C4 done")

    # ------------------------------------------------------------- summarise
    res: Dict = {"folds": folds, "n_pool_episodes": len(pool), "arms": sorted({a for v in arms_by_fold.values() for a in v}),
                 "llm_anchor_source": anchors_b.source if anchors_b else None,
                 "llm_prior_used_for_L0_L2llm": "full_batch" if pr_full else None,
                 "belief_config": BeliefConfig().to_dict(), "language_evidence": "off for every arm"}
    res["C0"] = c0(pool, arms_by_fold)
    res["C1"] = {name: {k: cluster_mean_ci(v) for k, v in d.items()} for name, d in c1_acc.items()}
    res["C2"] = {name: {k: cluster_mean_ci(v) for k, v in d.items()} for name, d in c2_acc.items()}
    # paired differences against L3clean
    res["C2_minus_L3clean_logloss"] = {}
    for name in c2_acc:
        rows = defaultdict(list)
        for item, vals in c2_acc[name]["logloss"].items():
            base = c2_acc["L3clean"]["logloss"].get(item, [])
            if len(vals) == len(base):
                rows[item] = [a - b for a, b in zip(vals, base)]
        res["C2_minus_L3clean_logloss"][name] = cluster_mean_ci(rows)
    res["C2_accept_calibration"] = {
        name: {cell: {"n": len(v), "pred": round(float(np.mean([a for a, _ in v])), 3),
                      "obs": round(float(np.mean([b for _, b in v])), 3)} for cell, v in sorted(d.items())}
        for name, d in c2_cal.items()}
    res["C3"] = {name: {k: cluster_mean_ci(v) for k, v in sorted(d.items())} for name, d in c3_acc.items()}
    if c4_out:
        ref = c4_out.get("own:L3", {})
        res["C4"] = {}
        for name, d in c4_out.items():
            first = [s[0] for s in d.values() if s]
            diff = [abs(d[i][0] - ref[i][0]) for i in d if d[i] and ref.get(i)]
            res["C4"][name] = {"first_offer_mean": round(float(np.mean(first)), 4),
                               "first_offer_sd": round(float(np.std(first)), 4),
                               "mean_abs_diff_vs_L3": round(float(np.mean(diff)), 4) if diff else None}
    gate = {}
    for name in res["C2_minus_L3clean_logloss"]:
        d2 = res["C2_minus_L3clean_logloss"][name]
        own = res["C3"].get(f"own:{name}", {}).get("crps@3")
        pname = {"L3": "regression", "L3clean": "regression", "L2u": "L2u_learned"}.get(
            name, "llm" if prior_for_em else "uniform")
        base = res["C3"].get(f"prior_only:{pname}", {}).get("crps@3")
        ok2 = d2 is not None and d2[0] <= GATE_LOGLOSS
        ok3 = own is not None and base is not None and own[0] <= base[0]
        gate[name] = {"C2_logloss_gap": d2, "C3_crps@3_own": own, "C3_crps@3_prior_only": base,
                      "pass": bool(ok2 and ok3)}
    res["gate"] = gate
    (out / "offline_checks.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {out / 'offline_checks.json'}")
    for name, g in gate.items():
        log(f"gate {name:8s}: logloss gap {g['C2_logloss_gap']}, CRPS@3 own {g['C3_crps@3_own']} "
            f"vs prior-only {g['C3_crps@3_prior_only']} -> {'PASS' if g['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
