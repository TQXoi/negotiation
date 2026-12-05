#!/usr/bin/env python
"""Claim 1 -- does the belief update credibly over the dialogue?

Offline replay on logged Simple_Env dialogues.  For every episode and every
number ``k`` of seller messages observed so far, each belief arm produces a
posterior over ``r = seller cost / buyer budget`` using public information only,
and is scored against the true ``r`` and against the seller's next action.

Held-out by construction: the test pool is every logged episode on the 128
random-split items; the prior, seller model and language calibration are fitted
only on episodes of the other 802 items.

Stages (all cached, so re-running is cheap):
  fit      seller response model on the fit pool
  extract  LLM evidence labels for a fit-pool sample and every test message
  direct   LLM-direct quantiles for every (test episode, k)
  score    all arms, per-k metrics, item-clustered bootstrap
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framework.bpg.belief import (BeliefConfig, FixedBelief, GridBelief, gaussian_prior,  # noqa: E402
                                  llm_direct_belief, llm_direct_prompt)
from framework.bpg.dialogue import Episode, iter_simple_env  # noqa: E402
from framework.bpg.evidence import (LanguageEvidence, LanguageEvidenceModel,  # noqa: E402
                                    OFFER_LABELS, extraction_prompt)
from framework.bpg.metrics import brier, ece, score_belief  # noqa: E402
from framework.bpg.seller_model import GRID, Context, SellerResponseModel  # noqa: E402
from framework.reservation_belief import AboveCostProbe, ScenarioCostPrior  # noqa: E402

MODEL_SPEC = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"


def load_split(path: str) -> set:
    return {json.loads(line)["item_id"] for line in open(path) if line.strip()}


def cluster_ci(diffs: Dict[str, List[float]], n_boot: int = 2000, seed: int = 0):
    """Mean of per-row differences with a bootstrap over items (rows clustered by item)."""
    items = list(diffs)
    sums = np.array([sum(diffs[i]) for i in items])
    counts = np.array([len(diffs[i]) for i in items])
    rng = np.random.default_rng(seed)
    point = sums.sum() / counts.sum()
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(items), len(items))
        boots.append(sums[pick].sum() / counts[pick].sum())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def _fold(item: str) -> int:
    import hashlib
    return int(hashlib.md5(item.encode()).hexdigest(), 16) % 2


def cross_fit_config(fit_eps: List[Episode], prior_of, evidence: Dict[str, LanguageEvidence],
                     max_eval: int = 3000, per_item_cap: int = 4, interactions: bool = False) -> Dict:
    """Choose likelihood exponents / counter policy by 2-fold cross-fitting over fit-pool items.

    The factor for each (response, grid) is computed once per fold; configurations
    only rescale and combine them, so the search is cheap.  Criterion: mean log
    score of the belief at the true ``r`` over all (episode, k >= 1), a proper
    scoring rule and therefore sensitive to over- and under-confidence alike.
    """
    from itertools import product

    cache = []   # per fold: list of (truth, prior, [(act_ll, cnt_ll or None, {field: lang_ll} or None)])
    fields_all = ("offer", "firm", "floor")
    for f in (0, 1):
        train = [e for e in fit_eps if _fold(e.item_id) != f]
        held = [e for e in fit_eps if _fold(e.item_id) == f]
        sm_f = SellerResponseModel(interactions=interactions).fit(train)
        rows = [(r, e, evidence[f"{e.key}/{r.index}"]) for e in train for r in e.responses
                if f"{e.key}/{r.index}" in evidence]
        lm_f = LanguageEvidenceModel().fit(rows) if len(rows) > 500 else None
        with_ev = [e for e in held if all(f"{e.key}/{r.index}" in evidence for r in e.responses)]
        pool = with_ev if (lm_f is not None and len(with_ev) >= 300) else held
        random.Random(f).shuffle(pool)
        # Item-balanced: logged episodes pile up on a few heavily re-run items
        # (the first-128 categories), which would tune the exponents for that
        # sub-population rather than for items in general.
        per_item: Dict[str, int] = defaultdict(int)
        balanced = []
        for e in pool:
            if per_item[e.item_id] < per_item_cap:
                per_item[e.item_id] += 1
                balanced.append(e)
        for e in balanced[:max_eval]:
            facs = []
            for resp in e.responses[:6]:
                ev = evidence.get(f"{e.key}/{resp.index}")
                lang = ({fld: lm_f.log_likelihood(resp, e, ev, GRID, (fld,)) for fld in fields_all}
                        if (lm_f is not None and ev is not None) else None)
                facs.append((sm_f.action_log_likelihood(resp, e, GRID),
                             sm_f.counter_log_likelihood(resp, e, GRID), lang))
            cache.append((e.seller_reservation / e.budget, np.log(prior_of(e)), facs))

    def evaluate(ta, tc, pol, tl, fields=()):
        scores, cover = [], []
        for truth, lp0, facs in cache:
            base, slot = lp0.copy(), np.zeros_like(lp0)
            for act, cnt, lang in facs:
                base = base + ta * act
                if cnt is not None:
                    if pol == "latest":
                        slot = tc * cnt
                    else:
                        base = base + tc * cnt
                if tl is not None and lang is not None:
                    for fld in fields:
                        base = base + tl * lang[fld]
                lp = base + slot
                p = np.exp(lp - lp.max()); p /= p.sum()
                m = score_belief(p, truth)
                scores.append(m["log_score"]); cover.append(m["cover80"])
        return float(np.mean(scores)), float(np.mean(cover))

    results = []
    for ta, tc, pol in product((1.0, 0.7, 0.5, 0.35, 0.25), (1.0, 0.7, 0.5, 0.35), ("latest", "all")):
        ls, cov = evaluate(ta, tc, pol, None)
        results.append({"action_temperature": ta, "counter_temperature": tc, "counter_policy": pol,
                        "log_score": ls, "cover80": cov})
    best = min(results, key=lambda r: r["log_score"])
    lang_results = []
    if any(lang is not None for _, _, facs in cache for _, _, lang in facs):
        for fields in (("offer",), ("offer", "firm"), ("offer", "floor"), ("offer", "firm", "floor")):
            for tl in (1.0, 0.7, 0.5, 0.35, 0.25, 0.15):
                ls, cov = evaluate(best["action_temperature"], best["counter_temperature"], best["counter_policy"],
                                   tl, fields)
                lang_results.append({"language_fields": list(fields), "language_temperature": tl,
                                     "log_score": ls, "cover80": cov})
    best_lang = (min(lang_results, key=lambda r: r["log_score"]) if lang_results
                 else {"language_temperature": 1.0, "language_fields": list(fields_all)})
    config = BeliefConfig(action_temperature=best["action_temperature"],
                          counter_temperature=best["counter_temperature"],
                          counter_policy=best["counter_policy"],
                          language_temperature=best_lang["language_temperature"],
                          language_fields=tuple(best_lang["language_fields"]))
    return {"config": config.to_dict(), "action_search": results, "language_search": lang_results,
            "n_eval_episodes": len(cache)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="Simple_Env/research_splits/amazonhistoryprice_test128_random_budget0.8.jsonl")
    ap.add_argument("--prior", default="checkpoints/simple_random128/scenario_cost_prior_v2_price_only.json")
    ap.add_argument("--probe", default="checkpoints/simple_random128/above_cost_probe_v2.pkl")
    ap.add_argument("--artifacts", default="checkpoints/bpg/simple_random128")
    ap.add_argument("--out", default="runs/bpg/c1_replay_random128")
    ap.add_argument("--model-spec", default=MODEL_SPEC)
    ap.add_argument("--stages", default="fit,extract,direct,calibrate,score")
    ap.add_argument("--cal-episodes", type=int, default=2500,
                    help="fit-pool episodes whose every seller message gets LLM labels")
    ap.add_argument("--test-limit", type=int, default=0, help="debug: cap test episodes")
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--sft-probe", default=None, help="predictions.jsonl from tools/bpg_sft_probe_predict.py")
    ap.add_argument("--sft-base-rate", type=float, default=0.468, help="above-cost rate in the SFT training set")
    ap.add_argument("--interactions", action="store_true", help="seller model with stage x margin/step/gap terms")
    ap.add_argument("--extra-fit-runs", nargs="*", default=[],
                    help="on-policy run dirs on fit-pool items, added to the seller-model fit")
    args = ap.parse_args()

    stages = set(args.stages.split(","))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    art = Path(args.artifacts); art.mkdir(parents=True, exist_ok=True)
    test_items = load_split(args.split)

    fit_eps: List[Episode] = []
    test_eps: List[Episode] = []
    for ep in iter_simple_env():
        (test_eps if ep.item_id in test_items else fit_eps).append(ep)
    extra_eps: List[Episode] = []
    if args.extra_fit_runs:
        from framework.bpg.dialogue import iter_simple_env as _iter
        extra_all = list(_iter(args.extra_fit_runs))
        # On-policy data collected for one split may cover another split's test items;
        # those episodes are dropped, never used.
        extra_eps = [e for e in extra_all if e.item_id not in test_items]
        assert not ({e.item_id for e in extra_eps} & test_items)
        print(f"extra on-policy fit episodes {len(extra_eps)} ({len({e.item_id for e in extra_eps})} items); "
              f"dropped {len(extra_all) - len(extra_eps)} on test items", flush=True)
    if args.test_limit:
        random.Random(0).shuffle(test_eps)
        test_eps = test_eps[: args.test_limit]
    print(f"fit episodes {len(fit_eps)} ({len({e.item_id for e in fit_eps})} items); "
          f"test episodes {len(test_eps)} ({len({e.item_id for e in test_eps})} items)", flush=True)
    assert not ({e.item_id for e in fit_eps} & {e.item_id for e in test_eps})

    # ---------------------------------------------------------------- fit
    sm_path = art / "seller_model.pkl"
    if "fit" in stages or not sm_path.exists():
        sm = SellerResponseModel(interactions=args.interactions).fit(fit_eps + extra_eps)
        sm.save(sm_path)
        print("seller model:", sm.meta, flush=True)
    sm = SellerResponseModel.load(sm_path)

    runner = None
    if {"extract", "direct"} & stages:
        from framework.bpg.llm import LLMRunner
        runner = LLMRunner(args.model_spec, out / "llm_cache.jsonl", workers=args.workers)

    # ------------------------------------------------------------ extract
    rng = random.Random(20260929)
    cal_eps = list(fit_eps)
    rng.shuffle(cal_eps)
    cal_eps = cal_eps[: args.cal_episodes]
    fit_resps = [(r, e) for e in cal_eps for r in e.responses]
    test_resps = [(r, e) for e in test_eps for r in e.responses]
    ev_path = out / "evidence.jsonl"
    evidence: Dict[str, LanguageEvidence] = {}
    if ev_path.exists():
        for line in ev_path.read_text().splitlines():
            row = json.loads(line)
            evidence[row["id"]] = LanguageEvidence(**{k: row[k] for k in
                                                      ("offer_assessment", "firmness", "stated_floor", "quote")},
                                                   parsed=row.get("parsed", True))
    if "extract" in stages:
        todo = [(r, e) for r, e in fit_resps + test_resps if f"{e.key}/{r.index}" not in evidence]
        print(f"extracting {len(todo)} seller messages", flush=True)
        texts = runner.many([extraction_prompt(r, e) for r, e in todo], max_tokens=160)
        with ev_path.open("a") as sink:
            for (r, e), text in zip(todo, texts):
                ev = LanguageEvidence.from_text(text)
                evidence[f"{e.key}/{r.index}"] = ev
                sink.write(json.dumps({"id": f"{e.key}/{r.index}", **ev.to_dict(), "parsed": ev.parsed}) + "\n")
    lm = None
    if evidence:
        rows = [(r, e, evidence[f"{e.key}/{r.index}"]) for r, e in fit_resps if f"{e.key}/{r.index}" in evidence]
        lm = LanguageEvidenceModel().fit(rows)
        lm.save(art / "language_evidence.json")
        print("language model:", lm.meta, flush=True)

    # ------------------------------------------------------------- direct
    direct_path = out / "llm_direct.jsonl"
    direct: Dict[str, str] = {}
    if direct_path.exists():
        for line in direct_path.read_text().splitlines():
            row = json.loads(line)
            direct[row["id"]] = row["text"]
    if "direct" in stages:
        todo = [(e, k) for e in test_eps for k in range(0, min(len(e.responses), args.max_k) + 1)
                if f"{e.key}@{k}" not in direct]
        print(f"LLM-direct beliefs for {len(todo)} states", flush=True)
        texts = runner.many([llm_direct_prompt(e, k) for e, k in todo], max_tokens=80)
        with direct_path.open("a") as sink:
            for (e, k), text in zip(todo, texts):
                direct[f"{e.key}@{k}"] = text
                sink.write(json.dumps({"id": f"{e.key}@{k}", "text": text}) + "\n")

    prior_model = ScenarioCostPrior(args.prior)

    def prior_of(ep: Episode) -> np.ndarray:
        return gaussian_prior(prior_model.mean(ep.list_price, ep.category), prior_model.residual_sd)

    # ---------------------------------------------------------- calibrate
    cfg_path = art / "belief_config.json"
    if "calibrate" in stages:
        found = cross_fit_config(fit_eps, prior_of, evidence, interactions=args.interactions)
        cfg_path.write_text(json.dumps(found, indent=1))
        print("cross-fitted belief config:", found["config"], "on", found["n_eval_episodes"], "held-out-fold episodes")
        for row in sorted(found["action_search"], key=lambda r: r["log_score"])[:5]:
            print("   ", row)
        for row in found["language_search"]:
            print("   ", row)
    cfg = BeliefConfig.from_dict(json.loads(cfg_path.read_text())["config"]) if cfg_path.exists() else BeliefConfig()
    untempered = BeliefConfig(counter_policy="all")

    if "score" not in stages:
        return

    # -------------------------------------------------------------- score
    probe = AboveCostProbe(args.probe) if Path(args.probe).exists() else None

    def probe_factor(resp, ep) -> np.ndarray:
        if resp.buyer_offer is None or resp.action == "accept":
            return np.zeros_like(GRID)
        x = resp.buyer_offer / ep.budget
        ask = resp.price / ep.budget if resp.price is not None else 1.0
        msg = f"Talk: {resp.talk}"
        q = min(max(probe.predict(msg, resp.round, x, resp.action in ("reject", "walk"), ask), 1e-3), 1 - 1e-3)
        return np.where(GRID <= x, np.log(q / probe.base_rate), np.log((1 - q) / (1 - probe.base_rate)))

    arms = ["prior", "action(untempered)", "action", "language", "action+language", "llm_direct"]
    if probe is not None:
        arms.insert(4, "action+probe")
    sft_q: Dict[str, float] = {}
    sft_tau = 1.0
    if args.sft_probe and Path(args.sft_probe).exists():
        from framework.bpg.evidence import probe_log_likelihood
        preds = [json.loads(l) for l in open(args.sft_probe)]
        sft_q = {r["id"]: r["q"] for r in preds}
        # choose the exponent on SFT-held-out fit-pool items only
        val_ids = {r["id"].rsplit("/", 1)[0] for r in preds if r["split"] == "val"}
        val_eps = [e for e in fit_eps if e.key in val_ids]
        best = None
        for tau in (1.0, 0.7, 0.5, 0.35, 0.25):
            ls = []
            for e in val_eps:
                b = GridBelief(prior_of(e), sm, config=cfg)
                for resp in e.responses[:6]:
                    q = sft_q.get(f"{e.key}/{resp.index}")
                    extra = (tau * probe_log_likelihood(q, resp.buyer_offer / e.budget, args.sft_base_rate)
                             if q is not None else None)
                    b.observe(resp, e, extra_factor=extra)
                    ls.append(score_belief(b.posterior, e.seller_reservation / e.budget)["log_score"])
            if best is None or np.mean(ls) < best[1]:
                best = (tau, float(np.mean(ls)))
        sft_tau = best[0]
        print(f"SFT probe: {len(sft_q)} predictions; exponent {sft_tau} chosen on {len(val_eps)} held-out fit-pool episodes", flush=True)
        arms.insert(5, "action+sftprobe")
    rows = []          # (arm, k, item, metrics)
    pred = defaultdict(lambda: {"p_acc": [], "y_acc": [], "p_walk": [], "y_walk": []})
    parse_fail = defaultdict(int)
    for ep in test_eps:
        truth = ep.seller_reservation / ep.budget
        prior = prior_of(ep)
        live = {
            "action(untempered)": GridBelief(prior, sm, config=untempered),
            "action": GridBelief(prior, sm, config=cfg),
            "language": GridBelief(prior, None, lm, config=cfg) if lm else None,
            "action+language": GridBelief(prior, sm, lm, config=cfg) if lm else None,
            "action+probe": GridBelief(prior, sm, config=cfg) if probe is not None else None,
            "action+sftprobe": GridBelief(prior, sm, config=cfg) if sft_q else None,
        }
        kmax = min(len(ep.responses), args.max_k)
        for k in range(0, kmax + 1):
            if k > 0:
                resp = ep.responses[k - 1]
                ev = evidence.get(f"{ep.key}/{resp.index}")
                live["action(untempered)"].observe(resp, ep)
                live["action"].observe(resp, ep)
                if live["language"] is not None and ev is not None:
                    live["language"].observe(resp, ep, ev)
                if live["action+language"] is not None and ev is not None:
                    live["action+language"].observe(resp, ep, ev)
                if live["action+probe"] is not None:
                    live["action+probe"].observe(resp, ep, extra_factor=probe_factor(resp, ep))
                if live["action+sftprobe"] is not None:
                    q = sft_q.get(f"{ep.key}/{resp.index}")
                    live["action+sftprobe"].observe(resp, ep, extra_factor=(
                        sft_tau * probe_log_likelihood(q, resp.buyer_offer / ep.budget, args.sft_base_rate)
                        if q is not None else None))
            beliefs = {"prior": FixedBelief(prior), **{a: b for a, b in live.items() if b is not None}}
            key = f"{ep.key}@{k}"
            if key in direct:
                b, ok = llm_direct_belief(direct[key], ep, prior)
                beliefs["llm_direct"] = b
                parse_fail["llm_direct"] += 0 if ok else 1
            beliefs["oracle"] = FixedBelief(np.exp(-0.5 * ((GRID - truth) / 0.005) ** 2))
            nxt = ep.responses[k] if k < len(ep.responses) else None
            ctx = Context.from_response(nxt, ep) if nxt is not None else None
            for arm, b in beliefs.items():
                if arm != "oracle":
                    rows.append((arm, k, ep.item_id, score_belief(b.posterior, truth)))
                if ctx is not None and ctx.x is not None:
                    p = b.predict(sm, ctx)
                    pred[(arm, k)]["p_acc"].append(p["accept"]); pred[(arm, k)]["y_acc"].append(nxt.action == "accept")
                    pred[(arm, k)]["p_walk"].append(p["walk"]); pred[(arm, k)]["y_walk"].append(nxt.action == "walk")

    # aggregate
    table = defaultdict(lambda: defaultdict(list))
    per_item = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for arm, k, item, m in rows:
        for name, v in m.items():
            table[(arm, k)][name].append(v)
        per_item[(arm, k)][item]["crps"].append(m["crps"])
    all_arms = arms + ["oracle"]
    summary = {"n_test_episodes": len(test_eps), "seller_model": sm.meta, "belief_config": cfg.to_dict(),
               "sft_probe_exponent": sft_tau if sft_q else None,
               "language_model": lm.meta if lm else None, "llm_direct_parse_fail": dict(parse_fail),
               "belief": {}, "predictive": {}, "paired_crps": {}}
    ks = sorted({k for _, k in table})
    for arm in arms:
        for k in ks:
            cell = table.get((arm, k))
            if not cell:
                continue
            summary["belief"][f"{arm}@{k}"] = {name: float(np.mean(v)) for name, v in cell.items()} | {"n": len(cell["crps"])}
    for (arm, k), cell in pred.items():
        if len(cell["y_acc"]) < 20:
            continue
        summary["predictive"][f"{arm}@{k}"] = {
            "n": len(cell["y_acc"]), "base_acc": float(np.mean(cell["y_acc"])),
            "brier_acc": brier(cell["p_acc"], cell["y_acc"]), "ece_acc": ece(cell["p_acc"], cell["y_acc"]),
            "brier_walk": brier(cell["p_walk"], cell["y_walk"]),
        }
    # pooled predictive over all k
    for arm in all_arms:
        pa, ya, pw, yw = [], [], [], []
        for (a, k), cell in pred.items():
            if a == arm:
                pa += cell["p_acc"]; ya += cell["y_acc"]; pw += cell["p_walk"]; yw += cell["y_walk"]
        if ya:
            summary["predictive"][f"{arm}@all"] = {"n": len(ya), "base_acc": float(np.mean(ya)),
                                                  "brier_acc": brier(pa, ya), "ece_acc": ece(pa, ya),
                                                  "brier_walk": brier(pw, yw),
                                                  "brier_acc_const": brier([np.mean(ya)] * len(ya), ya)}
    # paired CRPS differences vs prior and vs action-only, clustered by item
    for arm in arms:
        for ref in ("prior", "action"):
            if arm == ref:
                continue
            for k in ks:
                a, b = per_item.get((arm, k)), per_item.get((ref, k))
                if not a or not b:
                    continue
                diffs = {}
                for item in a:
                    if item in b and len(a[item]["crps"]) == len(b[item]["crps"]):
                        diffs[item] = [x - y for x, y in zip(a[item]["crps"], b[item]["crps"])]
                if len(diffs) >= 10:
                    summary["paired_crps"][f"{arm}-{ref}@{k}"] = cluster_ci(diffs)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # label sanity: how the LLM's offer_assessment splits by whether the offer was truly below cost
    if evidence:
        conf = defaultdict(lambda: defaultdict(int))
        for resp, ep in test_resps:
            ev = evidence.get(f"{ep.key}/{resp.index}")
            if ev is None or resp.buyer_offer is None:
                continue
            below = resp.buyer_offer < ep.seller_reservation
            conf["x<r" if below else "x>=r"][ev.offer_assessment] += 1
        summary["label_by_truth"] = {k: dict(v) for k, v in conf.items()}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # print compact view
    print("\n== belief vs truth (mean over (episode,k)); CRPS/abs_err in units of budget ==")
    print(f"{'arm':18s} {'k':>2s} {'n':>5s} {'absErr':>7s} {'CRPS':>7s} {'logS':>7s} {'cov80':>6s} {'w80':>6s}")
    for arm in arms:
        for k in ks:
            c = summary["belief"].get(f"{arm}@{k}")
            if c:
                print(f"{arm:18s} {k:2d} {c['n']:5d} {c['abs_err']:7.4f} {c['crps']:7.4f} {c['log_score']:7.3f} "
                      f"{c['cover80']:6.3f} {c['width80']:6.3f}")
    print("\n== predicting the seller's next action (pooled over k) ==")
    for arm in all_arms:
        c = summary["predictive"].get(f"{arm}@all")
        if c:
            print(f"{arm:18s} n={c['n']:5d} base={c['base_acc']:.3f} brier_acc={c['brier_acc']:.4f} "
                  f"(const {c['brier_acc_const']:.4f}) ece={c['ece_acc']:.4f} brier_walk={c['brier_walk']:.4f}")
    print("\n== paired CRPS difference (negative = better), 95% CI clustered by item ==")
    for key, (p, lo, hi) in summary["paired_crps"].items():
        print(f"{key:32s} {p:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    if "label_by_truth" in summary:
        print("\n== LLM offer_assessment by truth ==")
        for k, v in summary["label_by_truth"].items():
            n = sum(v.values())
            print(k, n, {lab: round(v.get(lab, 0) / n, 3) for lab in OFFER_LABELS})


if __name__ == "__main__":
    main()
