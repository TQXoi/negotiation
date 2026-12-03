#!/usr/bin/env python
"""Text reader + per-turn calibration for the Simple_Env belief (first-128 split), fitted on validation items only.

Design and pre-registered criteria: docs/shared/2026-10-09_读话模块与后期校准_设计_CN.md.

Items: test = first-128; validation = the other items whose md5(item_id) % 10 == 0 (the split the 30B SFT reader
held out); training = the rest.  Stages:
  probe    refit the TF-IDF above-cost reader (same vectorizer / classifier settings as above_cost_probe_v2_clean802,
           which had seen the validation items) on training items only
  extract  LLM language evidence for the validation episodes (needs the base model at --model-spec)
  fit      on validation episodes: the reader's likelihood exponent, then per-turn tempering beta_k for the full
           belief and for full + reader (each chosen to minimise mean CRPS); write checkpoints/bpg/simple_first128_v2b_rc
  report   test-pool replay (logged dialogues, report only): CRPS, pinball (10/50/90%), 80% coverage per turn for
           full, full + reader, full + 30B SFT reader, and the calibrated versions; paired by item
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.belief import BeliefConfig, GridBelief, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import iter_simple_env  # noqa: E402
from framework.bpg.evidence import LanguageEvidence, LanguageEvidenceModel, extraction_prompt, probe_log_likelihood  # noqa: E402
from framework.bpg.seller_model import GRID, SellerResponseModel  # noqa: E402
from framework.reservation_belief import AboveCostProbe, ScenarioCostPrior  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
BASE = Path("checkpoints/bpg/simple_first128_v2b")
OUT_ART = Path("checkpoints/bpg/simple_first128_v2b_rc")
CELL = GRID[1] - GRID[0]
DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
BETAS = [round(b, 2) for b in np.arange(0.3, 1.51, 0.1)]
TAUS = [1.0, 0.7, 0.5, 0.35, 0.25, 0.15]
KMAX = 6


def is_val(item: str) -> bool:
    return int(hashlib.md5(item.encode()).hexdigest(), 16) % 10 == 0


def crps(p, r):
    return float(np.sum((np.cumsum(p) - (GRID >= r)) ** 2) * CELL)


def quant(p, a):
    return float(np.interp(a, np.cumsum(p), GRID))


def pinball(p, r):
    return float(np.mean([max(a * (r - quant(p, a)), (a - 1) * (r - quant(p, a))) for a in (.1, .5, .9)]))


def cover(p, r):
    return float(quant(p, .1) <= r <= quant(p, .9))


def temper(log_prior, log_post, beta):
    lp = log_prior + beta * (log_post - log_prior)
    q = np.exp(lp - lp.max())
    return q / q.sum()


def probe_events(eps):
    rows = []
    for e in eps:
        for r in e.responses:
            if r.buyer_offer is None or r.action == "accept":
                continue
            rows.append((DIGITS.sub(" NUM ", f"Talk: {r.talk}"), [float(r.round), r.buyer_offer / e.budget,
                         1.0 if r.action in ("reject", "walk") else 0.0, (r.price / e.budget) if r.price is not None else 1.0],
                         int(r.buyer_offer >= e.seller_reservation)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="probe,extract,fit,report")
    ap.add_argument("--model-spec", default="openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base")
    ap.add_argument("--work", default="runs/bpg/reader_cal")
    ap.add_argument("--test-evidence", default="runs/bpg/c1_replay_first128_v2b/evidence.jsonl")
    ap.add_argument("--sft-predictions", default="runs/bpg/sft_probe_first128/predictions_30b.jsonl")
    ap.add_argument("--sft-base-rate", type=float, default=0.468)
    a = ap.parse_args()
    stages = set(a.stages.split(","))
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    test_items = {json.loads(l)["item_id"] for l in open(TEST) if l.strip()}
    eps = [e for e in iter_simple_env() if e.seller_reservation is not None]
    train = [e for e in eps if e.item_id not in test_items and not is_val(e.item_id)]
    val = [e for e in eps if e.item_id not in test_items and is_val(e.item_id) and e.responses]
    test = [e for e in eps if e.item_id in test_items and e.responses]
    print(json.dumps({"train_eps": len(train), "val_eps": len(val), "val_items": len({e.item_id for e in val}),
                      "test_eps": len(test)}), flush=True)
    probe_path = work / "above_cost_probe_v2_noval.pkl"

    # ------------------------------------------------------------ probe
    if "probe" in stages:
        from scipy.sparse import csr_matrix, hstack
        from sklearn.base import clone
        from sklearn.metrics import roc_auc_score
        ref = pickle.loads((BASE / "above_cost_probe_v2_clean802.pkl").read_bytes())
        tr, va = probe_events(train), probe_events(val)
        vec, clf = clone(ref["vectorizer"]), clone(ref["model"])
        Xt = hstack([vec.fit_transform([t for t, _, _ in tr]), csr_matrix(np.array([n for _, n, _ in tr]))]).tocsr()
        yt = np.array([y for _, _, y in tr])
        clf.fit(Xt, yt)
        Xv = hstack([vec.transform([t for t, _, _ in va]), csr_matrix(np.array([n for _, n, _ in va]))]).tocsr()
        yv = np.array([y for _, _, y in va])
        auc = float(roc_auc_score(yv, clf.predict_proba(Xv)[:, 1]))
        blob = {**{k: v for k, v in ref.items() if k not in ("vectorizer", "model")}, "vectorizer": vec, "model": clf,
                "base_rate": float(yt.mean()), "n_events": len(tr), "n_items": len({e.item_id for e in train}),
                "grouping": "item_id (validation and test items excluded)", "val_auc": auc}
        blob.pop("grouped_cv_auc", None); blob.pop("grouped_cv_brier", None)
        probe_path.write_bytes(pickle.dumps(blob))
        print(json.dumps({"probe_train_events": len(tr), "probe_val_events": len(va), "val_auc": round(auc, 4),
                          "base_rate": round(float(yt.mean()), 4)}), flush=True)

    # ------------------------------------------------------------ extract
    ev_path = work / "evidence_val.jsonl"
    if "extract" in stages:
        from framework.bpg.llm import LLMRunner
        runner = LLMRunner(a.model_spec, work / "llm_cache.jsonl", workers=48)
        done = {json.loads(l)["id"] for l in open(ev_path)} if ev_path.exists() else set()
        todo = [(e, r) for e in val for r in e.responses if f"{e.key}/{r.index}" not in done]
        texts = runner.many([extraction_prompt(r, e) for e, r in todo], max_tokens=160)
        with open(ev_path, "a") as f:
            for (e, r), t in zip(todo, texts):
                ev = LanguageEvidence.from_text(t)
                f.write(json.dumps({"id": f"{e.key}/{r.index}", **ev.to_dict(), "parsed": ev.parsed}) + "\n")
        print(json.dumps({"extracted": len(todo)}), flush=True)

    # ------------------------------------------------------------ shared pieces for fit / report
    sm = SellerResponseModel.load(BASE / "seller_model.pkl")
    lm = LanguageEvidenceModel.load(BASE / "language_evidence.json")
    cfg = BeliefConfig.from_dict(json.loads((BASE / "belief_config.json").read_text())["config"])
    prior_m = ScenarioCostPrior(BASE / "scenario_cost_prior.json")

    def load_ev(path):
        out = {}
        if Path(path).exists():
            for line in open(path):
                row = json.loads(line)
                out[row["id"]] = LanguageEvidence(**{k: row[k] for k in ("offer_assessment", "firmness", "stated_floor", "quote")},
                                                  parsed=row.get("parsed", True))
        return out

    sft = {}
    if Path(a.sft_predictions).exists():
        sft = {json.loads(l)["id"]: json.loads(l)["q"] for l in open(a.sft_predictions)}

    def trajectories(ep_list, evidence, reader, reader_tau, kind):
        """Per episode: (r_true, item, [log_prior, log_post after k = 1..]) for belief kind full / full+reader / full+sft."""
        out = []
        for e in ep_list:
            if not all(f"{e.key}/{r.index}" in evidence for r in e.responses[:KMAX]):
                continue
            pr = gaussian_prior(prior_m.mean(e.list_price, e.category), prior_m.residual_sd)
            b = GridBelief(pr, sm, lm, config=cfg)
            posts = []
            for r in e.responses[:KMAX]:
                extra = None
                if kind == "full+reader" and r.buyer_offer is not None and r.action != "accept":
                    x = r.buyer_offer / e.budget
                    ask = r.price / e.budget if r.price is not None else 1.0
                    q = min(max(reader.predict(f"Talk: {r.talk}", r.round, x, r.action in ("reject", "walk"), ask), 1e-3), 1 - 1e-3)
                    br = reader.base_rate
                    extra = reader_tau * np.where(GRID <= x, np.log(q / br), np.log((1 - q) / (1 - br)))
                elif kind == "full+sft" and r.buyer_offer is not None:
                    q = sft.get(f"{e.key}/{r.index}")
                    extra = reader_tau * probe_log_likelihood(q, r.buyer_offer / e.budget, a.sft_base_rate) if q is not None else None
                b.observe(r, e, evidence[f"{e.key}/{r.index}"], extra_factor=extra)
                posts.append(b.log_post.copy())
            out.append((e.seller_reservation / e.budget, e.item_id, np.log(np.maximum(pr, 1e-300)), posts))
        return out

    def mean_crps(trajs, betas=None, k=None):
        vals = []
        for r_true, _, lp0, posts in trajs:
            ks = [k] if k is not None else range(1, len(posts) + 1)
            for kk in ks:
                if kk <= len(posts):
                    beta = betas.get(str(kk), 1.0) if betas else 1.0
                    vals.append(crps(temper(lp0, posts[kk - 1], beta), r_true))
        return float(np.mean(vals)) if vals else float("nan"), len(vals)

    def fit_betas(trajs):
        betas = {}
        for k in range(1, KMAX + 1):
            n = sum(1 for t in trajs if len(t[3]) >= k)
            if n < 50:
                betas[str(k)] = betas.get(str(k - 1), 1.0)
                continue
            scores = {b: np.mean([crps(temper(t[2], t[3][k - 1], b), t[0]) for t in trajs if len(t[3]) >= k]) for b in BETAS}
            betas[str(k)] = min(scores, key=scores.get)
        return betas

    # ------------------------------------------------------------ fit
    if "fit" in stages:
        ev_val = load_ev(ev_path)
        reader = AboveCostProbe(probe_path)
        tau_scores = {}
        for tau in TAUS:
            tau_scores[tau] = mean_crps(trajectories(val, ev_val, reader, tau, "full+reader"))[0]
        tau = min(tau_scores, key=tau_scores.get)
        sft_scores = {t: mean_crps(trajectories(val, ev_val, None, t, "full+sft"))[0] for t in TAUS} if sft else {}
        sft_tau = min(sft_scores, key=sft_scores.get) if sft_scores else None
        tr_full = trajectories(val, ev_val, None, 0, "full")
        tr_reader = trajectories(val, ev_val, reader, tau, "full+reader")
        beta = {"full": fit_betas(tr_full), "full+reader": fit_betas(tr_reader)}
        if OUT_ART.exists():
            shutil.rmtree(OUT_ART)
        shutil.copytree(BASE, OUT_ART)
        shutil.copy2(probe_path, OUT_ART / probe_path.name)
        (OUT_ART / "reader.json").write_text(json.dumps({"probe": probe_path.name, "exponent": tau,
                                                         "chosen_on": "validation items, mean CRPS over turns 1-6",
                                                         "scores": tau_scores}, indent=1))
        (OUT_ART / "belief_calibration.json").write_text(json.dumps({"beta": beta, "grid": BETAS,
                                                                     "chosen_on": "validation items, per-turn mean CRPS",
                                                                     "val_trajectories": len(tr_full)}, indent=1))
        fit_rep = {"reader_exponent": tau, "reader_scores": tau_scores, "sft_exponent": sft_tau, "sft_scores": sft_scores,
                   "beta": beta, "val_trajectories": len(tr_full)}
        (work / "fit.json").write_text(json.dumps(fit_rep, indent=1))
        print(json.dumps(fit_rep), flush=True)

    # ------------------------------------------------------------ report
    if "report" in stages:
        fit_rep = json.loads((work / "fit.json").read_text())
        ev_test = load_ev(a.test_evidence)
        reader = AboveCostProbe(OUT_ART / probe_path.name)
        T = {"full": trajectories(test, ev_test, None, 0, "full"),
             "full+reader": trajectories(test, ev_test, reader, fit_rep["reader_exponent"], "full+reader")}
        if fit_rep.get("sft_exponent") is not None:
            T["full+sft30b"] = trajectories(test, ev_test, None, fit_rep["sft_exponent"], "full+sft")
        arms = {"full": (T["full"], None), "full+reader": (T["full+reader"], None),
                "full+cal": (T["full"], fit_rep["beta"]["full"]), "full+reader+cal": (T["full+reader"], fit_rep["beta"]["full+reader"])}
        if "full+sft30b" in T:
            arms["full+sft30b"] = (T["full+sft30b"], None)
        rep = {"test_trajectories": len(T["full"]), "fit": fit_rep, "per_k": {}, "paired_vs_full": {}}
        rng = np.random.default_rng(0)
        per_item = defaultdict(lambda: defaultdict(list))
        for arm, (trajs, betas) in arms.items():
            for k in range(1, KMAX + 1):
                c, pb, cv, n = [], [], [], 0
                for r_true, item, lp0, posts in trajs:
                    if len(posts) >= k:
                        p = temper(lp0, posts[k - 1], (betas or {}).get(str(k), 1.0))
                        c.append(crps(p, r_true)); pb.append(pinball(p, r_true)); cv.append(cover(p, r_true)); n += 1
                        per_item[arm][item].append(pinball(p, r_true))
                if n:
                    rep["per_k"][f"{arm}@{k}"] = {"crps": round(float(np.mean(c)), 4), "pinball": round(float(np.mean(pb)), 4),
                                                  "cover80": round(float(np.mean(cv)), 3), "n": n}
        items = sorted(per_item["full"])
        for arm in arms:
            if arm == "full":
                continue
            d = np.array([np.mean(per_item[arm][i]) - np.mean(per_item["full"][i]) for i in items if per_item[arm][i]])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            rep["paired_vs_full"][arm] = [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4),
                                          round(float(np.quantile(bs, .975)), 4), len(d)]
        (work / "report.json").write_text(json.dumps(rep, indent=1))
        for arm in arms:
            print(f"{arm:18s}", " ".join(f"k{k}: pb {rep['per_k'][f'{arm}@{k}']['pinball']:.4f} cov {rep['per_k'][f'{arm}@{k}']['cover80']:.2f}"
                                       for k in range(1, KMAX + 1) if f"{arm}@{k}" in rep["per_k"]))
        print("paired pinball vs full (test items):", rep["paired_vs_full"])


if __name__ == "__main__":
    main()
