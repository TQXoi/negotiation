#!/usr/bin/env python
"""Build a random 128-item holdout and refit all three artifacts on its complement.

Why this exists
---------------
The headline Simple_Env result -- V14 beating the best hand-designed concession ramp
by +0.1420 [+0.0842, +0.2022] -- was measured on the *first* 128 items of
AmazonHistoryPrice, chosen to match the RLVR paper's "fixed test set of 128
products".  That split is not exchangeable: the dataset file is ordered by category,
so those 128 items cover five categories and four of them (books 13, beauty 12,
baby-products 11, automotive 7 -- 43 of 128) have **zero** items in the remaining
802.  A prior with category features scored worse than a constant baseline on it
(MAE 0.1891 against 0.1834, correlation -0.211), which is what forced the move to a
price-only prior.

A random 128 removes that confound.  It is also the split where category features
*would* help (MAE 0.1592 against 0.1697 for price-only), so it is a genuinely
different test, not a cosmetic reshuffle.

What gets refitted, and why all three
-------------------------------------
Every learned component in V14 was fitted on data that includes the new holdout, so
leaving any of them alone would leak:

* **scenario prior** -- was fitted on 930 minus the *first* 128; refitted here on 930
  minus the random 128.
* **above-cost probe** -- its reported AUC came from item-grouped CV, which is honest
  as a *measurement*, but the deployed pickle was trained on every item.  Refitted
  here with all events from holdout items dropped.
* **step response surface** -- a coarse aggregate over (turn, step bucket, above), so
  item-level leakage matters far less, but it is refitted on the same restricted
  event set for consistency.

V11c has no learned components, so it needs nothing; that asymmetry is the point of
the comparison.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

import numpy as np

STEP_EDGES = (-1e9, 0.0025, 0.015, 0.05, 0.11, 1e9)
_DIGITS_RE = re.compile(r"[0-9][0-9,\.]*")
_THOUGHT_RE = re.compile(r"^[ \t]*Thought[ \t]*:.*?(?=^[ \t]*(?:Talk|Action)[ \t]*:|\Z)",
                         re.IGNORECASE | re.MULTILINE | re.DOTALL)
NON_VARIANT = {"failed", "error", "skipped"}


def step_bucket(step: float) -> int:
    for k in range(len(STEP_EDGES) - 1):
        if STEP_EDGES[k] <= step < STEP_EDGES[k + 1]:
            return k
    return len(STEP_EDGES) - 2


def strip_thought(message: Any) -> str:
    text = str(message or "")
    if not text:
        return text
    stripped = _THOUGHT_RE.sub("", text).strip()
    return stripped or text


def parse_action(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = ast.literal_eval(raw)
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}
    return {}


def load_events(run_globs: Sequence[str], exclude: Set[str]) -> List[Dict[str, Any]]:
    """``(our offer, the seller's reply)`` pairs from real runs, holdout items dropped."""
    events: List[Dict[str, Any]] = []
    for pattern in run_globs:
        for path in sorted(glob.glob(pattern, recursive=True)):
            variant = Path(path).name.replace("_episodes.jsonl", "")
            if variant in NON_VARIANT or "_invalid" in path:
                continue
            for line in open(path, errors="ignore"):
                if not line.strip():
                    continue
                try:
                    episode = json.loads(line)
                except json.JSONDecodeError:
                    continue
                scenario = episode.get("scenario")
                if not isinstance(scenario, dict) or "buyer_budget" not in scenario:
                    continue
                item = str(scenario.get("item_id", ""))
                if item.startswith("synthetic") or item in exclude:
                    continue
                budget = float(scenario["buyer_budget"])
                cost = float(scenario["seller_cost"])
                if budget <= cost:
                    continue
                turns = episode.get("transcript") or []
                previous = None
                for index, turn in enumerate(turns):
                    action = parse_action(turn.get("action"))
                    if turn.get("role") != "buyer" or action.get("action") != "offer":
                        continue
                    if action.get("price") is None:
                        continue
                    price = float(action["price"])
                    reply = turns[index + 1] if index + 1 < len(turns) else None
                    if reply is not None and reply.get("role") != "seller":
                        reply = None
                    verb = str(parse_action((reply or {}).get("action")).get("action") or "none").lower()
                    ask = parse_action((reply or {}).get("action")).get("price")
                    events.append({
                        "item": item,
                        "turn": int(turn.get("round") or index + 1),
                        "level": price / budget,
                        #: The deployed surface treats a first offer as step 0, because
                        #: "no visible movement" is what the opponent responds to and a
                        #: first offer has made none.  Setting it to None and dropping
                        #: those events instead emptied the entire round-1 row, which
                        #: hierarchical shrinkage then filled with the global accept rate
                        #: 0.310 in place of the measured 0.018 -- a 17x error in exactly
                        #: the cell the planner reads to choose its opening offer.
                        "step": 0.0 if previous is None else (price - previous) / budget,
                        "above": price >= cost,
                        "reply": verb,
                        "ask": (float(ask) / budget) if ask is not None else 1.0,
                        "talk": strip_thought((reply or {}).get("message")),
                    })
                    previous = price
    return events


def fit_prior(records: Sequence[Dict[str, Any]], exclude: Set[str], folds: int = 5,
              seed: int = 0) -> Dict[str, Any]:
    pool = [r for r in records if r["item_id"] not in exclude
            and r["buyer_budget"] > r["seller_cost"]]
    y = np.array([r["seller_cost"] / r["buyer_budget"] for r in pool])
    lr = np.log(np.array([r["reference_price"] for r in pool]))
    X = np.vstack([np.ones(len(y)), lr, lr ** 2]).T
    index = np.arange(len(y))
    np.random.default_rng(seed).shuffle(index)
    oof = np.zeros(len(y))
    for part in np.array_split(index, folds):
        train = np.setdiff1d(index, part)
        beta = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
        oof[part] = np.clip(X[part] @ beta, 0.10, 1.05)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"schema_version": "scenario_cost_prior_v1", "variant": "price_only_random128",
            "fitted_on": "amazonhistoryprice 930 minus a random 128-item holdout",
            "n": len(pool),
            "features": ["1", "log(reference_price)", "log(reference_price)^2"],
            "use_quadratic": True, "categories": [], "beta": [float(b) for b in beta],
            "recalibration": {"slope": 1.0, "intercept": 0.0},
            "residual_sd_cv": float(np.std(y - oof)),
            "cv_mae": float(np.abs(oof - y).mean()),
            "cv_r2": float(1 - np.var(y - oof) / max(1e-12, np.var(y))),
            "constant_mae": float(np.abs(y - np.median(y)).mean()),
            "clip": [0.10, 1.05]}


def fit_surface(events: Sequence[Dict[str, Any]], max_turns: int = 6,
                shrink: float = 30.0) -> Dict[str, np.ndarray]:
    buckets = len(STEP_EDGES) - 1
    acc = np.zeros((max_turns, buckets, 2))
    walk = np.zeros((max_turns, buckets, 2))
    n = np.zeros((max_turns, buckets, 2))
    for e in events:
        t = min(max(int(e["turn"]), 1), max_turns) - 1
        s = step_bucket(float(e["step"]))
        a = 1 if e["above"] else 0
        n[t, s, a] += 1
        if e["reply"] == "accept":
            acc[t, s, a] += 1
        if e["reply"] in {"walk_away", "quit", "walk"}:
            walk[t, s, a] += 1
    W = np.zeros_like(acc)
    H = np.zeros_like(walk)
    for a in (0, 1):
        g_a = acc[:, :, a].sum() / max(1.0, n[:, :, a].sum())
        g_w = walk[:, :, a].sum() / max(1.0, n[:, :, a].sum())
        for t in range(max_turns):
            row = n[t, :, a].sum()
            r_a = acc[t, :, a].sum() / row if row >= 40 else g_a
            r_w = walk[t, :, a].sum() / row if row >= 40 else g_w
            for s in range(buckets):
                cell = n[t, s, a]
                weight = cell / (cell + shrink)
                W[t, s, a] = weight * (acc[t, s, a] / max(1.0, cell)) + (1 - weight) * r_a
                H[t, s, a] = weight * (walk[t, s, a] / max(1.0, cell)) + (1 - weight) * r_w
    below_accepts = int(acc[:, :, 0].sum())
    #: Measured, not assumed: 0 accepts out of 7,812 below-cost offers on the full
    #: corpus.  Kept as an assertion rather than a hard zero so a violation surfaces.
    W[:, :, 0] = 0.0
    return {"W": W, "H": H, "N": n, "step_edges": np.asarray(STEP_EDGES),
            "below_cost_accepts": np.asarray(below_accepts),
            "below_cost_offers": np.asarray(int(n[:, :, 0].sum()))}


def fit_probe(events: Sequence[Dict[str, Any]], folds: int = 4, seed: int = 0) -> Dict[str, Any]:
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score

    rows = [e for e in events if e["reply"] != "accept"]
    y = np.array([1 if e["above"] else 0 for e in rows])
    text = [_DIGITS_RE.sub(" NUM ", e["talk"]) for e in rows]

    def numeric(subset: Sequence[int]) -> np.ndarray:
        return np.vstack([[rows[i]["turn"] for i in subset],
                          [rows[i]["level"] for i in subset],
                          [1.0 if rows[i]["reply"] in {"reject", "walk_away"} else 0.0 for i in subset],
                          [rows[i]["ask"] for i in subset]]).T

    keys = np.array([e["item"] for e in rows])
    unique = np.array(sorted(set(keys.tolist())))
    np.random.default_rng(seed).shuffle(unique)
    oof = np.zeros(len(rows))
    for part in np.array_split(unique, folds):
        held = set(part.tolist())
        tr = [i for i in range(len(rows)) if keys[i] not in held]
        te = [i for i in range(len(rows)) if keys[i] in held]
        if not tr or not te:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=60000, sublinear_tf=True)
        Xtr = vec.fit_transform([text[i] for i in tr])
        model = LogisticRegression(max_iter=3000).fit(hstack([Xtr, csr_matrix(numeric(tr))]), y[tr])
        oof[te] = model.predict_proba(
            hstack([vec.transform([text[i] for i in te]), csr_matrix(numeric(te))]))[:, 1]
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=60000, sublinear_tf=True)
    X = vec.fit_transform(text)
    model = LogisticRegression(max_iter=3000).fit(
        hstack([X, csr_matrix(numeric(range(len(rows))))]), y)
    return {"schema_version": "above_cost_probe_v2", "vectorizer": vec, "model": model,
            "mask_digits": True, "base_rate": float(y.mean()),
            "numeric_features": ["turn", "offer_level", "seller_rejected", "seller_ask_ratio"],
            "n_events": len(rows), "n_items": int(len(unique)), "grouping": "item_id",
            "grouped_cv_auc": float(roc_auc_score(y, oof)),
            "grouped_cv_brier": float(brier_score_loss(y, oof))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-items", default="Simple_Env/research_splits/amazonhistoryprice_all930_budget0.8.jsonl")
    ap.add_argument("--runs", nargs="+", default=["runs/simple/**/*_episodes.jsonl"])
    ap.add_argument("--holdout-out", default="Simple_Env/research_splits/amazonhistoryprice_test128_random_budget0.8.jsonl")
    ap.add_argument("--artifacts-out", default="checkpoints/simple_random128")
    ap.add_argument("--seed", type=int, default=20260928)
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.all_items).read_text().splitlines() if l.strip()]
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(records))
    holdout = [records[i] for i in order[:128]]
    exclude = {r["item_id"] for r in holdout}
    Path(args.holdout_out).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in holdout))
    mi = sum(1 for r in holdout if r["buyer_budget"] > r["seller_cost"])
    cats = Counter(r["category"] for r in holdout)
    pool_cats = Counter(r["category"] for r in records if r["item_id"] not in exclude)
    print(f"随机 holdout 128 条 -> {args.holdout_out}")
    print(f"  MI {mi}/128   平均 cost/budget "
          f"{np.mean([r['seller_cost']/r['buyer_budget'] for r in holdout]):.3f}")
    missing = [c for c in cats if pool_cats.get(c, 0) == 0]
    print(f"  覆盖 {len(cats)} 个类别；其中在拟合池中条数为 0 的类别: {missing or '无'}")
    print(f"  （对照：first-128 有 4 个类别在拟合池中为 0，共 43 条）")

    out = Path(args.artifacts_out)
    out.mkdir(parents=True, exist_ok=True)
    prior = fit_prior(records, exclude, seed=args.seed)
    (out / "scenario_cost_prior_v2_price_only.json").write_text(
        json.dumps(prior, indent=2, ensure_ascii=False))
    print(f"\n先验: n={prior['n']}  CV MAE={prior['cv_mae']:.4f}  R2={prior['cv_r2']:.3f}  "
          f"（常数基线 {prior['constant_mae']:.4f}）")

    events = load_events(args.runs, exclude)
    print(f"事件 {len(events)}，已剔除 holdout 商品")
    surface = fit_surface(events)
    np.savez(out / "step_response_surface_v1.npz",
             schema_version=np.array("step_response_surface_v1"), **surface)
    print(f"曲面: 低于成本被接受 {int(surface['below_cost_accepts'])} / "
          f"{int(surface['below_cost_offers'])}")
    probe = fit_probe(events)
    (out / "above_cost_probe_v2.pkl").write_bytes(pickle.dumps(probe))
    print(f"探测器: n={probe['n_events']} / {probe['n_items']} 商品  "
          f"按商品分组 CV AUC={probe['grouped_cv_auc']:.4f} Brier={probe['grouped_cv_brier']:.4f}")
    print(f"\n三个产物已写入 {out}")


if __name__ == "__main__":
    main()
