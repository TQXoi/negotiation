#!/usr/bin/env python
"""Measure the three artifacts the belief-planner framework needs, in any environment.

What the framework actually is
-----------------------------
The parts that transfer are two pieces of logic:

* ``framework/reservation_belief.ReservationBelief`` -- a grid posterior over the
  counterparty's reservation value, updated from their language;
* ``framework/belief_dp_planner.BeliefDPPlanner`` -- optimal stopping over
  ``(turn, our own last offer)`` against a measured response surface.

Everything else is an *environment measurement*.  Nothing in the Simple_Env result
justifies reusing Simple_Env's numbers elsewhere: the surface was fitted to one
seller prompt, and the whole point of porting is to find out whether its structure
holds. This script re-derives all three artifacts from logs, so a port costs one
small extractor rather than a reimplementation.

The three artifacts
-------------------
1. **Step-indexed response surface** ``(turns x step buckets x above/below)`` giving
   ``P(accept)`` and ``P(walk)``.  Indexed by our own *concession step*, because in
   Simple_Env the exit hazard is driven by absence of movement rather than by price
   level: 14 of 15 mutual-interest walk-aways had our last offer already above the
   opponent's cost, and 32.9% of consecutive offers were bit-identical.
2. **Above-reservation probe** -- ``P(our offer >= their reservation | their words)``.
   In Simple_Env this reached item-grouped, digit-masked CV AUC 0.9540 against
   0.8315 for numeric features alone.
3. **Scenario prior** over the reservation ratio, from features visible before the
   first message.  Optional: pass ``--prior-features`` to enable it.

Input format
------------
A JSONL file where each line is one episode::

    {"episode_id": "...",              # groups events for cross-validation
     "scenario_id": "...",             # groups episodes; use for CV splits
     "own_cap": 100.0,                 # our budget / walk-away value
     "opponent_reservation": 62.0,     # ground truth, for labels only
     "features": {"log_price": 4.6, "category": "electronics"},   # optional
     "turns": [{"role": "self"|"opponent", "round": 1,
                "price": 45.0,          # null for non-price actions
                "action": "offer"|"accept"|"reject"|"walk_away",
                "message": "..."}]}

``--self-role`` names which role is us.  Grouping for every split is by
``scenario_id``, never by episode: the same scenario replayed under several
policies otherwise leaks its prices across folds, which inflated one of this
project's own measurements from 0.035 to 0.173 of explained variance.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: Concession-step bucket edges, as a fraction of our own cap.  The first bucket
#: holds "no visible movement", which is the behaviour the exit hazard responds to.
STEP_EDGES = (-1e9, 0.0025, 0.015, 0.05, 0.11, 1e9)
_DIGITS_RE = re.compile(r"[0-9][0-9,\.]*")
_THOUGHT_RE = re.compile(r"^[ \t]*Thought[ \t]*:.*?(?=^[ \t]*(?:Talk|Action)[ \t]*:|\Z)",
                         re.IGNORECASE | re.MULTILINE | re.DOTALL)


def step_bucket(step: float) -> int:
    for k in range(len(STEP_EDGES) - 1):
        if STEP_EDGES[k] <= step < STEP_EDGES[k + 1]:
            return k
    return len(STEP_EDGES) - 2


def public_text(message: Any, strip_private: bool) -> str:
    """The opponent's words as the protocol allows them to be heard.

    ``strip_private`` removes a ``Thought:`` block.  Check whether the host
    forwards it before deciding: in Simple_Env it did, and the opponent stated its
    own hidden cost in 97.7% of messages, so every measurement there had to be
    taken twice.
    """
    text = str(message or "")
    if strip_private and text:
        stripped = _THOUGHT_RE.sub("", text).strip()
        return stripped or text
    return text


def extract_events(episodes: Iterable[Dict[str, Any]], self_role: str,
                   strip_private: bool) -> List[Dict[str, Any]]:
    """One record per ``(our offer, the reply it drew)`` pair."""
    events: List[Dict[str, Any]] = []
    for ep in episodes:
        cap = float(ep.get("own_cap") or 0.0)
        res = ep.get("opponent_reservation")
        if cap <= 0 or res is None:
            continue
        res = float(res)
        if res >= cap:
            continue  # no zone of agreement: the reward is 0 either way
        turns = ep.get("turns") or []
        previous: Optional[float] = None
        for index, turn in enumerate(turns):
            if turn.get("role") != self_role:
                continue
            if turn.get("action") != "offer" or turn.get("price") is None:
                continue
            price = float(turn["price"])
            reply = turns[index + 1] if index + 1 < len(turns) else None
            if reply is not None and reply.get("role") == self_role:
                reply = None
            verb = str((reply or {}).get("action") or "none").lower()
            ask = (float(reply["price"]) / cap) if (reply or {}).get("price") is not None else 1.0
            events.append({
                "episode_id": ep.get("episode_id"),
                "scenario_id": ep.get("scenario_id") or ep.get("episode_id"),
                "turn": int(turn.get("round") or index + 1),
                "level": price / cap,
                "step": 0.0 if previous is None else (price - previous) / cap,
                "has_previous": previous is not None,
                "above": price >= res,
                "margin": (price - res) / cap,
                "reply": verb,
                "ask": ask,
                "opponent_text": public_text((reply or {}).get("message"), strip_private),
            })
            previous = price
    return events


def fit_surface(events: Sequence[Dict[str, Any]], max_turns: int,
                shrink: float = 30.0) -> Dict[str, np.ndarray]:
    """Hierarchical-shrinkage estimate of ``P(accept)`` and ``P(walk)``.

    Cells are shrunk toward their ``(turn, above)`` margin and then toward the
    ``above`` margin, so thin cells do not produce confident nonsense.  The
    below-reservation acceptance row is then forced to exactly 0: in Simple_Env
    that was measured, not assumed -- 0 accepts out of 6,094 below-cost offers.
    """
    buckets = len(STEP_EDGES) - 1
    acc = np.zeros((max_turns, buckets, 2))
    walk = np.zeros((max_turns, buckets, 2))
    n = np.zeros((max_turns, buckets, 2))
    usable = [e for e in events if e["has_previous"]]
    for e in usable:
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
        g_acc = acc[:, :, a].sum() / max(1.0, n[:, :, a].sum())
        g_walk = walk[:, :, a].sum() / max(1.0, n[:, :, a].sum())
        for t in range(max_turns):
            row_n = n[t, :, a].sum()
            r_acc = acc[t, :, a].sum() / row_n if row_n >= 40 else g_acc
            r_walk = walk[t, :, a].sum() / row_n if row_n >= 40 else g_walk
            for s in range(buckets):
                cell = n[t, s, a]
                weight = cell / (cell + shrink)
                W[t, s, a] = weight * (acc[t, s, a] / max(1.0, cell)) + (1 - weight) * r_acc
                H[t, s, a] = weight * (walk[t, s, a] / max(1.0, cell)) + (1 - weight) * r_walk
    below_accepts = int(acc[:, :, 0].sum())
    W[:, :, 0] = 0.0
    return {"W": W, "H": H, "N": n, "step_edges": np.asarray(STEP_EDGES),
            "below_reservation_accepts": np.asarray(below_accepts),
            "below_reservation_offers": np.asarray(int(n[:, :, 0].sum()))}


def fit_probe(events: Sequence[Dict[str, Any]], mask_digits: bool = True,
              folds: int = 4, seed: int = 0) -> Dict[str, Any]:
    """``P(offer >= reservation | opponent's words, turn, level, reply, ask)``.

    Grouped by ``scenario_id`` and with digits masked.  Both matter: the loose
    grouping let a text model recognise a scenario by its prices, and masking cost
    nothing in Simple_Env (AUC 0.9506 with digits, 0.9540 without).
    """
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score

    rows = [e for e in events if e["reply"] != "accept"]
    if len(rows) < 200:
        raise SystemExit(f"only {len(rows)} usable events; need at least 200 to fit a probe")
    y = np.array([1 if e["above"] else 0 for e in rows])
    text = [_DIGITS_RE.sub(" NUM ", e["opponent_text"]) if mask_digits else e["opponent_text"]
            for e in rows]

    def numeric(subset: Sequence[int]) -> np.ndarray:
        return np.vstack([[rows[i]["turn"] for i in subset],
                          [rows[i]["level"] for i in subset],
                          [1.0 if rows[i]["reply"] in {"reject", "walk_away", "quit"} else 0.0
                           for i in subset],
                          [rows[i]["ask"] for i in subset]]).T

    keys = np.array([e["scenario_id"] for e in rows])
    unique = np.array(sorted(set(keys.tolist())))
    np.random.default_rng(seed).shuffle(unique)
    oof = np.zeros(len(rows))
    for part in np.array_split(unique, folds):
        held = set(part.tolist())
        tr = [i for i in range(len(rows)) if keys[i] not in held]
        te = [i for i in range(len(rows)) if keys[i] in held]
        if not te or not tr:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=60000, sublinear_tf=True)
        Xtr = vec.fit_transform([text[i] for i in tr])
        Xte = vec.transform([text[i] for i in te])
        model = LogisticRegression(max_iter=3000)
        model.fit(hstack([Xtr, csr_matrix(numeric(tr))]), y[tr])
        oof[te] = model.predict_proba(hstack([Xte, csr_matrix(numeric(te))]))[:, 1]
    auc = float(roc_auc_score(y, oof))
    brier = float(brier_score_loss(y, oof))

    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=60000, sublinear_tf=True)
    X = vec.fit_transform(text)
    model = LogisticRegression(max_iter=3000)
    model.fit(hstack([X, csr_matrix(numeric(range(len(rows))))]), y)
    # numeric-only control, same folds, so the language contribution is visible
    ctrl = np.zeros(len(rows))
    for part in np.array_split(unique, folds):
        held = set(part.tolist())
        tr = [i for i in range(len(rows)) if keys[i] not in held]
        te = [i for i in range(len(rows)) if keys[i] in held]
        if not te or not tr:
            continue
        ctrl[te] = LogisticRegression(max_iter=3000).fit(numeric(tr), y[tr]).predict_proba(numeric(te))[:, 1]
    return {"schema_version": "above_cost_probe_v2", "vectorizer": vec, "model": model,
            "mask_digits": mask_digits, "base_rate": float(y.mean()),
            "numeric_features": ["turn", "offer_level", "opponent_rejected", "opponent_ask_ratio"],
            "n_events": len(rows), "n_scenarios": int(len(unique)),
            "grouping": "scenario_id", "grouped_cv_auc": auc, "grouped_cv_brier": brier,
            "grouped_cv_auc_numeric_only": float(roc_auc_score(y, ctrl))}


def fit_prior(episodes: Sequence[Dict[str, Any]], feature_names: Sequence[str],
              folds: int = 5, seed: int = 0) -> Dict[str, Any]:
    """Linear prior on the reservation ratio from pre-dialogue features.

    Categorical features are deliberately *not* supported.  In Simple_Env a
    category dummy beat the alternatives inside the fit pool and then failed on the
    paper-style holdout, because that holdout is ordered by category and contained
    four categories with zero training items -- out-of-sample MAE 0.1891 against a
    0.1834 constant baseline, with correlation -0.211.  Pass continuous features
    that vary across groups, and check the reported holdout numbers before use.
    """
    usable = [ep for ep in episodes
              if ep.get("opponent_reservation") is not None and float(ep.get("own_cap") or 0) > 0
              and float(ep["opponent_reservation"]) < float(ep["own_cap"])
              and all(name in (ep.get("features") or {}) for name in feature_names)]
    if len(usable) < 100:
        raise SystemExit(f"only {len(usable)} episodes carry all prior features; need 100+")
    seen: Dict[str, Dict[str, Any]] = {}
    for ep in usable:
        seen.setdefault(str(ep.get("scenario_id") or ep.get("episode_id")), ep)
    rows = list(seen.values())
    y = np.array([float(ep["opponent_reservation"]) / float(ep["own_cap"]) for ep in rows])
    cols = [np.ones(len(rows))]
    for name in feature_names:
        v = np.array([float(ep["features"][name]) for ep in rows], dtype=float)
        cols += [v, v ** 2]
    X = np.vstack(cols).T
    idx = np.arange(len(rows))
    np.random.default_rng(seed).shuffle(idx)
    oof = np.zeros(len(rows))
    for part in np.array_split(idx, folds):
        tr = np.setdiff1d(idx, part)
        beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        oof[part] = np.clip(X[part] @ beta, 0.10, 1.05)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"schema_version": "scenario_cost_prior_v1", "variant": "measured_continuous",
            "features": ["1"] + [f"{n}^{p}" for n in feature_names for p in (1, 2)],
            "feature_names": list(feature_names), "use_quadratic": True, "categories": [],
            "beta": [float(b) for b in beta],
            "recalibration": {"slope": 1.0, "intercept": 0.0},
            "n": len(rows), "cv_mae": float(np.abs(oof - y).mean()),
            "cv_r2": float(1 - np.var(y - oof) / max(1e-12, np.var(y))),
            "residual_sd_cv": float(np.std(y - oof)),
            "constant_mae": float(np.abs(y - np.median(y)).mean()),
            "clip": [0.10, 1.05]}


def report_facts(events: Sequence[Dict[str, Any]], max_turns: int) -> None:
    """Print the three structural facts that decide whether the planner applies."""
    mi = list(events)
    below = [e for e in mi if not e["above"]]
    print("\n== 结构事实（决定 planner 是否适用）==")
    if below:
        acc = sum(1 for e in below if e["reply"] == "accept")
        print(f"  1. 低于对手保留值的报价：n={len(below)}  accept={acc}  "
              f"({acc/len(below):.4f})   —— 若为 0，硬阈值成立")
        early = [e for e in below if e["turn"] <= 2]
        if early:
            w = sum(1 for e in early if e["reply"] in {"walk_away", "quit"})
            print(f"  2. 前两轮低于保留值：n={len(early)}  walk={w} ({w/len(early):.4f})"
                  f"   —— 若为 0，早期试探免费")
    bands = [(0, 0.02), (0.02, 0.06), (0.06, 0.12), (0.12, 0.25), (0.25, 9)]
    print("  3. accept 随「高出保留值的幅度」变化（若不升，则贴着保留值报价最优）：")
    for lo, hi in bands:
        sub = [e for e in mi if e["above"] and lo <= e["margin"] < hi]
        if len(sub) >= 20:
            print(f"     +{lo:.0%}~{hi:.0%}: n={len(sub):<5} accept="
                  f"{sum(1 for e in sub if e['reply']=='accept')/len(sub):.3f}")
    steps = [(-9, 0.0025, "=0/极小"), (0.0025, 0.015, "0.25-1.5%"),
             (0.015, 0.05, "1.5-5%"), (0.05, 0.11, "5-11%"), (0.11, 9, ">11%")]
    print("  4. 在保留值之上时，accept / walk 随我方让步步长变化：")
    for lo, hi, label in steps:
        sub = [e for e in mi if e["above"] and e["has_previous"] and lo <= e["step"] < hi]
        if len(sub) >= 20:
            a = sum(1 for e in sub if e["reply"] == "accept") / len(sub)
            w = sum(1 for e in sub if e["reply"] in {"walk_away", "quit"}) / len(sub)
            print(f"     {label:<10} n={len(sub):<5} accept={a:.3f} walk={w:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, help="canonical JSONL, one episode per line")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--self-role", default="self")
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--strip-private-thought", action="store_true",
                    help="drop the opponent's Thought block before measuring; set this "
                         "whenever the host forwards it, and report both ways")
    ap.add_argument("--prior-features", default="",
                    help="comma-separated continuous feature names from episode['features']")
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args()

    episodes = [json.loads(line) for line in Path(args.episodes).read_text().splitlines() if line.strip()]
    events = extract_events(episodes, args.self_role, args.strip_private_thought)
    print(f"episode {len(episodes)}  ->  事件 {len(events)}  "
          f"(有前序报价 {sum(1 for e in events if e['has_previous'])})")
    print(f"回复分布: {dict(Counter(e['reply'] for e in events).most_common())}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    surface = fit_surface(events, args.max_turns)
    np.savez(out / "step_response_surface.npz",
             schema_version=np.array("step_response_surface_v1"), **surface)
    print(f"\n已写 {out/'step_response_surface.npz'}")
    print(f"  低于保留值的报价被接受: {int(surface['below_reservation_accepts'])} / "
          f"{int(surface['below_reservation_offers'])}")

    report_facts(events, args.max_turns)

    if not args.skip_probe:
        probe = fit_probe(events)
        (out / "above_cost_probe.pkl").write_bytes(pickle.dumps(probe))
        print(f"\n已写 {out/'above_cost_probe.pkl'}")
        print(f"  按 scenario 分组 CV: AUC={probe['grouped_cv_auc']:.4f} "
              f"Brier={probe['grouped_cv_brier']:.4f}  "
              f"(仅数值特征对照 AUC={probe['grouped_cv_auc_numeric_only']:.4f})")

    names = [n.strip() for n in args.prior_features.split(",") if n.strip()]
    if names:
        prior = fit_prior(episodes, names)
        (out / "scenario_prior.json").write_text(json.dumps(prior, indent=2, ensure_ascii=False))
        print(f"\n已写 {out/'scenario_prior.json'}")
        print(f"  {prior['n']} 个场景  CV MAE={prior['cv_mae']:.4f} R2={prior['cv_r2']:.3f} "
              f"(常数基线 {prior['constant_mae']:.4f})")


if __name__ == "__main__":
    main()
