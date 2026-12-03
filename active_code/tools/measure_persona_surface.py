#!/usr/bin/env python
"""Measure the two artifacts the persona-belief framework needs.

Produces, from canonical episodes carrying an ``opponent_type`` label:

1. ``persona_response_surface.npz`` -- ``P(accept)`` and ``P(walk)`` indexed by
   ``(turn bin, concession step bucket, above/below reservation, opponent type)``;
2. ``persona_classifier.pkl`` -- ``P(type | what the opponent just said)``.

Why the surface is fitted hierarchically
---------------------------------------
Adding a type dimension multiplies the cell count by the number of types, and Arena
episodes are short: the 700-episode bootstrap yields 442 transitions with a
computable concession step, about 63 per type.  A flat fit would be mostly noise.
So each cell is shrunk first toward the same cell **pooled across types**, then
toward the ``(turn, above)`` margin, then toward the global rate.  A type only
departs from pooled behaviour where it has the data to justify it, which is the
same discipline the Simple_Env surface used for thin step buckets.

Why folds are grouped by run, not by episode
--------------------------------------------
Arena's ``--runs R --episodes-per-run E`` means one opponent instance plays E
consecutive episodes and remembers them.  A run is therefore the independent unit.
Grouping by episode would let the same opponent instance appear on both sides of a
split -- the same mistake that inflated a Simple_Env text measurement from 0.035 to
0.173 of explained variance before it was caught.

Digits are masked for the same reason as in Simple_Env: a price identifies an
episode, not a personality.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

#: Bands of ``our price - their reservation``, as a fraction of our own cap.
#:
#: Arena prices are integers and the whole zone of agreement is 20 units wide
#: (reservation 43, cap 63), so the first few bands are **one unit each**.  That
#: granularity is not cosmetic: pooling "exactly at the reservation value" with "one
#: unit above it" reported acceptance 0.124 for both, while the direct measurement at
#: margin exactly 0 is **0.050** overall and **0.000** in rounds 1-2 (n=67).  A DP fed
#: the pooled number planned to sit at the reservation value for eight turns.
#:
#: The band structure itself was chosen by measurement, and it is the opposite of what
#: Simple_Env needed: here acceptance rises steeply with margin and our concession
#: *step* does not move it once margin is fixed, whereas in Simple_Env acceptance fell
#: with margin and the step drove the exit hazard.  Arena's opponent never walks away
#: (``P(walk)`` 0.000 for every type), so that mechanism is absent.
MARGIN_EDGES: Tuple[float, ...] = (-1e9, 0.0, 0.008, 0.024, 0.040, 0.087, 1e9)
_DIGITS_RE = re.compile(r"[0-9][0-9,\.]*")
WALK_VERBS = {"walk_away", "withdraw", "quit"}


def margin_band(margin: float) -> int:
    for k in range(len(MARGIN_EDGES) - 1):
        if MARGIN_EDGES[k] <= margin < MARGIN_EDGES[k + 1]:
            return k
    return len(MARGIN_EDGES) - 2


def extract(episodes: Sequence[Dict[str, Any]], self_role: str = "self") -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for ep in episodes:
        cap = float(ep.get("own_cap") or 0.0)
        res = ep.get("opponent_reservation")
        kind = ep.get("opponent_type")
        if cap <= 0 or res is None or not kind:
            continue
        res = float(res)
        turns = ep.get("turns") or []
        previous = None
        for index, turn in enumerate(turns):
            if turn.get("role") != self_role or turn.get("action") != "offer":
                continue
            if turn.get("price") is None:
                continue
            price = float(turn["price"])
            reply = turns[index + 1] if index + 1 < len(turns) else None
            if reply is not None and reply.get("role") == self_role:
                reply = None
            events.append({
                "type": str(kind),
                "run": str(ep.get("run") or ep.get("episode_id")),
                "turn": int(turn.get("round") or index + 1),
                "level": price / cap,
                "margin": (price - res) / cap,
                "step": None if previous is None else (price - previous) / cap,
                "above": price >= res,
                "reply": str((reply or {}).get("action") or "none").lower(),
                "opponent_text": str((reply or {}).get("message") or ""),
            })
            previous = price
    return events


def fit_surface(events: Sequence[Dict[str, Any]], types: Sequence[str],
                turn_bins: int, shrink_type: float = 8.0, shrink_row: float = 20.0):
    """Hierarchical fit of ``P(accept)``/``P(walk)`` over ``(turn, margin band, type)``.

    Each type's cell is shrunk toward the same cell pooled across types, then toward
    the turn margin, then toward the global rate, so a type only departs from pooled
    behaviour where it has the data.  Arena episodes are short, so this matters: the
    bootstrap gives roughly 130 events per type spread over 15 cells.
    """
    bands = len(MARGIN_EDGES) - 1
    shape = (turn_bins, bands, len(types))
    acc = np.zeros(shape); walk = np.zeros(shape); n = np.zeros(shape)
    max_turn = max((e["turn"] for e in events), default=turn_bins)
    for e in events:
        t = min(turn_bins - 1, int((e["turn"] - 1) / max(1, max_turn) * turn_bins))
        b = margin_band(float(e["margin"]))
        if e["type"] not in types:
            continue
        k = list(types).index(e["type"])
        n[t, b, k] += 1
        if e["reply"] == "accept":
            acc[t, b, k] += 1
        if e["reply"] in WALK_VERBS:
            walk[t, b, k] += 1

    pooled_n = n.sum(axis=2); pooled_a = acc.sum(axis=2); pooled_w = walk.sum(axis=2)
    W = np.zeros(shape); H = np.zeros(shape)
    g_a = acc.sum() / max(1.0, n.sum()); g_w = walk.sum() / max(1.0, n.sum())
    for t in range(turn_bins):
        row_n = n[t].sum()
        r_a = acc[t].sum() / row_n if row_n >= 25 else g_a
        r_w = walk[t].sum() / row_n if row_n >= 25 else g_w
        for b in range(bands):
            pn = pooled_n[t, b]
            weight_row = pn / (pn + shrink_row)
            cell_a = weight_row * (pooled_a[t, b] / max(1.0, pn)) + (1 - weight_row) * r_a
            cell_w = weight_row * (pooled_w[t, b] / max(1.0, pn)) + (1 - weight_row) * r_w
            for k in range(len(types)):
                cn = n[t, b, k]
                weight_type = cn / (cn + shrink_type)
                W[t, b, k] = weight_type * (acc[t, b, k] / max(1.0, cn)) + (1 - weight_type) * cell_a
                H[t, b, k] = weight_type * (walk[t, b, k] / max(1.0, cn)) + (1 - weight_type) * cell_w
    below = [e for e in events if e["margin"] < 0]
    return {"W": W, "H": H, "N": n, "margin_edges": np.asarray(MARGIN_EDGES),
            "types": np.asarray(list(types)),
            "below_reservation_accepts": np.asarray(sum(1 for e in below if e["reply"] == "accept")),
            "below_reservation_offers": np.asarray(len(below))}


def fit_classifier(events: Sequence[Dict[str, Any]], types: Sequence[str],
                   folds: int = 4, seed: int = 0) -> Dict[str, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, log_loss

    rows = [e for e in events if e["opponent_text"].strip()]
    if len(rows) < 200:
        raise SystemExit(f"only {len(rows)} labelled opponent messages; need 200+")
    y = np.array([e["type"] for e in rows])
    text = [_DIGITS_RE.sub(" NUM ", e["opponent_text"]) for e in rows]
    groups = np.array([e["run"] for e in rows])
    unique = np.array(sorted(set(groups.tolist())))
    np.random.default_rng(seed).shuffle(unique)
    labels = list(types)
    oof = np.zeros((len(rows), len(labels)))
    for part in np.array_split(unique, folds):
        held = set(part.tolist())
        tr = [i for i in range(len(rows)) if groups[i] not in held]
        te = [i for i in range(len(rows)) if groups[i] in held]
        if not tr or not te or len(set(y[tr])) < 2:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
        Xtr = vec.fit_transform([text[i] for i in tr])
        model = LogisticRegression(max_iter=3000, C=1.0).fit(Xtr, y[tr])
        probs = model.predict_proba(vec.transform([text[i] for i in te]))
        for col, name in enumerate(model.classes_):
            if name in labels:
                oof[np.array(te), labels.index(name)] = probs[:, col]
    row_sums = oof.sum(axis=1, keepdims=True)
    oof = np.where(row_sums > 0, oof / np.maximum(row_sums, 1e-12), 1.0 / len(labels))
    predicted = [labels[int(i)] for i in oof.argmax(axis=1)]
    accuracy = float(accuracy_score(y, predicted))
    try:
        ll = float(log_loss(y, oof, labels=labels))
    except Exception:
        ll = float("nan")

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
    X = vec.fit_transform(text)
    model = LogisticRegression(max_iter=3000, C=1.0).fit(X, y)
    return {"schema_version": "persona_classifier_v1", "vectorizer": vec, "model": model,
            "types": tuple(labels), "mask_digits": True,
            "n_messages": len(rows), "n_runs": int(len(unique)), "grouping": "run",
            "grouped_cv_accuracy": accuracy, "grouped_cv_logloss": ll,
            "chance_accuracy": float(max(Counter(y.tolist()).values()) / len(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--turn-bins", type=int, default=5)
    args = ap.parse_args()

    episodes: List[Dict[str, Any]] = []
    for path in args.episodes:
        episodes += [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    events = extract(episodes)
    types = sorted({e["type"] for e in events})
    print(f"episode {len(episodes)}  事件 {len(events)}  类型 {len(types)}")
    print(f"按类型: {dict(Counter(e['type'] for e in events).most_common())}")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    surface = fit_surface(events, types, args.turn_bins)
    np.savez(out / "persona_response_surface.npz",
             schema_version=np.array("persona_response_surface_v2"), **surface)
    print(f"\n已写 {out/'persona_response_surface.npz'}")
    print(f"  低于对手保留值的报价被接受: {int(surface['below_reservation_accepts'])} / "
          f"{int(surface['below_reservation_offers'])}   —— 若为 0，硬阈值在此环境也成立")

    print("\n== 逐类型边际（margin 在 +1~+5 ZUP，即真正在谈判的区间）==")
    print(f"{'type':<26}{'n':>6}{'accept':>9}{'walk':>8}")
    for kind in types:
        rows = [e for e in events if e["type"] == kind and 0.008 <= e["margin"] < 0.087]
        if len(rows) < 8:
            continue
        print(f"{kind:<26}{len(rows):>6}"
              f"{sum(1 for e in rows if e['reply']=='accept')/len(rows):>9.3f}"
              f"{sum(1 for e in rows if e['reply'] in WALK_VERBS)/len(rows):>8.3f}")
    print("\n== accept 按 margin 带（类型合并）==")
    labels = ["<0 (低于保留值)", "=0 (正好)", "+1 ZUP", "+2 ZUP", "+3~5 ZUP", "+6 ZUP 以上"]
    for b, label in enumerate(labels):
        rows = [e for e in events if margin_band(float(e["margin"])) == b]
        if len(rows) >= 10:
            print(f"  {label:<10} n={len(rows):<5} accept={sum(1 for e in rows if e['reply']=='accept')/len(rows):.3f}")

    probe = fit_classifier(events, types)
    (out / "persona_classifier.pkl").write_bytes(pickle.dumps(probe))
    print(f"\n已写 {out/'persona_classifier.pkl'}")
    print(f"  按 run 分组 CV: 准确率 {probe['grouped_cv_accuracy']:.4f}  logloss {probe['grouped_cv_logloss']:.4f}"
          f"  （多数类基线 {probe['chance_accuracy']:.4f}，随机 {1/len(types):.4f}）")


if __name__ == "__main__":
    main()
