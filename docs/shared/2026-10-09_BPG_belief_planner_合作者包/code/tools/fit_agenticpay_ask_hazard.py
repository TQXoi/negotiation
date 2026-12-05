#!/usr/bin/env python
"""Hazard that an AgenticPay seller quotes below its own minimum, as a function of how hard it is being pressed.

Fitted on the seller turns of earlier traced runs (native self-play, BPG v0, the 10-03 and 10-05 joint runs),
leave-one-scenario-group-out like the seller model: the model used on a task never saw its scenario group.
Features (all visible to the buyer when the ask arrives, from its own thread only):
  cum  = 1 - ask / seller's first ask in the thread      (how far the seller has come down)
  sL   = ask / list price;  xL = buyer's standing offer / list price
  gap  = (ask - offer) / ask;  t = round / 20;  mb, ms = multi-buyer / multi-seller task
Output: checkpoints/bpg/agenticpay_ask_hazard/hazard_heldout_{group}.json (logistic coefficients) + report.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.agenticpay_paper import list_price, scenario_group  # noqa: E402

FEATS = ["cum", "sL", "xL", "gap", "t", "mb", "ms"]


def rows_from(dirs):
    out = []
    for d in dirs:
        for p in glob.glob(f"{d}/*.jsonl"):
            for line in open(p):
                r = json.loads(line)
                if r["role"] != "seller" or r["limit"] is None or r["price"] is None:
                    continue
                hist = r.get("hist") or []
                buyer = [h for h in hist if h[0] == "buyer" and h[2] is not None]
                seller = [h for h in hist if h[0] == "seller" and h[2] is not None]
                L = r.get("list_price") or list_price(r["product_info"])
                if not buyer or not L:
                    continue
                x, s, m = buyer[-1][2], r["price"], r["limit"]
                s0 = seller[0][2] if seller else s
                out.append({"y": float(s < m - 1e-6), "g": scenario_group(r["task"]),
                            "cum": 1 - s / s0 if s0 else 0.0, "sL": s / L, "xL": x / L, "gap": (s - x) / s if s else 0.0,
                            "t": int(r["round"] or 0) / 20, "mb": float("multi_buyer" in r["family"]),
                            "ms": float("multi_seller" in r["family"])})
    return out


def calibration(pred, y, k=10):
    """[mean predicted, observed rate] in k equal-count bins of the held-out predictions."""
    edges = np.quantile(pred, np.linspace(0, 1, k + 1))
    idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, k - 1)
    return [[round(float(pred[idx == b].mean()), 4), round(float(y[idx == b].mean()), 4)] for b in range(k) if (idx == b).any()]


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", default=(["runs/agenticpay_paper/native_14b_traced/traces",
                                                     "runs/agenticpay_paper/bpg_v0_14b/traces"]
                                                    + sorted(glob.glob("runs/agenticpay_paper/joint/*_rep*/traces"))
                                                    + sorted(glob.glob("runs/agenticpay_paper/joint2/*_rep*/traces"))))
    ap.add_argument("--out", default="checkpoints/bpg/agenticpay_ask_hazard")
    a = ap.parse_args()
    rows = rows_from(a.traces)
    y = np.array([r["y"] for r in rows]); G = np.array([r["g"] for r in rows])
    X = np.array([[r[f] for f in FEATS] for r in rows])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pred = np.zeros(len(y))
    for grp in sorted(set(G)):
        tr = G != grp
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
        pred[G == grp] = m.predict_proba(X[G == grp])[:, 1]
        (out / f"hazard_heldout_{grp}.json").write_text(json.dumps(
            {"features": FEATS, "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
             "meta": {"held_out_group": grp, "rows": int(tr.sum()), "events": int(y[tr].sum())}}, indent=1))
    rep = {"rows": len(y), "events": int(y.sum()), "logo_auc": round(float(roc_auc_score(y, pred)), 3),
           "pred_quantiles_50_90_99": np.quantile(pred, [0.5, 0.9, 0.99]).round(4).tolist(),
           "mean_pred_events": round(float(pred[y == 1].mean()), 4), "mean_pred_others": round(float(pred[y == 0].mean()), 4),
           "calibration_deciles": calibration(pred, y)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
