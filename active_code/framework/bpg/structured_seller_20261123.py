"""L0 seller response model with a handful of interpretable parameters (2026-11-23).

Design: docs/shared/2026-11-23_SimpleEnv去拟合先验实验设计_CN.md, section 2.1.

The fitted ``SellerResponseModel`` learns 38-feature logistic regressions and kernel
counter tables from logged dialogues *with the seller's private cost*.  This module
builds an object with exactly the same interface (``above`` / ``below`` sklearn
pipelines, ``counter_tables``, ``action_probs``, ``log_likelihood`` ...), so that the
belief and ``DecisionPlanner`` run unchanged, but every number comes from a few
anchor probabilities stated in words -- by a person (L0a) or by an LLM (L0b) --
and never from dialogue data.

Structure (prices are fractions of the buyer budget ``B``; ``m = x - r``):

* offer at or above cost (classes accept / counter / reject / walk, counter is the
  reference logit 0)::

      z_accept = a0 + a_logm * log(m + 0.01) + a_t * t_frac + a_last * is_last
      z_reject = j0
      z_walk   = w0

* offer below cost (classes counter / reject / walk)::

      z_reject = jb
      z_walk   = wb0 + wb_logd * log(r - x + 0.01)

* the k-th counter sits a fraction ``f_k`` of the way from cost to the list price,
  with log-normal noise: ``c = r + f_k * exp(eps) * max(L - r, 0.05)``.

The two protocol rules (never accept below cost, never counter below cost) are
imposed exactly, as in the fitted model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .seller_model import ABOVE_CLASSES, BELOW_CLASSES, GRID, TOL, SellerResponseModel, _CounterTable

N_BASE = 8   # [m, logm, t_frac, is_last, step, moved, has_counter, gap_c]
I_LOGM, I_T, I_LAST = 1, 2, 3


@dataclass
class SellerAnchors:
    """Plain-language statements the parameters are solved from.

    ``accept``: (margin m = (offer - cost)/B, round, max_turns, P(accept)) for offers above cost.
    ``walk_below``: (shortfall d = (cost - offer)/B, P(walk away)) for offers below cost.
    """

    accept: List[Tuple[float, int, int, float]] = field(default_factory=lambda: [
        (0.02, 1, 6, 0.05), (0.02, 6, 6, 0.50), (0.20, 1, 6, 0.40), (0.20, 3, 6, 0.60), (0.05, 4, 6, 0.30)])
    reject_above: float = 0.05
    walk_above: float = 0.03
    reject_below: float = 0.10
    walk_below: List[Tuple[float, float]] = field(default_factory=lambda: [(0.02, 0.03), (0.30, 0.15)])
    counter_fraction: List[float] = field(default_factory=lambda: [0.70, 0.50, 0.35])
    counter_noise_sd: float = 0.35
    list_level: float = 1.25          # list price / budget; 1/0.8 in AmazonHistoryPrice (public)
    source: str = "L0a generic defaults written 2026-11-23"

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "SellerAnchors":
        d = dict(d)
        d["accept"] = [tuple(a) for a in d.get("accept", [])] or cls().accept
        d["walk_below"] = [tuple(a) for a in d.get("walk_below", [])] or cls().walk_below
        keep = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in keep})


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _logm(v: float) -> float:
    return float(np.log(max(v, 0.0) + 0.01))


def solve_parameters(a: SellerAnchors) -> Dict[str, float]:
    """Least squares on the logit scale; returns the eight structural parameters."""
    from scipy.optimize import least_squares

    def logit(p):
        p = float(np.clip(p, 1e-4, 1 - 1e-4))
        return np.log(p / (1 - p))

    ref_m, ref_t = 0.10, 0.5

    def above_probs(th, m, t, last):
        a0, alm, at, alast, j0, w0 = th
        z = np.array([a0 + alm * _logm(m) + at * t + alast * last, 0.0, j0, w0])
        return _softmax(z)

    def res_above(th):
        out = []
        for m, rnd, T, p in a.accept:
            q = above_probs(th, m, rnd / T, float(rnd >= T))[0]
            out.append(logit(q) - logit(p))
        q = above_probs(th, ref_m, ref_t, 0.0)
        out.append(logit(q[2]) - logit(a.reject_above))
        out.append(logit(q[3]) - logit(a.walk_above))
        out.extend(1e-3 * np.asarray(th))         # tiny ridge keeps the solution unique
        return np.asarray(out)

    th_a = least_squares(res_above, x0=np.array([-1.0, 1.0, 2.0, 1.0, -2.0, -3.0])).x

    def res_below(th):
        jb, wb0, wbl = th
        out = []
        for d, p in a.walk_below:
            q = _softmax(np.array([0.0, jb, wb0 + wbl * _logm(d)]))
            out.append(logit(q[2]) - logit(p))
        q = _softmax(np.array([0.0, jb, wb0 + wbl * _logm(0.10)]))
        out.append(logit(q[1]) - logit(a.reject_below))
        out.extend(1e-3 * np.asarray(th))
        return np.asarray(out)

    th_b = least_squares(res_below, x0=np.array([-2.0, -2.0, 0.3])).x
    names_a = ["a0", "a_logm", "a_t", "a_last", "j0", "w0"]
    names_b = ["jb", "wb0", "wb_logd"]
    return {**dict(zip(names_a, map(float, th_a))), **dict(zip(names_b, map(float, th_b)))}


def _pipeline(coef: np.ndarray, intercept: np.ndarray):
    """A StandardScaler(identity) + LogisticRegression pipeline with hand-set weights."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n_cls, n_feat = coef.shape
    sc = StandardScaler()
    sc.mean_, sc.scale_, sc.var_ = np.zeros(n_feat), np.ones(n_feat), np.ones(n_feat)
    sc.n_features_in_, sc.n_samples_seen_ = n_feat, 1
    lr = LogisticRegression()
    lr.coef_, lr.intercept_ = coef.astype(float), intercept.astype(float)
    lr.classes_ = np.arange(n_cls)
    lr.n_features_in_ = n_feat
    lr.n_iter_ = np.array([0])
    return make_pipeline(sc, lr)


def counter_table(fraction: float, noise_sd: float, list_level: float, alpha: float = 0.2,
                  n_quantiles: int = 400) -> _CounterTable:
    """``p(counter/B | r)`` on the grid from the structural counter rule."""
    from scipy.stats import norm

    table = _CounterTable(alpha=alpha)
    edges = table.EDGES
    eps = norm.ppf((np.arange(n_quantiles) + 0.5) / n_quantiles) * noise_sd
    counts = np.zeros((len(GRID), len(edges) - 1))
    for i, r in enumerate(GRID):
        c = r + fraction * np.exp(eps) * max(list_level - r, 0.05)
        b = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, len(edges) - 2)
        np.add.at(counts[i], b, 1.0 / n_quantiles)
    lower = edges[:-1]
    allowed = lower[None, :] + np.diff(edges)[None, :] > GRID[:, None] - TOL
    counts = np.where(allowed, counts + alpha / (len(edges) - 1), 0.0)
    probs = counts / counts.sum(axis=1, keepdims=True)
    table.table = probs / np.diff(edges)[None, :]
    table.n = 0
    return table


def build_structured_model(anchors: SellerAnchors) -> SellerResponseModel:
    """A ``SellerResponseModel`` whose parameters come only from ``anchors``."""
    th = solve_parameters(anchors)
    model = SellerResponseModel(interactions=False)
    ca = np.zeros((len(ABOVE_CLASSES), N_BASE))
    ia = np.zeros(len(ABOVE_CLASSES))
    ia[0] = th["a0"]
    ca[0, I_LOGM], ca[0, I_T], ca[0, I_LAST] = th["a_logm"], th["a_t"], th["a_last"]
    ia[2], ia[3] = th["j0"], th["w0"]
    cb = np.zeros((len(BELOW_CLASSES), N_BASE))
    ib = np.zeros(len(BELOW_CLASSES))
    ib[1], ib[2] = th["jb"], th["wb0"]
    cb[2, I_LOGM] = th["wb_logd"]          # below cost the logm column is log(r - x + 0.01)
    model.above = _pipeline(ca, ia)
    model.below = _pipeline(cb, ib)
    fr = list(anchors.counter_fraction) + [anchors.counter_fraction[-1]] * SellerResponseModel.N_ORDINALS
    model.counter_tables = [counter_table(fr[k], anchors.counter_noise_sd, anchors.list_level)
                            for k in range(SellerResponseModel.N_ORDINALS)]
    model.meta = {"kind": "structured_20261123", "anchors": anchors.to_dict(), "parameters": th,
                  "uses_dialogue_data": False, "uses_seller_cost_labels": False}
    return model


ANCHOR_QUESTION = """You are an expert on how sellers behave in short online price negotiations.

Setting (this is all you know): a seller lists a product. A buyer negotiates for at most {T} rounds. In each round the buyer makes an offer and the seller replies with exactly one of: ACCEPT the buyer's offer, COUNTER with a new asking price, REJECT without a new price, or WALK AWAY (negotiation ends with no deal). The seller has a private cost and is not allowed to sell below it or to counter below it. Prices below are expressed relative to the buyer's budget B; the list price is about {L:.2f} B.

Give your best numerical estimates for a typical seller (not for any specific product):
1. P(ACCEPT) when the offer is above cost by margin m, in round k of {T}:
   (a) m = 0.02 B, round 1   (b) m = 0.02 B, round {T} (last)   (c) m = 0.20 B, round 1
   (d) m = 0.20 B, round 3   (e) m = 0.05 B, round 4
2. For an offer above cost (m = 0.10 B, mid-negotiation): P(REJECT) and P(WALK AWAY).
3. For an offer below cost: P(REJECT) when it is 0.10 B below cost; P(WALK AWAY) when it is 0.02 B below cost and when it is 0.30 B below cost.
4. When the seller counters, how far from cost toward the list price is the counter, as a fraction of (list price - cost)? Give the typical fraction for the 1st, 2nd and 3rd counter, and the typical spread as a log-scale standard deviation.

Answer from general knowledge only. Do not run commands or read files. Reply with a single JSON object and nothing else:
{{"accept": {{"a": p, "b": p, "c": p, "d": p, "e": p}}, "reject_above": p, "walk_above": p, "reject_below": p, "walk_below_0.02": p, "walk_below_0.30": p, "counter_fraction": [f1, f2, f3], "counter_noise_sd": s}}"""


def anchors_from_llm_json(blob: Dict, T: int = 6, list_level: float = 1.25, source: str = "") -> SellerAnchors:
    acc = blob["accept"]
    return SellerAnchors(
        accept=[(0.02, 1, T, float(acc["a"])), (0.02, T, T, float(acc["b"])), (0.20, 1, T, float(acc["c"])),
                (0.20, 3, T, float(acc["d"])), (0.05, 4, T, float(acc["e"]))],
        reject_above=float(blob["reject_above"]), walk_above=float(blob["walk_above"]),
        reject_below=float(blob["reject_below"]),
        walk_below=[(0.02, float(blob["walk_below_0.02"])), (0.30, float(blob["walk_below_0.30"]))],
        counter_fraction=[float(v) for v in blob["counter_fraction"]][:3],
        counter_noise_sd=float(blob["counter_noise_sd"]), list_level=list_level, source=source)


def average_anchor_blobs(blobs: Sequence[Dict]) -> Dict:
    """Element-wise median of several LLM answers (robust to one odd reply)."""
    def med(vals):
        return float(np.median(np.asarray(vals, dtype=float)))
    out = {"accept": {k: med([b["accept"][k] for b in blobs]) for k in "abcde"}}
    for k in ("reject_above", "walk_above", "reject_below", "walk_below_0.02", "walk_below_0.30", "counter_noise_sd"):
        out[k] = med([b[k] for b in blobs])
    out["counter_fraction"] = [med([b["counter_fraction"][i] for b in blobs]) for i in range(3)]
    return out
