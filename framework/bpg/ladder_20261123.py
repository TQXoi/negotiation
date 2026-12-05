"""Shared pieces of the SimpleEnv "de-fitting" ladder (2026-11-23).

Design: docs/shared/2026-11-23_SimpleEnv去拟合先验实验设计_CN.md.

* data: the fit pool (logged Simple_Env episodes on the 802 training items), the
  rewritten-turn detector, label stripping, item folds;
* L3 / L3-clean: the existing supervised fit, optionally without rewritten turns;
* L2: EM with the seller's cost as a latent variable -- labels are removed before
  the data reaches the fitter, and ``fit_em`` refuses episodes that still carry one;
* priors: constant / regression (supervised, per fold) / LLM quantiles / uniform.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .belief import gaussian_prior, pmf_from_quantiles
from .dialogue import Episode, SellerResponse, iter_simple_env
from .seller_model import (ABOVE_CLASSES, BELOW_CLASSES, GRID, TINY, TOL, Context, SellerResponseModel,
                           _CounterTable, _features)

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SPLIT = ROOT / "Simple_Env/research_splits/amazonhistoryprice_train802_first128complement_budget0.8.jsonl"
TEST_SPLIT = ROOT / "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
#: Fixed phrases of the reproduction's post-interception rewrite
#: (``_PaperRegulatedLLMSeller`` in experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py).
REWRITE_PHRASES = ("I need to keep the price above my cost",
                   "I cannot accept that offer, but I can counter",
                   "I can make a counteroffer that stays above my cost")
N_FOLDS = 5


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def split_items(path: Path) -> set:
    return {json.loads(line)["item_id"] for line in Path(path).read_text().splitlines() if line.strip()}


def is_rewritten(resp: SellerResponse) -> bool:
    return any(p in (resp.talk or "") for p in REWRITE_PHRASES)


def load_pool(roots: Sequence[str] = ("runs/simple",), items: Optional[set] = None) -> List[Episode]:
    """Logged episodes on the training items (default: the 802-item complement of first-128)."""
    items = split_items(TRAIN_SPLIT) if items is None else items
    test = split_items(TEST_SPLIT)
    assert not (items & test), "training items overlap the first-128 test items"
    return [ep for ep in iter_simple_env(tuple(str(ROOT / r) for r in roots)) if ep.item_id in items]


def fold_of(item_id: str, k: int = N_FOLDS) -> int:
    return int(hashlib.md5(item_id.encode()).hexdigest(), 16) % k


def strip_labels(eps: Iterable[Episode]) -> List[Episode]:
    """Copies with the private cost removed -- the only form L2 may see."""
    return [replace(ep, seller_reservation=None) for ep in eps]


def drop_rewritten(ep: Episode) -> Episode:
    """Copy without rewritten seller turns (the turns that follow keep their recorded context)."""
    out = copy.copy(ep)
    out.responses = [r for r in ep.responses if not is_rewritten(r)]
    return out


def r_true(ep: Episode) -> Optional[float]:
    return None if ep.seller_reservation is None else ep.seller_reservation / ep.budget


# ---------------------------------------------------------------------------
# priors (all return a pmf over GRID for an episode / item)
# ---------------------------------------------------------------------------

class ConstantPrior:
    """Supervised baseline: mean and sd of r over the fit items."""

    def __init__(self, eps: Sequence[Episode]):
        per_item = {}
        for ep in eps:
            per_item[ep.item_id] = r_true(ep)
        v = np.array([x for x in per_item.values() if x is not None])
        self.mu, self.sd = float(v.mean()), float(v.std())

    def __call__(self, ep: Episode) -> np.ndarray:
        return gaussian_prior(self.mu, self.sd)


class RegressionPrior:
    """Supervised: r ~ 1 + log(list price) + category, OLS on the fit items (re-implements the L3 prior per fold)."""

    def __init__(self, eps: Sequence[Episode]):
        rows = {}
        for ep in eps:
            rows[ep.item_id] = (ep.list_price, ep.category, r_true(ep))
        self.cats = sorted({c for _, c, _ in rows.values()})
        X = np.array([self._x(lp, c) for lp, c, _ in rows.values()])
        y = np.array([r for _, _, r in rows.values()])
        self.beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.sd = float(np.std(y - X @ self.beta))

    def _x(self, lp: float, cat: str) -> np.ndarray:
        return np.array([1.0, np.log(max(lp, 1.0))] + [1.0 if cat == c else 0.0 for c in self.cats[1:]])

    def mean(self, ep: Episode) -> float:
        return float(np.clip(self._x(ep.list_price, ep.category) @ self.beta, 0.10, 1.05))

    def __call__(self, ep: Episode) -> np.ndarray:
        return gaussian_prior(self.mean(ep), self.sd)


class UniformPrior:
    """No information at all: flat over r in [0.05, 1.20]."""

    def __call__(self, ep: Episode) -> np.ndarray:
        return np.full(len(GRID), 1.0 / len(GRID))


class LLMQuantilePrior:
    """Per-item q10/q50/q90 of the cost from tools/llm_elicit_20261123.py, widened by a fixed factor.

    ``widen`` is set by hand before looking at any score (1.5); it is not tuned on labels.
    """

    def __init__(self, path: Path, widen: float = 1.5):
        self.q: Dict[str, Tuple[float, float, float]] = {}
        self.widen = widen
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            p = d.get("parsed")
            if d.get("used_tools") or not isinstance(p, dict):
                continue
            try:
                q = sorted(float(p[k]) / d["budget"] for k in ("q10", "q50", "q90"))
            except (KeyError, TypeError, ValueError):
                continue
            self.q[d["item_id"]] = tuple(q)
        self.fallback = UniformPrior()

    def has(self, item_id: str) -> bool:
        return item_id in self.q

    def __call__(self, ep: Episode) -> np.ndarray:
        if ep.item_id not in self.q:
            return self.fallback(ep)
        q10, q50, q90 = self.q[ep.item_id]
        lo, hi = q50 - self.widen * (q50 - q10), q50 + self.widen * (q90 - q50)
        return pmf_from_quantiles(max(lo, 0.02), q50, hi)


# ---------------------------------------------------------------------------
# L3 / L3-clean: supervised fit
# ---------------------------------------------------------------------------

def fit_supervised(eps: Sequence[Episode], clean: bool, interactions: bool = True) -> SellerResponseModel:
    data = [drop_rewritten(ep) for ep in eps] if clean else list(eps)
    m = SellerResponseModel(interactions=interactions).fit(data)
    m.meta.update({"kind": "L3clean" if clean else "L3", "uses_seller_cost_labels": True})
    return m


# ---------------------------------------------------------------------------
# L2: EM with the cost as a latent variable
# ---------------------------------------------------------------------------

def _weighted_counter_table(r: np.ndarray, c: np.ndarray, w: np.ndarray, bw: float = 0.04,
                            alpha: float = 0.2) -> _CounterTable:
    """``_CounterTable.fit`` with per-observation weights (posterior mass on each r)."""
    t = _CounterTable(bw=bw, alpha=alpha)
    edges = t.EDGES
    cbin = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, len(edges) - 2)
    onehot = np.zeros((len(c), len(edges) - 1))
    onehot[np.arange(len(c)), cbin] = 1.0
    kern = np.exp(-0.5 * ((GRID[:, None] - r[None, :]) / bw) ** 2) * w[None, :]
    counts = kern @ onehot
    allowed = edges[:-1][None, :] + np.diff(edges)[None, :] > GRID[:, None] - TOL
    counts = np.where(allowed, counts + alpha, 0.0)
    probs = counts / counts.sum(axis=1, keepdims=True)
    t.table = probs / np.diff(edges)[None, :]
    t.n = int(round(w.sum()))
    return t


def episode_log_lik(model: SellerResponseModel, ep: Episode) -> np.ndarray:
    """Sum over the episode's seller turns of log p(turn | r), on the grid (hard constraints included)."""
    total = np.zeros(len(GRID))
    for resp in ep.responses:
        total += model.log_likelihood(resp, ep, GRID)
    return total


def posterior_over_r(model: SellerResponseModel, ep: Episode, prior: np.ndarray) -> np.ndarray:
    lp = np.log(np.maximum(prior, 1e-300)) + episode_log_lik(model, ep)
    p = np.exp(lp - lp.max())
    return p / p.sum()


def fit_em(eps: Sequence[Episode], prior_fn: Callable[[Episode], np.ndarray], init: SellerResponseModel,
           iters: int = 8, interactions: bool = True, support_pts: int = 24, C: float = 1.0,
           log: Optional[Callable[[str], None]] = print, learn_prior: bool = False
           ) -> Tuple[SellerResponseModel, List[Dict]]:
    """Monte-Carlo-free EM over the cost grid; the data must carry no labels.

    E step: per episode, posterior over r ∝ prior × Π p(turn | r) under the current model.
    M step: the same logistic regressions and counter tables as the supervised fit, with every
    seller turn expanded over the ``support_pts`` most probable r values, weighted by posterior mass.

    ``learn_prior``: also learn a population weight ``w(r)`` shared by all items (prior_i ∝ base_i × w),
    updated to the mean posterior.  With a flat base prior the response model and the cost
    distribution trade off against each other (low costs + reluctant seller explains the same
    dialogues as high costs + willing seller); on simulated data a fixed flat prior biased
    mid-negotiation acceptance down by ~0.3, and learning ``w`` removes most of that.
    Returns the final model and per-iteration diagnostics (mean marginal log-likelihood).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if any(ep.seller_reservation is not None for ep in eps):
        raise ValueError("fit_em must be given label-free episodes (use strip_labels)")
    model, history = init, []
    base = [prior_fn(ep) for ep in eps]
    w = np.ones(len(GRID))
    for it in range(iters):
        priors = [b * w / (b * w).sum() for b in base]
        post_sum = np.zeros(len(GRID))
        xa, ya, wa, xb, yb, wb = [], [], [], [], [], []
        cr: List[List[float]] = [[] for _ in range(SellerResponseModel.N_ORDINALS)]
        cc: List[List[float]] = [[] for _ in range(SellerResponseModel.N_ORDINALS)]
        cw: List[List[float]] = [[] for _ in range(SellerResponseModel.N_ORDINALS)]
        marg = 0.0
        for ep, pr in zip(eps, priors):
            lp = np.log(np.maximum(pr, 1e-300)) + episode_log_lik(model, ep)
            mx = lp.max()
            marg += float(mx + np.log(np.exp(lp - mx).sum()))
            post = np.exp(lp - mx)
            post /= post.sum()
            post_sum += post
            idx = np.argsort(post)[::-1][:support_pts]
            idx = idx[post[idx] > 1e-4]
            rs, ws = GRID[idx], post[idx] / post[idx].sum()
            for resp in ep.responses:
                ctx = Context.from_response(resp, ep)
                if resp.action == "counter" and resp.price is not None:
                    k = min(resp.n_prev_counters, SellerResponseModel.N_ORDINALS - 1)
                    cr[k] += list(rs); cc[k] += [resp.price / ep.budget] * len(rs); cw[k] += list(ws)
                if ctx.x is None:
                    continue
                above = ctx.x > rs
                if above.any():
                    xa.append(_features(ctx, rs[above], True, interactions))
                    ya += [ABOVE_CLASSES.index(resp.action)] * int(above.sum()); wa.append(ws[above])
                keep = (~above) & (resp.action != "accept")
                if keep.any():
                    xb.append(_features(ctx, rs[keep], False, interactions))
                    yb += [BELOW_CLASSES.index(resp.action)] * int(keep.sum()); wb.append(ws[keep])
        new = SellerResponseModel(interactions=interactions, C=C)

        def _fit(x, y, w):
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=4000))
            return pipe.fit(np.concatenate(x), np.asarray(y), logisticregression__sample_weight=np.concatenate(w))

        new.above, new.below = _fit(xa, ya, wa), _fit(xb, yb, wb)
        new.counter_tables = [_weighted_counter_table(np.asarray(a), np.asarray(b), np.asarray(c))
                              for a, b, c in zip(cr, cc, cw)]
        new.meta = {"kind": "L2_em", "iteration": it + 1, "episodes": len(eps), "uses_seller_cost_labels": False,
                    "above_rows_weighted": float(np.concatenate(wa).sum()),
                    "below_rows_weighted": float(np.concatenate(wb).sum())}
        pop = post_sum / post_sum.sum()
        if learn_prior:
            base_mean = np.mean([b for b in base], axis=0)
            w = np.maximum(pop / np.maximum(base_mean, 1e-12), 1e-6)
            w /= w.max()
        new.meta["population_r"] = {"mean": float((GRID * pop).sum()),
                                    "q10": float(np.interp(0.1, np.cumsum(pop), GRID)),
                                    "q90": float(np.interp(0.9, np.cumsum(pop), GRID))}
        new.meta["learned_prior_weight"] = w.tolist() if learn_prior else None
        history.append({"iteration": it + 1, "marginal_loglik_per_episode": marg / len(eps),
                        "population_r": new.meta["population_r"]})
        if log:
            log(f"  EM iter {it + 1}: marginal log-lik/episode (under previous model) = {marg / len(eps):.4f}; "
                f"population r mean {new.meta['population_r']['mean']:.3f}")
        model = new
    return model, history


def learned_prior(model: SellerResponseModel, base: Callable[[Episode], np.ndarray]) -> Callable[[Episode], np.ndarray]:
    """The prior an EM model was fitted with (base × learned population weight), for use at test time."""
    w = model.meta.get("learned_prior_weight")
    if w is None:
        return base
    w = np.asarray(w)

    def prior(ep: Episode) -> np.ndarray:
        p = base(ep) * w
        return p / p.sum()
    return prior
