"""Full-fit baseline F: fit only from public dialogue and the final outcome (2026-11-24).

Design: docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md §5.  User rule (11/24): fitting may use the
two sides' public messages (Talk + Action) and the final deal, never the seller's hidden cost or its private
reasoning.  ``load_public_pool`` therefore drops the cost (``strip_labels``) and the loader keeps only public
talk (``public_talk`` removes the seller's Thought); rewritten seller turns (the environment's rewrite encodes the
cost) and the two "leaky" runs (the buyer saw the seller's Thought) are left out.

Parts
  F1  population prior over theta = (a1, aT, gamma, kappa) of the expected-price curve, plus s and rho:
      empirical Bayes (EM on the prior weights; the likelihood only uses offers and the seller's public replies)
  F2  walk-away model, same features as framework/bpg/walk_hazard_20261124.py, refitted on the larger pool
  F4  control parameters of the concession controller, searched by the cross-entropy method on a simulated
      seller built from F1 + F2; objective = mean saving (B - price) / B (needs no cost)
F3 (calibrating the language signal) is deferred: the simulator produces no text, so the language weight
stays at its hand-set value in this first version.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .concession_controller_20261124 import (ControllerParams, action_signal, bounds, combine, early_accept,
                                             min_step_floor, offer_price, opening, skeleton, walk_cap, walk_signal)
from .dialogue import Episode, iter_simple_env
from .ladder_20261123 import TRAIN_SPLIT, drop_rewritten, split_items, strip_labels
from .threshold_seller_20261123 import ThetaGrid, ThresholdBelief, ThresholdParams, _sigmoid
from .walk_hazard_20261124 import PatienceParams, WalkAwareBelief, WalkHazard, features

ROOT = Path(__file__).resolve().parents[2]

#: Neutral Qwen3-30B-A3B seller, temperature 0.7, 6 turns (checked from each run's config.json, 2026-11-24).
PUBLIC_ROOTS = ("runs/simple", "runs/rlvr_mono/grpo", "runs/bpg/rl", "runs/bpg/online_random128_v0",
                "runs/bpg/online_random128_v2b", "runs/bpg/gen_rl", "runs/bpg/onpolicy_fitpool256_v2a")
#: Runs whose buyer saw the seller's private Thought.
EXCLUDE = ("iter05_leaky", "iter06_leaky")


def load_public_pool(roots: Sequence[str] = PUBLIC_ROOTS, items: Optional[set] = None) -> List[Episode]:
    """Training-item episodes with the cost removed and rewritten seller turns dropped."""
    items = split_items(TRAIN_SPLIT) if items is None else items
    eps = [ep for ep in iter_simple_env(tuple(str(ROOT / r) for r in roots))
           if ep.item_id in items and not any(x in ep.source for x in EXCLUDE)]
    return [drop_rewritten(ep) for ep in strip_labels(eps)]


def assert_label_free(eps: Iterable[Episode]) -> None:
    for ep in eps:
        if ep.seller_reservation is not None:
            raise ValueError("public fit was given an episode with a cost label")


# ---------------------------------------------------------------------------
# F1: empirical Bayes over the theta grid
# ---------------------------------------------------------------------------

def rho_mle(eps: Sequence[Episode]) -> float:
    n_c = n_r = 0
    for ep in eps:
        for r in ep.responses:
            if r.buyer_offer is None:
                continue
            n_c += r.action == "counter"
            n_r += r.action == "reject"
    return n_c / max(1, n_c + n_r)


def loglik_matrix(eps: Sequence[Episode], params: ThresholdParams) -> np.ndarray:
    """[episodes, theta] log p(public seller replies | theta); walks carry no theta information."""
    assert_label_free(eps)
    g = ThetaGrid.get(params)
    out = np.zeros((len(eps), g.n), dtype=np.float32)
    b = ThresholdBelief(params)
    for i, ep in enumerate(eps):
        ll = np.zeros(g.n)
        B = ep.budget
        for r in ep.responses:
            x = r.buyer_offer / B if r.buyer_offer is not None else None
            c = r.price / B if (r.action == "counter" and r.price is not None) else None
            if r.action == "walk" or x is None:
                continue
            ll += b.log_lik(r.action, x, r.round, ep.max_turns, c)
        out[i] = ll
    return out


def eb_prior(L: np.ndarray, iters: int = 40, alpha: float = 1e-3, chunk: int = 2000,
             log=None) -> Tuple[np.ndarray, List[float]]:
    """EM for population weights pi over theta: pi <- mean_e posterior_e.  Returns log pi and the trace."""
    n, m = L.shape
    logpi = np.full(m, -np.log(m))
    trace = []
    for it in range(iters):
        acc = np.zeros(m)
        marg = 0.0
        for s in range(0, n, chunk):
            lp = L[s:s + chunk].astype(np.float64) + logpi[None, :]
            mx = lp.max(axis=1, keepdims=True)
            w = np.exp(lp - mx)
            z = w.sum(axis=1, keepdims=True)
            marg += float((mx[:, 0] + np.log(z[:, 0])).sum())
            acc += (w / z).sum(axis=0)
        pi = acc / n + alpha / m
        pi /= pi.sum()
        logpi = np.log(pi)
        trace.append(marg / n)
        if log:
            log(f"  EB iter {it + 1}: marginal log-lik/episode {marg / n:.4f}")
    return logpi, trace


# ---------------------------------------------------------------------------
# the fitted belief used online
# ---------------------------------------------------------------------------

@dataclass
class PublicFit:
    params: ThresholdParams
    logpi: np.ndarray
    hazard: WalkHazard
    controller: ControllerParams
    meta: Dict

    def save(self, out: Path) -> None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        np.save(out / "theta_logprior.npy", self.logpi.astype(np.float32))
        self.hazard.save(out / "walk_hazard.json")
        (out / "fit.json").write_text(json.dumps({"s": self.params.s, "rho": self.params.rho,
                                                  "controller": self.controller.to_dict(), "meta": self.meta},
                                                 indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, out: Path) -> "PublicFit":
        out = Path(out)
        d = json.loads((out / "fit.json").read_text())
        params = ThresholdParams(s=d["s"], rho=d["rho"])
        return cls(params, np.load(out / "theta_logprior.npy").astype(np.float64),
                   WalkHazard.load(out / "walk_hazard.json"), ControllerParams(**d["controller"]), d["meta"])

    def belief(self, ep: Episode) -> WalkAwareBelief:
        b = WalkAwareBelief(self.hazard, self.params, list_level=ep.list_price / ep.budget,
                            patience=PatienceParams())
        b.log_post = b.log_post + self.logpi
        for r in ep.responses:
            b.observe(r, ep)
        return b


def flat_belief(ep: Episode) -> ThresholdBelief:
    """Zero-fit belief: flat prior, hand-set constants."""
    return ThresholdBelief.from_episode(ep, ThresholdParams())


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


# Z v2 (2026-11-25): hand-set walk risk that rises with the round, the gap to the seller's ask and "buyer did
# not move".  Not fitted.  The shape follows what the 11/24 walk diagnostics showed (risk ~0 early, steep in the
# last two rounds; constant 4% was wrong at both ends); the numbers are round values set by hand.
HANDSET_RISING = WalkHazard(tuple([_logit(p) for p in (0.002, 0.005, 0.02, 0.05, 0.15, 0.30)]) + (3.0, 0.0, 1.0, 0.0),
                            0.0, "hand-set rising: 0.2/0.5/2/5/15/30% at zero gap, gap x3, no-move +1 logit")


def flat_walk_belief(ep: Episode) -> WalkAwareBelief:
    """Zero-fit belief v2: flat prior over theta + the hand-set rising walk risk; in-dialogue patience on."""
    b = WalkAwareBelief(HANDSET_RISING, ThresholdParams(), list_level=ep.list_price / ep.budget,
                        patience=PatienceParams())
    for r in ep.responses:
        b.observe(r, ep)
    return b


# ---------------------------------------------------------------------------
# F4: simulator + cross-entropy search
# ---------------------------------------------------------------------------

class SimBelief:
    """Incremental belief for simulation: same likelihood as ThresholdBelief, no ledger, fast quantiles of aT."""

    def __init__(self, params: ThresholdParams, logpi: np.ndarray):
        self.p = params
        self.g = ThetaGrid.get(params)
        self.log_post = logpi.copy()
        self._b = ThresholdBelief(params)
        self.aT_vals, self.aT_idx = np.unique(np.round(self.g.aT, 4), return_inverse=True)

    def update(self, action: str, x: float, t: int, T: int, c: Optional[float]) -> None:
        if action != "walk":
            self.log_post = self.log_post + self._b.log_lik(action, x, t, T, c)

    def aT_quantile(self, q: float) -> float:
        w = np.exp(self.log_post - self.log_post.max())
        mass = np.bincount(self.aT_idx, weights=w, minlength=len(self.aT_vals))
        cdf = np.cumsum(mass) / mass.sum()
        return float(self.aT_vals[min(int(np.searchsorted(cdf, q)), len(cdf) - 1)])


@dataclass
class BuyerModel:
    """What the simulated buyer believes: belief constants, prior over theta, walk model."""
    params: ThresholdParams
    logpi: np.ndarray
    hazard: Optional[WalkHazard] = None


def _risk(haz, t, T, xs, prev, counter, c50):
    """P(walk) for a v2 (gap to ask) or v3 (vs the cost estimate) walk model."""
    from .walk_hazard_v3_20261125 import WalkHazardV3
    if isinstance(haz, WalkHazardV3):
        return haz.prob(t, T, xs, prev, c50)
    return _sigmoid(haz.logit(features(t, T, xs, prev, counter)))


def simulate_episode(cp: ControllerParams, fit_params: ThresholdParams, hazard: WalkHazard, bm: BuyerModel,
                     theta_idx: int, c10: Optional[float], c50: Optional[float], rng: np.random.Generator,
                     T: int = 6, buyer: str = "controller") -> float:
    """One simulated negotiation; returns the saving (1 - price/B) or 0 without a deal.

    The seller is drawn from the fitted model (theta from the fitted prior, ``fit_params`` s / rho, ``hazard``);
    the buyer runs the controller with its own belief ``bm`` (the zero-fit arm uses a flat prior)."""
    g = ThetaGrid.get(fit_params)
    a1, aT, gam, kap = g.a1[theta_idx], g.aT[theta_idx], g.gamma[theta_idx], g.kappa[theta_idx]
    belief = SimBelief(bm.params, bm.logpi) if buyer == "controller" else None
    x1 = opening(c50, cp)
    last_x = np.nan
    counter = np.nan
    counters: List[float] = []
    last_action = None
    for t in range(1, T + 1):
        if buyer == "og":
            x = 0.5 + 0.5 * (t - 1) / (T - 1)
            if not np.isnan(counter) and (counter <= x or t == T):
                return 1.0 - counter if counter <= 1.0 else 0.0
        else:
            s = skeleton(t, T, x1, cp)
            a = action_signal(tuple(counters), last_action, t, T, cp)
            h = None
            cb = None if np.isnan(counter) else float(counter)
            risk = None
            if bm.hazard is not None:
                risk = (lambda xs, t=t, lx=last_x, c=counter: _risk(bm.hazard, t, T, xs, lx, c, c50))
            if cp.w_h != 0.0 and risk is not None:
                h = walk_signal(risk, s, cb, cp)
            d, _ = combine(a, 0.0, h, cp)
            lb = None if np.isnan(last_x) else last_x
            lo, hi = bounds(t, T, lb, belief.aT_quantile(cp.stop_q), belief.aT_quantile(cp.last_q), c10, cp)
            if risk is not None:
                hi = max(hi, walk_cap(hi, t, T, risk, cb, cp))
            x = min_step_floor(offer_price(s, d, lo, hi), t, T, lb, cp)
            if not np.isnan(counter) and (counter <= x or (t == T and counter <= 1.0)):
                return 1.0 - counter
            if cp.accept_early_from is not None and bm.hazard is not None and not np.isnan(counter):
                ra = lambda xs, k, prev, c=counter: _risk(bm.hazard, k, T, xs, np.nan if prev is None else prev, c, c50)  # noqa: E731
                ok, _ = early_accept(float(counter), t, T, x, lb, x1, belief.aT_quantile(cp.accept_q), ra, cp)
                if ok:
                    return 1.0 - counter
        # seller replies
        u = (t - 1) / (T - 1)
        A = aT + (a1 - aT) * (1 - u) ** gam
        hz = float(_risk(hazard, t, T, x, last_x, counter, c50))
        if rng.random() < hz:
            return 0.0
        if rng.random() < _sigmoid((x - A) / fit_params.s):
            return 1.0 - x
        if rng.random() < fit_params.rho:
            c = max(A + abs(rng.normal(0.0, kap)), x + 0.005)
            act = "counter"
        else:
            c = None
            act = "reject"
        if belief is not None:
            belief.update(act, x, t, T, c)
        last_x = x
        if c is not None:
            counter = c
            counters.append(c)
        last_action = act
    return 0.0


SEARCH_SPACE = {"k_open": (0.2, 0.9), "beta": (0.5, 4.0), "delta": (0.0, 0.2), "w_a": (0.0, 2.0),
                "w_h": (0.0, 10.0), "stop_q": (0.3, 0.95), "last_q": (0.5, 0.99)}
# v2 (2026-11-25): + the walk-cap tolerance and h_ref of the excess walk signal
SEARCH_SPACE_V2 = {**SEARCH_SPACE, "walk_cap_tol": (0.005, 0.2), "h_ref": (0.0, 0.1)}
# v3 (2026-11-25): + the early-accept rule (accept_early_from fixed at 3; horizon rounded to an integer)
SEARCH_SPACE_V3 = {**SEARCH_SPACE_V2, "accept_horizon": (1.0, 3.0), "accept_q": (0.1, 0.9)}


def _eval_worker(args):
    vec, base, keys, fit_params, hazard, bm, draws, buyer = args
    cp = replace(base, **dict(zip(keys, vec)))
    tot = 0.0
    for theta_idx, c10, c50, seed in draws:
        tot += simulate_episode(cp, fit_params, hazard, bm, theta_idx, c10, c50, np.random.default_rng(seed),
                                buyer=buyer)
    return tot / len(draws)


def make_draws(logpi: np.ndarray, cost_q: Sequence[Tuple[float, float]], n: int, seed: int) -> List[Tuple]:
    rng = np.random.default_rng(seed)
    pi = np.exp(logpi - logpi.max()); pi /= pi.sum()
    th = rng.choice(len(pi), size=n, p=pi)
    cq = [cost_q[i] for i in rng.integers(0, len(cost_q), n)]
    return [(int(th[i]), cq[i][0], cq[i][1], int(rng.integers(1 << 30))) for i in range(n)]


def evaluate(cp: ControllerParams, fit_params, hazard, bm: BuyerModel, draws, buyer="controller",
             procs: int = 1) -> float:
    if procs <= 1:
        return _eval_worker(([], cp, [], fit_params, hazard, bm, draws, buyer))
    from multiprocessing import Pool
    parts = [draws[i::procs] for i in range(procs)]
    with Pool(procs) as pool:
        vals = pool.map(_eval_worker, [([], cp, [], fit_params, hazard, bm, d, buyer) for d in parts])
    return float(np.average(vals, weights=[len(d) for d in parts]))


def cem_search(base: ControllerParams, fit_params, hazard, bm: BuyerModel, draws, iters: int = 15, pop: int = 32,
               elite: int = 6, seed: int = 0, procs: int = 32, log=None, space: Optional[Dict] = None
               ) -> Tuple[ControllerParams, List[Dict]]:
    from multiprocessing import Pool
    space = space or SEARCH_SPACE
    keys = list(space)
    lo = np.array([space[k][0] for k in keys]); hi = np.array([space[k][1] for k in keys])
    mu = np.array([getattr(base, k) for k in keys], dtype=float)
    sd = (hi - lo) / 4.0
    rng = np.random.default_rng(seed)
    history = []
    best = (-1.0, mu.copy())
    with Pool(procs) as pool:
        for it in range(iters):
            cand = np.clip(mu + sd * rng.standard_normal((pop, len(keys))), lo, hi)
            cand[0] = mu
            vals = np.array(pool.map(_eval_worker, [(c, base, keys, fit_params, hazard, bm, draws, "controller")
                                                    for c in cand]))
            order = np.argsort(vals)[::-1]
            el = cand[order[:elite]]
            mu, sd = el.mean(axis=0), np.maximum(el.std(axis=0), (hi - lo) * 0.01)
            if vals[order[0]] > best[0]:
                best = (float(vals[order[0]]), cand[order[0]].copy())
            history.append({"iter": it + 1, "best": round(float(vals[order[0]]), 4), "mean": round(float(vals.mean()), 4),
                            "mu": dict(zip(keys, np.round(mu, 3).tolist()))})
            if log:
                log(f"  CEM iter {it + 1}: best {vals[order[0]]:.4f}, mean {vals.mean():.4f}, mu {np.round(mu, 3).tolist()}")
    return replace(base, **dict(zip(keys, best[1].tolist()))), history
