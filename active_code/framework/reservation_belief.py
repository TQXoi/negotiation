"""A belief over the counterparty's reservation value that reads their language.

Design, and why each piece is here
----------------------------------
Iterations 1-4 tuned the concession *shape* and plateaued.  An exact offline
evaluation against the measured seller response surface showed why: the best
possible single concession ramp scores 0.4744 and the best ramp conditioned on
prompt-visible scenario features scores 0.4891, while an oracle that knows the
seller's cost scores 0.9400.  The entire problem is locating the cost.

Three channels were measured, over 16,272-20,447 events from real
AmazonHistoryPrice runs, all with episode-grouped splits:

1. *Scenario prior.*  ``cost/budget`` regressed on ``log(List Price)``, its
   square, and the product category.  Grouped 5-fold CV on the paper's 802-item
   train pool: MAE 0.1633, R^2 0.160, against a 0.1856 constant baseline.  The
   same quantity asked of Qwen3-30B zero-shot from the product text carries *no*
   information at all -- correlation +0.0075 with the truth over 200 held-out
   items, and recalibration collapses to the constant.  So the prior is a
   regression, not a prompt.
2. *Dialogue numbers.*  Our offers, the seller's asks, accept/reject labels.
   Three independent attempts put this at the noise floor (combined-observable
   MAE 0.1889 against a 0.1940 constant baseline).  It is used only through the
   hard fact that an offer the seller failed to accept is weak evidence of being
   under cost.
3. *The counterparty's language.*  This is the channel every earlier belief in
   this project ignored.  A classifier on the seller's ``Talk`` predicting
   whether our offer was above their hidden cost reaches grouped-CV **AUC 0.9595,
   Brier 0.0774**, against 0.7426 for the best hand-written keyword and 0.8317
   for the numeric features.

Substituting each observation model into the same planner and the same prior:

    no language signal                      0.4980
    hand keyword (likelihood ratio 5.09)    0.5743
    learned Talk classifier (AUC 0.9595)    0.6546

so the trained component is worth +0.157, and +0.080 over the hand-written rule.

Known limitation.  The classifier was fitted on seller replies to offers made by
*our* previous policies, so it inherits their offer-level distribution.  The
levels this belief probes (posterior quantiles 0.25-0.65) lie inside that range,
but a policy that moved far outside it would need the model refitted.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]

#: Point every artifact loader at a different directory without touching the
#: defaults, so a holdout can be evaluated with components refitted on its own
#: complement.  Used by the random-128 replication: the first-128 result relied on
#: artifacts fitted on 930 minus *first*-128, which leak into any other holdout.
ARTIFACTS_DIR_ENV = "NEGOTIATION_ARTIFACTS_DIR"


def _artifact(name: str, default: Path) -> Path:
    override = os.environ.get(ARTIFACTS_DIR_ENV)
    if override:
        candidate = Path(override) / name
        if candidate.exists():
            return candidate
    return default
#: ``v2`` drops the category dummies.  The dataset is ordered by category, so the
#: paper-style first-128 holdout contains four categories with zero items in the
#: 802 fit pool -- 43 of 128 items -- and a dummy that is 0 for an unseen category
#: makes the fit fall back on the reference level.  Measured on that holdout: with
#: categories, MAE 0.1891 and bias +0.079, *worse* than the 0.1834 constant
#: baseline; price-only, MAE 0.1711 and bias +0.005.  On a random,
#: category-overlapping split the categories do help (0.1592 against 0.1697), so
#: the feature is informative but not transferable across a category-blocked split.
#:
#: The v1 checkpoint also made every dev64 evaluation optimistic, because
#: ``dev64_from802`` is a subset of the pool v1 was fitted on: prior MAE 0.1318
#: with correlation +0.626 there, against 0.2366 and **-0.211** on first-128.
DEFAULT_PRIOR = _ROOT / "checkpoints" / "simple" / "scenario_cost_prior_v2_price_only.json"
#: ``v2`` re-fits ``v1`` under a stricter protocol: grouped by ``item_id`` rather
#: than by ``(item, variant, rollout)``, and with digits masked to ``NUM``.  The
#: looser grouping let a text model memorise the prices of a scenario it had seen
#: under a different variant.  For this probe the correction is small and the
#: masking is free -- AUC 0.9595 (loose) / 0.9506 (item-grouped, digits kept) /
#: 0.9540 (item-grouped, masked) -- but the same audit invalidated a separate
#: claim about the *buyer's* wording, so the honest protocol is the default here.
#: ``runs/simple/iter06_*`` was produced with ``v1``.
DEFAULT_PROBE = _ROOT / "checkpoints" / "simple" / "above_cost_probe_v2.pkl"

#: ``P(accept | offer >= cost, turn)`` in the +0-3%-over-cost band, measured.
ACCEPT_BY_TURN = (0.020, 0.150, 0.394, 0.640, 0.804, 0.745)

#: Prices in the counterparty's text identify the scenario, so a text model that
#: sees them memorises the scenario instead of learning the language.
_DIGITS_RE = re.compile(r"[0-9][0-9,\.]*")


class ScenarioCostPrior:
    """``E[cost/budget]`` from the scenario fields the buyer prompt shows."""

    def __init__(self, path: str | Path | None = None):
        path = path or _artifact(DEFAULT_PRIOR.name, DEFAULT_PRIOR)
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        if blob.get("schema_version") != "scenario_cost_prior_v1":
            raise ValueError(f"unexpected prior schema: {blob.get('schema_version')!r}")
        self.beta = np.asarray(blob["beta"], dtype=float)
        self.categories: List[str] = list(blob["categories"])
        self.residual_sd = float(blob["residual_sd_cv"])
        self.clip = tuple(blob.get("clip", (0.10, 1.05)))
        self.use_quadratic = bool(blob.get("use_quadratic", False))
        self.variant = str(blob.get("variant", "with_categories"))
        recal = blob.get("recalibration") or {}
        self.recal_slope = float(recal.get("slope", 1.0))
        self.recal_intercept = float(recal.get("intercept", 0.0))
        self.metadata = {k: blob[k] for k in ("n", "cv_mae", "cv_r2", "constant_mae") if k in blob}

    def mean(self, reference_price: float, category: str) -> float:
        """Recalibrated prediction, clipped to the economic range.

        The quadratic term in ``log(List Price)`` was dropped after it
        over-predicted the top prediction quintile by +0.127 (extrapolating at
        the high-price tail); the linear form is both better calibrated (worst
        quintile deviation 0.023) and marginally better on grouped CV
        (MAE 0.1627 against 0.1631).
        """
        lr = float(np.log(max(1e-6, float(reference_price))))
        row = [1.0, lr] + ([lr * lr] if self.use_quadratic else [])
        row += [1.0 if category == k else 0.0 for k in self.categories[:-1]]
        value = float(np.asarray(row, dtype=float) @ self.beta)
        value = self.recal_slope * value + self.recal_intercept
        return float(np.clip(value, self.clip[0], self.clip[1]))


class AboveCostProbe:
    """``P(our offer >= seller cost | seller's Talk, turn, level, action, ask)``."""

    SUPPORTED = ("above_cost_probe_v1", "above_cost_probe_v2")

    def __init__(self, path: str | Path | None = None):
        path = path or _artifact(DEFAULT_PROBE.name, DEFAULT_PROBE)
        blob = pickle.loads(Path(path).read_bytes())
        if blob.get("schema_version") not in self.SUPPORTED:
            raise ValueError(f"unexpected probe schema: {blob.get('schema_version')!r}")
        self.vectorizer = blob["vectorizer"]
        self.model = blob["model"]
        self.base_rate = float(blob["base_rate"])
        #: ``v2`` was fitted on digit-masked text, so inference has to mask too.
        self.mask_digits = bool(blob.get("mask_digits", False))
        self.metadata = {k: blob[k] for k in ("n_events", "n_items", "grouped_cv_auc",
                                              "grouped_cv_brier", "grouping") if k in blob}

    def predict(self, talk: str, turn: int, offer_level: float,
                seller_rejected: bool, seller_ask_ratio: float) -> float:
        from scipy.sparse import csr_matrix, hstack

        raw = str(talk or "")
        if self.mask_digits:
            raw = _DIGITS_RE.sub(" NUM ", raw)
        text = self.vectorizer.transform([raw])
        num = csr_matrix(np.array([[float(turn), float(offer_level),
                                    1.0 if seller_rejected else 0.0,
                                    float(seller_ask_ratio)]], dtype=float))
        return float(self.model.predict_proba(hstack([text, num]))[0, 1])


@dataclass
class ProbeObservation:
    """One ``(our offer, the reply it drew)`` pair, as the belief consumes it."""

    offer_level: float
    turn: int
    talk: str
    seller_rejected: bool
    seller_ask_ratio: float
    seller_accepted: bool = False


class ReservationBelief:
    """Grid posterior over ``c = cost / budget``.

    The grid is over the ratio rather than dollars so the prior and the response
    tables transfer across scenarios of any price scale.

    Each observation contributes two independent factors:

    * the probe's ``q = P(offer >= cost | language, ...)``, applied as
      probabilistic evidence on the event ``{c <= L}``: mass below ``L`` is
      scaled by ``q / base_rate`` and mass above by ``(1 - q) / (1 - base_rate)``;
    * the fact that an offer at or above cost was *not* accepted, which under the
      measured surface has likelihood ``1 - W(turn)`` for ``c <= L`` and ``1``
      otherwise.  This is the only thing the numeric channel contributes, and on
      its own it is worth 0.4980 against 0.6546 with the probe.
    """

    def __init__(self, prior_mean: float, prior_sd: float,
                 probe: Optional[AboveCostProbe] = None,
                 grid: Optional[np.ndarray] = None,
                 accept_by_turn: Sequence[float] = ACCEPT_BY_TURN,
                 temperature: float = 1.0):
        self.grid = np.linspace(0.05, 1.20, 116) if grid is None else np.asarray(grid, dtype=float)
        sd = max(0.06, float(prior_sd))
        post = np.exp(-0.5 * ((self.grid - float(prior_mean)) / sd) ** 2)
        self.log_posterior = np.log(np.maximum(post / post.sum(), 1e-300))
        self.probe = probe
        self.accept_by_turn = tuple(accept_by_turn)
        #: Likelihood exponent.  ``1.0`` is ordinary Bayes.  Values below 1 widen
        #: the posterior, which matters because a planner that trusts a posterior
        #: is only as good as the posterior: the probe is occasionally confidently
        #: wrong (one logged case returned P(above cost) = 0.313 for an offer that
        #: was above cost), and a hand-tuned quantile rule sitting permanently
        #: below the posterior median beat the exactly-optimal DP offline, which is
        #: what hedging against a mis-specified belief looks like.
        self.temperature = float(temperature)
        self.observations: List[Dict[str, Any]] = []

    @property
    def posterior(self) -> np.ndarray:
        shifted = self.log_posterior - self.log_posterior.max()
        p = np.exp(shifted)
        total = p.sum()
        return p / total if total > 1e-300 else np.full_like(p, 1.0 / len(p))

    def _accept_rate(self, turn: int, max_turns: int) -> float:
        n = len(self.accept_by_turn)
        index = turn - 1 if max_turns == n else int(round((turn - 1) / max(1, max_turns - 1) * (n - 1)))
        return float(self.accept_by_turn[min(max(index, 0), n - 1)])

    def update(self, obs: ProbeObservation, max_turns: int = 6) -> Dict[str, Any]:
        below = self.grid <= obs.offer_level
        record: Dict[str, Any] = {"offer_level": obs.offer_level, "turn": obs.turn}

        if obs.seller_accepted:
            # Acceptance is only possible at or above cost (0 of 6,094 below).
            self.log_posterior = np.where(below, self.log_posterior, -np.inf)
            record["kind"] = "accepted"
            self.observations.append(record)
            return record

        logl = np.zeros_like(self.grid)
        if self.probe is not None:
            q = self.probe.predict(obs.talk, obs.turn, obs.offer_level,
                                   obs.seller_rejected, obs.seller_ask_ratio)
            q = min(max(q, 1e-3), 1.0 - 1e-3)
            logl = logl + np.where(below,
                                   np.log(q / self.probe.base_rate),
                                   np.log((1.0 - q) / (1.0 - self.probe.base_rate)))
            record["probe_p_above"] = q
        w = self._accept_rate(obs.turn, max_turns)
        logl = logl + np.where(below, np.log(max(1e-6, 1.0 - w)), 0.0)
        record["accept_rate_used"] = w

        self.log_posterior = self.log_posterior + self.temperature * logl
        if not np.isfinite(self.log_posterior).any():
            self.log_posterior = np.zeros_like(self.grid)
        record["kind"] = "refused"
        self.observations.append(record)
        return record

    def quantile(self, q: float) -> float:
        cdf = np.cumsum(self.posterior)
        index = int(np.searchsorted(cdf, min(max(q, 0.0), 1.0), side="left"))
        return float(self.grid[min(index, len(self.grid) - 1)])

    def p_at_or_above(self, level: float) -> float:
        """``P(c <= level)`` -- the probability an offer at ``level`` is acceptable."""
        return float(self.posterior[self.grid <= float(level)].sum())

    def summary(self) -> Dict[str, Any]:
        post = self.posterior
        return {
            "mean": float((self.grid * post).sum()),
            "sd": float(np.sqrt(max(0.0, ((self.grid ** 2) * post).sum() - ((self.grid * post).sum()) ** 2))),
            "q10": self.quantile(0.10),
            "q50": self.quantile(0.50),
            "q90": self.quantile(0.90),
            "n_observations": len(self.observations),
        }
