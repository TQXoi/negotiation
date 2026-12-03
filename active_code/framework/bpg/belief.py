"""Belief over the seller's reservation price ``r`` (as a fraction of the buyer budget).

``GridBelief`` is the framework's belief: prior x behavioural likelihood x
language likelihood, with an evidence ledger recording why it moved.
``LLMDirectBelief`` is the comparison arm in which an LLM reads the dialogue and
states quantiles of ``r`` directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .dialogue import Episode, SellerResponse
from .evidence import LanguageEvidence, LanguageEvidenceModel
from .llm import parse_json_object
from .seller_model import GRID, Context, SellerResponseModel

CELL = GRID[1] - GRID[0]


def gaussian_prior(mean: float, sd: float, grid: np.ndarray = GRID) -> np.ndarray:
    sd = max(0.04, float(sd))
    p = np.exp(-0.5 * ((grid - float(mean)) / sd) ** 2)
    return p / p.sum()


def pmf_from_quantiles(q10: float, q50: float, q90: float, grid: np.ndarray = GRID) -> np.ndarray:
    """Piecewise-linear CDF through three stated quantiles, tails extended at the inner slopes."""
    q10, q50, q90 = sorted((float(q10), float(q50), float(q90)))
    q50 = max(q50, q10 + 0.005)
    q90 = max(q90, q50 + 0.005)
    lo = q10 - 0.25 * (q50 - q10)
    hi = q90 + 0.25 * (q90 - q50)
    edges = np.concatenate([[grid[0] - CELL / 2], (grid[:-1] + grid[1:]) / 2, [grid[-1] + CELL / 2]])
    cdf = np.interp(edges, [lo, q10, q50, q90, hi], [0.0, 0.1, 0.5, 0.9, 1.0])
    pmf = np.diff(cdf)
    pmf = np.maximum(pmf, 0.0) + 1e-4
    return pmf / pmf.sum()


class BeliefBase:
    """Shared read-outs of a grid posterior."""

    grid: np.ndarray = GRID

    @property
    def posterior(self) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def quantile(self, q: float) -> float:
        cdf = np.cumsum(self.posterior)
        return float(np.interp(q, cdf, self.grid))

    def mean(self) -> float:
        return float((self.grid * self.posterior).sum())

    def summary(self) -> Dict[str, float]:
        p = self.posterior
        mean = float((self.grid * p).sum())
        sd = float(np.sqrt(max(0.0, (self.grid ** 2 * p).sum() - mean ** 2)))
        ent = float(-(p * np.log(np.maximum(p, 1e-300))).sum())
        return {"mean": mean, "sd": sd, "q10": self.quantile(0.1), "q50": self.quantile(0.5),
                "q90": self.quantile(0.9), "p_zopa": float(p[self.grid <= 1.0].sum()), "entropy": ent}

    def predict(self, model: SellerResponseModel, ctx: Context) -> Dict[str, float]:
        """Marginal ``P(seller action | ctx)`` under the current belief."""
        probs = model.action_probs(ctx, self.grid)
        p = self.posterior
        return {a: float((v * p).sum()) for a, v in probs.items()}


@dataclass
class BeliefConfig:
    """Likelihood exponents and the counter policy, chosen by cross-fitting on the fit pool.

    Exponents below 1 are the standard remedy for a misspecified likelihood
    ("power" or "safe" Bayes): each seller turn is not independent evidence --
    a seller who refused once tends to refuse again whatever ``r`` is -- so full
    Bayes over-counts and the intervals shrink faster than the error does.
    ``counter_policy="latest"`` keeps only the most recent counter's factor,
    because successive counters restate largely the same bound.
    """

    action_temperature: float = 1.0
    counter_temperature: float = 1.0
    counter_policy: str = "latest"          # "latest" | "all"
    language_temperature: float = 1.0
    language_fields: tuple = ("offer", "firm", "floor")

    def to_dict(self) -> Dict[str, Any]:
        return {"action_temperature": self.action_temperature, "counter_temperature": self.counter_temperature,
                "counter_policy": self.counter_policy, "language_temperature": self.language_temperature,
                "language_fields": list(self.language_fields)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BeliefConfig":
        d = dict(d)
        d["language_fields"] = tuple(d.get("language_fields", ("offer", "firm", "floor")))
        return cls(**d)


class GridBelief(BeliefBase):
    def __init__(self, prior: np.ndarray, seller_model: Optional[SellerResponseModel] = None,
                 language_model: Optional[LanguageEvidenceModel] = None,
                 config: Optional[BeliefConfig] = None):
        self.log_base = np.log(np.maximum(np.asarray(prior, dtype=float), 1e-300))
        self.counter_slot = np.zeros_like(self.log_base)
        self.seller_model = seller_model
        self.language_model = language_model
        self.config = config or BeliefConfig()
        self.ledger: List[Dict[str, Any]] = []

    @property
    def log_post(self) -> np.ndarray:
        return self.log_base + self.counter_slot

    @property
    def posterior(self) -> np.ndarray:
        lp = self.log_post
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def _apply(self, log_factor: np.ndarray, entry: Dict[str, Any], replace_counter: bool = False) -> None:
        before = self.mean()
        if replace_counter:
            candidate_base, candidate_slot = self.log_base, log_factor
        else:
            candidate_base, candidate_slot = self.log_base + log_factor, self.counter_slot
        total = candidate_base + candidate_slot
        if not np.isfinite(total.max()) or total.max() < -600:
            entry["skipped"] = "factor would zero the posterior"
        else:
            self.log_base, self.counter_slot = candidate_base, candidate_slot
        s = self.summary()
        entry.update({"mean_before": round(before, 4), "mean_after": round(s["mean"], 4),
                      "q10": round(s["q10"], 4), "q90": round(s["q90"], 4)})
        self.ledger.append(entry)

    def observe(self, resp: SellerResponse, ep: Episode,
                evidence: Optional[LanguageEvidence] = None,
                extra_factor: Optional[np.ndarray] = None) -> None:
        cfg = self.config
        if self.seller_model is not None:
            self._apply(cfg.action_temperature * self.seller_model.action_log_likelihood(resp, ep, self.grid),
                        {"turn": resp.round, "source": "action", "action": resp.action})
            cll = self.seller_model.counter_log_likelihood(resp, ep, self.grid)
            if cll is not None:
                self._apply(cfg.counter_temperature * cll,
                            {"turn": resp.round, "source": "counter", "price": resp.price},
                            replace_counter=cfg.counter_policy == "latest")
        if self.language_model is not None and evidence is not None:
            ll = self.language_model.log_likelihood(resp, ep, evidence, self.grid, cfg.language_fields)
            self._apply(cfg.language_temperature * ll,
                        {"turn": resp.round, "source": "language", **evidence.to_dict()})
        if extra_factor is not None:
            self._apply(extra_factor, {"turn": resp.round, "source": "extra"})


class TemperedBelief(BeliefBase):
    """Calibrated read-out of a GridBelief: prior x (evidence)^beta.

    beta < 1 widens a posterior that is over-confident at this point of the dialogue (the evidence is
    over-counted), beta > 1 sharpens an under-confident one.  beta is chosen per number of seller messages on
    held-out items (tools/bpg_reader_calibration_fit.py); the inner belief and its ledger are unchanged.
    """

    def __init__(self, inner: "GridBelief", log_prior: np.ndarray, beta: float):
        self.inner, self.log_prior, self.beta = inner, np.asarray(log_prior, dtype=float), float(beta)
        self.ledger = inner.ledger

    @property
    def posterior(self) -> np.ndarray:
        lp = self.log_prior + self.beta * (self.inner.log_post - self.log_prior)
        p = np.exp(lp - lp.max())
        return p / p.sum()


class FixedBelief(BeliefBase):
    """A posterior given from outside (LLM-direct, oracle, frozen or shuffled arms)."""

    def __init__(self, pmf: np.ndarray):
        pmf = np.asarray(pmf, dtype=float)
        self._p = pmf / pmf.sum()

    @property
    def posterior(self) -> np.ndarray:
        return self._p


LLM_DIRECT_PROMPT = """You are an analyst estimating a SELLER's private reservation price (the lowest price they would accept; for this seller it equals their cost) from a negotiation in progress.

Rules the seller follows: the seller never accepts a price below their reservation price and never makes a counter-offer below it. The seller will not reveal the reservation price directly, but their words and actions carry information about it.

Product: {title}
Category: {category}
List price: ${list_price:.2f}
Buyer's budget: ${budget:.2f}
Negotiation length: {max_turns} rounds

Public conversation so far:
{transcript}

Estimate the seller's reservation price. Give the 10th, 50th and 90th percentiles of your uncertainty, in dollars, so that there is an 80% chance the true value lies between p10 and p90.
Output only a JSON object: {{"p10": number, "p50": number, "p90": number}}"""


def llm_direct_prompt(ep: Episode, n_seller_seen: int) -> str:
    upto = ep.responses[n_seller_seen - 1].history_len + 1 if n_seller_seen > 0 else 0
    return LLM_DIRECT_PROMPT.format(title=ep.title[:160], category=ep.category or "unknown",
                                    list_price=ep.list_price, budget=ep.budget,
                                    max_turns=ep.max_turns, transcript=ep.transcript(upto))


def llm_direct_belief(text: str, ep: Episode, fallback: np.ndarray) -> tuple[BeliefBase, bool]:
    blob = parse_json_object(text) or {}
    try:
        qs = [float(str(blob[k]).replace("$", "").replace(",", "")) / ep.budget for k in ("p10", "p50", "p90")]
    except (KeyError, ValueError, TypeError):
        return FixedBelief(fallback), False
    return FixedBelief(pmf_from_quantiles(*qs)), True
