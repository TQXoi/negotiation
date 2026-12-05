"""Walk-away risk v3 (2026-11-25): round, "buyer did not move", and the offer against the strong model's cost estimate.

Why (design doc §11.3): in the persona test the seller's walk-aways hardly depended on how far the buyer's offer
was from the seller's ask (the v2 feature), but they did depend on the round, on the buyer not moving, and on how
far the offer was below the strong model's cost estimate (round 4: 23% when > 0.2 B below, 6% when > 0.2 B above).
So the gap-to-ask features are replaced by

    f = [r1..r6 one-hot, no_move, below, below x u, above]
        below = clip(c50 - x, 0, 0.6),  above = clip(x - c50, 0, 0.6)

c50 is the strong model's cost-estimate median / B for the item (it only states cost; ``runs/simple/ladder_20261123/
elicitation/prior_full_batch.jsonl``).  It is an estimate the buyer has at deployment; the hidden cost is never read.
Items without an estimate get below = above = 0.

``WalkHazardV3.fit`` reads public actions of logged dialogues on training items only (a walk is visible to both
sides) plus c50.  ``HANDSET_V3`` is the zero-fit version: hand-set round values, not fitted.
``WalkAwareBeliefV3`` = WalkAwareBelief with these features (patience update and likelihood unchanged).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse
from .threshold_seller_20261123 import ThresholdParams, _sigmoid
from .walk_hazard_20261124 import NO_MOVE, PatienceParams, WalkAwareBelief

FEATURES_V3 = ("r1", "r2", "r3", "r4", "r5", "r6", "no_move", "below", "below_late", "above")
CAP = 0.6


def features_v3(t, T: int, x, prev_x, c50) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    prev_x = np.asarray(prev_x, dtype=float)
    c = np.asarray(np.nan if c50 is None else c50, dtype=float)
    shape = np.broadcast(t, x, prev_x, c).shape
    u = np.clip((t - 1.0) / max(1, T - 1), 0.0, 1.0)
    bucket = np.rint(u * 5).astype(int)
    onehot = [np.broadcast_to((bucket == j).astype(float), shape) for j in range(6)]
    no_move = np.broadcast_to(np.where(np.isnan(prev_x), 0.0, (x - np.nan_to_num(prev_x)) < NO_MOVE), shape)
    has = ~np.isnan(c)
    below = np.broadcast_to(np.where(has, np.clip(np.nan_to_num(c) - x, 0.0, CAP), 0.0), shape)
    above = np.broadcast_to(np.where(has, np.clip(x - np.nan_to_num(c), 0.0, CAP), 0.0), shape)
    late = np.broadcast_to(u, shape)
    return np.stack(onehot + [no_move.astype(float), below, below * late, above], axis=-1)


def response_features_v3(resp: SellerResponse, ep: Episode, c50: Optional[float]) -> Optional[np.ndarray]:
    if resp.buyer_offer is None:
        return None
    B = ep.budget
    prev = resp.buyer_prev_offer / B if resp.buyer_prev_offer is not None else np.nan
    return features_v3(resp.round, ep.max_turns, resp.buyer_offer / B, prev, c50)


@dataclass
class WalkHazardV3:
    coef: Tuple[float, ...]
    note: str = ""

    def logit(self, F: np.ndarray) -> np.ndarray:
        return F @ np.asarray(self.coef)

    def prob(self, t, T, x, prev_x, c50) -> np.ndarray:
        return _sigmoid(self.logit(features_v3(t, T, x, prev_x, c50)))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"features": FEATURES_V3, "coef": list(self.coef), "note": self.note}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "WalkHazardV3":
        d = json.loads(Path(path).read_text())
        assert tuple(d["features"]) == FEATURES_V3, "feature list changed"
        return cls(tuple(d["coef"]), d.get("note", ""))

    @classmethod
    def fit(cls, episodes: Iterable[Episode], c50_of: Callable[[str], Optional[float]], C: float = 1.0) -> "WalkHazardV3":
        """Logistic regression of 'seller walked' on v3 features.  Public actions + the strong model's estimate only."""
        from sklearn.linear_model import LogisticRegression

        X, y = [], []
        for ep in episodes:
            if ep.seller_reservation is not None:
                raise ValueError("walk fit was given an episode with a cost label")
            c50 = c50_of(ep.item_id)
            for resp in ep.responses:
                f = response_features_v3(resp, ep, c50)
                if f is not None:
                    X.append(f); y.append(resp.action == "walk")
        X, y = np.asarray(X), np.asarray(y, dtype=int)
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(X, y)
        return cls(tuple(float(v) for v in m.coef_[0]), f"fitted on {len(y)} replies, {int(y.sum())} walks")


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


#: Zero-fit v3: hand-set.  Round values as in v2 (risk ~0 early, steep in rounds 5-6); +1 logit if the buyer did not
#: move; +3 logit per B below the cost estimate (+1.5 more by the last round); -1 per B above it.  Not fitted.
HANDSET_V3 = WalkHazardV3(tuple(_logit(p) for p in (0.002, 0.005, 0.02, 0.05, 0.15, 0.30)) + (1.0, 3.0, 1.5, -1.0),
                          "hand-set v3")


class WalkAwareBeliefV3(WalkAwareBelief):
    """WalkAwareBelief whose walk model uses the v3 features (needs the item's cost-estimate median c50 / B)."""

    def __init__(self, hazard: WalkHazardV3, params: Optional[ThresholdParams] = None, c50: Optional[float] = None,
                 list_level: Optional[float] = None, patience: Optional[PatienceParams] = None, logprior=None):
        super().__init__(hazard, params, None, list_level, patience)   # type: ignore[arg-type]
        self.c50 = c50
        if logprior is not None:
            self.log_post = self.log_post + logprior

    def walk_prob(self, x, t, T: int, prev_x=None, counter=None) -> np.ndarray:
        prev_x = self.prev_x if prev_x is None else prev_x
        z = self.hazard.logit(features_v3(t, T, x, prev_x, self.c50))
        h = _sigmoid(np.asarray(z)[..., None] + self.log_m)
        return (h * self.p_patience).sum(-1)

    def observe(self, resp: SellerResponse, ep: Episode) -> None:
        x = resp.buyer_offer / ep.budget if resp.buyer_offer is not None else None
        if x is not None and self.pp.enabled:
            z = float(self.hazard.logit(features_v3(resp.round, ep.max_turns, x, self.prev_x, self.c50)))
            h = _sigmoid(z + self.log_m)
            self.log_pm = self.log_pm + np.log(np.maximum(h if resp.action == "walk" else 1.0 - h, 1e-12))
        # skip WalkAwareBelief.observe's v2 patience update; keep the theta update and the bookkeeping
        super(WalkAwareBelief, self).observe(resp, ep)
        if x is not None:
            self.prev_x = x
        if resp.action == "counter" and resp.price is not None:
            self.counter = resp.price / ep.budget


class BeliefFactoryV3:
    """belief_factory for ConcessionAgent: builds a v3 walk-aware belief from the episode so far."""

    def __init__(self, hazard: WalkHazardV3, params: ThresholdParams, cost_q: Dict[str, Tuple[float, float, float]],
                 logprior=None):
        self.hazard, self.params, self.cost_q, self.logprior = hazard, params, cost_q, logprior

    def __call__(self, ep: Episode) -> WalkAwareBeliefV3:
        q = self.cost_q.get(ep.item_id)
        b = WalkAwareBeliefV3(self.hazard, self.params, c50=q[1] if q else None, list_level=ep.list_price / ep.budget,
                              patience=PatienceParams(), logprior=self.logprior)
        for r in ep.responses:
            b.observe(r, ep)
        return b
