"""Seller response model: ``p(seller response | buyer offer, reservation r, context)``.

One model serves two roles:

* **likelihood** -- evaluated at every grid value of ``r`` it turns an observed
  seller response into a factor on the belief;
* **forward model** -- integrated against the belief it tells the planner how
  the seller is likely to answer a candidate offer.

Two structural constraints are imposed rather than learned, because they are the
rules of any price negotiation and are exact in the logs (0 of 15,692 offers
below cost accepted; 0 of 11,076 counters below cost):

* the seller never accepts an offer below ``r``;
* the seller never counters below ``r``.

Everything else -- how often an acceptable offer is still refused, how walk-away
risk moves with the gap, how far above ``r`` a counter sits, how fast counters
shrink -- is fitted from logged dialogues with the true ``r``.

All prices are normalised by the buyer's budget ``B``, which the buyer knows, so
one model covers items of any price level.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse

GRID = np.linspace(0.05, 1.20, 116)
TOL = 0.002           # rounding slack on the hard constraints, in units of B
TINY = 1e-9
ABOVE_CLASSES = ("accept", "counter", "reject", "walk")
BELOW_CLASSES = ("counter", "reject", "walk")


@dataclass
class Context:
    """The r-independent part of the situation the seller responds to."""

    x: Optional[float]          # buyer's standing offer / B
    t_frac: float
    is_last: float
    step: float                 # buyer's last visible concession / B
    has_counter: float
    gap_c: float                # (seller's previous counter - x) / B
    prev_counter: Optional[float]   # seller's previous counter / B
    list_level: float           # list price / B

    @classmethod
    def from_response(cls, resp: SellerResponse, ep: Episode) -> "Context":
        b = ep.budget
        x = resp.buyer_offer / b if resp.buyer_offer is not None else None
        prev = resp.buyer_prev_offer / b if resp.buyer_prev_offer is not None else None
        c = resp.prev_counter / b if resp.prev_counter is not None else None
        return cls.build(x, prev, c, resp.round, ep.max_turns, ep.list_price / b)

    @classmethod
    def build(cls, x: Optional[float], x_prev: Optional[float], counter: Optional[float],
              round_id: int, max_turns: int, list_level: float) -> "Context":
        step = (x - x_prev) if (x is not None and x_prev is not None) else 0.0
        gap = (counter - x) if (counter is not None and x is not None) else 0.0
        return cls(
            x=x,
            t_frac=round_id / max(1, max_turns),
            is_last=1.0 if round_id >= max_turns else 0.0,
            step=float(step),
            has_counter=1.0 if counter is not None else 0.0,
            gap_c=float(np.clip(gap, -0.5, 1.5)),
            prev_counter=counter,
            list_level=list_level,
        )


#: Negotiation stage from the fraction of rounds used; with 6 rounds each round
#: is its own stage and the last round is always the final stage.
STAGE_EDGES = (0.25, 0.42, 0.58, 0.75, 0.92)


def feature_array(m, t_frac, is_last, step, has_counter, gap_c, above: bool,
                  interactions: bool = False) -> np.ndarray:
    """Seller-model features for broadcastable arrays; returns ``[..., F]``.

    ``interactions`` adds stage x (margin, log-margin, step, counter gap).  The
    logs show why they are needed: an offer just above cost is accepted 1% of
    the time in round 1 and 75% of the time from round 4 on, so the effect of
    the margin depends on the stage and an additive model averages the two.
    """
    m, t_frac, is_last, step, has_counter, gap_c = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (m, t_frac, is_last, step, has_counter, gap_c)))
    logm = np.log(np.maximum(m if above else -m, 0.0) + 0.01)
    moved = (step > 1e-9).astype(float)
    cols = [m, logm, t_frac, is_last, step, moved, has_counter, gap_c]
    if interactions:
        stage = np.where(is_last > 0.5, len(STAGE_EDGES), np.searchsorted(np.asarray(STAGE_EDGES), t_frac))
        for k in range(len(STAGE_EDGES) + 1):
            ind = (stage == k).astype(float)
            cols += [ind, ind * m, ind * logm, ind * step, ind * gap_c]
    return np.stack(cols, axis=-1)


def _features(ctx: Context, r: np.ndarray, above: bool, interactions: bool = False) -> np.ndarray:
    return feature_array(ctx.x - r, ctx.t_frac, ctx.is_last, ctx.step, ctx.has_counter, ctx.gap_c,
                         above, interactions)


class _CounterTable:
    """Nonparametric ``p(counter / B | r)`` on the grid, one table per counter ordinal.

    Measured on the logs, the seller's first counter barely depends on ``r``
    (median ~1.0 B in every cost quartile, corr 0.21); what ``r`` controls is the
    lower tail.  Two parametric forms that assumed otherwise -- counter as a
    fixed fraction of the way from ``r`` to list price, and successive counters
    as a fixed shrink ratio toward ``r`` -- both biased the posterior low on
    held-out items (truth above q90 in 35-53% of late-turn beliefs).  So the
    density is estimated directly: a kernel over ``r`` (bandwidth ``bw``),
    histogram bins over the counter, then truncation at ``c >= r``.
    """

    EDGES = np.concatenate([np.arange(0.0, 2.0001, 0.025), [3.0, 10.0]])

    def __init__(self, bw: float = 0.04, alpha: float = 0.2):
        self.bw = bw
        self.alpha = alpha
        self.table: Optional[np.ndarray] = None   # [grid index, counter bin] -> density
        self.n = 0

    def fit(self, pairs: Sequence[Tuple[float, float]]) -> "_CounterTable":
        pairs = np.asarray(pairs, dtype=float).reshape(-1, 2)
        r_obs, c_obs = pairs[:, 0], pairs[:, 1]
        cbin = np.clip(np.searchsorted(self.EDGES, c_obs, side="right") - 1, 0, len(self.EDGES) - 2)
        onehot = np.zeros((len(pairs), len(self.EDGES) - 1))
        onehot[np.arange(len(pairs)), cbin] = 1.0
        weights = np.exp(-0.5 * ((GRID[:, None] - r_obs[None, :]) / self.bw) ** 2)   # [grid, obs]
        counts = weights @ onehot                                                    # [grid, bins]
        lower = self.EDGES[:-1]
        allowed = lower[None, :] + np.diff(self.EDGES)[None, :] > GRID[:, None] - TOL
        counts = np.where(allowed, counts + self.alpha, 0.0)
        probs = counts / counts.sum(axis=1, keepdims=True)
        self.table = probs / np.diff(self.EDGES)[None, :]
        self.n = int(len(pairs))
        return self

    def __call__(self, counter: float, r: np.ndarray) -> np.ndarray:
        k = int(np.clip(np.searchsorted(self.EDGES, counter, side="right") - 1, 0, len(self.EDGES) - 2))
        idx = np.clip(np.round((np.asarray(r) - GRID[0]) / (GRID[1] - GRID[0])).astype(int), 0, len(GRID) - 1)
        return self.table[idx, k]


class SellerResponseModel:
    """Fitted response model; see module docstring."""

    #: Counter ordinals get their own table: 1st, 2nd, 3rd and later.
    N_ORDINALS = 3

    def __init__(self, interactions: bool = False, C: float = 1.0):
        self.interactions = interactions
        self.C = C
        self.above = None
        self.below = None
        self.no_offer = np.array([0.6, 0.35, 0.05])  # counter/reject/walk when no offer stands
        self.counter_tables = [_CounterTable() for _ in range(self.N_ORDINALS)]
        self.meta: Dict = {}

    # -- fitting -----------------------------------------------------------
    def fit(self, episodes: Iterable[Episode]) -> "SellerResponseModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        xa, ya, xb, yb = [], [], [], []
        counters: List[List[Tuple[float, float]]] = [[] for _ in range(self.N_ORDINALS)]
        n_eps = 0
        for ep in episodes:
            if ep.seller_reservation is None:
                continue
            n_eps += 1
            r = ep.seller_reservation / ep.budget
            for resp in ep.responses:
                ctx = Context.from_response(resp, ep)
                if resp.action == "counter" and resp.price is not None:
                    counters[min(resp.n_prev_counters, self.N_ORDINALS - 1)].append((r, resp.price / ep.budget))
                if ctx.x is None:
                    continue
                above = ctx.x > r
                row = _features(ctx, np.array([r]), above, self.interactions)[0]
                if above:
                    xa.append(row); ya.append(ABOVE_CLASSES.index(resp.action))
                elif resp.action != "accept":
                    xb.append(row); yb.append(BELOW_CLASSES.index(resp.action))

        def _fit(x, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=4000))
            return model.fit(np.asarray(x), np.asarray(y))

        self.above = _fit(xa, ya)
        self.below = _fit(xb, yb)
        for table, pairs in zip(self.counter_tables, counters):
            table.fit(pairs)
        self.meta = {"episodes": n_eps, "above_rows": len(ya), "below_rows": len(yb),
                     "counters_by_ordinal": [len(p) for p in counters]}
        return self

    # -- inference ---------------------------------------------------------
    def action_probs(self, ctx: Context, r: np.ndarray = GRID) -> Dict[str, np.ndarray]:
        """``P(action | ctx, r)`` for every ``r`` on the grid."""
        r = np.asarray(r, dtype=float)
        out = {a: np.zeros_like(r) for a in ABOVE_CLASSES}
        if ctx.x is None:
            for a, p in zip(BELOW_CLASSES, self.no_offer):
                out[a] = np.full_like(r, p)
            return out
        above = ctx.x > r
        if above.any():
            pa = self._proba(self.above, _features(ctx, r[above], True, self.uses_interactions), len(ABOVE_CLASSES))
            for k, a in enumerate(ABOVE_CLASSES):
                out[a][above] = pa[:, k]
        if (~above).any():
            pb = self._proba(self.below, _features(ctx, r[~above], False, self.uses_interactions), len(BELOW_CLASSES))
            for k, a in enumerate(BELOW_CLASSES):
                out[a][~above] = pb[:, k]
        return out

    @property
    def uses_interactions(self) -> bool:
        return bool(getattr(self, "interactions", False))   # pickles from before the option are additive

    @staticmethod
    def _proba(model, feats: np.ndarray, n_classes: int) -> np.ndarray:
        p = model.predict_proba(feats)
        full = np.zeros((len(feats), n_classes))
        full[:, model.classes_] = p          # a class absent from training stays at 0
        return full

    def counter_density(self, resp: SellerResponse, counter: float, r: np.ndarray = GRID) -> np.ndarray:
        """``p(counter price / B | r)``; zero (up to ``TINY``) below ``r``."""
        table = self.counter_tables[min(resp.n_prev_counters, self.N_ORDINALS - 1)]
        dens = table(counter, r)
        return np.where(counter >= np.asarray(r) - TOL, np.maximum(dens, TINY), TINY)

    def action_log_likelihood(self, resp: SellerResponse, ep: Episode, r: np.ndarray = GRID) -> np.ndarray:
        """Log ``P(response type | offer, r, ctx)``, with the accept-only-above-r constraint."""
        ctx = Context.from_response(resp, ep)
        probs = self.action_probs(ctx, r)
        ll = np.log(np.maximum(probs[resp.action], TINY))
        if resp.action == "accept" and ctx.x is not None:
            ll = np.where(ctx.x >= r - TOL, ll, np.log(TINY))
        return ll

    def counter_log_likelihood(self, resp: SellerResponse, ep: Episode, r: np.ndarray = GRID) -> Optional[np.ndarray]:
        if resp.action != "counter" or resp.price is None:
            return None
        return np.log(self.counter_density(resp, resp.price / ep.budget, r))

    def log_likelihood(self, resp: SellerResponse, ep: Episode, r: np.ndarray = GRID) -> np.ndarray:
        ll = self.action_log_likelihood(resp, ep, r)
        c = self.counter_log_likelihood(resp, ep, r)
        return ll if c is None else ll + c

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(pickle.dumps({"schema_version": "bpg_seller_model_v1", "model": self}))

    @staticmethod
    def load(path: str | Path) -> "SellerResponseModel":
        blob = pickle.loads(Path(path).read_bytes())
        if blob.get("schema_version") != "bpg_seller_model_v1":
            raise ValueError(f"unexpected schema {blob.get('schema_version')!r}")
        return blob["model"]
