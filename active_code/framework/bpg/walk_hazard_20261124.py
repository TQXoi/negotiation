"""Walk-away risk for the expected-price BPG (2026-11-24).

Why: in the 30B online trial (runs/simple/threshold_online_20261123/r0) T2 / T_floor lost to seller
walk-aways (57% / 41% of episodes, OG 21%), not to bad price judgement.  Their seller model fixed the
per-turn walk probability at 4%, while the logged seller walks 0 / 0.1 / 3.6 / 7.7 / 30 / 45% of the
time in rounds 1..6 and more often when the buyer does not move.  So waiting looked free when it was not.

Walk model (a seller reply to the buyer's standing offer x in round t):

    logit P(walk) = w . f(t, x, buyer's previous offer, seller's last counter) + log m

  f  public features only: round bucket (6 one-hot), gap to the seller's last counter (clipped),
     whether there is a counter, "buyer did not move" (step < 1% of B), gap x late-round
  w  fitted by logistic regression on the *public actions* of logged dialogues on the 802 training
     items (``fit``).  No cost label is read -- a walk-away is an action both sides see.  This does use
     logged dialogues with the target seller (ladder column "target seller data": yes; cost labels: no).
  m  the seller's patience, learned inside the dialogue: m in {0.5, 1, 2} with prior (0.25, 0.5, 0.25);
     every reply that is not a walk multiplies P(m) by (1 - P(walk | m)).  Hand-set, not fitted.

The walk model does not depend on theta (the expected-price curve), so the theta posterior is
unchanged except that accept / counter / reject are scaled by (1 - P(walk)).  The planner now charges
every step of a schedule its walk risk, so holding low offers into the late rounds costs something.
For future steps the gap uses the seller's current counter (the next counters are not known yet).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse
from .planner import NegotiationState
from .threshold_seller_20261123 import ThresholdBelief, ThresholdParams, ThresholdPlanner, _erf, _sigmoid

FEATURES = ("r1", "r2", "r3", "r4", "r5", "r6", "gap", "has_counter", "no_move", "gap_late")
GAP_CAP = 0.6
NO_MOVE = 0.01


def features(t, T: int, x, prev_x, counter) -> np.ndarray:
    """Vectorised walk features.  t, x, prev_x, counter broadcast; prev_x / counter may be NaN (none)."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    prev_x = np.asarray(prev_x, dtype=float)
    counter = np.asarray(counter, dtype=float)
    shape = np.broadcast(t, x, prev_x, counter).shape
    u = np.clip((t - 1.0) / max(1, T - 1), 0.0, 1.0)
    bucket = np.rint(u * 5).astype(int)                       # 0..5, = round index when T == 6
    onehot = [np.broadcast_to((bucket == j).astype(float), shape) for j in range(6)]
    has_c = np.broadcast_to(~np.isnan(counter), shape).astype(float)
    gap = np.where(has_c > 0, np.clip(np.nan_to_num(counter) - x, 0.0, GAP_CAP), 0.0)
    gap = np.broadcast_to(gap, shape)
    no_move = np.broadcast_to(np.where(np.isnan(prev_x), 0.0, (x - np.nan_to_num(prev_x)) < NO_MOVE), shape)
    late = np.broadcast_to(u, shape)
    return np.stack(onehot + [gap, has_c, no_move.astype(float), gap * late], axis=-1)


def response_features(resp: SellerResponse, ep: Episode) -> Optional[np.ndarray]:
    if resp.buyer_offer is None:
        return None
    B = ep.budget
    prev = resp.buyer_prev_offer / B if resp.buyer_prev_offer is not None else np.nan
    c = resp.prev_counter / B if resp.prev_counter is not None else np.nan
    return features(resp.round, ep.max_turns, resp.buyer_offer / B, prev, c)


@dataclass
class WalkHazard:
    coef: Tuple[float, ...]
    intercept: float = 0.0
    note: str = ""

    def logit(self, F: np.ndarray) -> np.ndarray:
        return F @ np.asarray(self.coef) + self.intercept

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"features": FEATURES, "coef": list(self.coef), "intercept": self.intercept,
                                          "note": self.note}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "WalkHazard":
        d = json.loads(Path(path).read_text())
        assert tuple(d["features"]) == FEATURES, "feature list changed"
        return cls(tuple(d["coef"]), d["intercept"], d.get("note", ""))

    @classmethod
    def fit(cls, episodes: Iterable[Episode], skip=None, C: float = 1.0) -> "WalkHazard":
        """Logistic regression of 'seller walked' on public features.  Reads actions only, never costs."""
        from sklearn.linear_model import LogisticRegression

        X, y = [], []
        for ep in episodes:
            for resp in ep.responses:
                if skip is not None and skip(resp):
                    continue
                f = response_features(resp, ep)
                if f is not None:
                    X.append(f); y.append(resp.action == "walk")
        X, y = np.asarray(X), np.asarray(y, dtype=int)
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(X, y)   # round one-hots = intercepts
        return cls(tuple(float(v) for v in m.coef_[0]), 0.0, f"fitted on {len(y)} replies, {int(y.sum())} walks")


#: Constant 4% (what T / T2 assumed), for comparisons.
CONST_4PCT = WalkHazard(tuple([float(np.log(0.04 / 0.96))] * 6 + [0.0] * 4), 0.0, "constant 4%")


@dataclass
class PatienceParams:
    levels: Tuple[float, ...] = (0.5, 1.0, 2.0)     # odds multipliers on the fitted walk risk
    prior: Tuple[float, ...] = (0.25, 0.5, 0.25)
    enabled: bool = True


class WalkAwareBelief(ThresholdBelief):
    """ThresholdBelief whose walk probability comes from ``WalkHazard`` x in-dialogue patience."""

    def __init__(self, hazard: WalkHazard, params: Optional[ThresholdParams] = None, cost_pmf=None,
                 list_level: Optional[float] = None, patience: Optional[PatienceParams] = None):
        super().__init__(params, cost_pmf, list_level)
        self.hazard = hazard
        self.pp = patience or PatienceParams()
        lv = self.pp.levels if self.pp.enabled else (1.0,)
        self.log_m = np.log(np.asarray(lv, dtype=float))
        self.log_pm = np.log(np.asarray(self.pp.prior if self.pp.enabled else (1.0,), dtype=float))
        self.prev_x = np.nan          # buyer's previous offer / B
        self.counter = np.nan         # seller's last counter / B
        self._T = 6

    @property
    def p_patience(self) -> np.ndarray:
        w = np.exp(self.log_pm - self.log_pm.max())
        return w / w.sum()

    def walk_prob(self, x, t, T: int, prev_x=None, counter=None) -> np.ndarray:
        """P(walk) marginal over patience; broadcasts over x / t."""
        prev_x = self.prev_x if prev_x is None else prev_x
        counter = self.counter if counter is None else counter
        z = self.hazard.logit(features(t, T, x, prev_x, counter))
        h = _sigmoid(z[..., None] + self.log_m)                  # [..., M]
        return (h * self.p_patience).sum(-1)

    # -- likelihood (theta part unchanged; walk risk scales the rest) ------
    def action_probs(self, x, t: int, T: int, idx=None) -> Dict[str, np.ndarray]:
        n = self.g.n if idx is None else len(idx)
        if x is None:
            h = 0.0
            ones = np.ones(n)
            return {"accept": 0 * ones, "counter": self.p.rho * ones, "reject": (1 - self.p.rho) * ones,
                    "walk": 0 * ones}
        h = float(self.walk_prob(x, t, T))
        A = self.g.threshold(t, T, idx)
        acc = _sigmoid((x - A) / self.p.s)
        stay = 1.0 - h
        return {"accept": stay * acc, "counter": stay * (1 - acc) * self.p.rho,
                "reject": stay * (1 - acc) * (1 - self.p.rho), "walk": np.full(n, h)}

    def observe(self, resp: SellerResponse, ep: Episode) -> None:
        x = resp.buyer_offer / ep.budget if resp.buyer_offer is not None else None
        if x is not None and self.pp.enabled:
            z = float(self.hazard.logit(features(resp.round, ep.max_turns, x, self.prev_x, self.counter)))
            h = _sigmoid(z + self.log_m)
            self.log_pm = self.log_pm + np.log(np.maximum(h if resp.action == "walk" else 1.0 - h, 1e-12))
        super().observe(resp, ep)
        if x is not None:
            self.prev_x = x
        if resp.action == "counter" and resp.price is not None:
            self.counter = resp.price / ep.budget

    def summary(self, next_round: int = 1, T: int = 6) -> Dict[str, float]:
        s = super().summary(next_round, T)
        s["patience_mean"] = float((np.exp(self.log_m) * self.p_patience).sum())
        return s


class WalkAwarePlanner(ThresholdPlanner):
    """ThresholdPlanner with a per-step walk risk from the belief's walk model."""

    name = "decision_theoretic_threshold_walk"

    def value_of_schedules_theta(self, paths: np.ndarray, belief: WalkAwareBelief, state: NegotiationState,
                                 seed: int = 0) -> np.ndarray:
        import math

        p = belief.p
        idx = belief.particles(p.n_particles, seed)
        S, K = paths.shape
        B = state.budget
        rounds = state.round_id + np.arange(K)
        A = belief.g.threshold(rounds, state.max_turns, idx)             # [P, K]
        kap = belief.g.kappa[idx]
        prev = np.concatenate([np.full((S, 1), state.last_offer / B if state.last_offer is not None else np.nan),
                               paths[:, :-1]], axis=1)                    # [S, K]
        c = state.seller_counter / B if state.seller_counter is not None else np.nan
        H = belief.walk_prob(paths, rounds[None, :], state.max_turns, prev_x=prev, counter=c)   # [S, K]
        survive = np.ones((S, len(idx)))
        value = np.zeros((S, len(idx)))
        for k in range(K):
            stay = (1.0 - H[:, k])[:, None]                               # [S, 1]
            acc = stay * _sigmoid((paths[:, k, None] - A[None, :, k]) / p.s)   # [S, P]
            value += survive * acc * (1.0 - paths[:, k, None])
            leave = acc + H[:, k, None]
            if self.counter_option and k < K - 1:
                refuse = stay - acc
                d = np.maximum(paths[:, k + 1, None] - A[None, :, k], 0.0)
                z = d / (kap[None, :] * math.sqrt(2.0))
                F = _erf(z)
                mean_d = kap[None, :] * math.sqrt(2.0 / math.pi) * (1.0 - np.exp(-z ** 2))
                value += survive * refuse * p.rho * ((1.0 - A[None, :, k]) * F - mean_d)
                leave = leave + refuse * p.rho * F
            survive = survive * np.clip(1.0 - leave, 0.0, 1.0)
        return value.mean(axis=1)


class WalkAwareAgent:
    """WalkAwareBelief -> WalkAwarePlanner -> the usual generator (same interface as ThresholdAgent)."""

    def __init__(self, generator, hazard: WalkHazard, support_floors=None, params: Optional[ThresholdParams] = None,
                 cost_prior=None, patience: Optional[PatienceParams] = None, counter_option: bool = True):
        self.generator = generator
        self.hazard = hazard
        self.params = params or ThresholdParams()
        self.cost_prior = cost_prior
        self.patience = patience or PatienceParams()
        self.planner = WalkAwarePlanner(support_floors=support_floors, counter_option=counter_option)

    def belief(self, ep: Episode) -> WalkAwareBelief:
        pmf = self.cost_prior(ep) if self.cost_prior is not None else None
        b = WalkAwareBelief(self.hazard, self.params, pmf, list_level=ep.list_price / ep.budget, patience=self.patience)
        for resp in ep.responses:
            b.observe(resp, ep)
        return b

    def act(self, ep: Episode, state: NegotiationState, truth: Optional[float] = None, seed: int = 0) -> Dict:
        from .agent import BPGAgent
        from .planner import enforce

        b = self.belief(ep)
        plan = self.planner.plan(b, state, seed=seed)
        plan.talking_points = BPGAgent._talking_points(state, [])
        plan = enforce(plan, state)
        seller_prices = [r.price for r in ep.responses if r.price is not None]
        gen = self.generator.generate(plan, state, seller_prices, seed=seed)
        return {"belief": b.summary(state.round_id, state.max_turns), "belief_mode": "threshold_walk",
                "planner": "dt_threshold_walk", "ledger": b.ledger[-6:], "plan": plan.to_dict(), "talk": gen.talk,
                "generator": gen.source, "generator_problems": gen.problems}
