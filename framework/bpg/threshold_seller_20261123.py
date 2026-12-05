"""BPG with a belief over the seller's *expected price*, learned inside the dialogue (2026-11-23).

Motivation (user, 2026-11-23): when the seller refuses an offer we do not need to know whether the
offer was below cost or above cost but refused -- in both cases the offer was below the price the
seller currently expects.  So the hidden variable is not the cost but the seller's acceptance
threshold A_t ("expected price"), and how it moves over the rounds.  Everything about it is learned
from this dialogue's public turns; nothing is fitted offline and no cost label is used.

Latent  theta = (a1, aT, gamma, kappa), prices as fractions of the buyer budget B:

    A_t = aT + (a1 - aT) * (1 - u_t) ** gamma,     u_t = (t - 1) / (T - 1)

  a1     threshold in round 1         aT  threshold in the last round (aT <= a1)
  gamma  concession shape: < 1 holds then drops late, > 1 drops early
  kappa  how far above the threshold the seller's counter usually sits

Observation model for the seller's reply in round t to a standing buyer offer x:

    P(accept)  = (1 - eps_walk) * sigmoid((x - A_t) / s)
    P(walk)    = eps_walk
    P(counter) = (1 - eps_walk) * (1 - sigmoid(...)) * rho,  counter c: c - A_t ~ HalfNormal(kappa)
    P(reject)  = (1 - eps_walk) * (1 - sigmoid(...)) * (1 - rho)

A refusal says x < A_t, an acceptance says x >= A_t, a counter says A_t <= c (and roughly where).
eps_walk, rho and s are fixed by hand (``ThresholdParams``); they are not fitted to any data.
The prior over theta is flat, optionally multiplied by P(cost <= aT) under a per-item cost prior
(the seller never accepts below cost, so the last-round threshold sits above it).

The planner (``ThresholdPlanner``) keeps DecisionPlanner's schedule enumeration and offer floors and
replaces the forward model: a schedule's value is E_theta[ sum_k P(first accept at step k) * (1 - x_k) ],
plus the option of taking a later counter that falls below our next planned offer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse
from .planner import DecisionPlanner, NegotiationState, Plan
from .seller_model import GRID

ACTIONS = ("accept", "counter", "reject", "walk")


@dataclass
class ThresholdParams:
    s: float = 0.03            # softness of the accept decision around A_t (fraction of B)
    eps_walk: float = 0.04     # per-turn walk-away probability (carries no information about theta)
    rho: float = 0.75          # share of refusals that come with a counter price
    a1_grid: Tuple[float, float, float] = (0.40, 1.60, 0.02)
    aT_grid: Tuple[float, float, float] = (0.20, 1.40, 0.02)
    gammas: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
    kappas: Tuple[float, ...] = (0.03, 0.06, 0.12, 0.25)
    n_particles: int = 512     # planner integrates over this many draws from the posterior
    # Round-aware prior (user request 2026-11-23, "take the round into account"); None = flat.
    # Both settings are written down a priori from generic negotiation knowledge, not fitted:
    #  * a1_list_sd: the seller opens near the public list price -> a1 ~ N(list/B, a1_list_sd)
    #  * gamma_weights: prior weight of each concession shape in ``gammas``; more weight on
    #    gamma < 1 means "holds early, concedes toward the deadline" (time-dependent / Boulware
    #    tactics, Faratin et al. 1998).  Caveat: the designer had already seen that this seller
    #    rarely accepts early (offline diagnosis of the labelled model), so this is not blind.
    a1_list_sd: Optional[float] = None
    gamma_weights: Optional[Tuple[float, ...]] = None


#: The round-aware preset (arms T2 / T2_floor).  Chosen before any replay score was looked at.
ROUND_AWARE = ThresholdParams(a1_list_sd=0.20, gamma_weights=(0.4, 0.3, 0.2, 0.1))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _halfnormal_logpdf(d: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    out = np.log(np.sqrt(2.0 / np.pi) / kappa) - 0.5 * (d / kappa) ** 2
    return np.where(d >= -0.005, out, -30.0)          # a counter below the threshold is (almost) impossible


class ThetaGrid:
    """The (a1, aT, gamma, kappa) grid, flattened."""

    _cache: Dict[Tuple, "ThetaGrid"] = {}

    def __init__(self, p: ThresholdParams):
        a1 = np.arange(*p.a1_grid[:2], p.a1_grid[2]); a1 = a1[a1 <= p.a1_grid[1] + 1e-9]
        aT = np.arange(*p.aT_grid[:2], p.aT_grid[2]); aT = aT[aT <= p.aT_grid[1] + 1e-9]
        A1, AT, G, K = np.meshgrid(a1, aT, np.asarray(p.gammas), np.asarray(p.kappas), indexing="ij")
        keep = AT <= A1 + 1e-9
        self.a1, self.aT, self.gamma, self.kappa = A1[keep], AT[keep], G[keep], K[keep]
        self.n = int(keep.sum())

    @classmethod
    def get(cls, p: ThresholdParams) -> "ThetaGrid":
        key = (p.a1_grid, p.aT_grid, p.gammas, p.kappas)
        if key not in cls._cache:
            cls._cache[key] = ThetaGrid(p)
        return cls._cache[key]

    def threshold(self, t, T: int, idx: Optional[np.ndarray] = None) -> np.ndarray:
        """A_t for every theta (or the subset ``idx``); ``t`` may be an array of rounds -> [n, len(t)]."""
        a1, aT, g = (self.a1, self.aT, self.gamma) if idx is None else (self.a1[idx], self.aT[idx], self.gamma[idx])
        u = np.clip((np.asarray(t, dtype=float) - 1.0) / max(1, T - 1), 0.0, 1.0)
        if u.ndim == 0:
            return aT + (a1 - aT) * (1.0 - u) ** g
        return aT[:, None] + (a1 - aT)[:, None] * (1.0 - u[None, :]) ** g[:, None]


class ThresholdBelief:
    """Posterior over theta from the public dialogue only."""

    def __init__(self, params: Optional[ThresholdParams] = None, cost_pmf: Optional[np.ndarray] = None,
                 list_level: Optional[float] = None):
        self.p = params or ThresholdParams()
        self.g = ThetaGrid.get(self.p)
        self.log_post = np.zeros(self.g.n)
        if self.p.a1_list_sd is not None and list_level is not None:
            self.log_post += -0.5 * ((self.g.a1 - list_level) / self.p.a1_list_sd) ** 2
        if self.p.gamma_weights is not None:
            w = dict(zip(self.p.gammas, self.p.gamma_weights))
            self.log_post += np.log(np.array([w[g] for g in self.g.gamma]))
        if cost_pmf is not None:
            # P(cost <= aT): the seller never accepts below cost, so its final threshold is above it
            cdf = np.cumsum(np.asarray(cost_pmf, dtype=float) / np.sum(cost_pmf))
            self.log_post += np.log(np.maximum(np.interp(self.g.aT, GRID, cdf, left=0.0, right=1.0), 1e-6))
        self.ledger: List[Dict] = []

    # -- likelihood -------------------------------------------------------
    def action_probs(self, x: Optional[float], t: int, T: int, idx: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        n = self.g.n if idx is None else len(idx)
        if x is None:
            ones = np.ones(n)
            return {"accept": 0 * ones, "counter": self.p.rho * (1 - self.p.eps_walk) * ones,
                    "reject": (1 - self.p.rho) * (1 - self.p.eps_walk) * ones, "walk": self.p.eps_walk * ones}
        A = self.g.threshold(t, T, idx)
        acc = _sigmoid((x - A) / self.p.s)
        stay = 1.0 - self.p.eps_walk
        return {"accept": stay * acc, "counter": stay * (1 - acc) * self.p.rho,
                "reject": stay * (1 - acc) * (1 - self.p.rho), "walk": np.full(n, self.p.eps_walk)}

    def log_lik(self, action: str, x: Optional[float], t: int, T: int, counter: Optional[float] = None) -> np.ndarray:
        probs = self.action_probs(x, t, T)
        ll = np.log(np.maximum(probs[action], 1e-12))
        if action == "counter" and counter is not None:
            ll = ll + _halfnormal_logpdf(counter - self.g.threshold(t, T), self.g.kappa)
        return ll

    def observe(self, resp: SellerResponse, ep: Episode) -> None:
        x = resp.buyer_offer / ep.budget if resp.buyer_offer is not None else None
        c = resp.price / ep.budget if (resp.action == "counter" and resp.price is not None) else None
        before = self.summary_for(resp.round, ep.max_turns)
        self.log_post = self.log_post + self.log_lik(resp.action, x, resp.round, ep.max_turns, c)
        after = self.summary_for(resp.round, ep.max_turns)
        self.ledger.append({"turn": resp.round, "action": resp.action, "x": x, "counter": c,
                            "A_t_median_before": round(before["q50"], 4), "A_t_median_after": round(after["q50"], 4)})

    @classmethod
    def from_episode(cls, ep: Episode, params: Optional[ThresholdParams] = None,
                     cost_pmf: Optional[np.ndarray] = None, upto: Optional[int] = None) -> "ThresholdBelief":
        b = cls(params, cost_pmf, list_level=ep.list_price / ep.budget)
        for resp in ep.responses[: (len(ep.responses) if upto is None else upto)]:
            b.observe(resp, ep)
        return b

    # -- read-outs --------------------------------------------------------
    @property
    def posterior(self) -> np.ndarray:
        p = np.exp(self.log_post - self.log_post.max())
        return p / p.sum()

    def _wq(self, values: np.ndarray, q: float) -> float:
        order = np.argsort(values)
        cdf = np.cumsum(self.posterior[order])
        return float(values[order][min(np.searchsorted(cdf, q), len(cdf) - 1)])

    def summary_for(self, t: int, T: int) -> Dict[str, float]:
        A = self.g.threshold(t, T)
        p = self.posterior
        return {"round": t, "mean": float((A * p).sum()), "q10": self._wq(A, 0.1), "q50": self._wq(A, 0.5),
                "q90": self._wq(A, 0.9)}

    def summary(self, next_round: int = 1, T: int = 6) -> Dict[str, float]:
        s = self.summary_for(next_round, T)
        p = self.posterior
        s.update({"a1_mean": float((self.g.a1 * p).sum()), "aT_mean": float((self.g.aT * p).sum()),
                  "gamma_mean": float((self.g.gamma * p).sum()), "kappa_mean": float((self.g.kappa * p).sum()),
                  "latent": "seller expected price (acceptance threshold)"})
        return s

    def predict(self, x: Optional[float], t: int, T: int) -> Dict[str, float]:
        """Marginal P(seller action | public history, our offer x) -- usable without any label."""
        p = self.posterior
        return {a: float((v * p).sum()) for a, v in self.action_probs(x, t, T).items()}

    def predict_counter_logpdf(self, c: float, x: Optional[float], t: int, T: int) -> float:
        """log p(counter price = c | the seller counters), marginal over the posterior."""
        p = self.posterior
        refuse = 1.0 - (_sigmoid((x - self.g.threshold(t, T)) / self.p.s) if x is not None else 0.0)
        w = p * refuse
        dens = np.exp(_halfnormal_logpdf(c - self.g.threshold(t, T), self.g.kappa))
        return float(np.log(max((w * dens).sum() / max(w.sum(), 1e-300), 1e-12)))

    def particles(self, n: int, seed: int = 0) -> np.ndarray:
        """Systematic resample of theta indices from the posterior (deterministic for a given seed)."""
        p = self.posterior
        cdf = np.cumsum(p)
        u = (np.random.default_rng(seed).random() + np.arange(n)) / n
        return np.minimum(np.searchsorted(cdf, u), len(p) - 1)


class ThresholdPlanner(DecisionPlanner):
    """DecisionPlanner's schedules and offer floors, valued with the threshold belief."""

    name = "decision_theoretic_threshold"

    def __init__(self, support_floors=None, counter_option: bool = True, offer_step: float = 0.01,
                 end_step: float = 0.025, shapes=(0.5, 1.0, 2.0, 3.0), floor: float = 0.15):
        # deliberately not calling DecisionPlanner.__init__: there is no fitted seller model
        self.support_floors = tuple(support_floors) if support_floors else None
        self.counter_option = counter_option
        self.offer_step, self.end_step, self.shapes, self.floor = offer_step, end_step, tuple(shapes), floor
        self.outside = 0.0
        self.walk_outside = False

    def value_of_schedules_theta(self, paths: np.ndarray, belief: ThresholdBelief, state: NegotiationState,
                                 seed: int = 0) -> np.ndarray:
        p = belief.p
        idx = belief.particles(p.n_particles, seed)
        S, K = paths.shape
        rounds = state.round_id + np.arange(K)
        A = belief.g.threshold(rounds, state.max_turns, idx)             # [P, K]
        kap = belief.g.kappa[idx]                                         # [P]
        stay = 1.0 - p.eps_walk
        acc = stay * _sigmoid((paths[:, None, :] - A[None, :, :]) / p.s)  # [S, P, K]
        survive = np.ones((S, len(idx)))
        value = np.zeros((S, len(idx)))
        for k in range(K):
            value += survive * acc[:, :, k] * (1.0 - paths[:, k, None])
            leave = acc[:, :, k] + p.eps_walk
            if self.counter_option and k < K - 1:
                # the seller counters at c = A + d, d ~ HalfNormal(kappa); we take it if c <= our next offer
                refuse = stay - acc[:, :, k]
                d = np.maximum(paths[:, k + 1, None] - A[None, :, k], 0.0)   # [S, P]
                z = d / (kap[None, :] * math.sqrt(2.0))
                F = _erf(z)
                mean_d = kap[None, :] * math.sqrt(2.0 / math.pi) * (1.0 - np.exp(-z ** 2))
                p_take = refuse * p.rho * F
                value += survive * refuse * p.rho * ((1.0 - A[None, :, k]) * F - mean_d)
                leave = leave + p_take
            survive = survive * np.clip(1.0 - leave, 0.0, 1.0)
        return value.mean(axis=1)

    def plan(self, belief: ThresholdBelief, state: NegotiationState, seed: int = 0) -> Plan:  # type: ignore[override]
        paths = self.schedules(state)
        values = self.value_of_schedules_theta(paths, belief, state, seed)
        best = int(np.argmax(values))
        v_offer = float(values[best])
        x = float(paths[best, 0]) * state.budget
        diag = {"v_offer": round(v_offer, 4), "n_schedules": int(len(paths)),
                "schedule": [round(float(v), 4) for v in paths[best]]}
        c = state.seller_counter
        if c is not None and c <= state.budget + 1e-9:
            v_acc = 1.0 - c / state.budget
            diag["v_accept"] = round(v_acc, 4)
            if v_acc >= v_offer:
                return Plan("ACCEPT", c, rationale=f"accepting ${c:.2f}: u={v_acc:.3f} >= best offer plan {v_offer:.3f}",
                            diagnostics=diag)
        return Plan("OFFER", x, rationale=f"best of {len(paths)} schedules, E[u]={v_offer:.3f}", diagnostics=diag)


def _erf(z: np.ndarray) -> np.ndarray:
    """Vectorised erf (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7), z >= 0."""
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return y


class ThresholdAgent:
    """Belief over the seller's expected price -> ThresholdPlanner -> the usual generator."""

    def __init__(self, generator, support_floors=None, params: Optional[ThresholdParams] = None,
                 cost_prior: Optional[Callable[[Episode], np.ndarray]] = None, counter_option: bool = True):
        self.generator = generator
        self.params = params or ThresholdParams()
        self.cost_prior = cost_prior
        self.planner = ThresholdPlanner(support_floors=support_floors, counter_option=counter_option)

    def belief(self, ep: Episode) -> ThresholdBelief:
        pmf = self.cost_prior(ep) if self.cost_prior is not None else None
        return ThresholdBelief.from_episode(ep, self.params, pmf)

    def act(self, ep: Episode, state: NegotiationState, truth: Optional[float] = None, seed: int = 0) -> Dict:
        from .agent import BPGAgent
        from .planner import enforce

        b = self.belief(ep)
        plan = self.planner.plan(b, state, seed=seed)
        plan.talking_points = BPGAgent._talking_points(state, [])
        plan = enforce(plan, state)
        seller_prices = [r.price for r in ep.responses if r.price is not None]
        gen = self.generator.generate(plan, state, seller_prices, seed=seed)
        return {"belief": b.summary(state.round_id, state.max_turns), "belief_mode": "threshold",
                "planner": "dt_threshold", "ledger": b.ledger[-6:], "plan": plan.to_dict(), "talk": gen.talk,
                "generator": gen.source, "generator_problems": gen.problems}
