"""A second hidden variable for the belief: how tough the seller is.

The seller-response model predicts P(action | offer, round, ..., r).  Two sellers with the same
reservation r can still behave very differently -- a "begging" seller accepts early, an
"unyielding" one walks away and counters high, and a seller that remembers earlier games gets
tougher over time.  With r as the only hidden variable, such behaviour can only be explained by
moving r, so a tough seller is misread as an expensive one.

Toughness tau is a per-seller latent (prior N(0, 1) on a grid).  It tilts the base model:

    P(a | ctx, r, tau)      ∝ P_base(a | ctx, r) * exp(tau * delta_a)          (delta per action, above / below r)
    p(counter c | r, tau)   ∝ p_base(c | r)      * exp(tau * kappa * min(c, 2))   (c in units of the budget)

The six tilt parameters are fitted by maximising the marginal likelihood (tau integrated out per
episode) on training-item episodes whose true r is known.  No seller-type labels are used.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .belief import BeliefBase, BeliefConfig
from .dialogue import Episode, SellerResponse
from .seller_model import ABOVE_CLASSES, GRID, TINY, TOL, Context, SellerResponseModel

TAU_GRID = np.linspace(-2.0, 2.0, 9)
_LOG_TAU_PRIOR = -0.5 * TAU_GRID ** 2
_LOG_TAU_PRIOR = _LOG_TAU_PRIOR - np.log(np.exp(_LOG_TAU_PRIOR).sum())
A_INDEX = {a: i for i, a in enumerate(ABOVE_CLASSES)}       # accept, counter, reject, walk
C_CAP = 2.0


class ToughnessModel:
    """Base response model + toughness tilt.  params = [acc+, rej+, walk+, rej-, walk-, kappa]."""

    def __init__(self, base: SellerResponseModel, params: Optional[Sequence[float]] = None,
                 tau_grid: np.ndarray = TAU_GRID):
        self.base = base
        self.params = np.zeros(6) if params is None else np.asarray(params, dtype=float)
        self.tau = np.asarray(tau_grid, dtype=float)
        if len(self.tau) == 1:
            self.log_tau_prior = np.zeros(1)
        else:
            lp = -0.5 * self.tau ** 2
            self.log_tau_prior = lp - np.log(np.exp(lp).sum())

    # -- tilt vectors over (accept, counter, reject, walk)
    def deltas(self) -> Tuple[np.ndarray, np.ndarray]:
        p = self.params
        return np.array([p[0], 0.0, p[1], p[2]]), np.array([0.0, 0.0, p[3], p[4]])

    def action_probs(self, ctx: Context, r: np.ndarray = GRID) -> np.ndarray:
        """[tau, r, action] probabilities."""
        base = self.base.action_probs(ctx, r)
        P = np.stack([base[a] for a in ABOVE_CLASSES], axis=-1)              # [r, 4]
        above = (ctx.x is not None) & (np.asarray(ctx.x if ctx.x is not None else -1.0) > r)
        d_up, d_dn = self.deltas()
        D = np.where(above[:, None], d_up[None, :], d_dn[None, :])            # [r, 4]
        W = P[None] * np.exp(self.tau[:, None, None] * D[None])               # [tau, r, 4]
        return W / np.maximum(W.sum(-1, keepdims=True), TINY)

    def action_loglik(self, resp: SellerResponse, ep: Episode, r: np.ndarray = GRID) -> np.ndarray:
        ctx = Context.from_response(resp, ep)
        P = self.action_probs(ctx, r)[..., A_INDEX[resp.action]]
        ll = np.log(np.maximum(P, TINY))
        if resp.action == "accept" and ctx.x is not None:
            ll = np.where(ctx.x >= np.asarray(r) - TOL, ll, np.log(TINY))
        return ll                                                             # [tau, r]

    def counter_loglik(self, resp: SellerResponse, ep: Episode, r: np.ndarray = GRID) -> Optional[np.ndarray]:
        if resp.action != "counter" or resp.price is None:
            return None
        c = resp.price / ep.budget
        base_ll = np.log(self.base.counter_density(resp, c, r))              # [r]
        table = self.base.counter_tables[min(resp.n_prev_counters, self.base.N_ORDINALS - 1)]
        edges = table.EDGES
        idx = np.clip(np.round((np.asarray(r) - GRID[0]) / (GRID[1] - GRID[0])).astype(int), 0, len(GRID) - 1)
        q = table.table[idx] * np.diff(edges)[None, :]                        # [r, bins]
        centers = np.minimum(0.5 * (edges[:-1] + edges[1:]), C_CAP)
        kappa = self.params[5]
        logZ = np.log(np.maximum(np.einsum("rb,tb->tr", q, np.exp(self.tau[:, None] * kappa * centers[None, :])), TINY))
        return base_ll[None, :] + self.tau[:, None] * kappa * min(c, C_CAP) - logZ   # [tau, r]

    # -- fitting
    def fit(self, episodes: Iterable[Episode], x0: Optional[Sequence[float]] = None) -> Dict:
        from scipy.optimize import minimize
        rows = []                       # per response: (episode id, P[4], above, action idx, counter info)
        for k, ep in enumerate(episodes):
            if ep.seller_reservation is None:
                continue
            r = np.array([ep.seller_reservation / ep.budget])
            for resp in ep.responses:
                ctx = Context.from_response(resp, ep)
                base = self.base.action_probs(ctx, r)
                P = np.array([base[a][0] for a in ABOVE_CLASSES])
                above = ctx.x is not None and ctx.x > r[0]
                cinfo = None
                if resp.action == "counter" and resp.price is not None:
                    c = resp.price / ep.budget
                    table = self.base.counter_tables[min(resp.n_prev_counters, self.base.N_ORDINALS - 1)]
                    i = int(np.clip(np.round((r[0] - GRID[0]) / (GRID[1] - GRID[0])), 0, len(GRID) - 1))
                    q = table.table[i] * np.diff(table.EDGES)
                    centers = np.minimum(0.5 * (table.EDGES[:-1] + table.EDGES[1:]), C_CAP)
                    cinfo = (min(c, C_CAP), q, centers)
                rows.append((k, P, above, A_INDEX[resp.action], cinfo))
        eid = np.array([r[0] for r in rows])
        P = np.stack([r[1] for r in rows])
        above = np.array([r[2] for r in rows])
        aidx = np.array([r[3] for r in rows])
        cmask = np.array([r[4] is not None for r in rows])
        cobs = np.array([r[4][0] if r[4] is not None else 0.0 for r in rows])
        Q, cen = None, None
        if cmask.any():
            first = next(r[4] for r in rows if r[4] is not None)
            Q = np.zeros((len(rows), len(first[1])))
            for i, r in enumerate(rows):
                if r[4] is not None:
                    Q[i] = r[4][1]
            cen = first[2]
        uniq, inv = np.unique(eid, return_inverse=True)
        tau = TAU_GRID

        def negll(theta):
            self.params = np.asarray(theta)
            d_up, d_dn = self.deltas()
            D = np.where(above[:, None], d_up[None, :], d_dn[None, :])        # [n, 4]
            W = P[None] * np.exp(tau[:, None, None] * D[None])                 # [tau, n, 4]
            lp = np.log(np.maximum(W[:, np.arange(len(aidx)), aidx], TINY)) - np.log(np.maximum(W.sum(-1), TINY))
            if Q is not None:
                kap = theta[5]
                logZ = np.log(np.maximum(Q @ np.exp(np.outer(cen, tau) * kap), TINY)).T   # [tau, n]
                lp = lp + np.where(cmask[None, :], tau[:, None] * kap * cobs[None, :] - logZ, 0.0)
            per_ep = np.zeros((len(tau), len(uniq)))
            np.add.at(per_ep.T, inv, lp.T)
            tot = per_ep + _LOG_TAU_PRIOR[:, None]
            m = tot.max(0)
            return -float((m + np.log(np.exp(tot - m).sum(0))).sum())

        base_nll = negll(np.zeros(6))
        res = minimize(negll, np.zeros(6) if x0 is None else np.asarray(x0), method="L-BFGS-B",
                       bounds=[(-3, 3)] * 5 + [(-5, 5)])
        self.params = res.x
        return {"params": res.x.round(4).tolist(), "nll_tau0": round(base_nll, 2), "nll_fit": round(float(res.fun), 2),
                "responses": int(len(rows)), "episodes": int(len(uniq)), "converged": bool(res.success)}


class ToughBelief(BeliefBase):
    """Joint grid posterior over (tau, r); the r-marginal is what the planner and the scores read."""

    def __init__(self, prior_r: np.ndarray, model: ToughnessModel, language_model=None,
                 config: Optional[BeliefConfig] = None):
        self.m = model
        self.lm = language_model
        self.config = config or BeliefConfig()
        assert self.config.counter_policy == "all", "only the additive counter policy is implemented"
        self.logp = model.log_tau_prior[:, None] + np.log(np.maximum(np.asarray(prior_r, float), 1e-300))[None, :]

    @property
    def joint(self) -> np.ndarray:
        p = np.exp(self.logp - self.logp.max())
        return p / p.sum()

    @property
    def posterior(self) -> np.ndarray:
        return self.joint.sum(0)

    @property
    def tau_posterior(self) -> np.ndarray:
        return self.joint.sum(1)

    def observe(self, resp: SellerResponse, ep: Episode, evidence=None) -> None:
        cfg = self.config
        f = cfg.action_temperature * self.m.action_loglik(resp, ep, self.grid)
        c = self.m.counter_loglik(resp, ep, self.grid)
        if c is not None:
            f = f + cfg.counter_temperature * c
        if self.lm is not None and evidence is not None:
            f = f + cfg.language_temperature * self.lm.log_likelihood(resp, ep, evidence, self.grid, cfg.language_fields)[None, :]
        new = self.logp + f
        if np.isfinite(new.max()) and new.max() > -600:
            self.logp = new

    def predict_next(self, ctx: Context) -> np.ndarray:
        """Predictive P(next seller action) over (accept, counter, reject, walk)."""
        P = self.m.action_probs(ctx, self.grid)                               # [tau, r, 4]
        return np.einsum("tr,tra->a", self.joint, P)


# ---------------------------------------------------------------------------
# Planner on the joint (tau, r) belief
# ---------------------------------------------------------------------------

from .planner import DecisionPlanner, NegotiationState, Plan  # noqa: E402


class ToughPlanner(DecisionPlanner):
    """DT planner whose forward model is tilted by toughness and averaged over the joint posterior.

    For every tau with posterior mass, the seller's accept / counter / reject / walk probabilities along each
    offer schedule are tilted as in ToughnessModel, the schedule's value is computed per r, and the values are
    combined with the joint posterior p(tau, r).  The counter-option term keeps the base counter table
    (approximation: the counter tilt kappa is not applied to the option value).
    """

    def __init__(self, seller_model: SellerResponseModel, tm: ToughnessModel, **kw):
        super().__init__(seller_model, **kw)
        self.tm = tm

    def _value_matrix(self, acc, walk, cnt, paths, state):
        S, K = paths.shape
        util = self.utility(paths[..., None], GRID[None, None, :])
        survive = np.ones((S, len(GRID)))
        value = np.zeros((S, len(GRID)))
        denom = np.maximum(np.abs(1.0 - GRID), 1e-3)[None, :]
        if self.counter_option:
            edges, cp, cu = self._counter_cum[min(len(state.seller_counters), len(self._counter_cum) - 1)]
        for k in range(K):
            value += survive * acc[:, k] * util[:, k]
            leave = acc[:, k] + walk[:, k]
            if self.counter_option and k < K - 1:
                idx = np.clip(np.searchsorted(edges, paths[:, k + 1], side="right") - 1, 0, cp.shape[1] - 1)
                value += survive * cnt[:, k] * np.clip(cu[:, idx].T / denom, -1.0, 1.0)
                leave = leave + cnt[:, k] * cp[:, idx].T
            survive = survive * np.clip(1.0 - leave, 0.0, 1.0)
        return value + survive * self.outside

    def value_of_schedules_joint(self, paths, joint, state):
        b = state.budget
        S, K = paths.shape
        prev = np.concatenate([np.full((S, 1), state.last_offer / b if state.last_offer else np.nan), paths[:, :-1]], axis=1)
        step = np.where(np.isnan(prev), 0.0, paths - prev)
        counter = state.seller_counter / b if state.seller_counter is not None else None
        has_c = 1.0 if counter is not None else 0.0
        gap = np.clip(counter - paths, -0.5, 1.5) if counter is not None else np.zeros_like(paths)
        rounds = state.round_id + np.arange(K)
        t_frac = (rounds / state.max_turns)[None, :]
        is_last = (rounds >= state.max_turns).astype(float)[None, :]
        if self.sm.uses_interactions:
            acc, walk, cnt = self._probs_by_column(paths, t_frac[0], is_last[0], step, has_c, gap)
        else:
            acc, walk, cnt = self._probs(paths[..., None], GRID[None, None, :], t_frac[..., None],
                                         is_last[..., None], step[..., None], has_c, gap[..., None])
        above = (paths[..., None] - GRID[None, None, :]) > 0
        rej = np.clip(1.0 - acc - walk - cnt, 0.0, 1.0)
        d_up, d_dn = self.tm.deltas()
        total = np.zeros(S)
        for ti, tau in enumerate(self.tm.tau):
            w_tau = joint[ti]
            if w_tau.sum() < 1e-4:
                continue
            ea = np.where(above, np.exp(tau * d_up[0]), 0.0)
            er = np.where(above, np.exp(tau * d_up[2]), np.exp(tau * d_dn[2]))
            ew = np.where(above, np.exp(tau * d_up[3]), np.exp(tau * d_dn[3]))
            wa, wc, wr, ww = acc * ea, cnt, rej * er, walk * ew
            z = np.maximum(wa + wc + wr + ww, 1e-12)
            V = self._value_matrix(wa / z, ww / z, wc / z, paths, state)
            total += V @ w_tau
        return total

    def plan(self, belief, state: NegotiationState) -> Plan:
        if not hasattr(belief, "joint"):
            return super().plan(belief, state)
        joint = belief.joint
        post = joint.sum(0)
        paths = self.schedules(state)
        values = self.value_of_schedules_joint(paths, joint, state)
        best = int(np.argmax(values))
        v_offer = float(values[best])
        x = float(paths[best, 0]) * state.budget
        diag = {"v_offer": round(v_offer, 4), "n_schedules": int(len(paths)),
                "schedule": [round(float(v), 4) for v in paths[best]],
                "tau_mean": round(float(belief.tau_posterior @ self.tm.tau), 3)}
        c = state.seller_counter
        if c is not None and c <= state.budget + 1e-9:
            v_acc = float(self.utility(np.array([c / state.budget]), GRID) @ post)
            diag["v_accept"] = round(v_acc, 4)
            if v_acc >= v_offer:
                return Plan("ACCEPT", c, rationale=f"accepting ${c:.2f}: E[u]={v_acc:.3f} >= best offer plan {v_offer:.3f}",
                            diagnostics=diag)
        if v_offer < self.outside:
            return Plan("WALK", None, rationale="outside option beats every offer plan", diagnostics=diag)
        return Plan("OFFER", x, rationale=f"best of {len(paths)} schedules, E[u]={v_offer:.3f}", diagnostics=diag)
