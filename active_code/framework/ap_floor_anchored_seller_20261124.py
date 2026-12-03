"""Floor-anchored seller response model and belief for the bounded BPG on AgenticPay (2026-11-24).

FITTING LEVEL L1 (approved 2026-11-24). The response model below has a small number of
floor-relative parameters fitted OFFLINE, with the sellers' hidden minimums as labels,
on logged official Qwen3-14B seller replies of the 28 single-buyer multi-seller tasks
(only_multi_seller + multi_products_multi_seller, runs of 2026-11-19..22), by
tools/fit_floor_anchored_seller_20261124.py. It is evaluated on the 27 OTHER tasks
(single_buyer_product_seller + only_multi_products). The prior over the current seller's
minimum stays UNIFORM; no task name, task file or minimum of an evaluation task is read.

WHAT THE LOGS SHOW (training split): the seller almost never takes a buyer's offer below
its ask (0.4%); deals come from the buyer meeting the ask. Asks fall toward the minimum
by a fraction of the remaining gap, then hold there; some asks drop BELOW the minimum
("dip"), and a dipped seller mostly stays below. So the buyer's problem is when to accept
an ask, and the danger is accepting a dip.

MODEL, in u = ask/m - 1 (m = the seller's minimum), tau = TAU:
  state of the previous ask a0:  above (u0 >= tau), floor (0 <= u0 < tau), below (u0 < 0)
  first reply (no a0):  dip0 (u1 < 0), to_m (0 <= u1 < tau), open (u1 >= tau)
  later replies, categories by state (probabilities by reply bucket for 'above'):
    hold        a1 == a0 (point mass)
    to_m        0 <= u1 < tau, uniform              ("asks its minimum")
    concede     above only: r = (u1-tau)/(u0-tau) in (0,1) ~ Beta
    up          u1 > u0 (above/floor) or u1 >= tau (below): increment ~ LogNormal
    dip         above/floor: D = -u1 > 0 ~ LogNormal
    below_move  below only: log(D1/D0) ~ Normal
  the buyer meets the ask: the seller confirms with probability `confirm`
  the buyer offers x < ask: the seller takes it with probability `take_valid` if x >= m, 0 otherwise
Every density is taken in price units (Jacobian 1/m), so hypotheses with different m are comparable.

The one-sided to_m kernel is deliberate: "the seller asks its minimum" puts the minimum
at or just BELOW the ask, so accepting that ask stays valid under the belief.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from framework import ap_decomposition_20261123 as dm
from framework import ap_oracle_rollout_20261123 as oracle

p = dm.p                      # framework.ap_belief_adaptive_20261111 (policies, narrator, adapters)
core = p.core
TOL = .011                    # equal prices (cents)
TAU = .004                    # width of "at the minimum", relative to m
GRID_STEP = .002              # floor hypotheses: 0.15 .. 1.40 x scale in steps of GRID_STEP x scale
GRID = np.arange(.15, 1.40+1e-9, GRID_STEP)
ABOVE = ('hold', 'to_m', 'concede', 'up', 'dip')
FLOOR = ('hold', 'to_m', 'up', 'dip')
BELOW = ('hold', 'to_m', 'up', 'below_move')
FIRST = ('dip', 'to_m', 'open')
N_BUCKETS = 4                 # reply index 1, 2, 3, 4+
FIT_DIR = Path(__file__).resolve().parents[1]/'runs/ap_floor_anchored_seller_20261124/fit_r0'
PARAMS_PATH = FIT_DIR/'params_official14b.json'


def bucket(j):
    return min(max(int(j), 1), N_BUCKETS)-1


def state_of(a0, m):
    """0 above, 1 floor, 2 below (arrays broadcast)."""
    u0 = np.asarray(a0, float)/np.asarray(m, float)-1
    return np.where(u0 >= TAU, 0, np.where(u0 >= 0, 1, 2))


def category(j, a0, a1, m):
    """Category of one observed reply under minimum m (scalar; used by the fit and the tests)."""
    u1 = a1/m-1
    if j == 0 or a0 is None:
        return 'dip' if u1 < 0 else 'to_m' if u1 < TAU else 'open'
    if abs(a1-a0) < TOL:
        return 'hold'
    s = int(state_of(a0, m))
    u0 = a0/m-1
    if s == 2:
        return 'below_move' if u1 < 0 else 'to_m' if u1 < TAU else 'up'
    if u1 < 0:
        return 'dip'
    if s == 0 and u1 < u0:
        return 'to_m' if u1 < TAU else 'concede'
    if s == 1 and u1 < TAU:
        return 'to_m'
    return 'up'


def _lognorm_logpdf(x, mu, s):
    x = np.maximum(x, 1e-12)
    return -np.log(x*s*math.sqrt(2*math.pi))-(np.log(x)-mu)**2/(2*s*s)


def _beta_logpdf(r, a, b):
    r = np.clip(r, 1e-6, 1-1e-6)
    return (a-1)*np.log(r)+(b-1)*np.log1p(-r)-(math.lgamma(a)+math.lgamma(b)-math.lgamma(a+b))


class SellerModel:
    def __init__(self, params):
        self.P = params
        self.above = np.asarray(params['p_above'], float)            # [bucket, ABOVE]
        self.floor = np.asarray(params['p_floor'], float)            # [FLOOR]
        self.below = np.asarray(params['p_below'], float)            # [BELOW]
        self.first = np.asarray(params['p_first'], float)            # [FIRST]

    @classmethod
    def load(cls, path=PARAMS_PATH):
        return cls(json.loads(Path(path).read_text())['params'])

    # ----- likelihood -------------------------------------------------------------------------
    def loglik(self, j, a0, a1, m):
        """log p(a1 | a0, j, m) in price units, vectorised over the hypotheses m."""
        P, m = self.P, np.asarray(m, float)
        u1 = a1/m-1
        if j == 0 or a0 is None:
            out = np.where(u1 < 0, math.log(self.first[0])+_lognorm_logpdf(-u1, *P['dip0']),
                           np.where(u1 < TAU, math.log(self.first[1])-np.log(TAU),
                                    math.log(self.first[2])+_lognorm_logpdf(u1, *P['open'])))
            return out-np.log(m)
        s = state_of(a0, m)
        u0 = a0/m-1
        b = bucket(j)
        pa, pf, pb = self.above[b], self.floor, self.below
        if abs(a1-a0) < TOL:                                           # hold: a point mass, no Jacobian
            return np.log(np.choose(s, [np.full_like(m, pa[0]), np.full_like(m, pf[0]), np.full_like(m, pb[0])]))
        to_m = (u1 >= 0) & (u1 < TAU)
        lp_to_m = -np.log(TAU)
        span = np.maximum(u0-TAU, 1e-9)
        lp_concede = _beta_logpdf((u1-TAU)/span, *P['concede'])-np.log(span)
        lp_up_from = _lognorm_logpdf(np.maximum(u1-np.maximum(u0, 0), 1e-12), *P['up'])
        lp_dip = _lognorm_logpdf(np.maximum(-u1, 1e-12), *P['dip'])
        d0, d1 = np.maximum(-u0, 1e-9), np.maximum(-u1, 1e-12)
        lp_bmove = -0.5*((np.log(d1/d0)-P['below_move'][0])/P['below_move'][1])**2-np.log(P['below_move'][1]*math.sqrt(2*math.pi))-np.log(d1)
        lp_up_above = _lognorm_logpdf(np.maximum(u1, 1e-12), *P['up_from_below'])
        L = np.log
        above = np.where(u1 < 0, L(pa[4])+lp_dip, np.where(u1 < u0, np.where(to_m, L(pa[1])+lp_to_m, L(pa[2])+lp_concede),
                                                           L(pa[3])+lp_up_from))
        floor = np.where(u1 < 0, L(pf[3])+lp_dip, np.where(u1 < TAU, L(pf[1])+lp_to_m, L(pf[2])+lp_up_from))
        below = np.where(u1 < 0, L(pb[3])+lp_bmove, np.where(u1 < TAU, L(pb[1])+lp_to_m, L(pb[2])+lp_up_above))
        return np.choose(s, [above, floor, below])-np.log(m)

    # ----- forward simulation ---------------------------------------------------------------
    def step(self, rng, j, a, m):
        """Sample the next ask for every (hypothesis, sample) given the current ask a (same shape)."""
        P = self.P
        u0 = a/m-1
        s = state_of(a, m)
        b = bucket(j)
        r = rng.random(a.shape)
        cum = [np.cumsum(self.above[b]), np.cumsum(self.floor), np.cumsum(self.below)]
        cat_above = np.searchsorted(cum[0], r*cum[0][-1])          # index in ABOVE
        cat_floor = np.searchsorted(cum[1], r*cum[1][-1])          # index in FLOOR
        cat_below = np.searchsorted(cum[2], r*cum[2][-1])          # index in BELOW
        z = rng.standard_normal(a.shape)
        v = rng.random(a.shape)
        to_m = TAU*v
        conc = TAU+(np.maximum(u0, TAU)-TAU)*rng.beta(*P['concede'], size=a.shape)
        up = np.maximum(u0, 0)+np.exp(P['up'][0]+P['up'][1]*z)
        dip = -np.exp(P['dip'][0]+P['dip'][1]*z)
        bmove = u0*np.exp(P['below_move'][0]+P['below_move'][1]*z)
        upb = np.maximum(TAU, np.exp(P['up_from_below'][0]+P['up_from_below'][1]*z))
        hold = u0
        u_above = np.choose(np.minimum(cat_above, 4), [hold, to_m, conc, up, dip])
        u_floor = np.choose(np.minimum(cat_floor, 3), [hold, to_m, up, dip])
        u_below = np.choose(np.minimum(cat_below, 3), [hold, to_m, upb, bmove])
        u1 = np.choose(s, [u_above, u_floor, u_below])
        return np.round(m*(1+u1), 2)


class Mixture:
    """Seller TYPES, each a SellerModel fitted on one seller condition of the training tasks, with a type prior.
    The buyer never learns which seller it faces; the type posterior comes from the public asks only."""

    def __init__(self, models, prior=None, names=None):
        self.models = list(models)
        self.prior = np.full(len(self.models), 1/len(self.models)) if prior is None else np.asarray(prior, float)/np.sum(prior)
        self.names = names or [f'type{i}' for i in range(len(self.models))]

    @classmethod
    def load(cls, paths, prior=None):
        blobs = [json.loads(Path(x).read_text()) for x in paths]
        return cls([SellerModel(b['params']) for b in blobs], prior, [b.get('seller_type', Path(x).stem) for b, x in zip(blobs, paths)])


def as_mixture(model):
    return model if isinstance(model, Mixture) else Mixture([model])


def hypotheses(scale):
    return GRID*scale


def _loglik_history(model, history, m):
    logw = np.zeros(len(m))
    pairs = core.thread_pairs(history)
    for j, (_, x, s, prev) in enumerate(pairs):
        if s is None:
            continue
        if x is not None and prev is not None and abs(s-x) < TOL and x < prev-TOL:
            continue                                                  # the seller took the buyer's offer: a deal, not an ask
        logw += model.loglik(j, prev if j else None, s, m)
    return logw, len(pairs)


def posterior_joint(model, history, scale):
    """Joint weights over (seller type, floor) from the public history; uniform floor prior."""
    mix = as_mixture(model)
    m = hypotheses(scale)
    logs = []
    n = 0
    for mod, pt in zip(mix.models, mix.prior):
        lw, n = _loglik_history(mod, history, m)
        logs.append(lw+math.log(max(pt, 1e-300)))
    logs = np.array(logs)
    w = np.exp(logs-logs.max())
    w /= w.sum()
    return m, w, n                                                    # w: [type, floor]


def posterior(model, history, scale, prior=None):
    """Marginal weights over the floor grid (types summed out)."""
    m, w, n = posterior_joint(model, history, scale)
    if prior is not None:
        w = w*np.asarray(prior, float)[None, :]
        w /= w.sum()
    return m, w.sum(axis=0), n


def summary(m, w):
    c = np.cumsum(w)
    q = lambda x: float(m[min(len(m)-1, int(np.searchsorted(c, x)))])
    return dict(cost_mean=float(m@w), cost_q25_q50_q75=[q(.25), q(.5), q(.75)], cost_q90=q(.9), cost_q975=q(.975))


def p_valid(m, w, ask):
    """Posterior probability that an ask is at or above the seller's minimum."""
    return float(w[m <= ask+1e-9].sum())


QUANTILES = ('q50', 'q75', 'q90', 'q975')
NEAR = (0., .03, .08, .15)


def candidate_rows(budget, t, horizon, info):
    """Accept rules on top of OG offers: (name, offer path, accept-up-to path, floor).

    Offers are always OG's, so the seller sees the same kind of buyer it was fitted on; a
    rule only decides WHEN to take the seller's ask:
      og                      ask <= OG offer (OG itself)
      og_floor_<q>            ask <= OG offer and ask >= the belief's q-quantile of the minimum
      near_<q>_<d>            ask >= q-quantile and ask <= max(OG offer, median minimum x (1+d))
    """
    times = np.clip(np.arange(t, max(t+1, horizon))/max(1, horizon-1), 0, 1)
    og = budget*(.5+.5*times)
    med = float(info['cost_q25_q50_q75'][1])
    rows = [('og', og, og, 0.)]
    for q in QUANTILES:
        f = min(float(info['cost_'+q] if q in ('q90', 'q975') else info['cost_q25_q50_q75'][['q50', 'q75'].index(q)+1]), budget)
        rows.append(('og_floor_'+q, og, og, f))
        for d in NEAR:
            rows.append((f'near_{q}_{d:g}', og, np.maximum(og, min(budget, med*(1+d))), f))
    return rows


def official_score(price, m, budget, decision_round):
    """Official BuyerScore of a deal struck at buyer decision ``decision_round`` (0-based): discount gamma^(round+1)."""
    return core.official_buyer_score(price, m, budget, decision_round+2)


def evaluate(model, rows, ask, budget, t, horizon, j, m, w, samples=24, top=160, seed=0):
    """Expected official BuyerScore of each row by Monte Carlo under the fitted seller(s).

    ``model`` is a SellerModel (``w`` over floors) or a Mixture (``w`` joint [type, floor])."""
    if isinstance(model, Mixture):
        w = np.atleast_2d(w)
        total = np.zeros(len(rows))
        for mod, wt in zip(model.models, w):
            if wt.sum() > 1e-9:
                total += wt.sum()*evaluate(mod, rows, ask, budget, t, horizon, j, m, wt/wt.sum(), samples, top, seed)
        return total
    keep = np.argsort(w)[::-1][:top]
    keep = keep[w[keep] > 1e-6*w.max()]
    mh, wh = m[keep], w[keep]/w[keep].sum()
    cap = np.floor(budget*100)/100
    conf = model.P['confirm']
    values = []
    for name, offers, upto, floor in rows:
        rng = np.random.default_rng(seed)                               # common random numbers across rows
        a = np.full((len(mh), samples), float(ask))
        mm = np.broadcast_to(mh[:, None], a.shape)
        value = np.zeros(a.shape)
        alive = np.ones(a.shape)
        steps = max(1, min(len(offers), horizon+1-t))
        for k in range(steps):
            x = min(cap, round(float(offers[k]), 2))
            accept = (a <= min(cap, float(upto[k]))) & (a >= floor)
            value += alive*accept*conf*official_score(a, mm, budget, t+k)
            take = np.where(x >= mm, model.P['take_valid'], 0.)
            value += alive*(~accept)*take*official_score(np.full(a.shape, x), mm, budget, t+k)
            alive = alive*np.where(accept, 1-conf, 1-take)
            a = model.step(rng, j+k+1, a, mm)
        values.append(float(((value+alive*core.NO_DEAL).mean(axis=1))@wh))
    return np.array(values)


def load_model(config):
    """config['params']: one params.json (a single seller model) or a list of them (a Mixture of seller types)."""
    params = config.get('params', PARAMS_PATH)
    if isinstance(params, (list, tuple)):
        return Mixture.load(params, config.get('type_prior'))
    return SellerModel.load(params)


def choose(config, history, budget, t, horizon=20, scale=None, model=None, truth=None):
    """config: min_obs (default 0), min_gain (default .25), samples, prior ('uniform' | 'true_minimum')."""
    if not np.isfinite(budget) or budget <= 0 or t < 0 or horizon < 1:
        raise ValueError('Invalid public state')
    model = model or load_model(config)
    asks = [p.base.price(h.get('content')) for h in history if h.get('role') == 'seller']
    asks = [x for x in asks if x is not None]
    ask = asks[-1] if asks else None
    default = dict(**p.action(p.og_offer(budget, t, horizon), budget, ask), policy='og', deviated=False)
    min_obs = int(config.get('min_obs', 0))
    provenance = dict(response_model='floor_anchored_l1', cost_prior=config.get('prior', 'uniform'), min_obs=min_obs,
                      public_observations=dm.info_mod.observations(history))
    if ask is None or provenance['public_observations'] < min_obs:
        return dict(**default, **provenance, reason='og_or_observation_gate')
    scale = scale or budget/.8
    m, wj, n_asks = posterior_joint(model, history, scale)
    if truth is not None:                                              # diagnostic arm only: floor known, type still inferred
        types = wj.sum(axis=1)
        m, wj = np.array([float(truth)]), types[:, None]
    if not isinstance(model, Mixture):
        wj = wj[0]
    w = np.atleast_2d(wj).sum(axis=0)
    info = summary(m, w)
    info['p_ask_valid'] = p_valid(m, w, ask)
    if isinstance(model, Mixture):
        info['type_posterior'] = dict(zip(model.names, np.atleast_2d(wj).sum(axis=1).round(4).tolist()))
    rows = candidate_rows(budget, t, horizon, info)
    assert rows[0][0] == 'og'
    values = evaluate(model, rows, ask, budget, t, horizon, n_asks-1, m, wj, samples=int(config.get('samples', 24)))
    i = int(np.argmax(values))
    if values[i]-values[0] < float(config.get('min_gain', .25)):
        i = 0
    name, offers, upto, floor = rows[i]
    cap = np.floor(budget*100)/100
    accept = 0 <= ask <= min(cap, float(upto[0])) and ask >= floor
    d = dict(action='ACCEPT', price=float(ask)) if accept else dict(action='OFFER', price=default['price'] if default['action'] == 'OFFER'
                                                                     else min(cap, round(float(offers[0]), 2)))
    return dict(**d, **provenance, policy='fas_'+name, deviated=any(d[k] != default[k] for k in d),
                reason='bounded_policy_search', predicted_gain=float(values[i]-values[0]), belief=info,
                candidates=[dict(policy=r[0], accept_up_to=float(r[2][0]), floor=float(r[3]), value=float(v)) for r, v in zip(rows, values)])


def install(config):
    if config.get('prior', 'uniform') not in ('uniform', 'true_minimum'):
        raise ValueError(config.get('prior'))
    model = load_model(config)

    def factory(endpoint, served_model, repo_root, task, family):
        dest = Path(os.environ['BPG_AP_DECISIONS'])

        def respond(agent, history, state):
            proxy, h, sid = p.public_adapter(agent, history, state)
            public = p.base.view(proxy, h, state)
            scale = core.list_price(public['product']) or public['buyer_budget']/.8
            truth = oracle.seller_minimum(oracle.SIM['seller']) if config.get('prior') == 'true_minimum' else None
            d = choose(config, public['current_dialogue'], public['buyer_budget'], public['round'], public['max_rounds'],
                       scale, model, truth)
            d['true_minimum'] = truth
            text = p.narrate(proxy.model, public, h, d, sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task, family=family, version=config['id'], round=public['round'],
                                        pmax=public['buyer_budget'], scale=scale, horizon=public['max_rounds'], decision=d,
                                        oracle_used=truth is not None, public_history=public['current_dialogue'], output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond = factory
