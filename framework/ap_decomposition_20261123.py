"""Decomposition of the oracle gap on AgenticPay (2026-11-23). DIAGNOSTIC arms, not methods.

The oracle ceiling (framework/ap_oracle_rollout_20261123.py) beat the prior-free BPG by
about 20 points under the official seller, and in 23 of 26 tasks the two diverged in
rounds 1-2, where BPG is held to OG until it has seen two public exchanges. These arms
change ONE thing at a time in the prior-free BPG (framework/ap_information_ablation_20261119.py),
keeping its hand-written response model:

  min_obs        observations required before the bounded search may leave OG
                 (2 in the prior-free BPG; 0 here = no gate; a seller ask is still needed)
  prior          'uniform' (as the prior-free BPG) or 'true_minimum': the belief over the
                 seller minimum is a point mass at the TRUE minimum (read from the live
                 seller object; diagnostic only), on the nearest grid point
  bank           'shared' (as the prior-free BPG: candidates built from a uniform static
                 belief) or 'native' (candidates built from the arm's own belief, so the
                 protected paths sit at the true minimum when the prior is true_minimum)

Everything else is the prior-free BPG: the same belief update, candidate shapes,
evaluation, 0.25 margin and narrator. The old modules are not edited.
"""
import json
import os
from pathlib import Path

import numpy as np

from framework import ap_information_ablation_20261119 as info_mod
from framework import ap_oracle_rollout_20261123 as oracle

p = info_mod.p


def point_prior(minimum, scale):
    """Point mass at the grid point nearest the true minimum; also returns that grid value."""
    grid = p.core.R_GRID*scale
    i = int(np.argmin(np.abs(grid-minimum)))
    prior = np.zeros(len(grid))
    prior[i] = 1.
    return prior, float(grid[i])


def choose(config, history, budget, t, horizon=20, scale=None, prior=None, truth=None):
    """info_mod.choose with a configurable observation gate and candidate bank.

    ``truth`` (true-minimum arms): the point-mass prior sits on the nearest GRID point, which
    can lie a little above the true minimum (r0: 6802 for 6800), so the protected floor
    refused the seller's valid ask at exactly the minimum and the arm timed out. With
    ``truth`` the hypothesis value and the belief quantiles are set to the exact minimum."""
    if not np.isfinite(budget) or budget <= 0 or t < 0 or horizon < 1:
        raise ValueError('Invalid public state')
    asks = [p.base.price(h.get('content')) for h in history if h.get('role') == 'seller']
    asks = [x for x in asks if x is not None]
    ask = asks[-1] if asks else None
    default = dict(**p.action(p.og_offer(budget, t, horizon), budget, ask), policy='og', deviated=False)
    min_obs = int(config.get('min_obs', 2))
    provenance = dict(cost_prior=config.get('prior', 'uniform'), online_update=bool(config.get('update', True)),
                      candidate_bank=config.get('bank', 'shared'), min_obs=min_obs,
                      public_observations=info_mod.observations(history))
    if ask is None or provenance['public_observations'] < min_obs:
        return dict(**default, **provenance, reason='og_or_observation_gate')
    scale = scale or budget/.8
    m, rate, soft, w, agree, info = p.belief(history, budget, scale, prior, provenance['online_update'])
    if truth is not None:
        grid_value = float(m[int(np.argmax(w))])
        m = np.where(np.isclose(m, grid_value), float(truth), m)
        info = dict(info, cost_q25_q50_q75=[float(truth)]*3, cost_mean=float(truth))
    rows = info_mod.candidate_rows(history, budget, t, horizon, scale, info, provenance['candidate_bank'])
    assert rows[0][0] == 'og'
    values = p.evaluate(rows, ask, budget, t, m, rate, soft, w, agree)
    i = int(np.argmax(values))
    if values[i]-values[0] < float(config.get('min_gain', .25)):
        i = 0
    name, path, floor = rows[i]
    planned = min(np.floor(budget*100)/100, round(float(path[0]), 2))
    accept = 0 <= ask <= min(budget, planned) and ask >= floor
    d = dict(action='ACCEPT' if accept else 'OFFER', price=float(ask if accept else planned))
    return dict(**d, **provenance, policy='bounded_'+name, deviated=any(d[k] != default[k] for k in d),
                reason='bounded_policy_search', predicted_gain=float(values[i]-values[0]), belief=info,
                candidates=[dict(policy=r[0], first_offer=float(r[1][0]), floor=r[2], value=float(v)) for r, v in zip(rows, values)])


def install(config):
    if config.get('prior', 'uniform') not in ('uniform', 'true_minimum'):
        raise ValueError(config.get('prior'))

    def factory(endpoint, served_model, repo_root, task, family):
        dest = Path(os.environ['BPG_AP_DECISIONS'])

        def respond(agent, history, state):
            proxy, h, sid = p.public_adapter(agent, history, state)
            public = p.base.view(proxy, h, state)
            scale = p.core.list_price(public['product']) or public['buyer_budget']/.8
            prior, used, truth = None, None, None
            if config.get('prior') == 'true_minimum':
                truth = oracle.seller_minimum(oracle.SIM['seller'])     # diagnostic: hidden information
                prior, used = point_prior(truth, scale)
            d = choose(config, public['current_dialogue'], public['buyer_budget'], public['round'], public['max_rounds'], scale, prior,
                       truth)
            d['true_minimum_used'] = used is not None
            d['true_minimum_grid'] = used
            d['true_minimum'] = truth
            text = p.narrate(proxy.model, public, h, d, sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task, family=family, version=config['id'], round=public['round'],
                                        pmax=public['buyer_budget'], scale=scale, horizon=public['max_rounds'], decision=d,
                                        oracle_used=used is not None, public_history=public['current_dialogue'], output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond = factory
