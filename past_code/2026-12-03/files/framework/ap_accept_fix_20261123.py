"""Accept-rule fix for the bounded BPG on AgenticPay (2026-11-23).

Finding (runs/ap_decomposition_20261123/r1): every below-minimum deal of every BPG arm,
including the arm told the TRUE minimum, came from a model decision in which the bank's
early cap had removed all protected candidates. `candidate_rows` drops a candidate whose
floor is above the round's cap (budget*(0.5+0.5*progress) + 5% of budget), so what is
left has floor 0 and accepts any ask at or below its planned offer, whatever the belief.

Fix (``keep_floors``): the cap still limits what a candidate OFFERS, but no candidate is
dropped, so the protected candidates keep their floor and never accept an ask below it.
Which candidate is played is still decided by the arm's own expected-value evaluation.
Protected floors come from the arm's own belief (``bank: native``). Everything else is
framework/ap_decomposition_20261123.py (gate, prior incl. exact true minimum, margin,
narrator). Old modules are not edited.
"""
import json
import os
from pathlib import Path

import numpy as np

from framework import ap_decomposition_20261123 as dm
from framework import ap_oracle_rollout_20261123 as oracle

p = dm.p


def candidate_rows(history, budget, t, horizon, scale, info, keep_floors):
    """info_mod.candidate_rows (native bank) with the floor filter optional."""
    times = np.clip(np.arange(t, max(t+1, horizon))/max(1, horizon-1), 0, 1)
    cap = np.minimum(budget, budget*(.5+.5*times)+.05*budget)
    rows = [(name, np.minimum(path, cap), floor) for name, path, floor in p.policies(history, budget, t, horizon, info)]
    return rows if keep_floors else [r for r in rows if r[2] <= cap[0]+.001]


def choose(config, history, budget, t, horizon=20, scale=None, prior=None, truth=None):
    asks = [p.base.price(h.get('content')) for h in history if h.get('role') == 'seller']
    asks = [x for x in asks if x is not None]
    ask = asks[-1] if asks else None
    default = dict(**p.action(p.og_offer(budget, t, horizon), budget, ask), policy='og', deviated=False)
    min_obs = int(config.get('min_obs', 2))
    keep = bool(config.get('keep_floors', False))
    provenance = dict(cost_prior=config.get('prior', 'uniform'), candidate_bank='native', keep_floors=keep, min_obs=min_obs,
                      public_observations=dm.info_mod.observations(history))
    if ask is None or provenance['public_observations'] < min_obs:
        return dict(**default, **provenance, reason='og_or_observation_gate')
    scale = scale or budget/.8
    m, rate, soft, w, agree, info = p.belief(history, budget, scale, prior, True)
    if truth is not None:
        grid_value = float(m[int(np.argmax(w))])
        m = np.where(np.isclose(m, grid_value), float(truth), m)
        info = dict(info, cost_q25_q50_q75=[float(truth)]*3, cost_mean=float(truth))
    rows = candidate_rows(history, budget, t, horizon, scale, info, keep)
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
                candidates=[dict(policy=r[0], first_offer=float(r[1][0]), floor=float(r[2]), value=float(v)) for r, v in zip(rows, values)])


def install(config):
    if config.get('prior', 'uniform') not in ('uniform', 'true_minimum'):
        raise ValueError(config.get('prior'))

    def factory(endpoint, served_model, repo_root, task, family):
        dest = Path(os.environ['BPG_AP_DECISIONS'])

        def respond(agent, history, state):
            proxy, h, sid = p.public_adapter(agent, history, state)
            public = p.base.view(proxy, h, state)
            scale = p.core.list_price(public['product']) or public['buyer_budget']/.8
            prior, truth = None, None
            if config.get('prior') == 'true_minimum':
                truth = oracle.seller_minimum(oracle.SIM['seller'])     # diagnostic: hidden information
                prior, _ = dm.point_prior(truth, scale)
            d = choose(config, public['current_dialogue'], public['buyer_budget'], public['round'], public['max_rounds'],
                       scale, prior, truth)
            d['true_minimum'] = truth
            text = p.narrate(proxy.model, public, h, d, sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task, family=family, version=config['id'], round=public['round'],
                                        pmax=public['buyer_budget'], scale=scale, horizon=public['max_rounds'], decision=d,
                                        oracle_used=truth is not None, public_history=public['current_dialogue'], output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond = factory
