"""Separated reservation-price and behavioral hypotheses with useful policy choices.

Cost-prior fitting is optional and explicitly logged. Its historical training
scenario is held out; online updates use the current seller's public history.
Seller quotes may violate reservation prices. The optimizer values valid deals,
not cheap agreements alone. No claim of calibrated Bayes or guaranteed OG gain.
"""
import json
import os
from pathlib import Path

import numpy as np

from framework.bpg import agenticpay_baselines as base
from framework.bpg import agenticpay_paper as core
from framework.ap_research_20261103 import public_adapter
from framework.ap_og_residual_20261111_r1 import action, narrate, og_offer


def belief(history, budget, scale, prior=None, update=True):
    # Reservation price and response style are distinct latent variables.
    cost = core.R_GRID*scale
    rates = np.array([0., .15, .35, .6, 1.])
    m, rate, soft = np.meshgrid(cost, rates, [0., 1.], indexing='ij')
    m, rate, soft = m.ravel(), rate.ravel(), soft.ravel()
    p = np.full(len(cost), 1/len(cost)) if prior is None else np.asarray(prior, float)
    if p.shape != cost.shape or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
        raise ValueError('Invalid cost prior')
    p = p/p.sum()
    logw = np.log(np.repeat(p, len(rates)*2)+1e-300)
    # Equal-price confirmation, above-ask, below-ask agreement rates.
    counts = np.array([[1., 1.], [.5, 4.5], [.5, 9.5]])
    nobs = 0
    pairs = core.thread_pairs(history) if update else []
    for _, x, ask, prev in pairs[-8:]:
        # A quote constrains the compliant hypothesis, not the anchoring one.
        logw -= (1-soft)*.5*(np.maximum(m-ask, 0)/(.05*budget))**2
        if x is None or prev is None:
            continue
        rel = 0 if abs(x-prev)<.011 else 1 if x>prev else 2
        counts[rel, 0 if abs(x-ask)<.011 else 1] += 1
        target = np.where(soft > .5, x, np.maximum(x, m))
        prediction = prev+rate*(target-prev)
        residual = (ask-prediction)/(.05*budget)
        logw -= 1.5*np.log1p(residual**2/3.)
        nobs += 1
    w = np.exp(logw-logw.max()); w /= w.sum()
    marginal = w.reshape(len(cost), len(rates), 2).sum(axis=(1, 2))
    quantiles = [float(cost[min(len(cost)-1, np.searchsorted(np.cumsum(marginal), q))]) for q in [.25,.5,.75]]
    info = dict(cost_mean=float(m@w), cost_q25_q50_q75=quantiles,
                rate_mean=float(rate@w), anchoring_probability=float(soft@w),
                p_agree_equal_above_below=(counts[:,0]/counts.sum(axis=1)).tolist(),
                observations=nobs, cost_grid=cost.tolist(), cost_probabilities=marginal.tolist())
    return m, rate, soft, w, counts[:,0]/counts.sum(axis=1), info


def policies(history, budget, t, horizon, info):
    times = np.clip(np.arange(t, max(t+1, horizon))/max(1,horizon-1),0,1)
    offers = [base.price(h.get('content')) for h in history if h.get('role')=='buyer']
    offers = [x for x in offers if x is not None]
    last = offers[-1] if offers else .5*budget
    og = budget*(.5+.5*times)
    slow = np.maximum(last, budget*(.5+.5*times**2))
    fast = np.maximum(last, budget*(.5+.5*np.sqrt(times)))
    rows = [('og', og, 0.), ('slow_concession', slow, 0.),
            ('fast_concession', fast, 0.), ('meet_ask', np.full(len(times),budget), 0.)]
    repeats = 0
    for x in reversed(offers):
        if abs(x-last) > .011: break
        repeats += 1
    if repeats < 2:
        hold = og.copy(); hold[:min(2-repeats,len(hold))] = last
        rows.append(('bounded_hold_then_og', hold, 0.))
    # Explicit offers above a suspect low ask must survive action normalization.
    for q, floor in zip(['q50','q75'], info['cost_q25_q50_q75'][1:]):
        floor = min(float(floor), budget)
        rows += [('protected_og_'+q, np.maximum(og,floor), floor),
                 ('protected_slow_'+q, np.maximum(slow,floor), floor)]
    return rows


def evaluate(rows, ask, budget, t, m, rate, soft, w, agree):
    n = len(rows); a = np.full((n,len(m)),ask)
    value = np.zeros_like(a); alive = np.ones_like(a)
    floors = np.array([r[2] for r in rows])[:,None]
    for k in range(len(rows[0][1])):
        planned = np.array([min(np.floor(budget*100)/100, round(float(r[1][k]),2)) for r in rows])[:,None]
        match = (a <= planned) & (a <= budget) & (a >= floors)
        x = np.where(match, a, planned)
        rel = np.where(np.abs(x-a)<.011,0,np.where(x>a,1,2))
        pa = agree[rel]
        # A compliant seller seldom accepts an invalid price; an anchoring
        # seller can, and such a deal receives the failure score in expectation.
        pa = np.where((soft[None,:]<.5)&(x<m[None,:]), np.minimum(pa,.01), pa)
        value += alive*pa*core.official_buyer_score(x,m,budget,t+k+1)
        alive *= 1-pa
        target = np.where(soft[None,:]>.5,x,np.maximum(x,m[None,:]))
        a = a+rate[None,:]/(1+k/3.)*(target-a)
    return (value+alive*core.NO_DEAL)@w


def choose(config, history, budget, t, horizon=20, scale=None, prior=None):
    if not np.isfinite(budget) or budget<=0 or t<0 or horizon<1:
        raise ValueError('Invalid public state')
    asks = [base.price(h.get('content')) for h in history if h.get('role')=='seller']
    asks = [x for x in asks if x is not None]; ask = asks[-1] if asks else None
    default = dict(**action(og_offer(budget,t,horizon),budget,ask),policy='og',deviated=False)
    if config['kind']=='og' or ask is None:
        return dict(**default, reason='og_control' if config['kind']=='og' else 'shared_og_opening')
    scale = scale or budget/.8
    m, rate, soft, w, agree, info = belief(history,budget,scale,prior,bool(config.get('update',True)))
    rows = policies(history,budget,t,horizon,info)
    values = evaluate(rows,ask,budget,t,m,rate,soft,w,agree)
    i = int(np.argmax(values))
    if values[i]-values[0] < float(config.get('min_gain',.25)):
        i = 0
    name, path, floor = rows[i]
    planned = min(np.floor(budget*100)/100,round(float(path[0]),2))
    accept = 0<=ask<=min(budget,planned) and ask>=floor
    chosen = dict(action='ACCEPT' if accept else 'OFFER',price=float(ask if accept else planned))
    return dict(**chosen, policy=name, deviated=any(chosen[k]!=default[k] for k in chosen),
                reason='policy_value_improvement' if i else 'og_value_not_exceeded',
                predicted_gain=float(values[i]-values[0]),belief=info,
                candidates=[dict(policy=r[0],first_offer=float(r[1][0]),floor=r[2],value=float(v)) for r,v in zip(rows,values)],
                cost_prior='historical_heldout' if prior is not None else 'uniform',
                online_update=bool(config.get('update',True)))


def install(config):
    def factory(endpoint, served_model, repo_root, task, family):
        prior = None; artifacts = []
        if config.get('prior')=='historical':
            group = core.scenario_group(task)
            path = Path(config['prior_dir'])/f'seller_model_heldout_{group}.json'
            blob = json.loads(path.read_text())
            if blob.get('meta',{}).get('held_out_group') != group:
                raise ValueError('Historical prior must exclude current scenario')
            prior = core.SellerModel(blob).prior(); artifacts = [str(path)]
        dest = Path(os.environ['BPG_AP_DECISIONS'])
        def respond(agent, history, state):
            proxy,h,sid = public_adapter(agent,history,state)
            public = base.view(proxy,h,state)
            d = choose(config,public['current_dialogue'],public['buyer_budget'],public['round'],
                       public['max_rounds'],core.list_price(public['product']),prior)
            d['offline_artifacts'] = artifacts
            text = narrate(proxy.model,public,h,d,sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task,family=family,version=config['id'],round=public['round'],
                    pmax=public['buyer_budget'],decision=d,oracle_used=False,
                    public_history=public['current_dialogue'],output=text))+'\n')
            return text
        return respond
    core.make_buyer_respond = factory
