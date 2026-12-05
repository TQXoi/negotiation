"""Single-dialogue response belief and reactive planning, with no fitted artifact.

Cold start uses an explicit OG-style information probe. Subsequent turns infer
latent minimum, concession, drift and exact-match behavior from this seller's
public dialogue ONLY. This is a hypothesis to test, not a claimed improvement.
"""
import json
import os
from pathlib import Path

import numpy as np

from framework.ap_research_20261103 import public_adapter
from framework.bpg import agenticpay_paper as core


def particles(budget):
    axes = np.meshgrid(np.linspace(.2, 1.1, 31), [.0, .2, .5, .8], [.05, .5, .95],
                       [-.025, 0., .025], [0., .3, .6], indexing='ij')
    m, concession, equal, drift, markup = [a.ravel() for a in axes]
    return dict(m=m*budget, concession=concession, equal=equal,
                drift=drift*budget, markup=markup)


def response(p, offer, ask, L, budget):
    """Publicly specified behavioral hypotheses; no learned offline coefficient."""
    m = p['m']
    if ask is None:
        prediction = m + p['markup'] * np.maximum(L-m, 0) + .5*np.maximum(offer-m, 0)
        pa = np.where(offer >= m, .15, .01)
    else:
        prediction = np.maximum(m, ask - p['concession'] * np.maximum(ask - np.maximum(offer,m), 0) + p['drift'])
        pa = np.where(np.abs(offer-ask) < 1e-6, p['equal'], np.where(offer < ask, .15, .02))
        pa = np.where((offer < m) & (np.abs(offer-ask) >= 1e-6), .01, pa)
    return np.clip(prediction, 0, 3*budget), pa


def belief(history, L, budget):
    p = particles(budget)
    logw = np.zeros(len(p['m']))
    events = []
    # Each call is evaluated on a single seller's history after public_adapter.
    # No state persists across episodes or sellers.
    for t, x, s, previous in core.thread_pairs(history):
        if x is None:
            continue
        predicted, pa = response(p, x, previous, L, budget)
        if abs(s-x) < 1e-6:
            lik = pa
        else:
            # Heavy-tailed observation contamination avoids a single unexpected
            # response collapsing the entire belief. Fixed, not test-tuned.
            normal = np.exp(-.5*((s-predicted)/(.06*budget))**2)
            lik = (1-pa) * (.9*normal + .1)
        # A quote is soft evidence for feasibility, not proof of a private cost.
        lik *= np.where(s >= p['m'], .98, .02)
        logw += .5*np.log(np.maximum(lik, 1e-12))
        events.append(dict(round=t, offer=x, ask=s))
    weights = np.exp(logw-logw.max());weights /= weights.sum()
    return p, weights, events


def policies(budget, t, max_rounds, last, ask):
    K = max(1,max_rounds-t);frac=np.clip((t+np.arange(K))/max(1,max_rounds-1),0,1)
    offers, labels, meet = [], [], []
    for start in (.35,.5,.65):
        for exponent in (.5,1.,2.,4.):
            offers.append(budget*(start+(1-start)*frac**exponent)); labels.append(f'schedule_{start}_{exponent}');meet.append(False)
    if last is not None:
        offers.append(np.full(K,min(last,budget)));labels.append('hold_last');meet.append(False)
    if ask is not None:
        offers.append(np.full(K,budget));labels.append('meet_ask');meet.append(True)
        for fraction in (.8,.9,.95):
            start=min(budget,ask*fraction)
            offers.append(np.linspace(start,budget,K));labels.append(f'counter_{fraction}');meet.append(False)
    return np.array(offers),np.array(meet),labels


def decide(history, L, budget, t, max_rounds=20):
    p,w,events=belief(history,L,budget)
    asks=[core.msg_price(h.get('content')) for h in history if h.get('role')=='seller']
    asks=[x for x in asks if x is not None];ask=asks[-1] if asks else None
    previous=[core.msg_price(h.get('content')) for h in history if h.get('role')=='buyer']
    previous=[x for x in previous if x is not None];last=previous[-1] if previous else None
    if ask is None and t < max_rounds-1:
        # An explicit, disclosed design choice: do not optimize a highly
        # uncertain cold-start model as if it were calibrated.
        return {'action':'OFFER','price':round(.5*budget,2),'value':None,'policy':'cold_start_probe',
                'evidence_turns':0,'offline_fitted':False}
    offers,meet_all,labels=policies(budget,t,max_rounds,last,ask)
    n,K=offers.shape
    a=np.full((n,len(w)),ask if ask is not None else max(L,budget),dtype=float)
    alive=np.ones_like(a);value=np.zeros_like(a)
    for k in range(K):
        take=meet_all[:,None] | (a<=offers[:,k,None])
        x=np.where(take,np.minimum(a,budget),offers[:,k,None])
        predicted,pa=response(p,x,None if ask is None and k==0 else a,L,budget)
        value+=alive*pa*core.official_buyer_score(x,p['m'],budget,t+k+1)
        alive*=1-pa;a=predicted
    scores=(value+alive*core.NO_DEAL)@w
    idx=int(np.argmax(scores));accept=ask is not None and ask<=budget and (meet_all[idx] or ask<=offers[idx,0])
    price=ask if accept else min(budget,float(offers[idx,0]))
    q=sorted(zip(p['m'].tolist(),w.tolist()))
    median=float(np.interp(.5,np.cumsum([x[1] for x in q]),[x[0] for x in q]))
    return dict(action='ACCEPT' if accept else 'OFFER',price=round(price,2),value=float(scores[idx]),policy=labels[idx],
                evidence_turns=len(events),offline_fitted=False,belief_min_mean=float(p['m']@w),belief_min_median=median,
                belief_match_probability=float(p['equal']@w),belief_drift=float(p['drift']@w),
                scores={label:float(v) for label,v in zip(labels,scores)})


def install():
    def factory(endpoint,served_model,repo_root,task,family):
        gen=core.Generator(endpoint,served_model)
        path=Path(os.environ['BPG_AP_DECISIONS']);path.parent.mkdir(parents=True,exist_ok=True)
        def respond(agent,history,state):
            proxy,h,sid=public_adapter(agent,history,state)
            budget=float(agent.buyer_max_price or agent.context['max_price'])
            L=core.list_price(proxy.context.get('product_info')) or budget/.8
            t=int((state or {}).get('current_round',0) or 0)
            d=decide(h or [],L,budget,t)
            text=gen(proxy.context,h,d)
            if sid is not None:text=f'I want to negotiate with seller {sid}. '+text
            with path.open('a') as sink:
                sink.write(json.dumps(dict(task=task,family=family,round=t,decision=d,public_list_price=L,budget=budget,seller=sid))+'\n')
            return text
        return respond
    core.make_buyer_respond=factory
