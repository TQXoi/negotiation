"""Isolated refinements of frozen handshake; no policy receives current truth.

v1: one 0.5-budget probe before the original handshake planner.
v2: gap-conditioned acceptance model in planner only (belief unchanged).
v3: combine v1 and v2. All share the original adapter and confirmation text.
"""
import json
import os
from pathlib import Path

import numpy as np
from framework import ap_research_20261103 as old

VARIANTS = ('v0_handshake','v1_probe','v2_conditional','v3_probe_conditional','og','og_handshake')


def acceptance_features(x, ask, minimum, t, scale, first=False):
    x, ask, minimum = np.broadcast_arrays(np.asarray(x,float),np.asarray(ask,float),np.asarray(minimum,float))
    scale=max(float(scale),1e-6)
    return np.stack([np.ones_like(x),np.clip((x-minimum)/scale,-2,2),
                     np.clip((ask-x)/scale,-2,2), (np.abs(x-ask)<1e-6).astype(float),
                     (x<minimum).astype(float), np.full_like(x,min(t/20,1)),
                     np.full_like(x,float(first))],axis=-1)


class ConditionalResponse:
    def __init__(self, base, blob, scale, first_t=None):
        self.base, self.blob, self.scale, self.first_t = base, blob, scale, first_t
    def __getattr__(self,name):return getattr(self.base,name)
    def p_agree(self,x,ask,m,t):
        features=acceptance_features(x,ask,m,t,self.scale,self.first_t==t)
        z=features@np.asarray(self.blob['coef'])
        learned=1/(1+np.exp(-np.clip(z,-30,30)))
        # Fixed shrinkage, no outcome-driven hyperparameter search.
        return .5*learned+.5*self.base.p_agree(x,ask,m,t)


def confirmation(text):
    if 'MAKE_DEAL' in text:
        p=old.core.msg_price(text)
        if p is not None:
            text+=(f' I accept exactly ${p:.2f}. Please confirm by repeating exactly this same '
                   'amount in your SELLER_PRICE tag, without changing the price.')
    return text


def install(variant):
    assert variant in VARIANTS
    if variant.startswith('og'):
        old.install_og_context()
        if variant=='og_handshake':
            from framework.bpg import agenticpay_baselines as b
            factory=b.make_baseline_respond
            def make(*args,**kwargs):
                respond=factory(*args,**kwargs)
                return lambda agent,history,state: confirmation(respond(agent,history,state))
            b.make_baseline_respond=make
        return
    old.install('handshake')
    factory=old.core.make_buyer_respond
    def make(endpoint,served_model,repo_root,task,family):
        respond=factory(endpoint,served_model,repo_root,task,family)
        planner=old.core.plan
        blob=None
        if variant in ('v2_conditional','v3_probe_conditional'):
            blob=json.loads((Path(os.environ['AP_REFINEMENT_MODEL'])/f'heldout_{old.core.scenario_group(task)}.json').read_text())
        def plan(model,post,L,budget,t,last,ask,t_max=20):
            if variant in ('v1_probe','v3_probe_conditional') and ask is None and last is None:
                return dict(action='OFFER',price=round(.5*budget,2),value=None,
                            policy=variant+'_first_probe',probe_fraction=.5)
            if blob is None:return planner(model,post,L,budget,t,last,ask,t_max)
            opening=json.loads((Path(os.environ['AP_RESEARCH_OPENING'])/f'heldout_{old.core.scenario_group(task)}.json').read_text())
            adapted=ConditionalResponse(model,blob,L,t if ask is None else None)
            # The conditional model replaces the flat first-step agreement
            # probability; the frozen opening-price regression is retained.
            bank=old.candidate_bank(L,budget,t,last,ask,t_max,extended=True)
            values=evaluate(adapted,post,L,budget,t,ask,bank,opening)
            i=int(np.argmax(values));offers,meets,reactive,names=bank
            accept=ask is not None and ask<=budget and (meets[i,0] or (reactive[i] and ask<=offers[i,0]))
            price=ask if accept else min(budget,offers[i,0])
            return dict(action='ACCEPT' if accept else 'OFFER',price=round(float(price),2),
                        value=float(values[i]),policy=names[i],version=variant,candidate_count=len(names))
        old.core.plan=plan
        return respond
    old.core.make_buyer_respond=make


def evaluate(model,post,L,budget,t,ask,bank,opening):
    offers,meets,reactive,_=bank
    minimum=old.core.R_GRID[None,:]*L
    n,K=offers.shape
    a=np.full((n,len(old.core.R_GRID)),ask if ask is not None else max(L,budget),dtype=float)
    alive=np.ones_like(a);value=np.zeros_like(a)
    for k in range(K):
        meet=meets[:,k,None] | (reactive[:,None] & (a<=offers[:,k,None]) & ((k>0) or ask is not None))
        x=np.where(meet,np.minimum(a,budget),offers[:,k,None])
        pa=model.p_agree(x,a,minimum,t+k)
        value+=alive*pa*old.core.official_buyer_score(x,minimum,budget,t+k+1)
        alive*=1-pa
        nxt=a-model.delta_mean[old.core._bucket(t+k)]*np.maximum(a-np.maximum(x,minimum),0)
        if k==0 and ask is None:
            nxt=np.clip(old.opening_features(x,minimum,L)@np.asarray(opening['coef']),0,3)*L
        a=np.where(~meet | reactive[:,None],nxt,a)
    return (value+alive*old.core.NO_DEAL)@post
