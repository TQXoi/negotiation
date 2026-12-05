"""Frozen follow-up: smooth failed-response estimates vs recovery candidates.

The same anchored belief is used in all three research arms. Public numeric
history only; no model identity, hidden task fields, or cross-episode fitting.
"""
import threading
import numpy as np
from framework import ap_llama_repair_20261110 as parent

old=parent.old
core=parent.core
NEAR_BAND=.02
EVIDENCE_BAND=.10
PSEUDO_COUNT=2.


def acceptance(model,x,a,m,t,L,history):
    """Local Beta shrinkage shares failures across nearby price differences.

    A failed exact-price match is evidence about near-identical offers too.
    This is a prespecified kernel model, not an empirically validated kernel.
    """
    prior=model.p_agree(x,a,m,t)
    numerator=PSEUDO_COUNT*prior
    denominator=np.full_like(prior,PSEUDO_COUNT)
    for _,offer,reply,prev in core.thread_pairs(history)[-6:]:
        if offer is None or prev is None:continue
        weight=np.maximum(0.,1.-np.abs((x-a)-(offer-prev))/(EVIDENCE_BAND*L))
        numerator=numerator+weight*float(abs(offer-reply)<=.011)
        denominator=denominator+weight
    return numerator/denominator


def smooth_next_quote(a,x,m,rate,shift,L):
    ordinary=a-rate*np.maximum(a-np.maximum(x,m),0.)
    proximity=np.maximum(0.,1.-np.abs(x-a)/(NEAR_BAND*L))
    return np.maximum(0.,(1-proximity)*ordinary+proximity*(a+shift*L))


def candidate_bank(L,budget,t,last,ask,t_max,history,post,extend):
    bank=old.candidate_bank(L,budget,t,last,ask,t_max,extended=True)
    failures=parent.public_failures(history)
    if not extend or not failures:return bank
    offers,meets,reactive,names=bank
    # Unlike reactive schedules, these can explicitly OFFER above the current
    # ask. That is legal: agreement still requires an exact seller reply.
    quantiles=np.interp([.5,.75],np.cumsum(post),core.R_GRID)*L
    anchors=sorted(set(round(float(np.clip(x,0.,budget)),2) for x in
                       [failures[0][1],failures[-1][1],*(quantiles.tolist())]))
    K=offers.shape[1];extra=[];tails=[];labels=[]
    for x in anchors:
        for hold in sorted(set([min(2,K),K])):
            extra.append(np.full(K,x));tails.append(np.arange(K)>=hold)
            labels.append(f'recovery_offer_{x:.2f}_hold_{hold}')
    return (np.concatenate([offers,extra]),np.concatenate([meets,tails]),
            np.concatenate([reactive,np.zeros(len(extra),dtype=bool)]),names+labels)


def evaluate(model,post,L,budget,t,ask,bank,info,history,smooth):
    if not smooth:return parent.evaluate(model,post,L,budget,t,ask,bank,info,history)
    offers,meets,reactive,_=bank
    minimum=core.R_GRID[None,:]*L
    rates,_=parent.previous.response_estimates(model,info,L,t)
    values=[]
    for offset in (0.,.15):
        for shift in parent.failed_quote_shifts(history,L):
            rate=np.clip(rates+offset,-.5,1.)[None,:]
            a=np.full((len(offers),len(core.R_GRID)),ask,dtype=float)
            alive=np.ones_like(a);value=np.zeros_like(a)
            for k in range(offers.shape[1]):
                match=meets[:,k,None] | (reactive[:,None] & (a<=offers[:,k,None]))
                x=np.where(match,np.minimum(a,budget),offers[:,k,None])
                pa=acceptance(model,x,a,minimum,t+k,L,history)
                value+=alive*pa*core.official_buyer_score(x,minimum,budget,t+k+1)
                alive*=1-pa
                a=smooth_next_quote(a,x,minimum,rate,shift,L)
            values.append((value+alive*core.NO_DEAL)@post)
    return np.mean(values,axis=0)


def decide(config,base_plan,model,post,L,budget,t,last,ask,t_max,history):
    if ask is None:return {**base_plan(model,post,L,budget,t,last,ask,t_max),'iterative_version':config['id']}
    bank=candidate_bank(L,budget,t,last,ask,t_max,history,post,config.get('recovery_bank',False))
    info=parent.previous.feedback(history,budget)
    values=evaluate(model,post,L,budget,t,ask,bank,info,history,config.get('smooth_response',False))
    offers,meets,reactive,names=bank
    accepts=(ask<=budget)&(meets[:,0]|(reactive&(ask<=offers[:,0])))
    first=np.where(accepts,ask,np.minimum(budget,offers[:,0]));i=int(np.argmax(values))
    return dict(action='ACCEPT' if accepts[i] else 'OFFER',price=round(float(first[i]),2),
                value=float(values[i]),policy=names[i],iterative_version=config['id'],candidate_count=len(names),
                public_exact_failures=len(parent.public_failures(history)),
                smooth_response=bool(config.get('smooth_response')),recovery_bank=bool(config.get('recovery_bank')),
                recovery_selected=names[i].startswith('recovery_'))


def install(config):
    if config.get('baseline') in ['og','v1','r1_dynamics']:
        parent.install(config);return
    if config.get('baseline')=='combined_repair':
        parent.install(dict(id='combined_repair',failed_quote_transition=True,anchor_belief=True));return
    parent.previous.parent.install('v1_probe')
    core.posterior=parent.anchored_posterior
    factory=core.make_buyer_respond
    def make(*args,**kwargs):
        respond=factory(*args,**kwargs);base=core.plan;local=threading.local()
        def plan(model,post,L,budget,t,last,ask,t_max=20):
            return decide(config,base,model,post,L,budget,t,last,ask,t_max,getattr(local,'history',[]))
        core.plan=plan
        def wrapped(agent,history,state):
            _,h,_=old.public_adapter(agent,history,state);local.history=h
            try:return respond(agent,history,state)
            finally:local.history=[]
        return wrapped
    core.make_buyer_respond=make
