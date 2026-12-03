"""Training-free BPG repairs: explicit actions, then public response hypotheses.

No task/model identifiers, true limits, result files or fitted artifacts enter
choose(). Numerical grids and decision gates are manual modelling assumptions.
One locked first action is valued against the SAME OG continuation in every row.
"""
import json
import os
from pathlib import Path
import numpy as np
from framework import ap_information_ablation_20261119 as old
p = old.p


def response_belief(history, budget, update=True):
    """Posterior over response slope and additive repricing, within this episode.

    A point mass models repeating the buyer's exact price; a heavy-tailed
    density models a counteroffer. This keeps agreement and counteroffer
    evolution separate. Parameters are never fitted across episodes.
    """
    beta, drift = np.meshgrid([0., .25, .5, .75, 1.],
                             budget*np.array([-.05, -.025, 0., .01, .025, .05]), indexing='ij')
    beta, drift = beta.ravel(), drift.ravel()
    logw = np.log(np.tile([.1, .1, .5, .1, .1, .1], 5)/5)
    n = 0
    pairs = p.core.thread_pairs(history)
    if update:
        for _, x, ask, prev in pairs[-8:]:
            if x is None or prev is None:
                continue
            prediction = np.maximum(0., prev+beta*(x-prev)+drift)
            chance = agreement_probability(x, prediction, budget)
            if abs(ask-x)<.011:
                logw += np.log(chance+1e-12)
            else:
                residual = (ask-prediction)/max(.02*budget,.02)
                logw += np.log(1-chance+1e-12)-1.5*np.log1p(residual**2/3.)
            n += 1
    w = np.exp(logw-logw.max()); w /= w.sum()
    return beta, drift, w, dict(beta_mean=float(beta@w), drift_mean=float(drift@w),
        probability_upward_drift=float(w[drift>0].sum()), observations=n,
        beta=beta.tolist(), drift=drift.tolist(), probabilities=w.tolist())


def agreement_probability(offer, predicted_counteroffer, budget):
    z = np.clip((offer-predicted_counteroffer)/max(.02*budget,.02),-40,40)
    return .8/(1+np.exp(-z))


def response_candidates(history,budget,t,horizon,beta,drift,weights):
    rows=old.action_candidates(history,budget,t,horizon)
    ask=p.core.thread_pairs(history)[-1][2]
    # Invert plausible response models to create explicit OFFER fixed points.
    # This changes proposals using public observations, never a hidden floor.
    cap=min(budget,p.og_offer(budget,t,horizon)+.05*budget)
    low=max(0.,p.og_offer(budget,t,horizon)-.5*budget/max(1,horizon-1))
    solutions=ask+drift/np.maximum(1-beta,1e-9)
    eligible=(beta<1)&(solutions>=low)&(solutions<=cap)&(solutions>=0)
    if np.any(eligible):
        xs,ws=solutions[eligible],weights[eligible]
        order=np.argsort(xs);xs,ws=xs[order],ws[order];ws=ws/ws.sum()
        for q in [.5,.9]:
            value=float(xs[min(len(xs)-1,np.searchsorted(np.cumsum(ws),q))])
            price=min(np.floor(budget*100)/100,round(value,2))
            if abs(price-ask)<.011:continue
            if not any((r['action'],r['price'])==('OFFER',price) for r in rows):
                rows.append(dict(name=f'response_fixed_point_q{int(q*100)}',action='OFFER',price=price))
    return rows


def response_values(cs,history,budget,t,horizon,scale,update):
    # Cost uncertainty remains explicit, inferred using the current dialogue
    # only. This is not a calibrated estimate of private task limits.
    _,_,_,_,_,cost_info=p.belief(history,budget,scale,None,update)
    cost=np.array(cost_info['cost_grid']);cw=np.array(cost_info['cost_probabilities'])
    beta,drift,rw,info=response_belief(history,budget,update)
    ask=p.core.thread_pairs(history)[-1][2]
    a=np.full((len(cs),len(beta)),ask);alive=np.ones_like(a)
    value=np.zeros((len(cs),len(beta),len(cost)))
    for k in range(max(1,horizon-t)):
        if k==0:x=np.broadcast_to(np.array([c['price'] for c in cs])[:,None],a.shape)
        else:
            offer=p.action(p.og_offer(budget,t+k,horizon),budget,None)['price']
            x=np.where((a>=0)&(a<=min(budget,offer)),a,offer)
        predicted=np.maximum(0.,a+beta[None,:]*(x-a)+drift[None,:])
        pa=agreement_probability(x,predicted,budget)
        payoff=p.core.official_buyer_score(x[:,:,None],cost[None,None,:],budget,t+k+1)
        value += (alive*pa)[:,:,None]*payoff
        alive *= 1-pa
        a=predicted
    value += alive[:,:,None]*p.core.NO_DEAL
    per_response=value@cw
    means=per_response@rw
    gains=per_response-per_response[0]
    info.update(cost_belief=cost_info,probability_gain=((gains>0)*rw).sum(axis=1).tolist())
    return means,info


def choose(config,history,budget,t,horizon=20,scale=None,prior=None):
    if prior is not None:raise ValueError('No offline prior supported in this campaign')
    if not np.isfinite(budget) or budget<=0 or t<0 or horizon<1:raise ValueError('Invalid public state')
    kind=config['kind'];update=bool(config.get('update',True));scale=scale or budget/.8
    if kind in ['og','legacy']:
        return old.choose(dict(kind='og' if kind=='og' else 'adaptive',update=kind!='og',bank='shared'),history,budget,t,horizon,scale)
    default=old.choose(dict(kind='og'),history,budget,t,horizon,scale)
    if old.observations(history)<2:return dict(default,reason='observe_two_responses',online_update=update)
    if kind=='semantic':
        cs=old.action_candidates(history,budget,t,horizon)
        vals=np.array(old.evaluate_actions(cs,history,budget,t,horizon,scale,None,update))
        info=p.belief(history,budget,scale,None,update)[-1]
        allowed=list(range(1,len(cs)))
    elif kind=='response':
        beta,drift,w,_=response_belief(history,budget,update)
        cs=response_candidates(history,budget,t,horizon,beta,drift,w)
        vals,info=response_values(cs,history,budget,t,horizon,scale,update)
        allowed=[i for i in range(1,len(cs)) if info['probability_gain'][i]>=float(config.get('probability_gate',.75))]
    else:raise ValueError(kind)
    allowed=[i for i in allowed if vals[i]-vals[0]>=float(config.get('min_gain',.25))]
    i=max(allowed,key=lambda i:vals[i]) if allowed else 0
    d=cs[i]
    # Crucially, never normalize a scored explicit OFFER back to ACCEPT here.
    return dict(action=d['action'],price=d['price'],policy=d['name'],deviated=i!=0,
        reason='explicit_action_improvement' if i else 'gate_keeps_og',
        predicted_gain=float(vals[i]-vals[0]),belief=info,online_update=update,
        cost_prior='uniform',public_observations=old.observations(history),
        continuation='same OG rule after the locked first action; replan at next callback',
        gate_is_calibrated=False,candidates=[dict(**c,value=float(v)) for c,v in zip(cs,vals)])


def install(config):
    def factory(endpoint,served_model,repo_root,task,family):
        dest=Path(os.environ['BPG_AP_DECISIONS'])
        def respond(agent,history,state):
            proxy,h,sid=p.public_adapter(agent,history,state)
            public=p.base.view(proxy,h,state);scale=p.core.list_price(public['product'])
            d=choose(config,public['current_dialogue'],public['buyer_budget'],public['round'],public['max_rounds'],scale)
            d['offline_artifacts']=[]
            text=p.narrate(proxy.model,public,h,d,sid)
            with dest.open('a') as f:f.write(json.dumps(dict(task=task,family=family,version=config['id'],round=public['round'],
                pmax=public['buyer_budget'],scale=scale,horizon=public['max_rounds'],decision=d,oracle_used=False,
                public_history=public['current_dialogue'],output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond=factory
