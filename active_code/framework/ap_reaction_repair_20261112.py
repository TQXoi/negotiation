"""Versioned corrections for premature agreement and repeated repricing.

All evidence comes from the current public seller history. Historical cost
priors remain explicitly optional; model predictions are not guarantees.
"""
import numpy as np
from framework import ap_belief_adaptive_20261111 as previous

ORIGINAL_CHOOSE = previous.choose


def repricing(history, budget):
    pairs = previous.core.thread_pairs(history)
    if len(pairs)<3:
        return None
    latest = pairs[-2:]
    # Require two consecutive failed attempts to match the standing ask.
    if not all(x is not None and prev is not None and abs(x-prev)<.011 and abs(s-x)>=.011
               for _,x,s,prev in latest):
        return None
    moves = np.array([s-prev for _,x,s,prev in latest])
    drift = float(np.median(moves))
    if moves[0]*moves[1]<=0 or np.max(np.abs(moves-drift))>max(.02,.1*abs(drift)):
        return None
    beta = np.array([0.,.25,.5,.75,1.])
    logw = np.zeros(len(beta))
    # Recent nonmatching offers can identify whether repricing is tied to the
    # previous ask or the buyer offer. Matching offers alone cannot identify it.
    for _,x,s,prev in pairs[-4:]:
        if x is None or prev is None:continue
        residual=(s-(prev+drift+beta*(x-prev)))/max(.01*budget,abs(drift),.02)
        logw-=1.5*np.log1p(residual**2/3.)
    w=np.exp(logw-logw.max());w/=w.sum()
    return dict(drift=drift,beta=beta,weights=w,evidence_rounds=[int(p[0]) for p in latest])


def intercept(history,budget,t,horizon,scale,prior,config):
    fit=repricing(history,budget)
    if fit is None:return None
    ask=previous.core.thread_pairs(history)[-1][2]
    m,_,_,w,_,info=previous.belief(history,budget,scale,prior,True)
    # Marginal over reservation price, not independent duplicate cost particles.
    cost=np.asarray(info['cost_grid']);cw=np.asarray(info['cost_probabilities'])
    beta=fit['beta'];bw=fit['weights'];drift=fit['drift']
    default=previous.action(previous.og_offer(budget,t,horizon),budget,ask)
    candidates=[dict(name='og',**default)]
    for b in beta[:-1]:
        x=round(ask+drift/(1-b),2)
        if not 0<=x<=budget or any(abs(c['price']-x)<.011 for c in candidates):continue
        # This is a counteroffer aimed at the predicted next price, not a claim
        # that the seller has already made an offer at this new price.
        candidates.append(dict(name=f'intercept_beta_{b}',action='OFFER',price=x))
    if len(candidates)==1:return None
    values=[];valid=[]
    for c in candidates:
        a=np.full((len(beta),len(cost)),ask);alive=np.ones_like(a);value=np.zeros_like(a)
        for k in range(max(1,horizon-t)):
            if k==0:x=np.full_like(a,c['price'])
            else:
                offer=previous.action(previous.og_offer(budget,t+k,horizon),budget,None)['price']
                x=np.where((a>=0)&(a<=min(budget,offer)),a,offer)
            response=np.round(a+drift+beta[:,None]*(x-a),2)
            matches=(np.abs(response-x)<.011).astype(float)
            value+=alive*matches*previous.core.official_buyer_score(x,cost,budget,t+k+1)
            alive*=1-matches;a=response
        values.append(float(bw@(value+alive*previous.core.NO_DEAL)@cw))
        valid.append(float(cw[cost<=c['price']+.001].sum()))
    eligible=[i for i in range(1,len(candidates)) if values[i]-values[0]>=1.
              and (prior is None or valid[i]>=.5)]
    if not eligible:return None
    i=max(eligible,key=lambda i:values[i])
    chosen=candidates[i]
    return dict(action=chosen['action'],price=chosen['price'],policy=chosen['name'],deviated=True,
                reason='persistent_public_repricing',predicted_gain=values[i]-values[0],
                repricing=dict(drift=drift,beta=beta.tolist(),weights=bw.tolist(),
                    evidence_rounds=fit['evidence_rounds']),
                candidates=[dict(**c,value=v,valid_probability=p) for c,v,p in zip(candidates,values,valid)],
                caveat='Deterministic response hypotheses; common OG continuation; model-based advantage only.')


def choose(config,history,budget,t,horizon=20,scale=None,prior=None):
    mode=config.get('repair','none')
    default=ORIGINAL_CHOOSE(dict(kind='og'),history,budget,t,horizon,scale,prior)
    if config['kind']=='og':return default
    if mode=='none':return ORIGINAL_CHOOSE(config,history,budget,t,horizon,scale,prior)
    scale=scale or budget/.8
    if mode in ['intercept','bounded_intercept']:
        repaired=intercept(history,budget,t,horizon,scale,prior,config)
        if repaired is not None:return repaired
    if mode=='intercept':return default
    asks=[previous.base.price(h.get('content')) for h in history if h.get('role')=='seller']
    asks=[x for x in asks if x is not None]
    if not asks:return default
    ask=asks[-1]
    m,rate,soft,w,agree,info=previous.belief(history,budget,scale,prior,True)
    if info['observations']<2:
        return dict(**{k:v for k,v in default.items() if k!='reason'},reason='observe_two_responses_before_acceleration')
    raw=previous.policies(history,budget,t,horizon,info)
    times=np.clip(np.arange(t,max(t+1,horizon))/max(1,horizon-1),0,1)
    cap=np.minimum(budget,budget*(.5+.5*times)+.05*budget)
    rows=[]
    for name,path,floor in raw:
        if floor>cap[0]+.001:continue
        rows.append((name,np.minimum(path,cap),floor))
    assert rows[0][0]=='og'
    values=previous.evaluate(rows,ask,budget,t,m,rate,soft,w,agree)
    i=int(np.argmax(values))
    if values[i]-values[0]<.25:i=0
    name,path,floor=rows[i];planned=min(np.floor(budget*100)/100,round(float(path[0]),2))
    accept=0<=ask<=min(budget,planned) and ask>=floor
    chosen=dict(action='ACCEPT' if accept else 'OFFER',price=float(ask if accept else planned))
    return dict(**chosen,policy='bounded_'+name,deviated=any(chosen[k]!=default[k] for k in chosen),
                reason='bounded_policy_search',predicted_gain=float(values[i]-values[0]),belief=info,
                candidates=[dict(policy=r[0],first_offer=float(r[1][0]),floor=r[2],value=float(v)) for r,v in zip(rows,values)])


def install(config):
    # Each arm runs in a separate child process. Frozen source files are never
    # changed; only this child's factory dispatch uses the new policy.
    previous.choose=choose
    previous.install(config)
