"""Matched information interventions on the bounded BPG planner.

No old source is modified. Static really disables belief updates; the two-
response observation gate still applies to every arm. Default candidate bank
uses uniform-static quantiles, making proposals identical across evaluators
at a given public state. A native-bank bridge reproduces the old bounded arm.
"""
import json
import os
from pathlib import Path
import numpy as np
from framework import ap_belief_adaptive_20261111 as p


def observations(history):
    return sum(x is not None and prev is not None
               for _, x, ask, prev in p.core.thread_pairs(history)[-8:])


def candidate_rows(history, budget, t, horizon, scale, info, bank='shared'):
    if bank == 'shared':
        # Proposal construction never sees the evaluated information source.
        info = p.belief(history, budget, scale, None, False)[-1]
    elif bank != 'native':
        raise ValueError(bank)
    times = np.clip(np.arange(t, max(t+1, horizon))/max(1,horizon-1),0,1)
    cap = np.minimum(budget, budget*(.5+.5*times)+.05*budget)
    return [(name,np.minimum(path,cap),floor)
            for name,path,floor in p.policies(history,budget,t,horizon,info)
            if floor <= cap[0]+.001]


def choose(config, history, budget, t, horizon=20, scale=None, prior=None):
    if not np.isfinite(budget) or budget <= 0 or t < 0 or horizon < 1:
        raise ValueError('Invalid public state')
    asks = [p.base.price(h.get('content')) for h in history if h.get('role')=='seller']
    asks = [x for x in asks if x is not None]
    ask = asks[-1] if asks else None
    default = dict(**p.action(p.og_offer(budget,t,horizon),budget,ask),policy='og',deviated=False)
    provenance = dict(cost_prior='historical_heldout' if prior is not None else 'uniform',
        online_update=bool(config.get('update',False)),candidate_bank=config.get('bank','shared'),
        public_observations=observations(history))
    if config['kind']=='og' or ask is None or observations(history)<2:
        return dict(**default,**provenance,reason='og_or_shared_observation_gate')
    scale = scale or budget/.8
    m,rate,soft,w,agree,info = p.belief(history,budget,scale,prior,provenance['online_update'])
    rows = candidate_rows(history,budget,t,horizon,scale,info,provenance['candidate_bank'])
    assert rows[0][0]=='og'
    values = p.evaluate(rows,ask,budget,t,m,rate,soft,w,agree)
    i = int(np.argmax(values))
    if values[i]-values[0]<.25:i=0
    name,path,floor = rows[i]
    planned = min(np.floor(budget*100)/100,round(float(path[0]),2))
    accept = 0<=ask<=min(budget,planned) and ask>=floor
    d = dict(action='ACCEPT' if accept else 'OFFER',price=float(ask if accept else planned))
    return dict(**d,**provenance,policy='bounded_'+name,
        deviated=any(d[k]!=default[k] for k in d),reason='bounded_policy_search',
        predicted_gain=float(values[i]-values[0]),belief=info,
        candidates=[dict(policy=r[0],first_offer=float(r[1][0]),floor=r[2],value=float(v))
                    for r,v in zip(rows,values)])


def action_candidates(history,budget,t,horizon=20):
    """Fixed public action set for diagnosis, at most four unique actions."""
    asks=[p.base.price(h.get('content')) for h in history if h.get('role')=='seller']
    ask=next((x for x in reversed(asks) if x is not None),None)
    og=p.og_offer(budget,t,horizon)
    rows=[]
    for name,offer in [('og',og),('slower',og-.5*budget/max(1,horizon-1)),
                       ('faster',min(budget,og+.05*budget))]:
        d=p.action(offer,budget,ask)
        if not any((r['action'],r['price'])==(d['action'],d['price']) for r in rows):
            rows.append(dict(name=name,**d))
    # Explicit higher offer (within the same 5% cap) can escape a suspect ask.
    offer=min(np.floor(budget*100)/100,round(min(budget,og+.05*budget),2))
    if ask is not None and offer>ask+.011:
        d=dict(name='protected_offer',action='OFFER',price=offer)
        if not any((r['action'],r['price'])==(d['action'],d['price']) for r in rows):rows.append(d)
    return rows


def evaluate_actions(cs, history,budget,t,horizon,scale,prior,update):
    """Change only first action; every numerical continuation is the OG policy."""
    m,rate,soft,w,agree,info=p.belief(history,budget,scale,prior,update)
    ask=next(p.base.price(h['content']) for h in reversed(history)
             if h.get('role')=='seller' and p.base.price(h.get('content')) is not None)
    a=np.full((len(cs),len(m)),ask);alive=np.ones_like(a);value=np.zeros_like(a)
    for k in range(max(1,horizon-t)):
        if k==0:x=np.broadcast_to(np.array([c['price'] for c in cs])[:,None],a.shape)
        else:
            offer=p.action(p.og_offer(budget,t+k,horizon),budget,None)['price']
            x=np.where((a>=0)&(a<=min(budget,offer)),a,offer)
        rel=np.where(np.abs(x-a)<.011,0,np.where(x>a,1,2))
        pa=agree[rel]
        pa=np.where((soft[None,:]<.5)&(x<m[None,:]),np.minimum(pa,.01),pa)
        value+=alive*pa*p.core.official_buyer_score(x,m,budget,t+k+1)
        alive*=1-pa
        target=np.where(soft[None,:]>.5,x,np.maximum(x,m[None,:]))
        a=a+rate[None,:]/(1+k/3.)*(target-a)
    return ((value+alive*p.core.NO_DEAL)@w).tolist()


def install(config):
    def factory(endpoint,served_model,repo_root,task,family):
        prior=None;artifacts=[]
        if config.get('prior')=='historical':
            group=p.core.scenario_group(task)
            path=Path(config['prior_dir'])/f'seller_model_heldout_{group}.json'
            blob=json.loads(path.read_text())
            if blob.get('meta',{}).get('held_out_group')!=group:raise ValueError('Wrong held-out group')
            prior=p.core.SellerModel(blob).prior();artifacts=[str(path)]
        dest=Path(os.environ['BPG_AP_DECISIONS'])
        def respond(agent,history,state):
            proxy,h,sid=p.public_adapter(agent,history,state)
            public=p.base.view(proxy,h,state)
            scale=p.core.list_price(public['product'])
            d=choose(config,public['current_dialogue'],public['buyer_budget'],public['round'],public['max_rounds'],scale,prior)
            d['offline_artifacts']=artifacts
            text=p.narrate(proxy.model,public,h,d,sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task,family=family,version=config['id'],round=public['round'],
                    pmax=public['buyer_budget'],scale=scale,horizon=public['max_rounds'],decision=d,
                    oracle_used=False,public_history=public['current_dialogue'],output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond=factory
