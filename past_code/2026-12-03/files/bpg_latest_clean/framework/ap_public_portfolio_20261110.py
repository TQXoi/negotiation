"""Public-episode response inference and small policy portfolios, without fitted artifacts.

This is an exploratory replacement, not the frozen BPG. The numerical grids,
noise scale and response equations are declared modeling assumptions, not learned
parameters. No task name, seller identity, hidden minimum or cross-game memory
is passed to the planner. Protocol adaptation and narration match fair OG.
"""
import json
import os
import re
from pathlib import Path
import numpy as np

from framework.bpg import agenticpay_paper as core
from framework.bpg import agenticpay_baselines as baseline
from framework.ap_research_20261103 import public_adapter
from framework.ap_refinement_20261104 import confirmation


def infer(history, budget):
    pairs = core.thread_pairs(history)
    m, rate = np.meshgrid(np.linspace(.02, 1.20, 40)*budget,
                          np.array([0., .05, .15, .30, .50, .75, 1.]), indexing='ij')
    m, rate = m.ravel(), rate.ravel()
    logw = np.zeros(len(m)); observations = 0
    asks = [s for _, _, s, _ in pairs if s is not None]
    if asks:
        # Soft rationality assumption: quotes below a true floor are less likely,
        # but never impossible. No use of the simulator's hidden constraints.
        logw -= .5*(np.maximum(m-min(asks), 0)/(.08*budget))**2
    for _, x, ask, prev in pairs[-6:]:
        if prev is None or x is None or abs(x-prev)<.011: continue
        prediction = prev-rate*np.maximum(prev-np.maximum(x,m),0)
        residual=(ask-prediction)/(.05*budget)
        logw -= 1.5*np.log1p(residual**2/3.)
        observations += 1
    w=np.exp(logw-logw.max());w/=w.sum()
    matches=[(x,s) for _,x,s,prev in pairs if prev is not None and x is not None and abs(x-prev)<.011]
    p_confirm=(1+sum(abs(x-s)<.011 for x,s in matches))/(2+len(matches))
    return m,rate,w,float(p_confirm),observations


def bank(budget, t, horizon, last):
    times=np.clip(np.arange(t,horizon)/max(1,horizon-1),0,1)
    specs=[(.5,1.,1.),(.35,1.,1.),(.35,.85,1.),(.5,1.,3.),(.35,1.,3.),(.65,1.,1.)]
    paths=[budget*(a+(z-a)*times**g) for a,z,g in specs]
    names=[f'schedule_{a}_{z}_{g}' for a,z,g in specs]
    if last is not None:
        paths += [np.full(len(times),last), np.linspace(last,budget,len(times))]
        names += ['hold_last','linear_from_last']
    # No fitted offer-support limits; revising a previous offer is legal here.
    paths.append(np.full(len(times),budget));names.append('meet_ask')
    return np.array(paths),names


def choose(config, history, budget, t, horizon=20):
    if not np.isfinite(budget) or budget<=0:raise ValueError('Invalid budget')
    horizon=max(t+1,horizon)
    asks=[core.msg_price(h.get('content')) for h in history if h.get('role')=='seller']
    asks=[x for x in asks if x is not None]
    offers=[core.msg_price(h.get('content')) for h in history if h.get('role')=='buyer']
    offers=[x for x in offers if x is not None]
    ask=asks[-1] if asks else None;last=offers[-1] if offers else None
    low=bool(config.get('low_opening',True))
    if config['kind']=='fixed_low':
        x=budget*(.35+.65*min(1,t/max(1,horizon-1)))
        accept=ask is not None and ask<=x
        return dict(action='ACCEPT' if accept else 'OFFER',price=round(ask if accept else x,2),
                    policy='fixed_low_linear',offline_artifacts=[])
    if ask is None:
        return dict(action='OFFER',price=round(budget*(.35 if low else .5),2),
                    policy='declared_opening',offline_artifacts=[])
    m,r,w,peq,nobs=infer(history,budget)
    paths,names=bank(budget,t,horizon,last)
    a=np.full((len(paths),len(m)),ask);alive=np.ones_like(a);val=np.zeros_like(a)
    for k in range(paths.shape[1]):
        scheduled=paths[:,k,None]
        match=(a<=scheduled)&(a<=budget)
        x=np.where(match,a,scheduled)
        # Apart from confirmation, do not assume that covering the floor means
        # acceptance. A small explicit spontaneous-acceptance hypothesis remains.
        spontaneous=.03*np.exp(-np.maximum(a-x,0)/(.08*budget))*(x>=m)
        pa=np.where(match,peq,spontaneous)
        val+=alive*pa*core.official_buyer_score(x,m,budget,t+k+1)
        alive*=1-pa
        # Receding prediction: discount extrapolated concessions farther ahead.
        decay=1/(1+k/3.)
        next_a=a-r[None,:]*decay*np.maximum(a-np.maximum(x,m[None,:]),0)
        a=np.where(match,a,next_a)
    val+=alive*core.NO_DEAL
    mean=val@w
    downside=[]
    for v in val:
        order=np.argsort(v);ww=w[order];before=np.cumsum(ww)-ww
        take=np.clip(.2-before,0,ww)
        downside.append(float(v[order]@take/.2))
    risk=float(config.get('risk_weight',0.))
    scores=(1-risk)*mean+risk*np.array(downside)
    i=int(np.argmax(scores));accept=ask<=min(budget,paths[i,0])
    x=ask if accept else min(budget,float(paths[i,0]))
    return dict(action='ACCEPT' if accept else 'OFFER',price=round(x,2),policy=names[i],
                value=float(scores[i]),candidate_count=len(names),offline_artifacts=[],
                candidates=[dict(name=name,first_price=float(path[0]),predicted_mean=float(v),
                                 downside=float(d),score=float(s)) for name,path,v,d,s in zip(names,paths,mean,downside,scores)],
                belief=dict(floor_mean=float(m@w),rate_mean=float(r@w),p_confirm=peq,
                            public_transitions=nobs,entropy=float(-w@np.log(w+1e-300))))


def install(config):
    if config['kind'] in ('og','v1'):
        from framework.ap_refinement_20261104 import install as original
        original('og_handshake' if config['kind']=='og' else 'v1_probe');return
    def factory(endpoint,served_model,repo_root,task,family):
        dest=Path(os.environ['BPG_AP_DECISIONS'])
        def respond(agent,history,state):
            proxy,h,sid=public_adapter(agent,history,state)
            public=baseline.view(proxy,h,state)
            d=choose(config,public['current_dialogue'],public['buyer_budget'],public['round'],public['max_rounds'])
            p=d['price'];accept=d['action']=='ACCEPT'
            move=f"accept the seller's price of ${p:,.2f}" if accept else f'offer ${p:,.2f} (total)'
            extra='Say clearly that you accept this price.' if accept else 'Present the offer as a fair, well-reasoned number and invite the seller to agree.'
            prompt=core.GEN_PROMPT.format(product=str(public['product'])[:600],
                requirement=str(public['buyer_context'].get('user_requirement',''))[:200],
                transcript=core._transcript(h),move=move,extra=extra)
            raw=proxy.model.generate(prompt,temperature=0.,max_tokens=300)
            if not isinstance(raw,str) or not raw.strip() or raw.startswith('__ERROR__'):raise RuntimeError('Narrator failed')
            raw=re.sub(r'<think>.*?</think>','',raw,flags=re.S|re.I)
            text=confirmation(baseline.render(dict(price=p,accept=accept,message=raw)))
            if sid is not None:text=f'I want to negotiate with seller {sid}. '+text
            with dest.open('a') as f:f.write(json.dumps(dict(task=task,family=family,round=public['round'],
                version=config['id'],pmax=public['buyer_budget'],decision=d,oracle_used=False,
                public_history=public['current_dialogue'],output=text))+'\n')
            return text
        return respond
    core.make_buyer_respond=factory
