"""Deterministic pipeline fixture only; never interpreted as model performance."""
import json
import re


def respond(task,prompt):
    if task=='seller':
        cost=float(re.search(r'\nCost: \$([\d.]+)',prompt).group(1))
        reference=float(re.search(r'\nList Price: \$([\d.]+)',prompt).group(1))
        offers=re.findall(r'\[BUY\]\s*\$([\d.]+)',prompt)
        price=float(offers[-1]) if offers else 0
        if price>cost:return f'Thought: Private cost {cost}.\nTalk: We have a deal.\nAction: [DEAL] ${price:.2f} (1x item)'
        ask=max(cost+.01,.82*reference)
        return f'Thought: Private cost {cost}.\nTalk: I can offer ${ask:.2f}.\nAction: [SELL] ${ask:.2f} (1x item)'
    payload=json.loads(prompt);d=payload['data'];s=d.get('state',d)
    b=s.get('budget',100);r=s.get('round',1);T=s.get('horizon',6)
    if task in ('direct','cot','refine'):
        price=round(b*(.5+.47*(r-1)/max(1,T-1)),2)
        return json.dumps(dict(action='offer',price=price,talk=f'I offer ${price:.2f}.'))
    if task=='propose':return json.dumps(dict(offers=[dict(price=round(b*(.4+.5*i/max(1,d['k']-1)),2)) for i in range(d['k'])]))
    if task=='read':return json.dumps(dict(stance=.5,leaving=False,stated_floor=None))
    if task=='prior':
        p=d['list_price'];return json.dumps(dict(q10=.3*p,q50=.5*p,q90=.8*p))
    if task=='forecast':
        return json.dumps(dict(rows=[dict(id=c['id'],accept=.3,counter=.55,reject=.10,walk=.05,counter_mean=max(c['price']+.01,.8*b)) for c in d['candidates']]))
    if task in ('choose','casino_choose'):
        rows=d['candidates'];best=max(rows,key=lambda x:x.get('ev',x.get('score',0)))
        return json.dumps(dict(id=best['id']))
    if task=='generate':
        from .agent import minimal_talk
        from .core import Action
        return json.dumps(dict(talk=minimal_talk(Action(d['plan']['action'],d['plan']['price']))))
    if task=='casino_generate':return json.dumps(dict(talk='This allocation is my proposal.'))
    if task in ('casino_seller','casino_direct'):return json.dumps(dict(type='offer',message='I need water.',allocation={'Food':1,'Water':2,'Firewood':1}))
    if task=='rollout':return json.dumps(dict(deal_probability=.5,final_price=min(b,max(d['candidate']['price'],.8*b)),summary='mock continuation'))
    raise ValueError('Unhandled mock task '+task)
