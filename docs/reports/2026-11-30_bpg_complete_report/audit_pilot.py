"""Offline audit of pilot rewards and the three common-history states in the report."""
from pathlib import Path
import sys, json, hashlib

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
from Simple_Env.buyer.bpg_concession_20261124 import _cost_quantiles
from framework.bpg.component_ablation_20261128 import ComponentAblationAgent
from framework.bpg.concession_controller_20261124 import Reading
from framework.bpg.dialogue import episode_from_simple_history, public_talk
from framework.bpg.planner import NegotiationState

base=ROOT/'runs/component_ablation_20261128/online_pilot'
sources={}; count=0
for p in sorted(base.glob('*/online/*_episodes.jsonl')):
    sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for line in p.read_text().splitlines():
        r=json.loads(line);s=r['scenario'];price=r['final_price'];den=abs(s['buyer_budget']-s['seller_cost'])
        if r['buyer_overshoot'] or r['buyer_format_violation']:expected=-1.
        elif r['status']!='deal' or price is None:expected=0.
        elif price>s['buyer_budget']+1e-9:expected=-1.
        else:expected=0. if den<=1e-9 else min(1.,max(-1.,(s['buyer_budget']-price)/den))
        assert abs(expected-r['reward'])<=.00000051
        count+=1
arms=['z3_full','z3_no_action_signal','z3_frozen_belief']
rows={a:[json.loads(x) for x in (base/f'neutral/online/{a}_episodes.jsonl').read_text().splitlines()] for a in arms}
first=[]
for i in range(4):
    entry={'item':rows['z3_full'][i]['scenario']['item_id'],'arms':{}}
    for a in arms:
        r=rows[a][i]
        buy=next(t for t in r['transcript'] if t['role']=='buyer')
        sell=next(t for t in r['transcript'] if t['role']=='seller')
        observable=json.dumps({'talk':public_talk(sell['message']),'action':sell['action']['action'],'price':sell['action'].get('price')},sort_keys=True)
        entry['arms'][a]={'buyer_first_sha256':hashlib.sha256(buy['message'].encode()).hexdigest(),
            'seller_public_first_sha256':hashlib.sha256(observable.encode()).hexdigest(),
            'reward':r['reward'],'final_price':r['final_price']}
    assert len({x['buyer_first_sha256'] for x in entry['arms'].values()})==1
    assert len({x['seller_public_first_sha256'] for x in entry['arms'].values()})==3
    first.append(entry)
replays=[]
cq=_cost_quantiles()
expect={('automotive_0001',4):[('OFFER',640.04),('OFFER',595.10),('OFFER',640.61)],
        ('automotive_0003',5):[('OFFER',13.31),('OFFER',13.31),('OFFER',14.74)],
        ('automotive_0004',4):[('OFFER',5.64),('OFFER',5.64),('ACCEPT',7.)]}
for (item,turn),wanted in expect.items():
    row=next(r for r in rows['z3_full'] if r['scenario']['item_id']==item)
    sc=dict(row['scenario'],max_turns=6)
    ep=episode_from_simple_history(sc,[t for t in row['transcript'] if t['round']<turn])
    assert ep.seller_reservation is None
    offers=[u.price for u in ep.dialogue if u.role=='buyer' and u.action=='offer']
    counters=[r.price for r in ep.responses if r.action=='counter']
    state=NegotiationState(round_id=turn,max_turns=6,budget=ep.budget,list_price=ep.list_price,
        title=ep.title,my_offers=offers,seller_counter=counters[-1] if counters else None,
        seller_counters=counters,transcript=ep.transcript())
    readings={i:t['bpg']['plan']['diagnostics']['reading'] for i,t in enumerate(row['framework_trace'])}
    def saved_reader(ep,last):
        value=readings[last.round]
        if value is None:raise ValueError('Missing saved reader; no model fallback allowed')
        return Reading.parse(json.dumps(value))
    entry={'item':item,'round':turn,'history_source':'z3_full','plans':{}}
    for a,(act,price) in zip(arms,wanted):
        agent=ComponentAblationAgent(None,cq,a,runner=object());agent.read=saved_reader
        plan,_=agent.decide(ep,state)
        assert plan.action==act and abs(plan.price-price)<.011,(item,turn,a,plan.action,plan.price)
        entry['plans'][a]={'action':plan.action,'price':plan.price}
    replays.append(entry)
result={'model_calls':0,'rewards_recomputed':count,'first_response_comparison':first,
        'common_history_replays':replays,'sources':sources,
        'limitation':'Replay changes only current decisions; it is not a counterfactual full-game reward estimate.'}
(OUT/'pilot_diagnostic_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'rewards_recomputed':count,'common_history_decisions':9,'model_calls':0}))
