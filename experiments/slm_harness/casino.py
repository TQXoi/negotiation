"""Multi-issue structural check on existing CaSiNo data, not a new official benchmark.

All 64 feasible allocations are public candidates. The response heuristic is
reused; its old composite 'belief_score' is NOT treated as expected utility.
"""
from dataclasses import asdict
import json
from pathlib import Path
import re
from types import SimpleNamespace
from .core import json_object, public_talk
from .data import ROOT, atomic_json, immutable_json, source_hashes
from .runner import run_lock,verify_servers
from .transport import Client, Ledger, Limits, digest
from CaSiNo_Env.environment.actions import NegotiationAction
from CaSiNo_Env.environment.casino import ITEMS, enumerate_allocations, complement_allocation, score_allocation, load_casino_split
from CaSiNo_Env.buyer.belief_usable_planner.belief_model import MathPartnerBeliefModel

CASINO_ARMS=('casino_ev','casino_action_only','casino_frozen','casino_llm_choice','casino_direct')


def public_history(history):
    return [dict(actor=r['actor'],round=r['round'],action=dict(type=r['action']['type'],allocation=r['action'].get('allocation'),
                message=public_talk(r['action'].get('message',''))[:100] if i>=len(history)-4 else '')) for i,r in enumerate(history)]


def strict_action(obj,pool,history,actor):
    kind=obj.get('type');alloc=obj.get('allocation')
    if kind not in ('offer','accept','walk_away','ask_preference'):raise ValueError('Invalid action kind')
    if kind=='offer':
        if not isinstance(alloc,dict) or set(alloc)!=set(pool):raise ValueError('Allocation keys mismatch')
        if any(isinstance(alloc[k],bool) or not isinstance(alloc[k],int) or not 0<=alloc[k]<=pool[k] for k in pool):raise ValueError('Infeasible allocation')
    elif kind=='accept':
        offers=[r for r in history if r['action']['type']=='offer']
        if not offers or offers[-1]['actor']==actor:raise ValueError('Accept without opposing offer')
        alloc=None
    else:alloc=None
    return NegotiationAction(kind,str(obj.get('message',''))[:400],alloc,json.dumps(obj))


class CasinoBuyer:
    def __init__(self,name,client):self.name=name;self.client=client;self.model=MathPartnerBeliefModel()

    def act(self,*,scenario,history,round_id,max_rounds):
        # Explicit boundary: never inspect raw, P2 values/reasons, or human negotiation outcomes.
        proxy=SimpleNamespace(pool=dict(scenario.pool),p1_values=dict(scenario.p1_values))
        hist=public_history(history);view=dict(pool=proxy.pool,own_values=proxy.p1_values,history=hist,round=round_id,horizon=max_rounds)
        self.client.context['round']=round_id
        if self.name=='casino_direct':
            raw=self.client.ask('casino_direct',view,temperature=.7,max_tokens=256)
            try:action=strict_action(json_object(raw),proxy.pool,hist,'buyer');return action,dict(public_state=view)
            except (ValueError,KeyError,TypeError) as exc:return NegotiationAction('walk_away','',None,raw,str(exc)),dict(protocol_invalid=True,public_state=view)
        evidence=[] if self.name=='casino_frozen' else hist
        if self.name=='casino_action_only':evidence=[dict(r,action=dict(r['action'],message='')) for r in hist]
        belief=self.model.update(proxy,evidence);table=[]
        for alloc in enumerate_allocations(proxy.pool):
            scored=self.model.score_candidate(proxy,belief,dict(allocation=alloc),round_id=round_id,max_rounds=max_rounds)
            table.append(dict(id=len(table),type='offer',allocation=alloc,accept=scored['accept_prob'],ev=scored['self_norm']*scored['accept_prob']))
        offers=[r for r in hist if r['action']['type']=='offer']
        if offers and offers[-1]['actor']=='seller':
            own=complement_allocation(offers[-1]['action']['allocation'],proxy.pool)
            table.append(dict(id=len(table),type='accept',allocation=None,accept=1.,ev=score_allocation(own,proxy.p1_values)/score_allocation(proxy.pool,proxy.p1_values)))
        table.append(dict(id=len(table),type='walk_away',allocation=None,accept=0.,ev=0.))
        choice=max(range(len(table)),key=lambda i:(table[i]['ev'],-i));fallback=False
        if self.name=='casino_llm_choice':
            compact=[dict(id=x['id'],type=x['type'],keep=[x['allocation'][k] for k in ITEMS] if x['allocation'] else None,ev=round(x['ev'],4),p=round(x['accept'],4)) for x in table]
            try:
                pick=json_object(self.client.ask('casino_choose',dict(state=view,columns=list(ITEMS),candidates=compact),max_tokens=96))['id']
                if isinstance(pick,bool) or not isinstance(pick,int) or not 0<=pick<len(table):raise ValueError('Invalid id')
                choice=pick
            except (ValueError,KeyError,TypeError):fallback=True
        selected=table[choice]
        try:talk=str(json_object(self.client.ask('casino_generate',dict(state=view,plan=selected),temperature=.7,max_tokens=128))['talk'])
        except (ValueError,KeyError,TypeError):talk='Please consider this proposal.';fallback=True
        if re.search(r'\d|point|priority value|<think>|Thought:',talk,re.I):talk='Please consider this proposal.';fallback=True
        action=strict_action(dict(selected,message=talk),proxy.pool,hist,'buyer')
        return action,dict(public_state=view,belief=belief.to_json(),candidates=table,chosen_id=choice,fallback=fallback)


class CasinoSeller:
    name='bounded_llm_partner'
    def __init__(self,client):self.client=client
    def act(self,*,scenario,history,round_id,max_rounds):
        self.client.context['round']=round_id;hist=public_history(history)
        # P2 private values are allowed only in the seller model, never the buyer model.
        data=dict(pool=scenario.pool,own_values=scenario.p2_values,history=hist,round=round_id,horizon=max_rounds)
        raw=self.client.ask('casino_seller',data,temperature=.7,max_tokens=256)
        action=strict_action(json_object(raw),scenario.pool,hist,'seller')
        return action,dict(protocol='bounded local P2; private values are not in public trace')


def run_casino(config,out,backend,ownership,n):
    from CaSiNo_Env.environment.episode import run_episode
    if n<1:raise ValueError('items must be positive')
    source=ROOT/'CaSiNo_Env/data/casino/casino_valid.json';all_scenarios=load_casino_split(source,split='valid')
    # Keep both perspective variants of a dialogue in the same group.
    ids=sorted({s.dialogue_id for s in all_scenarios},key=lambda i:digest((config['campaign_seed'],i)))[:n]
    if len(ids)!=n:raise ValueError('Not enough validation dialogues')
    scenarios=[s for s in all_scenarios if s.dialogue_id in ids]
    out=Path(out)
    with run_lock(out):
        if backend=='live':verify_servers(config,ownership)
        immutable_json(out/'manifest.json',dict(environment='casino_structural_check',backend=backend,config=config,dialogue_ids=ids,
            arms=CASINO_ARMS,source_hashes=source_hashes(),data_sha256=__import__('hashlib').sha256(source.read_bytes()).hexdigest(),
            note='Existing validation set; heuristic probabilities, identical 64 public allocations; no claim of pristine holdout.'))
        if backend=='live':immutable_json(out/'server_identity.json',ownership)
        ledger=Ledger(out/'requests.sqlite',Limits(**config['limits']));results=[]
        for scenario in scenarios:
            for arm in CASINO_ARMS:
                key=digest((scenario.scenario_id,arm))[:20];path=out/'episodes'/f'{key}.json'
                if path.exists():
                    record=json.loads(path.read_text())
                    if record.get('execution')!='complete':raise RuntimeError('Prior casino error requires investigation')
                    results.append(record);continue
                context=dict(campaign_seed=config['campaign_seed'],item=scenario.scenario_id,persona='base',rollout=0)
                bc=Client(ledger,config['models']['buyer'],dict(context),backend,ownership);sc=Client(ledger,config['models']['seller'],dict(context),backend,ownership)
                try:
                    ep=run_episode(scenario,CasinoBuyer(arm,bc),CasinoSeller(sc),max_rounds=6)
                    record=dict(execution='complete',arm=arm,dialogue_id=scenario.dialogue_id,episode=ep,buyer_calls=bc.stats,seller_calls=sc.stats)
                except Exception as exc:
                    record=dict(execution='error',arm=arm,error_type=type(exc).__name__,error=str(exc),buyer_calls=bc.stats,seller_calls=sc.stats)
                    atomic_json(path,record);raise
                atomic_json(path,record);results.append(record)
        summary=dict(result_label='MOCK_NOT_RESEARCH' if backend=='mock' else 'DEVELOPMENT_STRUCTURAL_CHECK',episodes=len(results),dialogues=len(ids),ledger=ledger.summary(),
          arms={a:dict(n=sum(r['arm']==a for r in results),mean_score_ratio=sum(r['episode']['score_ratio_p1'] for r in results if r['arm']==a)/sum(r['arm']==a for r in results),buyer_invalid=sum(any(t['actor']=='buyer' and t['action'].get('parse_error') for t in r['episode']['history']) for r in results if r['arm']==a),agreements=sum(r['episode']['status']=='agreement' for r in results if r['arm']==a)) for a in CASINO_ARMS})
        atomic_json(out/'summary.json',summary);return summary
