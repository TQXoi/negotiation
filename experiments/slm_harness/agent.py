"""Factorized experimental arms. Candidate banks never read the posterior.

Protocol validation has no accept/monotonic/min-step strategy. Those choices are
explicit policy factors. Legacy Z3 is a separately labelled reference adapter.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
import math
import re
import numpy as np
from .core import Action, PublicState, ResponseBelief, json_object, merge_proposals, structured_candidates


@dataclass(frozen=True)
class Arm:
    policy: str = 'search'
    candidates: str = 'structured'
    response: str = 'numeric'
    language: str = 'none'
    online: bool = True
    hazard: str = 'dynamic'
    depth: int = 1
    counter_option: bool = False
    chooser: str = 'ev'
    generator: str = 'llm'
    prior: str = 'public'
    k: int = 6
    min_step: float = 0.
    lock_talk: bool = True
    early_accept: bool = True


BASE=Arm()
FULL=replace(BASE,language='change',depth=6,counter_option=True)
ARMS={
    'direct':replace(BASE,policy='direct'), 'cot':replace(BASE,policy='cot'),
    'direct_refine3':replace(BASE,policy='refine'),
    'og_shared':replace(BASE,policy='og'), 'boulware_shared':replace(BASE,policy='boulware'),
    'os5_shared':replace(BASE,policy='os',k=5), 'os1_shared':replace(BASE,policy='os',k=1),
    'controller_public':replace(BASE,policy='controller'),
    'z3_public_reference':replace(BASE,policy='z3'),
    'bank_numeric':BASE,
    'llm_numeric':replace(BASE,candidates='llm'), 'hybrid_numeric':replace(BASE,candidates='hybrid'),
    'bank_forecast':replace(BASE,response='slm'),
    'bank_stance_level':replace(BASE,language='level'), 'bank_stance_delta':replace(BASE,language='change'),
    'bank_no_response_chooser':replace(BASE,response='none',chooser='llm'),
    'full':FULL, 'full_frozen':replace(FULL,online=False), 'full_action_only':replace(FULL,language='none'),
    'full_level':replace(FULL,language='level'), 'full_constant_hazard':replace(FULL,hazard='constant'),
    'full_myopic':replace(FULL,depth=1),
    'full_no_counter':replace(FULL,counter_option=False),
    'full_no_early_accept':replace(FULL,early_accept=False),
    'full_no_response_choice':replace(FULL,response='none',language='none',chooser='llm'),
    'full_llm_choice':replace(FULL,chooser='llm'), 'full_guarded_choice':replace(FULL,chooser='guarded'),
    'full_minimal':replace(FULL,generator='minimal'), 'full_template':replace(FULL,generator='template'),
    'full_min_step':replace(FULL,min_step=.01), 'full_self_prior':replace(FULL,prior='self'),
    'direct_unlocked_talk':replace(BASE,policy='direct',lock_talk=False),
}


def action_from_json(row):
    p=row.get('price')
    if p is not None:
        if isinstance(p,bool):raise ValueError('Boolean price')
        p=float(p)
        if not math.isfinite(p):raise ValueError('Nonfinite price')
    return Action(str(row.get('action','')).lower(),p,'slm')


def minimal_talk(a):
    if a.kind=='offer':return f'I offer ${a.price:.2f}.'
    if a.kind=='accept':return f'I accept ${a.price:.2f}.'
    return 'I will end the negotiation.'


def guarded_talk(talk,a):
    bad=[]
    if re.search(r'\b(?:budget|Thought|Action)\b|<think>|\[(?:BUY|SELL|DEAL|QUIT)\]',talk,re.I):bad.append('private_or_action_markup')
    money=[float(x.replace(',','')) for x in re.findall(r'\$\s*([\d,]+(?:\.\d+)?)',talk)]
    if any(a.price is None or abs(p-a.price)>.005 for p in money):bad.append('different_monetary_amount')
    if len(talk)>600:bad.append('overlong_talk')
    return (minimal_talk(a) if bad else talk),bad


class HarnessBuyer:
    def __init__(self,name,client,arm=None):
        self.variant=self.name=name;self.arm=arm or ARMS[name];self.client=client
        a=self.arm;self.belief=ResponseBelief(a.online,a.language,a.hazard)
        self.seen=0;self.prior_done=False

    def update(self,s):
        trace={}
        a=self.arm
        if not self.prior_done:
            if a.prior=='self':
                try:
                    d=json_object(self.client.ask('prior',dict(title=s.title,list_price=s.reference),max_tokens=160))
                    self.belief.apply_self_prior([d['q10'],d['q50'],d['q90']],s.budget)
                    trace['self_prior']=d
                except (ValueError,KeyError,TypeError) as exc:trace['self_prior_parse_failure']=str(exc)
            self.prior_done=True
        if a.response=='none':return trace
        previous=None;current=None
        for i,row in enumerate(s.history):
            if row['role']=='buyer' and row['action']=='offer':previous,current=current,row['price']
            if i>=self.seen and row['role']=='seller' and current is not None:
                reading=None
                if a.language!='none' and a.online:
                    try:
                        view=replace(s,history=s.history[:i+1],round=int(row['round'])+1).prompt_view()
                        reading=json_object(self.client.ask('read',view,max_tokens=160))
                        if not math.isfinite(float(reading.get('stance',0))):raise ValueError('nonfinite stance')
                    except (ValueError,TypeError):trace['reader_parse_failure']=True;reading=None
                self.belief.observe(current,row,int(row['round']),s.horizon,s.budget,previous,reading)
                if reading is not None:trace['reading']=reading
        self.seen=len(s.history)
        trace['belief']=self.belief.summary()
        return trace

    def bank(self,s):
        a=self.arm
        if a.candidates=='structured':return structured_candidates(s,a.k,a.min_step),{}
        try:
            raw=self.client.ask('propose',dict(state=s.prompt_view(),k=a.k if a.candidates=='llm' else 2),temperature=.7,max_tokens=320)
            rows=json_object(raw)['offers']
            if not isinstance(rows,list):raise ValueError('offers must be list')
        except (ValueError,KeyError,TypeError):rows=[]
        return merge_proposals(s,rows,a.candidates,a.k,a.min_step)

    def table(self,s,bank):
        a=self.arm
        table=[dict(id=i,**x.public(),**self.belief.predict(x,s),ev=self.belief.score(x,s,a.depth,a.counter_option)) for i,x in enumerate(bank)]
        if a.response=='none':return [dict(id=i,**x.public()) for i,x in enumerate(bank)],{}
        trace={}
        if a.response=='slm':
            offers=[r for r in table if r['action']=='offer']
            try:
                raw=self.client.ask('forecast',dict(state=s.prompt_view(),candidates=[{k:r[k] for k in ('id','action','price')} for r in offers]),max_tokens=768)
                rows=json_object(raw)['rows'];byid={r['id']:r for r in rows}
                if len(rows)!=len(offers) or set(byid)!={r['id'] for r in offers}:raise ValueError('candidate ids mismatch')
                checked={}
                for r in offers:
                    f=byid[r['id']];p=np.asarray([f[k] for k in ('accept','counter','reject','walk')],dtype=float)
                    if not np.isfinite(p).all() or (p<0).any() or abs(p.sum()-1)>.01:raise ValueError('bad response probabilities')
                    mean=f.get('counter_mean')
                    if p[1]>0 and (not isinstance(mean,(int,float)) or not math.isfinite(mean) or mean<=0):raise ValueError('bad counter mean')
                    checked[r['id']]={**dict(zip(('accept','counter','reject','walk'),(p/p.sum()).tolist())),
                                      'counter_mean':mean,'ev':float(p[0]/p.sum())*(1-r['price']/s.budget)}
                for r in table:
                    if r['id'] in checked:r.update(checked[r['id']])
            except (ValueError,KeyError,TypeError) as exc:trace['forecast_fallback']=str(exc)
        return table,trace

    def choose(self,s,table):
        if self.arm.response=='none':best=0
        else:best=max(range(len(table)),key=lambda i:(table[i]['ev'],-i))
        chooser=self.arm.chooser
        seller_rows=[r for r in s.history if r['role']=='seller']
        stalled=len(seller_rows)>=2 and all(r['action']=='reject' for r in seller_rows[-2:])
        activate=chooser=='llm' or chooser=='guarded' and (stalled or s.progress>=.55)
        trace=dict(deterministic_id=best,chooser_called=activate)
        if activate:
            try:
                compact=[{k:(round(v,4) if isinstance(v,float) else v) for k,v in row.items()} for row in table]
                selected=json_object(self.client.ask('choose',dict(state=s.prompt_view(),candidates=compact),max_tokens=96))['id']
                if isinstance(selected,bool) or not isinstance(selected,int) or not 0<=selected<len(table):raise ValueError('invalid candidate id')
                if chooser=='guarded':
                    # Explicit heuristic trust region, not a guaranteed safe-improvement theorem.
                    gain=table[selected]['accept']-table[best]['accept'];loss=max(0,table[best]['ev']-table[selected]['ev'])
                    allowed=(selected==best or loss<=.03 and gain>=max(.04,loss))
                    if table[best]['action']=='accept' and s.round==s.horizon:allowed=selected==best
                    trace['guard_allowed']=allowed
                    if allowed:best=selected
                else:best=selected
            except (ValueError,KeyError,TypeError):trace['chooser_fallback']=True
        return best,trace

    def controller(self,s):
        u=s.progress;last=s.last_offer
        if self.arm.policy=='og':x=.5+.5*u
        elif self.arm.policy=='boulware':x=.5+.5*u**2
        else:
            # Z3-inspired public-price ablation anchor, not a relabelling of legacy Z3.
            opening=min(.6,max(.2,.4*s.reference/s.budget));x=opening+(1-opening)*u**1.5
            asks=[r['price']/s.budget for r in s.history if r['role']=='seller' and r['action']=='offer' and r['price'] is not None]
            signal=-1 if len(asks)>1 and asks[-2]-asks[-1]>=.02 else (1 if u>=.5 and asks else 0)
            x=min(.97,x+.05*signal)
        price=round(min(s.budget,max(.01,x*s.budget,last or 0)),2)
        if s.ask is not None and 0<s.ask<=price:return Action('accept',s.ask,'policy_accept')
        return Action('offer',price,'controller')

    def legacy_z3(self,s):
        from framework.bpg.concession_controller_20261124 import ConcessionAgent
        from framework.bpg.concession_v3_20261125 import Z3_PARAMS,z3_belief_factory
        from framework.bpg.dialogue import episode_from_simple_history
        from framework.bpg.planner import NegotiationState
        rows=[dict(role=r['role'],round=r['round'],message='Talk: '+r['talk'],action=dict(action=r['action'],price=r['price'])) for r in s.history]
        ep=episode_from_simple_history(dict(item_id=s.item_id,title=s.title,buyer_budget=s.budget,reference_price=s.reference,max_turns=s.horizon),rows,hide_truth=True)
        offers=[r['price'] for r in s.history if r['role']=='buyer' and r['action']=='offer']
        asks=[r['price'] for r in s.history if r['role']=='seller' and r['action']=='offer']
        state=NegotiationState(s.round,s.horizon,s.budget,s.reference,s.title,offers,s.ask,asks)
        ctrl=ConcessionAgent(None,z3_belief_factory({}),{},replace(Z3_PARAMS,use_language=False))
        p,trace=ctrl.decide(ep,state)
        return Action({'OFFER':'offer','ACCEPT':'accept','WALK':'walk'}[p.action],p.price,'legacy_z3'),trace

    def render(self,s,action,existing=None):
        problems=[]
        if existing is not None:talk=existing
        elif self.arm.generator=='minimal':talk=minimal_talk(action)
        elif self.arm.generator=='template':talk=('This is a reasonable compromise. '+minimal_talk(action))
        else:
            try:talk=str(json_object(self.client.ask('generate',dict(state=s.prompt_view(),plan=action.public()),temperature=.7,max_tokens=192))['talk'])
            except (ValueError,KeyError,TypeError):talk=minimal_talk(action);problems.append('generator_parse_failure')
        if self.arm.lock_talk:talk,new=guarded_talk(talk,action);problems+=new
        return talk,problems

    def decide(self,s):
        a=self.arm;trace=dict(arm=self.name,factors=asdict(a));existing=None
        if a.policy in ('direct','cot','refine'):
            task='cot' if a.policy=='cot' else 'direct'
            try:
                row=json_object(self.client.ask(task,s.prompt_view(),temperature=.7,max_tokens=384))
                if a.policy=='refine':
                    for i in range(2):row=json_object(self.client.ask('refine',dict(state=s.prompt_view(),proposal=row),max_tokens=384,slot=i))
                action=action_from_json(row);existing=str(row.get('talk',''))
            except (ValueError,KeyError,TypeError):action=Action('invalid');existing='';trace['parse_failure']=True
        elif a.policy in ('og','boulware','controller'):action=self.controller(s)
        elif a.policy=='z3':action,ztrace=self.legacy_z3(s);trace['legacy_z3']=ztrace
        elif a.policy=='os':
            # Independent candidate samples and serialized full continuation per sample.
            bank=[];table=[]
            for i in range(a.k):
                try:
                    row=json_object(self.client.ask('direct',s.prompt_view(),temperature=.7,max_tokens=256,slot=i))
                    cand=action_from_json(row)
                    if not cand.valid(s):raise ValueError('invalid OS candidate')
                    if cand.kind=='offer':
                        d=json_object(self.client.ask('rollout',dict(state=s.prompt_view(),candidate=cand.public()),temperature=.7,max_tokens=384,slot=i))
                        price=float(d['final_price']);prob=float(d['deal_probability'])
                        if not math.isfinite(price) or not math.isfinite(prob) or not 0<price<=s.budget or not 0<=prob<=1:raise ValueError('invalid rollout')
                        value=prob*(1-price/s.budget)
                    else:value=1-cand.price/s.budget if cand.kind=='accept' else 0.
                    bank.append(cand);table.append(dict(id=len(bank)-1,**cand.public(),ev=value))
                except (ValueError,KeyError,TypeError):trace['os_parse_failures']=trace.get('os_parse_failures',0)+1
            if not bank:action=self.controller(s);trace['os_fallback']=True
            else:
                chosen=max(range(len(bank)),key=lambda i:table[i]['ev']);action=bank[chosen]
                trace.update(candidates=table,chosen_id=chosen)
        else:
            trace.update(self.update(s));bank,extra=self.bank(s);trace.update(extra)
            if not a.early_accept and s.round<s.horizon:bank=[x for x in bank if x.kind!='accept']
            table,extra=self.table(s,bank);trace.update(extra)
            chosen,extra=self.choose(s,table);trace.update(extra)
            action=bank[chosen];trace.update(candidates=table,chosen_id=chosen,offer_candidate_count=sum(x.kind=='offer' for x in bank),prediction=table[chosen] if a.response!='none' else None)
        if not action.valid(s):return action,existing or '',dict(trace,protocol_invalid=True)
        talk,problems=self.render(s,action,existing);trace['generator_problems']=problems
        return action,talk,trace

    def act(self,*,scenario,history,round_id,max_turns):
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import ParsedAction
        s=PublicState.from_simple(scenario,history,round_id,max_turns)
        self.client.context['round']=round_id
        a,talk,trace=self.decide(s)
        tag={'offer':'BUY','accept':'DEAL','walk':'QUIT'}.get(a.kind,'INVALID')
        number=f' ${a.price:.2f} (1x {s.item_id})' if a.price is not None else ''
        raw=f'Talk: {talk}\nAction: [{tag}]{number}'
        trace.update(public_state=s.prompt_view(),locked_action=a.public())
        return ParsedAction('buyer',{'walk':'walk_away'}.get(a.kind,a.kind),a.price,raw,a.valid(s)),trace
