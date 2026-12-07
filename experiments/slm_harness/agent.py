"""Eleven public-only study arms; price decisions are independent of narration.

Archived methods live in Git tag archive/dev16-rlvr-20261204, not duplicate files.
"""
from dataclasses import asdict, dataclass, replace
import math
from .core import (Action,ResponseBelief,json_object,merge_proposals,structured_candidates,
                   ABTrustRegionPlanner,UtilityTrustRegionPlanner,feasible_bounds,anchored_candidates,append_proposals,parse_proposals)
from .verbal import read as read_verbal


@dataclass(frozen=True)
class Arm:
    policy: str = 'search'
    candidates: str = 'structured'
    proposal_belief: bool = False
    online: bool = True
    depth: int = 6
    counter_option: bool = False  # To be locked after the approved P0 factorial test.
    chooser: str = 'ev'
    k: int = 6
    min_step: float = .01
    fusion: bool = False
    reader: str = 'none'


BASE=Arm()
ARMS={
    'direct':replace(BASE,policy='direct'),
    'og':replace(BASE,policy='og'),
    'a_base':replace(BASE,policy='a_base'),
    'a_cap':replace(BASE,policy='a_cap'),
    'a_feedback':replace(BASE,policy='a_feedback'),
    'b_repaired_h6':BASE,
    'b_repaired_frozen':replace(BASE,online=False),
    'b_hybrid_monotone':replace(BASE,candidates='hybrid'),
    'b_belief_proposal':replace(BASE,candidates='hybrid',proposal_belief=True),
    'b_llm_arbitrator':replace(BASE,chooser='llm'),
    'ab_residual':replace(BASE,policy='residual'),
}
P0_ARMS={
    'p0_h1':replace(BASE,depth=1,counter_option=False),
    'p0_h6':replace(BASE,depth=6,counter_option=False),
    'p0_h6_counter':replace(BASE,depth=6,counter_option=True),
}

# Active matrix. Legacy arms remain inspectable/replayable, not scheduled again.
V3=replace(BASE,fusion=True,reader='regex',counter_option=True)
TRUST=replace(V3,policy='trust')
FUSION_ARMS={
    'a_cap':ARMS['a_cap'],
    'b_online_v3':V3,
    'ab_trust_action':replace(TRUST,reader='none'),
    'ab_trust_num':TRUST,
    'direct_guarded':replace(BASE,policy='direct_guarded'),
    'ab_slm_read':replace(TRUST,reader='slm'),
    'ab_slm_read_prop':replace(TRUST,reader='slm',candidates='hybrid',proposal_belief=True),
    'ab_slm_full':replace(TRUST,reader='slm',candidates='hybrid',proposal_belief=True),
}
DETERMINISTIC_ARMS={'a_cap','b_online_v3','ab_trust_action','ab_trust_num'}

UNIFIED_BASE=replace(BASE,policy='utility_trust',fusion=True,reader='none',counter_option=True)
UNIFIED_ARMS={
    'direct_guarded':replace(BASE,policy='direct_guarded'),
    'ab_unified_action':UNIFIED_BASE,
    'ab_unified_regex':replace(UNIFIED_BASE,reader='regex'),
    'ab_unified_read':replace(UNIFIED_BASE,reader='slm_v2'),
    'ab_unified_read_gen':replace(UNIFIED_BASE,reader='slm_v2'),
}
UNIFIED_DETERMINISTIC_ARMS={'ab_unified_action','ab_unified_regex'}


def protocol_arms(protocol):
    if protocol=='slm_ab_unified_v1':return UNIFIED_ARMS,UNIFIED_DETERMINISTIC_ARMS
    if protocol=='slm_ab_fusion_v1':return FUSION_ARMS,DETERMINISTIC_ARMS
    return {**ARMS,**P0_ARMS},set()


def minimal_talk(a):
    if a.kind=='offer':return f'I can offer ${a.price:.2f}.'
    if a.kind=='accept':return f'I accept ${a.price:.2f}.'
    return 'I will end the negotiation.'


class HarnessBuyer:
    def __init__(self,name,client,arm=None):
        self.variant=self.name=name;self.arm=arm or {**ARMS,**P0_ARMS,**FUSION_ARMS,**UNIFIED_ARMS}[name];self.client=client
        self.reset()

    def reset(self):
        self.belief=ResponseBelief(online=self.arm.online,tempered=self.arm.fusion);self.seen=0;self.episode_key=None
        self.region=None;self.readings=[]

    def update(self,s):
        # run_episode creates one buyer per episode; this also protects reused buyers.
        key=(s.item_id,s.budget,s.reference,s.horizon)
        if self.episode_key!=key or len(s.history)<self.seen or s.round==1 and self.seen:
            self.reset()
        self.episode_key=key;self.belief.anchor(s.reference,s.budget)
        previous=current=None
        self.readings=[]
        for i,row in enumerate(s.history):
            if row['role']=='buyer' and row['action']=='offer':previous,current=current,row['price']
            if i>=self.seen and row['role']=='seller' and current is not None:
                reading=read_verbal(row.get('talk',''),current,s.reference,self.arm.reader,self.client) if self.arm.reader!='none' else None
                if reading and reading.get('usable') and reading.get('price_role')=='verbal_counter_ask' and row['action']=='offer' and row.get('price')==reading.get('mentioned_price'):
                    reading=dict(reading,usable=False,ignored_reason='same_price_already_observed_as_formal_offer')
                if reading is not None:self.readings.append(dict(history_index=i,**reading))
                self.belief.observe(current,row,int(row['round']),s.horizon,s.budget,previous,reading)
        self.seen=len(s.history)
        return dict(belief=self.belief.summary(),verbal_readings=self.readings)

    def bank(self,s):
        a=self.arm
        if a.fusion:return self.fusion_bank(s)
        if a.candidates=='structured':return structured_candidates(s,a.k,a.min_step),{}
        payload=dict(state=s.prompt_view(),k=2)
        if a.proposal_belief:
            references=[x for x in structured_candidates(s,a.k,a.min_step) if x.kind=='offer']
            payload['belief']=dict(summary=self.belief.proposal_summary(s),
                reference_offers=[dict(**x.public(),**self.belief.predict(x,s)) for x in references],
                caveat='Uncertain action/price-only estimates, not seller private facts. Propose diverse complements; final selection is separate.')
        rows=[];error=None
        try:
            rows=json_object(self.client.ask('propose',payload,temperature=.7,max_tokens=4000))['offers']
            if not isinstance(rows,list):raise ValueError('offers must be list')
        except (ValueError,KeyError,TypeError) as exc:rows=[];error=str(exc)
        bank,trace=merge_proposals(s,rows,'hybrid',a.k,a.min_step)
        trace.update(proposal_belief=payload.get('belief'),proposed_offers=rows,proposal_parse_error=error)
        return bank,trace

    def fusion_bank(self,s):
        if self.arm.policy=='utility_trust':base,self.region=UtilityTrustRegionPlanner().bank(s,self.belief)
        elif self.arm.policy=='trust':base,self.region=ABTrustRegionPlanner().bank(s,self.belief)
        else:
            lo,hi,hold=feasible_bounds(s)
            anchors=[(lo,'coverage_low'),(hi,'coverage_high')]
            if self.belief.last_verbal_ask is not None:anchors.append((self.belief.last_verbal_ask-.01,'verbal_probe'))
            base=anchored_candidates(s,anchors,lo,hi,hold)
            self.region=dict(lo_dollar=lo,hi_dollar=hi,cap_hold=hold)
        trace=dict(region=self.region,proposal_called=False)
        lo=self.region['lo_dollar'];hi=self.region['hi_dollar']
        if self.arm.candidates=='structured' or lo>=hi:return base,trace
        payload=dict(state=s.prompt_view(),k=2,lo_dollar=lo,hi_dollar=hi,
            rounds_left=s.horizon-s.round+1,existing_grid_offers=[a.price for a in base if a.kind=='offer'],
            belief=self.belief.proposal_summary(s))
        payload['belief']['final_quantiles']={f'q{q}':self.belief.quantile(q/100)*s.budget for q in (25,50,80)}
        prices=[];error=None;parser={}
        try:
            raw=self.client.ask('propose_v2',payload,temperature=.7,max_tokens=4000)
            prices,parser=parse_proposals(raw,getattr(self.client,'last_finish_reason',None))
        except (ValueError,TypeError,KeyError) as exc:error=str(exc)
        bank,merge=append_proposals(s,base,prices,lo,hi)
        trace.update(merge,**parser,proposal_called=True,proposed_offers=prices,proposal_parse_error=error,
                     proposal_belief=payload['belief'])
        return bank,trace

    def table(self,s,bank):
        cap=(self.region or {}).get('cap_fraction',.96 if self.arm.policy=='utility_trust' else .92) if self.arm.policy in ('trust','utility_trust') else .94 if self.name=='b_online_v3' else .92
        table=[dict(id=i,**a.public(),**self.belief.predict(a,s),
                     ev=self.belief.score(a,s,self.arm.depth,self.arm.counter_option,cap=cap)) for i,a in enumerate(bank)]
        if self.arm.policy=='trust':
            for row,action in zip(table,bank):
                row['objective'],row['regularization_penalty']=ABTrustRegionPlanner().objective(row['ev'],action,s,self.region)
        if self.arm.policy=='utility_trust':
            for row,action in zip(table,bank):
                row['objective'],row['regularization_penalty']=UtilityTrustRegionPlanner().objective(row['ev'],action,s,self.region)
        return table

    def choose(self,s,table):
        best=max(range(len(table)),key=lambda i:(table[i].get('objective',table[i]['ev']),-i));trace=dict(deterministic_id=best,chooser_called=False)
        if self.arm.chooser=='llm':
            trace['chooser_called']=True
            try:
                row=json_object(self.client.ask('choose',dict(state=s.prompt_view(),candidates=table),temperature=0.,max_tokens=4000))
                selected=row['choice_id']
                if type(selected) is not int or not 0<=selected<len(table):raise ValueError('invalid_choice_id')
                if table[selected]['action']=='walk' and table[best]['ev']>0:raise ValueError('dominated_walk')
                best=selected;trace['chooser_reason']=str(row.get('reason',''))
            except (ValueError,KeyError,TypeError) as exc:trace['chooser_fallback']=str(exc)
        return best,trace

    def controller(self,s,policy=None):
        policy=policy or self.arm.policy;u=s.progress;b=s.budget
        if policy in ('og','a_base'):
            x0=.5 if policy=='og' else .3;target=round(b*(x0+(1-x0)*u),2)
            if s.ask is not None and 0<s.ask<=target:return Action('accept',s.ask,'curve_accept')
            return Action('offer',target,'curve')
        target=b*(.3+.62*u);delta=0.
        sellers=[r for r in s.history if r['role']=='seller']
        asks=[r['price'] for r in sellers if r['action']=='offer' and r.get('price') is not None]
        if policy=='a_feedback' and sellers:
            last=sellers[-1]
            concession=asks[-2]-asks[-1] if last['action']=='offer' and len(asks)>=2 else None
            stagnant=last['action']=='reject' or concession is not None and concession<.005*b
            # Count consecutive nonconcessions, with an ask update providing the comparison baseline.
            streak=0;prior_ask=None
            for row in sellers:
                if row['action']=='reject':streak+=1
                elif row['action']=='offer':
                    streak=streak+1 if prior_ask is not None and prior_ask-row['price']<.005*b else 0
                    prior_ask=row['price']
                else:streak=0
            if concession is not None and concession>=.03*b:delta=-.05*b
            elif u>=.5 and stagnant:
                if s.ask is not None and 0<s.ask<=.88*b and streak>=2:return Action('accept',s.ask,'feedback_stall_accept')
                delta=.04*b
        target+=delta
        if s.last_offer is not None:target=max(target,s.last_offer+.01*b)
        cap=math.floor((.92*b+1e-9)*100)/100
        accept_limit=.97*b if s.round==s.horizon else min(target,cap)
        if s.ask is not None and 0<s.ask<=accept_limit:return Action('accept',s.ask,'cap_accept')
        if s.last_offer is not None and s.last_offer+.01*b>cap+1e-9:return Action('walk',None,'cap_exhausted')
        price=min(cap,math.ceil((target-1e-9)*100)/100)
        return Action('offer',price,'feedback' if policy=='a_feedback' else 'cap_curve')

    def decide(self,s):
        trace=dict(arm=self.name,factors=asdict(self.arm));policy=self.arm.policy
        if policy in ('og','a_base','a_cap','a_feedback'):action=self.controller(s)
        elif policy in ('search','residual','trust','utility_trust'):
            trace.update(self.update(s));bank,extra=self.bank(s);trace.update(extra)
            baseline=self.controller(s,'a_cap') if policy=='residual' else None
            if baseline is not None and baseline.key() not in {x.key() for x in bank}:bank.append(baseline)
            table=self.table(s,bank);chosen,extra=self.choose(s,table);trace.update(extra)
            if baseline is not None:
                base_id=next(i for i,a in enumerate(bank) if a.key()==baseline.key())
                gain=table[chosen]['ev']-table[base_id]['ev']
                responses=sum(r['role']=='seller' for r in s.history)
                override=s.round>=2 and responses>=1 and gain>=.03
                trace.update(residual_gain=gain,residual_override=override,baseline=baseline.public())
                if not override:chosen=base_id
            action=bank[chosen];trace.update(candidates=table,chosen_id=chosen,prediction=table[chosen],
                                            offer_candidate_count=sum(a.kind=='offer' for a in bank))
            if policy in ('trust','utility_trust'):
                reference=self.controller(s,'a_cap')
                trace['a_cap_same_state']=reference.public()
                trace['material_adjustment']=action.kind!=reference.kind or (
                    action.price is not None and reference.price is not None and abs(action.price-reference.price)>=.01*s.budget-1e-9)
                trace['round']=s.round
                trace['adjustment_direction']=('kind_change' if action.kind!=reference.kind else
                    'lower' if action.price is not None and reference.price is not None and action.price<reference.price-.005 else
                    'higher' if action.price is not None and reference.price is not None and action.price>reference.price+.005 else 'same')
        else:raise ValueError('Direct is implemented by the protocol baseline adapter')
        if not action.valid(s):raise ValueError('Controller produced invalid action')
        talk,problems=self.render(s,action);trace.update(generator_problems=problems,locked_action=action.public(),decision_source=action.source)
        return action,talk,trace

    def render(self,s,action):
        return minimal_talk(action),[]
