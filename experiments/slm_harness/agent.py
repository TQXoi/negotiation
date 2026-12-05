"""Eleven public-only study arms; price decisions are independent of narration.

Archived methods live in Git tag archive/dev16-rlvr-20261204, not duplicate files.
"""
from dataclasses import asdict, dataclass, replace
import math
from .core import Action,ResponseBelief,json_object,merge_proposals,structured_candidates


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


def minimal_talk(a):
    if a.kind=='offer':return f'I can offer ${a.price:.2f}.'
    if a.kind=='accept':return f'I accept ${a.price:.2f}.'
    return 'I will end the negotiation.'


class HarnessBuyer:
    def __init__(self,name,client,arm=None):
        self.variant=self.name=name;self.arm=arm or {**ARMS,**P0_ARMS}[name];self.client=client
        self.reset()

    def reset(self):
        self.belief=ResponseBelief(online=self.arm.online);self.seen=0;self.episode_key=None

    def update(self,s):
        # run_episode creates one buyer per episode; this also protects reused buyers.
        key=(s.item_id,s.budget,s.reference,s.horizon)
        if self.episode_key!=key or len(s.history)<self.seen or s.round==1 and self.seen:
            self.reset()
        self.episode_key=key;self.belief.anchor(s.reference,s.budget)
        previous=current=None
        for i,row in enumerate(s.history):
            if row['role']=='buyer' and row['action']=='offer':previous,current=current,row['price']
            if i>=self.seen and row['role']=='seller' and current is not None:
                self.belief.observe(current,row,int(row['round']),s.horizon,s.budget,previous)
        self.seen=len(s.history)
        return dict(belief=self.belief.summary())

    def bank(self,s):
        a=self.arm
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

    def table(self,s,bank):
        return [dict(id=i,**a.public(),**self.belief.predict(a,s),
                     ev=self.belief.score(a,s,self.arm.depth,self.arm.counter_option)) for i,a in enumerate(bank)]

    def choose(self,s,table):
        best=max(range(len(table)),key=lambda i:(table[i]['ev'],-i));trace=dict(deterministic_id=best,chooser_called=False)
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
        elif policy in ('search','residual'):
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
        else:raise ValueError('Direct is implemented by the protocol baseline adapter')
        if not action.valid(s):raise ValueError('Controller produced invalid action')
        talk,problems=self.render(s,action);trace.update(generator_problems=problems,locked_action=action.public())
        return action,talk,trace

    def render(self,s,action):
        return minimal_talk(action),[]
