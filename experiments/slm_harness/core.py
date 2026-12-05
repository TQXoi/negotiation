"""Public-only interfaces, candidate generation, and finite-grid response belief.

These are explicit heuristic structural assumptions, not a prior-free theorem.
Prices are normalized by the buyer budget, never the seller's hidden cost.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, replace
import itertools
import json
import math
import re
import numpy as np


def public_talk(raw):
    # Fail closed: an unmatched Thought or think block never becomes public text.
    text = re.sub(r'<think>.*?(?:</think>|\Z)', '', str(raw or ''), flags=re.I|re.S)
    match = re.search(r'\bTalk\s*:(.*?)(?=\b(?:Action|Thought)\s*:|\Z)', text, re.I|re.S)
    if match:return match.group(1).strip()
    if re.search(r'\bThought\s*:', text, re.I):return ''
    return re.split(r'\bAction\s*:', text, flags=re.I)[0].strip()


def json_object(text):
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            value,_ = decoder.raw_decode(text[match.start():])
            if isinstance(value,dict):return value
        except ValueError:pass
    raise ValueError('No JSON object')


@dataclass(frozen=True)
class PublicState:
    item_id: str
    title: str
    budget: float
    reference: float
    round: int
    horizon: int
    history: tuple = ()

    @classmethod
    def from_simple(cls, scenario, history, round_id, max_turns):
        rows=[]
        for row in history:
            a=row.get('action') or {}
            rows.append(dict(role=row.get('role'),round=row.get('round'),action=a.get('action'),
                             price=a.get('price'),talk=public_talk(row.get('message',''))[:500]))
        # Deliberately no asdict(scenario), no scenario.__dict__, no seller_cost access.
        return cls(str(scenario.item_id),str(scenario.title)[:240],float(scenario.buyer_budget),
                   float(scenario.reference_price),int(round_id),int(max_turns),tuple(rows))

    @property
    def last_offer(self):
        return next((x['price'] for x in reversed(self.history) if x['role']=='buyer' and x['action']=='offer' and x['price'] is not None),None)

    @property
    def ask(self):
        return next((x['price'] for x in reversed(self.history) if x['role']=='seller' and x['action']=='offer' and x['price'] is not None),None)

    @property
    def progress(self):return (self.round-1)/max(1,self.horizon-1)

    def prompt_view(self):
        d=asdict(self);d['history']=[]
        # All numeric actions retained; identical public language window for all arms.
        for i,row in enumerate(self.history):
            r=dict(row);r['talk']=r['talk'][:160] if i>=len(self.history)-4 else ''
            d['history'].append(r)
        return d


@dataclass(frozen=True)
class Action:
    kind: str
    price: float | None = None
    source: str = ''

    def key(self):return self.kind,round(self.price,2) if self.price is not None else None

    def valid(self,s):
        if self.kind=='walk':return self.price is None
        if self.kind not in ('offer','accept'):return False
        if isinstance(self.price,bool) or not isinstance(self.price,(int,float)) or not math.isfinite(self.price):return False
        if not 0<self.price<=s.budget+1e-9:return False
        return self.kind!='accept' or s.ask is not None and abs(self.price-s.ask)<1e-6

    def public(self):return {'action':self.kind,'price':self.price}


def protocol_validate(action,s):
    """Validate only. No monotonic projection, forced ACCEPT, or strategy repair."""
    if not action.valid(s):raise ValueError('Invalid public action')
    return action


def offer_bounds(s, min_step=.01):
    """Integer-cent bounds; an empty interval means no legal active offer."""
    lower = .30*s.budget if s.last_offer is None else s.last_offer+min_step*s.budget
    upper = min(.94*s.budget, s.ask-.01) if s.ask is not None else .94*s.budget
    return math.ceil((lower-1e-9)*100)/100, math.floor((upper+1e-9)*100)/100


def structured_candidates(s,k=6,min_step=.01):
    lo,hi=offer_bounds(s,min_step)
    out=[]
    if lo<=hi:
        # Even coverage including both endpoints; rounding can reduce K near cap.
        cents=sorted(set(int(round(x)) for x in np.linspace(round(lo*100),round(hi*100),k)))
        out=[Action('offer',c/100,'structured') for c in cents]
    if s.ask is not None and 0<s.ask<=s.budget:out.append(Action('accept',s.ask,'standing_ask'))
    out.append(Action('walk',None,'exit'))
    return out


def merge_proposals(s,rows,mode='hybrid',k=6,min_step=.01):
    base=structured_candidates(s,k,min_step);lo,hi=offer_bounds(s,min_step)
    offers=[a for a in base if a.kind=='offer'];required=[a for a in base if a.kind!='offer']
    selected=offers[:max(0,k-2)] if mode=='hybrid' else []
    rejected=projected=0
    for row in rows[:2] if mode=='hybrid' else rows[:k]:
        try:
            value=row['price']
            if isinstance(value,bool) or not math.isfinite(float(value)) or lo>hi:raise ValueError('invalid proposal')
            price=round(min(hi,max(lo,float(value))),2);projected+=abs(price-float(value))>1e-8
            a=Action('offer',price,'slm_projected')
        except (TypeError,ValueError,KeyError,OverflowError):rejected+=1;continue
        if a.key() not in {x.key() for x in selected}:selected.append(a)
    fallback=max(0,min(k,len(offers))-len(selected))
    for a in offers:
        if len(selected)>=k:break
        if a.key() not in {x.key() for x in selected}:selected.append(replace(a,source='structured_fallback'))
    return selected+required,dict(invalid_proposals=rejected,projected_proposals=projected,fallback_slots=fallback)


def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))


class ResponseBelief:
    """Within-episode public response model. All constants are declared, unfitted assumptions.

    A reference-price anchor is a structural prior, not an external cost prior.
    Non-walk likelihood updates the joint patience posterior on every response.
    """
    def __init__(self,online=True,language='none',hazard='dynamic'):
        grid=[x for x in itertools.product((.5,.7,.9,1.1,1.3,1.6),(.3,.5,.7,.9,1.1),(.5,1.,2.),(.5,1.,2.)) if x[1]<=x[0]]
        self.grid=np.asarray(grid);self.weights=np.full(len(grid),1/len(grid))
        self.initial=self.weights.copy();self.online=online;self.hazard=hazard
        self.alpha=self.beta=1.5;self.observations=0;self.anchored=False

    @property
    def rho(self):return self.alpha/(self.alpha+self.beta)

    def anchor(self,reference,budget):
        if self.anchored:return
        p=np.exp(-.5*((self.grid[:,0]-reference/budget)/.25)**2);p/=p.sum()
        self.weights=.8*p+.2*self.initial;self.initial=self.weights.copy();self.anchored=True

    def aspiration(self,r,T):
        start,end,power,_=self.grid.T;u=np.clip((r-1)/max(1,T-1),0,1)
        return end+(start-end)*(1-u)**power

    def per_particle(self,x,r,T,previous):
        x=np.asarray(x)[...,None];threshold=self.aspiration(r,T);u=(r-1)/max(1,T-1)
        accept=sigmoid((x-threshold)/.065)
        no_move=False if previous is None else x-np.asarray(previous)[...,None]<.01-1e-9
        hazard=np.clip(self.grid[:,3]*(.015+.10*u*u+.10*np.asarray(no_move)+.18*np.clip(threshold-x,0,.8)),.005,.65)
        rem=1-accept;walk=rem*hazard;counter=(rem-walk)*self.rho;reject=(rem-walk)*(1-self.rho)
        return dict(accept=accept,walk=walk,counter=counter,reject=reject),np.maximum(x+.01,threshold+.06)

    def observe(self,offer,response,r,T,budget,previous=None,reading=None):
        if not self.online:return
        probs,mean=self.per_particle(offer/budget,r,T,previous/budget if previous is not None else None)
        outcome={'offer':'counter','walk_away':'walk'}.get(response['action'],response['action'])
        if outcome not in probs:return
        likelihood=probs[outcome].copy();price=response.get('price')
        if outcome=='counter' and isinstance(price,(int,float)) and math.isfinite(price):
            likelihood*=np.exp(-.5*((price/budget-mean)/.18)**2)+1e-6
        if outcome=='reject':
            # Soft evidence only: favor slow concession (small power) and high end thresholds.
            likelihood*=np.exp(.35*(self.grid[:,1]-.7)-.25*np.log(self.grid[:,2]))
        self.weights*=np.maximum(likelihood,1e-12);self.weights/=self.weights.sum();self.observations+=1
        if outcome=='counter':self.alpha+=1
        elif outcome=='reject':self.beta+=1

    def predict(self,a,s):
        if a.kind=='accept':return dict(accept=1.,counter=0.,reject=0.,walk=0.,counter_mean=None)
        if a.kind=='walk':return dict(accept=0.,counter=0.,reject=0.,walk=1.,counter_mean=None)
        p,c=self.per_particle(a.price/s.budget,s.round,s.horizon,s.last_offer/s.budget if s.last_offer is not None else None)
        out={key:float(self.weights@value) for key,value in p.items()}
        conditional=self.weights*p['counter'];den=conditional.sum()
        out['counter_mean']=float(conditional@c/den)*s.budget if den else None
        return out

    def score(self,a,s,depth=6,counter_option=False):
        if a.kind=='accept':return 1-a.price/s.budget
        if a.kind=='walk':return 0.
        end=min(s.horizon,s.round+depth-1);x=a.price/s.budget
        # Three continuation curves, vectorized over curves AND particles.
        # No future posterior oracle; choose a curve by posterior mean, never per particle.
        powers=np.array([.5,1.,2.]);schedule={s.round:np.full(3,x)}
        for r in range(s.round+1,end+1):
            u=(r-s.round)/max(1,s.horizon-s.round)
            target=x+(max(x,.92)-x)*u**powers
            schedule[r]=np.maximum(target,schedule[r-1]+.01)
        value=np.zeros((3,len(self.weights)))
        for r in range(end,s.round-1,-1):
            prev=schedule[r-1] if r>s.round else (s.last_offer/s.budget if s.last_offer is not None else None)
            p,mean=self.per_particle(schedule[r],r,s.horizon,prev)
            counter=value
            if counter_option and r<end:
                quotes=np.stack((np.maximum(schedule[r][:,None]+.01,mean-.12),mean,mean+.12))
                savings=np.maximum(0,1-quotes)
                counter=np.sum(np.array([.25,.5,.25])[:,None,None]*np.maximum(savings,value[None,:,:]),axis=0)
            value=p['accept']*np.maximum(0,1-schedule[r][:,None])+p['counter']*counter+p['reject']*value
            # Continuations stop at .92B. A supplied first offer above .92B is
            # still evaluated, but cannot create a rising continuation below
            # that cap. Counter acceptance remains available one turn earlier.
            value=np.where(schedule[r][:,None]<=max(x,.92)+1e-9,value,0.)
        return float(np.max(value@self.weights))

    def summary(self):
        return dict(observations=self.observations,rho=self.rho,alpha=self.alpha,beta=self.beta,
                    entropy=float(-np.sum(self.weights*np.log(np.maximum(self.weights,1e-15)))),
                    aspiration_end=float(self.weights@self.grid[:,1]),patience_multiplier=float(self.weights@self.grid[:,3]))

    def proposal_summary(self,s):
        """Read-only posterior summaries in dollars; no language extraction or private labels."""
        def quantiles(values):
            order=np.argsort(values);cdf=np.cumsum(self.weights[order])
            return {name:float(values[order[min(int(np.searchsorted(cdf,q)),len(order)-1)]]*s.budget)
                    for name,q in [('q10',.1),('q50',.5),('q90',.9)]}
        return dict(**self.summary(),current_acceptance_threshold=quantiles(self.aspiration(s.round,s.horizon)),
                    final_acceptance_threshold=quantiles(self.grid[:,1]),units='price in dollars; thresholds are model hypotheses')
