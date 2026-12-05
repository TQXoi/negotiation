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


def structured_candidates(s,k=6,min_step=0.0):
    u=s.progress;b=s.budget;last=s.last_offer
    lo=max(.01,last if last is not None else .35*b)
    floor=min(b,lo+min_step*b) if last is not None else .01
    ratios=[lo/b, min(1,lo/b+.02), .5+.47*u**2, .5+.47*u,
            .5+.47*math.sqrt(u), min(1,(s.ask*.95/b) if s.ask else .75)]
    # Fill collisions so different candidate generators share the same offer count.
    ratios+=list(np.linspace(.30,.97,k*3))
    out=[];seen=set()
    for x in ratios:
        a=Action('offer',float(round(min(b,max(floor,x*b)),2)),'structured')
        if a.valid(s) and a.key() not in seen:out.append(a);seen.add(a.key())
        if len(out)==k:break
    if s.ask is not None and 0<s.ask<=b:out.append(Action('accept',s.ask,'standing_ask'))
    out.append(Action('walk',None,'exit'))
    return out


def merge_proposals(s,rows,mode,k,min_step=0.0):
    base=structured_candidates(s,k,min_step)
    required=[a for a in base if a.kind!='offer']
    offers=[a for a in base if a.kind=='offer']
    selected=offers[:max(0,k-2)] if mode=='hybrid' else []
    rejected=0
    for row in rows:
        try:
            if isinstance(row['price'],bool):raise ValueError('Boolean price')
            a=Action('offer',round(float(row['price']),2),'slm')
        except (TypeError,ValueError,KeyError):rejected+=1;continue
        if not a.valid(s) or min_step and s.last_offer is not None and a.price<min(s.budget,s.last_offer+min_step*s.budget)-1e-8:
            rejected+=1;continue
        if a.key() not in {x.key() for x in selected}:selected.append(a)
        if len(selected)==k:break
    fallback=max(0,k-len(selected))
    for a in offers:
        if len(selected)==k:break
        if a.key() not in {x.key() for x in selected}:selected.append(replace(a,source='structured_fallback'))
    return selected+required,dict(invalid_proposals=rejected,fallback_slots=fallback)


def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))


class ResponseBelief:
    """Joint aspiration-curve / patience posterior, updated from public observations.

    Counter quote likelihood is a broad Gaussian; action outcomes are four-way.
    A seller's counter is NOT a hard upper bound on its later acceptance threshold.
    """
    def __init__(self,online=True,language='none',hazard='dynamic'):
        grid=[x for x in itertools.product((.5,.7,.9,1.1,1.3,1.6),(.3,.5,.7,.9,1.1),(.5,1.,2.),(.5,1.,2.)) if x[1]<=x[0]]
        self.grid=np.asarray(grid);self.weights=np.full(len(grid),1/len(grid))
        self.initial=self.weights.copy();self.online=online;self.language=language;self.hazard=hazard
        self.observations=0;self.semantic_updates=0;self.last_stance=None

    def apply_self_prior(self,quantiles,budget):
        q=np.asarray(quantiles,dtype=float)/budget
        if q.shape!=(3,) or not np.isfinite(q).all() or not 0<q[0]<q[1]<q[2]<2.5:raise ValueError('Invalid quantiles')
        sigma=max(.15,1.5*(q[2]-q[0])/2.563)
        # Soft, broadened cost-to-aspiration assumption; never a hard floor.
        p=np.exp(-.5*((self.grid[:,1]-q[1])/sigma)**2);p/=p.sum()
        self.weights=.7*p+.3*self.initial;self.initial=self.weights.copy()

    def aspiration(self,r,T):
        start,end,power,_=self.grid.T
        u=np.clip((r-1)/max(1,T-1),0,1)
        return end+(start-end)*(1-u)**power

    def per_particle(self,x,r,T,previous):
        threshold=self.aspiration(r,T);u=(r-1)/max(1,T-1)
        accept=sigmoid((x-threshold)/.065)
        no_move=previous is not None and x-previous<.01
        walk=np.full(len(threshold),.04) if self.hazard=='constant' else np.clip(
            self.grid[:,3]*(.015+.10*u*u+.10*int(no_move)+.18*np.clip(threshold-x,0,.8)),.005,.65)
        # walk is conditional on not accepting; all four probabilities sum to one.
        rem=1-accept;walk=rem*walk;counter=(rem-walk)*.85;reject=(rem-walk)*.15
        mean=np.maximum(x+.01,threshold+.06)
        return dict(accept=accept,walk=walk,counter=counter,reject=reject),mean

    def observe(self,offer,response,r,T,budget,previous=None,reading=None):
        if not self.online:return
        x=offer/budget;prev=previous/budget if previous is not None else None
        probs,mean=self.per_particle(x,r,T,prev)
        outcome={'offer':'counter','walk_away':'walk'}.get(response['action'],response['action'])
        if outcome not in probs:return
        likelihood=probs[outcome].copy()
        price=response.get('price')
        if outcome=='counter' and isinstance(price,(int,float)) and math.isfinite(price):
            likelihood*=np.exp(-.5*((price/budget-mean)/.18)**2)+1e-6
        self.weights*=np.maximum(likelihood,1e-12);self.weights/=self.weights.sum();self.observations+=1
        if self.language!='none' and reading is not None:
            stance=float(np.clip(reading.get('stance',0),-1,1))
            delta=stance if self.language=='level' else (0. if self.last_stance is None else stance-self.last_stance)
            self.last_stance=stance
            # Capped soft likelihood; a claimed floor is cheap talk, never a hard price bound.
            log_factor=.3*np.clip(delta,-1,1)*(self.grid[:,1]-.7)+.25*bool(reading.get('leaving',False))*np.log(self.grid[:,3])
            floor=reading.get('stated_floor')
            if isinstance(floor,(int,float)) and not isinstance(floor,bool) and math.isfinite(floor) and 0<floor<2.5*budget:
                log_factor-=.12*np.minimum(((self.grid[:,1]-floor/budget)/.3)**2,2)
            self.weights*=np.exp(np.clip(log_factor,-.5,.5));self.weights/=self.weights.sum();self.semantic_updates+=1

    def predict(self,a,s):
        if a.kind=='accept':return dict(accept=1.,counter=0.,reject=0.,walk=0.,counter_mean=None)
        if a.kind=='walk':return dict(accept=0.,counter=0.,reject=0.,walk=1.,counter_mean=None)
        p,c=self.per_particle(a.price/s.budget,s.round,s.horizon,s.last_offer/s.budget if s.last_offer else None)
        out={key:float(self.weights@value) for key,value in p.items()}
        conditional=self.weights*p['counter'];den=conditional.sum()
        out['counter_mean']=float(conditional@c/den)*s.budget if den else None
        return out

    def score(self,a,s,depth=1,counter_option=True):
        if a.kind=='accept':return 1-a.price/s.budget
        if a.kind=='walk':return 0.
        x=a.price/s.budget;end=min(s.horizon,s.round+depth-1)
        schedule={s.round:x}
        for r in range(s.round+1,end+1):schedule[r]=max(x,.5+.47*((r-1)/max(1,s.horizon-1)))
        value=np.zeros(len(self.weights))
        # Finite-horizon rollout of a declared common continuation, not Bayes-adaptive optimal planning.
        for r in range(end,s.round-1,-1):
            prev=schedule[r-1] if r>s.round else (s.last_offer/s.budget if s.last_offer else None)
            p,mean=self.per_particle(schedule[r],r,s.horizon,prev)
            counter=value
            if counter_option and r<end:
                quotes=np.stack((np.maximum(schedule[r]+.01,mean-.12),mean,mean+.12))
                savings=np.maximum(0,1-quotes)
                counter=np.array([.25,.5,.25])@np.maximum(savings,value[None,:])
            value=p['accept']*max(0,1-schedule[r])+p['counter']*counter+p['reject']*value
        return float(self.weights@value)

    def summary(self):
        return dict(observations=self.observations,semantic_updates=self.semantic_updates,
                    entropy=float(-np.sum(self.weights*np.log(np.maximum(self.weights,1e-15)))),
                    aspiration_end=float(self.weights@self.grid[:,1]),patience_multiplier=float(self.weights@self.grid[:,3]))
