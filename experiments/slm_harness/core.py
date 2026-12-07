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


def parse_proposals(text,finish_reason=None,legacy=False):
    """Parse the leading root object. Never search inner objects or guess prices.

    A complete Markdown JSON fence is transport decoration; brace checks apply
    to its entire payload. Explanatory prose after a complete root is ignored.
    Legacy object prices are accepted only for replay.
    """
    payload=str(text).strip();fenced=False
    fence=re.match(r'```(?:json)?\s*\n?(.*?)\n?```',payload,re.S|re.I)
    if fence:payload=fence.group(1).strip();fenced=True
    repaired=False
    trailing=False
    try:
        value,end=json.JSONDecoder().raw_decode(payload)
        trailing=bool(payload[end:].strip())
    except ValueError:
        stack=[];quoted=False;escape=False;invalid=False
        for char in payload:
            if quoted:
                if escape:escape=False
                elif char=='\\':escape=True
                elif char=='"':quoted=False
            elif char=='"':quoted=True
            elif char in '{[':stack.append(char)
            elif char in '}]':
                if not stack or stack.pop()!=('{' if char=='}' else '['):invalid=True;break
        if finish_reason!='stop' or not payload.startswith('{') or invalid or quoted or stack!=['{']:
            raise ValueError('proposal_json_incomplete_or_invalid')
        value=json.loads(payload+'}');repaired=True
    if not isinstance(value,dict) or not isinstance(value.get('offers'),list):raise ValueError('proposal_schema')
    prices=[]
    for price in value['offers']:
        if legacy and isinstance(price,dict):price=price.get('price')
        if type(price) not in (int,float) or not math.isfinite(price) or price<=0:raise ValueError('illegal_proposal_number')
        prices.append(float(price))
    # Same k=2 contract as the old merger: extra well-formed proposals are ignored,
    # after validating EVERY supplied number. Do not turn old valid JSON into a failure.
    return prices[:2],dict(repaired_outer_brace=repaired,unwrapped_json_fence=fenced,
                           ignored_extra_proposals=max(0,len(prices)-2),ignored_trailing_prose=trailing)


def feasible_bounds(s,cap=.94,lower=None,min_step=.01):
    """Reserve cents for future offers; HOLD safely if history spent the reserve.

    The horizon guarantee assumes a fixed/nondecreasing cap and no new ask.
    A new standing ask may remove offers, but opens a legal ACCEPT instead.
    """
    step=math.ceil(min_step*s.budget*100-1e-9)/100
    lo=.30*s.budget if s.last_offer is None else s.last_offer+step
    if lower is not None:lo=max(lo,lower)
    hi=cap*s.budget-(s.horizon-s.round)*step
    if s.ask is not None:hi=min(hi,s.ask-.01)
    lo=math.ceil(lo*100-1e-9)/100;hi=math.floor(hi*100+1e-9)/100
    hold=False
    if lo>hi and s.last_offer is not None and (s.ask is None or s.ask>s.budget):
        if 0<s.last_offer<=s.budget:lo=hi=round(s.last_offer,2);hold=True
    return lo,hi,hold


def anchored_candidates(s,anchors,lo,hi,hold=False,accept_limit=None,k=6):
    offers=[]
    if lo<=hi:
        for x,source in anchors:
            a=Action('offer',round(min(hi,max(lo,x)),2),'cap_hold' if hold else source)
            if a.valid(s) and a.key() not in {v.key() for v in offers}:offers.append(a)
            if len(offers)==k:break
        # Fill uncovered grid points by distance, not left-to-right over a dense
        # grid (which would silently concentrate all spare slots at low prices).
        grid=sorted(set(round(float(x),2) for x in np.linspace(lo,hi,k)))
        while len(offers)<k:
            unused=[x for x in grid if ('offer',x) not in {a.key() for a in offers}]
            if not unused:break
            price=max(unused,key=lambda x:(min(abs(x-a.price) for a in offers) if offers else 0,-x))
            candidate=Action('offer',price,'cap_hold' if hold else 'coverage_fill')
            if not candidate.valid(s):break
            offers.append(candidate)
    limit=s.budget if accept_limit is None else accept_limit
    if s.ask is not None and 0<s.ask<=min(limit,s.budget):offers.append(Action('accept',s.ask,'standing_ask'))
    if not offers:
        # Do not bypass a configured terminal ACCEPT limit with a fallback.
        # A cap contraction must not force EXIT when a formal ask improves on
        # the buyer's own earlier offer. Respect the terminal .98B ceiling.
        if s.ask is not None and s.last_offer is not None and 0<s.ask<=min(s.last_offer,.98*s.budget):
            offers.append(Action('accept',s.ask,'improved_standing_ask'))
        elif s.last_offer is not None and 0<s.last_offer<=s.budget and (s.ask is None or s.last_offer<s.ask):
            offers.append(Action('offer',s.last_offer,'cap_hold'))
        else:offers.append(Action('walk',None,'protocol_no_feasible_action'))
    return offers


def append_proposals(s,base,prices,lo,hi):
    result=list(base);invalid=duplicates=0
    for price in prices[:2]:
        if type(price) not in (int,float) or not math.isfinite(price) or not lo<=price<=hi:
            invalid+=1;continue
        a=Action('offer',round(price,2),'slm_proposal')
        if not a.valid(s) or not lo<=a.price<=hi:invalid+=1;continue
        if a.key() in {v.key() for v in result}:duplicates+=1
        else:result.append(a)
    return result,dict(invalid_proposals=invalid,duplicate_proposals=duplicates,projected_proposals=0,
                       structural_offers_retained=sum(a.kind=='offer' for a in base))


class ABTrustRegionPlanner:
    """Structural constants are preregistered assumptions, not fitted parameters."""
    regularization=1.0
    confidence_threshold=.15
    corridor_base=.06
    corridor_confidence=.16
    upper_braking_margin=.04

    def bank(self,s,belief):
        center=(.30+.62*s.progress)*s.budget;uncertainty=belief.uncertainty();confidence=1-uncertainty
        qs={f'q{int(q*100)}':belief.quantile(q) for q in (.25,.35,.50,.55,.75,.80)}
        if s.round==1 and s.ask is None and not any(r['role']=='seller' for r in s.history):
            price=round(.30*s.budget,2)
            return [Action('offer',price,'r1_skeleton_anchor')],dict(
                lo_dollar=price,hi_dollar=price,cap_hold=False,center=center,cap_fraction=.92,
                uncertainty=uncertainty,confidence=confidence,unlock_strength=0.,quantiles=qs,
                r1_anchor=True,upper_braking=False)
        sellers=[r for r in s.history if r['role']=='seller']
        asks=[r['price'] for r in sellers if r['action']=='offer' and r.get('price') is not None]
        concession=len(asks)>1 and asks[-2]-asks[-1]>=.03*s.budget
        verbal=belief.last_verbal_ask
        low_verbal=verbal is not None and verbal<center
        step=math.ceil(.01*s.budget*100-1e-9)/100
        lower=center-(self.corridor_base+self.corridor_confidence*confidence)*s.budget
        if (concession or low_verbal or belief.conceding_count>0) and qs['q50']<center/s.budget:
            lower=s.last_offer+step if s.last_offer is not None else .30*s.budget
        firm=len(sellers)>=2 and all(r['action']=='reject' for r in sellers[-2:])
        feasible_ask=any(p is not None and 0<p<=s.budget for p in (s.ask,verbal))
        unlock=s.round>=4 and qs['q50']>=.86 and (firm or feasible_ask)
        strength=float(np.clip((confidence-self.confidence_threshold)/(1-self.confidence_threshold),0,1)) if unlock else 0.
        cap=.92+strength*max(0,min(.96,qs['q75'])-.92)
        unbraked_cap=cap
        low_formal=s.ask is not None and 0<s.ask<center
        braking=s.round>=2 and (concession or low_verbal or low_formal) and qs['q75']<center/s.budget and confidence>=self.confidence_threshold
        if braking:
            desired=min(cap,max(center/s.budget,qs['q75']+self.upper_braking_margin))
            # Preserve the monotone next offer AND reserve for remaining turns.
            # Do not let a newly tightened cap manufacture an empty corridor.
            monotone=s.last_offer+step if s.last_offer is not None else .30*s.budget
            required=(monotone+(s.horizon-s.round)*step)/s.budget
            cap=min(cap,max(desired,required))
            lower=min(lower,cap*s.budget-(s.horizon-s.round)*step)
        lo,hi,hold=feasible_bounds(s,cap,lower)
        anchors=[(center,'skeleton'),(qs['q35']*s.budget,'belief_q35'),(qs['q55']*s.budget,'belief_q55')]
        if verbal is not None:anchors.append((verbal-.01,'verbal_probe'))
        anchors.extend([(lo,'coverage_low'),(hi,'coverage_high')])
        bank=anchored_candidates(s,anchors,lo,hi,hold,.98*s.budget if s.round==s.horizon else cap*s.budget)
        return bank,dict(lo_dollar=lo,hi_dollar=hi,cap_hold=hold,center=center,cap_fraction=cap,
                         uncertainty=uncertainty,confidence=confidence,unlock_strength=strength,quantiles=qs,
                         upper_braking=braking and cap<unbraked_cap,unbraked_cap_fraction=unbraked_cap,r1_anchor=False)

    def objective(self,ev,action,s,region):
        penalty=0. if action.price is None else self.regularization*region['uncertainty']*((action.price-region['center'])/s.budget)**2
        return ev-penalty,penalty


def self_utility(action,s,batna=0.):
    """Own utility only; seller cost is deliberately unavailable here."""
    if action.kind=='walk':return batna
    if action.kind in ('offer','accept'):
        return max(0.,(s.budget-action.price)/s.budget)
    raise ValueError('Unsupported utility action')


class UtilityTrustRegionPlanner:
    """Uncertainty-weighted utility regularization, with protocol safety bounds.

    This is not a KL trust region: uncertainty is normalized posterior entropy.
    The anchor and candidate adapter below remain the specified price adapter;
    a future multi-issue adapter must supply its own utility and candidates.
    """
    regularization=1.0

    @staticmethod
    def u_anchor(s):return .70-.62*s.progress

    def bank(self,s,belief):
        anchor=self.u_anchor(s);uncertainty=belief.uncertainty()
        price=round((1-anchor)*s.budget,2)
        region=dict(u_anchor=anchor,uncertainty=uncertainty,cap_fraction=.96)
        if belief.observations==0 and s.ask is None:
            # Nearest representable legal cent for sub-cent rounding edges.
            price=min(math.floor(s.budget*100+1e-9)/100,max(.01,price))
            action=Action('offer',price,'r1_utility_anchor')
            if not action.valid(s):raise ValueError('Budget has no legal positive cent offer')
            return [action],dict(region,lo_dollar=price,hi_dollar=price,cap_hold=False)
        lo,hi,hold=feasible_bounds(s,cap=.96)
        anchors=[((1-anchor)*s.budget,'utility_anchor'),
                 (belief.quantile(.35)*s.budget,'belief_q35'),
                 (belief.quantile(.55)*s.budget,'belief_q55')]
        if belief.last_verbal_ask is not None:anchors.append((belief.last_verbal_ask-.01,'verbal_probe'))
        anchors.extend([(lo,'coverage_low'),(hi,'coverage_high')])
        bank=anchored_candidates(s,anchors,lo,hi,hold,
            accept_limit=(.98 if s.round==s.horizon else .96)*s.budget,k=11)
        return bank,dict(region,lo_dollar=lo,hi_dollar=hi,cap_hold=hold)

    def objective(self,ev,action,s,region):
        penalty=(self.regularization*region['uncertainty']*
                 (self_utility(action,s)-region['u_anchor'])**2) if action.kind=='offer' else 0.
        return ev-penalty,penalty


class ResponseBelief:
    """Within-episode public response model. All constants are declared, unfitted assumptions.

    A reference-price anchor is a structural prior, not an external cost prior.
    Non-walk likelihood updates the joint patience posterior on every response.
    """
    # Preregistered structural assumptions from the 2026-12-06 review.
    # Never tuned against archived episode rewards or probe labels.
    end_grid=(.3,.4,.5,.6,.7,.8,.9,1.0,1.1)
    early_readiness=(.25,.50)
    minimum_readiness=.03
    terminal_release=.5
    hostile_damping=1.2
    conceding_multiplier=1.1
    conceding_maximum=1.25
    hostile_end_tilt=.45
    hostile_power_tilt=.25

    def __init__(self,online=True,language='none',hazard='dynamic',tempered=False):
        grid=[x for x in itertools.product((.5,.7,.9,1.1,1.3,1.6),self.end_grid,(.5,1.,2.),(.5,1.,2.)) if x[1]<=x[0]]
        self.grid=np.asarray(grid);self.weights=np.full(len(grid),1/len(grid))
        self.initial=self.weights.copy();self.online=online;self.hazard=hazard
        self.alpha=self.beta=1.5;self.observations=0;self.anchored=False
        # Declared structural constants, never fitted on replay outcomes.
        self.tempered=tempered;self.refusal_surprise=0.;self.gamma=2.
        self.last_verbal_ask=None;self.verbal_observations=0
        self.hostile_count=0;self.conceding_count=0

    def readiness(self,r,T):
        if not self.tempered:return 1.
        early=self.early_readiness[r-1] if r in (1,2) else 1.
        release=self.terminal_release if r==T else 1.
        # The review's final stance_term formula, not both alternative formulas.
        stance_term=math.exp(-self.hostile_damping*release*self.hostile_count)*min(
            self.conceding_maximum,self.conceding_multiplier**min(self.conceding_count,3))
        return float(np.clip(early*math.exp(-self.gamma*release*self.refusal_surprise)*stance_term,self.minimum_readiness,1.))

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
        raw_accept=sigmoid((x-threshold)/.065)
        accept=raw_accept*self.readiness(r,T)
        no_move=False if previous is None else x-np.asarray(previous)[...,None]<.01-1e-9
        hazard=np.clip(self.grid[:,3]*(.015+.10*u*u+.10*np.asarray(no_move)+.18*np.clip(threshold-x,0,.8)),.005,.65)
        rem=1-accept;walk=rem*hazard;counter=(rem-walk)*self.rho;reject=(rem-walk)*(1-self.rho)
        return dict(accept=accept,walk=walk,counter=counter,reject=reject),np.maximum(x+.01,threshold+.06)

    def observe(self,offer,response,r,T,budget,previous=None,reading=None):
        if not self.online:return
        probs,mean=self.per_particle(offer/budget,r,T,previous/budget if previous is not None else None)
        outcome={'offer':'counter','walk_away':'walk'}.get(response['action'],response['action'])
        if outcome not in probs:return
        raw_accept=sigmoid((offer/budget-self.aspiration(r,T))/.065)
        raw_predicted_before=float(self.weights@raw_accept)
        likelihood=probs[outcome].copy();price=response.get('price')
        if self.last_verbal_ask is not None:
            # A formal counter supersedes a stale informal ask, including an
            # upward counter. A rejected matching/higher buyer offer invalidates it.
            formal_update=outcome=='counter' and type(price) in (int,float) and math.isfinite(price)
            rejected_probe=offer>=self.last_verbal_ask-1e-6 and outcome=='reject'
            if formal_update or rejected_probe:self.last_verbal_ask=None
        if outcome=='counter' and isinstance(price,(int,float)) and math.isfinite(price):
            likelihood*=np.exp(-.5*((price/budget-mean)/.18)**2)+1e-6
        if outcome=='reject':
            # Soft evidence only: favor slow concession (small power) and high end thresholds.
            likelihood*=np.exp(.35*(self.grid[:,1]-.7)-.25*np.log(self.grid[:,2]))
        self.weights*=np.maximum(likelihood,1e-12);self.weights/=self.weights.sum();self.observations+=1
        if outcome=='counter':self.alpha+=1
        elif outcome=='reject':self.beta+=1
        if self.tempered and outcome!='accept':self.refusal_surprise+=raw_predicted_before
        if reading:self.observe_verbal(reading,r,T,budget)

    def observe_verbal(self,reading,r,T,budget):
        """Validated public claims are noisy evidence, never a private cost floor."""
        if not self.online:return
        price=reading.get('mentioned_price');role=reading.get('price_role')
        likelihood=np.ones_like(self.weights)
        if reading.get('usable') and role=='verbal_counter_ask':
            self.last_verbal_ask=price
            # One-sided soft upper bound: all lower aspirations remain plausible.
            likelihood=np.exp(-.5*(np.maximum(0,self.aspiration(r,T)-price/budget)/.25)**2)
        elif reading.get('usable') and role=='floor_claim':
            # An inflated claim: broad, weak mixture; no hard lower bound.
            likelihood=.8+.2*np.exp(-.5*((self.grid[:,1]-(price/budget-.15))/.35)**2)
        if reading.get('stance_usable'):
            if reading.get('stance')=='hostile':
                self.hostile_count+=1
                likelihood*=np.exp(self.hostile_end_tilt*(self.grid[:,1]-.7)-self.hostile_power_tilt*np.log(self.grid[:,2]))
            elif reading.get('stance')=='conceding':self.conceding_count+=1
        if reading.get('usable') or reading.get('stance_usable') and reading.get('stance')=='hostile':
            self.weights*=np.maximum(likelihood,1e-12);self.weights/=self.weights.sum()
        if reading.get('usable'):self.verbal_observations+=1

    def quantile(self,q):
        order=np.argsort(self.grid[:,1]);i=min(int(np.searchsorted(np.cumsum(self.weights[order]),q)),len(order)-1)
        return float(self.grid[order[i],1])

    def uncertainty(self):
        entropy=lambda w:float(-np.sum(w*np.log(np.maximum(w,1e-15))))
        return float(np.clip(entropy(self.weights)/max(entropy(self.initial),1e-12),0,1))

    def predict(self,a,s):
        if a.kind=='accept':return dict(accept=1.,counter=0.,reject=0.,walk=0.,counter_mean=None)
        if a.kind=='walk':return dict(accept=0.,counter=0.,reject=0.,walk=1.,counter_mean=None)
        p,c=self.per_particle(a.price/s.budget,s.round,s.horizon,s.last_offer/s.budget if s.last_offer is not None else None)
        out={key:float(self.weights@value) for key,value in p.items()}
        conditional=self.weights*p['counter'];den=conditional.sum()
        out['counter_mean']=float(conditional@c/den)*s.budget if den else None
        return out

    def score(self,a,s,depth=6,counter_option=False,cap=.92):
        if a.kind=='accept':return 1-a.price/s.budget
        if a.kind=='walk':return 0.
        end=min(s.horizon,s.round+depth-1);x=a.price/s.budget;eff_cap=max(x,cap)
        # Three continuation curves, vectorized over curves AND particles.
        # No future posterior oracle; choose a curve by posterior mean, never per particle.
        powers=np.array([.5,1.,2.]);schedule={s.round:np.full(3,x)}
        for r in range(s.round+1,end+1):
            u=(r-s.round)/max(1,s.horizon-s.round)
            target=x+(eff_cap-x)*u**powers
            schedule[r]=np.minimum(eff_cap,np.maximum(target,schedule[r-1]+.01))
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
            # At the effective cap, hold rather than erase future value.
            value=np.where(schedule[r][:,None]<=eff_cap+1e-9,value,0.)
        return float(np.max(value@self.weights))

    def summary(self):
        return dict(observations=self.observations,rho=self.rho,alpha=self.alpha,beta=self.beta,
                    entropy=float(-np.sum(self.weights*np.log(np.maximum(self.weights,1e-15)))),
                    aspiration_end=float(self.weights@self.grid[:,1]),patience_multiplier=float(self.weights@self.grid[:,3]),
                    tempered=self.tempered,refusal_surprise=self.refusal_surprise,
                    verbal_observations=self.verbal_observations,last_verbal_ask=self.last_verbal_ask,
                    hostile_count=self.hostile_count,conceding_count=self.conceding_count)

    def proposal_summary(self,s):
        """Read-only posterior summaries in dollars; no language extraction or private labels."""
        def quantiles(values):
            order=np.argsort(values);cdf=np.cumsum(self.weights[order])
            return {name:float(values[order[min(int(np.searchsorted(cdf,q)),len(order)-1)]]*s.budget)
                    for name,q in [('q10',.1),('q50',.5),('q90',.9)]}
        return dict(**self.summary(),current_acceptance_threshold=quantiles(self.aspiration(s.round,s.horizon)),
                    final_acceptance_threshold=quantiles(self.grid[:,1]),units='price in dollars; thresholds are model hypotheses')
