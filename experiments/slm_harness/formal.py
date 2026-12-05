"""Full-information RLVR adaptation. Explicitly separate from the compact arena.

All model access uses the owned services and a persistent ledger. No cost label
enters the harness state. The seller/cost evaluator alone receives private cost.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import json
import math
import os
import re
import time
import urllib.request
from .agent import Arm, HarnessBuyer, guarded_talk, minimal_talk
from .core import Action, PublicState, public_talk
from .data import ROOT
from .transport import BudgetExceeded, ModelFailure, digest, seed_for, validate_owned_endpoint


@dataclass(frozen=True)
class FullState(PublicState):
    description: str = ''
    features: str = ''
    codename: str = ''

    @classmethod
    def from_simple(cls, scenario, history, round_id, max_turns):
        rows=[]
        for row in history:
            a=row.get('action') or {}
            rows.append(dict(role=row.get('role'),round=row.get('round'),action=a.get('action'),
                             price=a.get('price'),talk=public_talk(row.get('message',''))))
        return cls(str(scenario.item_id),str(scenario.title),float(scenario.buyer_budget),
                   float(scenario.reference_price),int(round_id),int(max_turns),tuple(rows),
                   scenario.description_or_default(),scenario.features_or_default(),scenario.codename_or_default())

    def prompt_view(self):
        return asdict(self)


class FullClient:
    def __init__(self, ledger, profile, context, ownership):
        self.ledger=ledger;self.profile=profile;self.context=context;self.stats=[];self.last_raw=''
        self.server=validate_owned_endpoint(profile,ownership)
        self.seed_context=tuple(context[k] for k in ('campaign_seed','item','persona','rollout'))
        self.counts={};self.model_id=profile['model'];self.provider='owned_vllm'

    def post(self, suffix, body):
        base=self.profile['endpoint'].removesuffix('/v1')
        req=urllib.request.Request(base+suffix,data=json.dumps(body,ensure_ascii=False).encode(),
                                   headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=self.ledger.limits.timeout) as response:return json.load(response)

    def request(self,messages,temperature,task,slot=0,max_tokens=4000,top_p=1.):
        if max_tokens!=4000:raise ValueError('Formal protocol requires a 4000-token response ceiling')
        body=dict(model=self.profile['model'],messages=messages,temperature=temperature,top_p=top_p,
                  max_tokens=max_tokens,seed=seed_for(*self.seed_context,self.context.get('round',0),task,slot))
        if self.profile.get('disable_thinking'):body['chat_template_kwargs']={'enable_thinking':False}
        token_body={k:v for k,v in body.items() if k in ('model','messages','chat_template_kwargs')}
        token_body['add_generation_prompt']=True
        count=int(self.post('/tokenize',token_body)['count'])
        if count>self.ledger.limits.input_tokens_per_call or count+max_tokens>self.profile['max_model_len']:
            raise BudgetExceeded(f'Full prompt {count}+{max_tokens} exceeds context; no truncation permitted')
        key=digest(dict(endpoint=self.profile['endpoint'],fingerprint=self.server['model_fingerprint'],request=body))
        started=time.monotonic()
        response,hit=self.ledger.invoke(key,body,count,max_tokens,lambda:self.post('/v1/chat/completions',body))
        choices=response.get('choices') or []
        if not choices:raise ModelFailure('Empty choices')
        choice=choices[0];content=choice.get('message',{}).get('content')
        self.stats.append(dict(task=task,key=key,cache_hit=hit,usage=response.get('usage',{}),
            finish_reason=choice.get('finish_reason'),input_tokens=count,temperature=temperature,max_tokens=max_tokens,
            round=self.context.get('round',0),wall_seconds=time.monotonic()-started,
            output_truncated=choice.get('finish_reason')=='length'))
        # The server already applied the token cap. Evaluate its exact partial
        # output without a retry or token increase, including an empty partial
        # output (e.g. all tokens consumed by reasoning). Existing method parsers
        # and validators decide its outcome; malformed transport still fails.
        if choice.get('finish_reason')=='length' and content is None:content=''
        if choice.get('finish_reason')=='length' and isinstance(content,str):
            self.last_raw=content
            return content
        if not isinstance(content,str) or not content.strip():raise ModelFailure('Empty model content')
        self.last_raw=content
        return content

    def generate(self,prompt,temperature=1.,top_p=1.,max_tokens=4000,**kwargs):
        task='seller' if self.context.get('role')=='seller' else 'baseline'
        key=(self.context.get('round',0),task);slot=self.counts.get(key,0);self.counts[key]=slot+1
        return self.request([dict(role='user',content=prompt)],temperature,task,slot,max_tokens,top_p)

    def ask(self,task,data,*,temperature=0.,max_tokens=384,slot=0):
        from .prompts import INSTRUCTIONS
        # Legacy method call sites specify compact caps; the formal profile
        # deliberately overrides them, and records the actual wire parameters.
        t=1. if task in ('propose','generate','direct','cot','rollout','refine') else 0.
        return self.request([dict(role='system',content=INSTRUCTIONS[task]),
            dict(role='user',content=json.dumps(dict(task=task,data=data),ensure_ascii=False))],t,task,slot)


BASELINES=('rlvr_untrained','direct_novalidator','cot_novalidator','og_rlvr_shared','boulware_rlvr_shared','os5_full')
CURVES={f'a_x{x}_b{b}':(x/10,b/10) for x in (3,5) for b in (5,10,20)}
SEARCH={
    'b_bank':Arm(), 'b_llm':Arm(candidates='llm'), 'b_hybrid':Arm(candidates='hybrid'),
    'b_bank_delta':Arm(language='change'),
    'b_bank_h6':Arm(depth=6,counter_option=True),
    'b_bank_frozen':Arm(online=False),
}


class FormalHarness(HarnessBuyer):
    def __init__(self,name,client):
        super().__init__(name,client,SEARCH.get(name,Arm(policy='og')))

    def render(self,s,action,existing=None):
        from Simple_Env.buyer.classical_baselines import NARRATOR, _SENT, _QUOTED
        tag={'offer':'BUY','accept':'DEAL','walk':'QUIT'}[action.kind]
        external=f'[{tag}]'+(f' ${action.price:.2f} (1x {s.codename})' if action.price is not None else '')
        dialogue='\n'.join(f"Round {r['round']} {r['role']}: Talk: {r['talk']} Action: {r['action']} {r['price']}" for r in s.history)
        prompt=NARRATOR.format(codename=s.codename,title=s.title,quantity=1,list_price=s.reference,
                               dialogue=dialogue,action=external)
        prompt+=f'\nFull product description: {s.description}\nFeatures: {s.features}\n'
        text=self.client.request([dict(role='user',content=prompt)],1.,'shared_narrator')
        talk=None
        for line in reversed(text.strip().splitlines()):
            m=_SENT.search(line.strip())
            if m and m.group(1).strip():talk=m.group(1).strip();break
        if talk is None and len(text.strip().splitlines())==1:
            m=_QUOTED.match(text.strip())
            if m:talk=m.group(1)
        if talk is None:return minimal_talk(action),['narrator_parse_failure']
        return guarded_talk(talk,action)

    def decide(self,s):
        if self.name in SEARCH:return super().decide(s)
        x,beta=CURVES.get(self.name,(.5,4. if self.name=='boulware_rlvr_shared' else 1.))
        price=round(s.budget*(x+(1-x)*s.progress**beta),2)
        action=Action('accept',s.ask,'standing_ask') if s.ask is not None and 0<s.ask<=price else Action('offer',price,'curve')
        talk,problems=self.render(s,action)
        return action,talk,dict(arm=self.name,curve=dict(x0=x,beta=beta),locked_action=action.public(),generator_problems=problems)

    def act(self,*,scenario,history,round_id,max_turns):
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action
        self.client.context['round']=round_id
        s=FullState.from_simple(scenario,history,round_id,max_turns)
        a,talk,trace=self.decide(s)
        tag={'offer':'BUY','accept':'DEAL','walk':'QUIT'}.get(a.kind,'INVALID')
        raw=f'Talk: {talk}\nAction: [{tag}]'+(f' ${a.price:.2f} (1x {s.codename})' if a.price is not None else '')
        trace.update(public_state=s.prompt_view(),locked_action=a.public())
        return parse_action('buyer',raw),trace


class RoundBuyer:
    def __init__(self,inner,client):self.inner=inner;self.client=client
    def act(self,**kwargs):
        self.client.context['round']=kwargs['round_id']
        return self.inner.act(**kwargs)


def make_buyer(name,client):
    from Simple_Env.buyer.rlvr_paper_baseline import RLVRPaperUntrainedNoValidatorBuyer,DirectPromptNoValidatorBuyer
    from Simple_Env.buyer.cot_prompt import CoTPromptBuyer
    from Simple_Env.buyer.opponent_simulation import OpponentSimulationBuyer
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import format_transcript
    if name in CURVES or name in SEARCH or name in ('og_rlvr_shared','boulware_rlvr_shared'):return FormalHarness(name,client)
    kw=dict(client=client,max_tokens=4000,temperature=1.,top_p=1.)
    if name=='rlvr_untrained':buyer=RLVRPaperUntrainedNoValidatorBuyer(**kw)
    elif name=='direct_novalidator':buyer=DirectPromptNoValidatorBuyer(**kw)
    elif name=='cot_novalidator':
        buyer=CoTPromptBuyer(**kw);buyer.disable_action_validator=True
    elif name=='os5_full':
        class FullOS(OpponentSimulationBuyer):
            def _rollout_prompt(self,scenario,history,round_id,max_turns,candidate):
                # Preserve OS search, remove its 400-char history/1200-char
                # candidate truncations and strip the opponent's private Thought.
                base=super()._rollout_prompt(scenario,[],round_id,max_turns,candidate)
                base=base.replace('(no dialogue yet)',format_transcript(history,viewer_role='buyer'))
                base=base.replace(candidate['response'][:1200],candidate['response'])
                return base+f'\nProduct: {scenario.title}\nDescription: {scenario.description_or_default()}\nFeatures: {scenario.features_or_default()}\n'
        buyer=FullOS(**kw,candidate_offer_k=5)
    else:raise ValueError('Unknown formal arm '+name)
    return RoundBuyer(buyer,client)


class AuditedSeller:
    def __init__(self,client,persona):
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RegulatedLLMSeller
        self.client=client;self.inner=RegulatedLLMSeller(client,4000,.7,1.,persona);self.events=[]

    def act(self,**kwargs):
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action
        self.client.context['round']=kwargs['round_id']
        parsed,raw=self.inner.act(**kwargs)
        original=parse_action('seller',self.client.last_raw);cost=kwargs['scenario'].seller_cost
        self.events.append(dict(round=kwargs['round_id'],raw=original.to_dict(),regulated=parsed.to_dict(),
            changed=(original.action,original.price,original.valid)!=(parsed.action,parsed.price,parsed.valid),
            raw_loss_accept=original.action=='accept' and original.price is not None and original.price<cost-1e-9,
            raw_loss_offer=original.action=='offer' and original.price is not None and original.price<cost-1e-9))
        return parsed,raw


def scenario_from_row(row):
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario
    keys=RLVRScenario.__dataclass_fields__
    return RLVRScenario(**{k:v for k,v in row.items() if k in keys})


def execute(job,row,config,ledger,ownership):
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import run_episode
    os.environ['NEGOTIATION_REDACT_PRIVATE_THOUGHT']='1'
    ctx=dict(campaign_seed=config['campaign_seed'],item=job['item'],persona=job['persona'],rollout=job['rollout'])
    buyer=FullClient(ledger,config['models'][job['model']],dict(ctx,role='buyer'),ownership)
    seller=FullClient(ledger,config['models']['seller'],dict(ctx,role='seller'),ownership)
    opponent=AuditedSeller(seller,job['persona']);started=time.monotonic()
    record=dict(job=job,protocol='rlvr_full_v1',result_label='DEVELOPMENT_PROVISIONAL')
    try:
        ep=run_episode(variant=job['arm'],scenario=scenario_from_row(row),rollout=job['rollout'],
                       buyer=make_buyer(job['arm'],buyer),seller=opponent,max_turns=6)
        record.update(execution='complete',episode=asdict(ep))
    except Exception as exc:
        record.update(execution='infrastructure_or_code_error',error_type=type(exc).__name__,error=str(exc))
    record.update(buyer_calls=buyer.stats,seller_calls=seller.stats,seller_guard_events=opponent.events,
                  wall_seconds=time.monotonic()-started)
    return record
