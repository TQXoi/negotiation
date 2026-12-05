"""Bounded local inference, request-identity cache and a persistent call ledger.

No automatic retries. A timeout reserves its full output allowance because the
server may still be computing. No existing/unowned model endpoint is accepted.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import urllib.request
from urllib.parse import urlparse


class BudgetExceeded(RuntimeError):pass
class ModelFailure(RuntimeError):pass


def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def seed_for(*parts):return int(digest(parts)[:8],16)%2147483647


@dataclass
class Limits:
    calls: int = 2600
    reserved_tokens: int = 14000000
    output_tokens: int = 2000000
    input_tokens_per_call: int = 6144
    timeout: float = 120.


class Ledger:
    def __init__(self,path,limits):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.limits=limits;self.condition=threading.Condition()
        with self.db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS requests (key TEXT PRIMARY KEY,status TEXT,prompt_bound INTEGER,output_cap INTEGER,body TEXT,response TEXT,elapsed REAL,error TEXT)')
            # The arena holds an exclusive process lock. Pending from a prior crashed run is
            # conservatively counted and requires explicit investigation, never free retried.
            db.execute("UPDATE requests SET status='error',error='interrupted request; budget retained' WHERE status='pending'")

    def db(self):return sqlite3.connect(self.path,timeout=30)

    def invoke(self,key,body,prompt_bound,output_cap,perform):
        with self.condition:
            while True:
                with self.db() as db:
                    row=db.execute('SELECT status,response,error FROM requests WHERE key=?',(key,)).fetchone()
                    if row and row[0]=='done':return json.loads(row[1]),True
                    if row and row[0]=='error':raise ModelFailure('Previously failed request: '+str(row[2]))
                    if row:self.condition.wait(timeout=.2);continue
                    db.execute('BEGIN IMMEDIATE')
                    n,t,o=db.execute('SELECT COUNT(*),COALESCE(SUM(prompt_bound+output_cap),0),COALESCE(SUM(output_cap),0) FROM requests').fetchone()
                    if n+1>self.limits.calls or t+prompt_bound+output_cap>self.limits.reserved_tokens or o+output_cap>self.limits.output_tokens:
                        raise BudgetExceeded('Persistent request/token reservation cap reached')
                    db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)',(key,'pending',prompt_bound,output_cap,json.dumps(body,ensure_ascii=False),None,0,None))
                break
        started=time.monotonic()
        try:
            response=perform()
            with self.db() as db:db.execute("UPDATE requests SET status='done',response=?,elapsed=? WHERE key=?",(json.dumps(response),time.monotonic()-started,key))
        except Exception as exc:
            with self.db() as db:db.execute("UPDATE requests SET status='error',error=?,elapsed=? WHERE key=?",(str(exc),time.monotonic()-started,key))
            raise ModelFailure(str(exc)) from exc
        finally:
            with self.condition:self.condition.notify_all()
        return response,False

    def summary(self):
        with self.db() as db:
            rows=db.execute('SELECT status,prompt_bound,output_cap,response FROM requests').fetchall()
        input_used=output_used=0
        for _,_,_,r in rows:
            u=json.loads(r).get('usage',{}) if r else {}
            input_used+=u.get('prompt_tokens',0);output_used+=u.get('completion_tokens',0)
        return dict(physical_requests=len(rows),errors=sum(r[0]=='error' for r in rows),
                    reserved_tokens=sum(r[1]+r[2] for r in rows),reserved_output_tokens=sum(r[2] for r in rows),
                    reported_input_tokens=input_used,reported_output_tokens=output_used)


def validate_owned_endpoint(profile,manifest):
    u=urlparse(profile['endpoint'])
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost') or u.username or u.password:
        raise ValueError('Only owned loopback model services are enabled in Phase 1')
    if manifest.get('purpose')!='slm-harness-phase1' or manifest.get('status')!='ready':raise ValueError('Need ready owned-server manifest')
    matches=[s for s in manifest['servers'] if s['endpoint']==profile['endpoint'] and s['served_model']==profile['model']]
    if len(matches)!=1 or not matches[0].get('model_fingerprint'):raise ValueError('Endpoint/model absent from owned-server manifest')
    return matches[0]


class Client:
    def __init__(self,ledger,profile,context,backend='mock',ownership=None):
        self.ledger=ledger;self.profile=profile;self.context=context;self.backend=backend;self.stats=[]
        self.seed_context=tuple(context[k] for k in ('campaign_seed','item','persona','rollout'))
        if backend=='live':
            self.server=validate_owned_endpoint(profile,ownership)
        else:self.server=dict(model_fingerprint='mock-v1')

    def ask(self,task,data,*,temperature=0.,max_tokens=384,slot=0):
        from .prompts import INSTRUCTIONS
        prompt=json.dumps(dict(task=task,data=data),ensure_ascii=False,separators=(',',':'),allow_nan=False)
        return self.complete(INSTRUCTIONS[task],prompt,temperature,max_tokens,task,slot)

    def complete(self,system,prompt,temperature,max_tokens,task,slot=0):
        # Byte count plus 512 reserved chat-template tokens is conservative for the
        # pinned Qwen byte-level tokenizers. Report it as a bound, not measured usage.
        bound=len(system.encode())+len(prompt.encode())+512
        if bound>self.ledger.limits.input_tokens_per_call:raise BudgetExceeded(f'Context bound {bound} > cap')
        if not 0<max_tokens<=1024:raise ValueError('Per-call output cap must be 1..1024')
        body=dict(model=self.profile['model'],messages=[dict(role='system',content=system),dict(role='user',content=prompt)],
                  temperature=temperature,top_p=1.,max_tokens=max_tokens,
                  seed=seed_for(*self.seed_context,self.context.get('round',0),task,slot))
        if self.profile.get('disable_thinking'):body['chat_template_kwargs']={'enable_thinking':False}
        key=digest(dict(backend=self.backend,endpoint=self.profile['endpoint'],fingerprint=self.server['model_fingerprint'],request=body))
        def perform():
            if self.backend=='mock':
                from .mock import respond
                answer=respond(task,prompt)
                return dict(choices=[dict(message=dict(content=answer),finish_reason='stop')],usage=dict(prompt_tokens=bound//4,completion_tokens=max(1,len(answer)//4)))
            req=urllib.request.Request(self.profile['endpoint'].rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),
                                       headers={'Content-Type':'application/json','Authorization':'Bearer EMPTY'})
            with urllib.request.urlopen(req,timeout=self.ledger.limits.timeout) as response:result=json.load(response)
            if not result.get('choices'):raise ModelFailure('Empty choices')
            return result
        started=time.monotonic()
        response,hit=self.ledger.invoke(key,body,bound,max_tokens,perform)
        choice=response['choices'][0];content=choice.get('message',{}).get('content')
        self.stats.append(dict(task=task,key=key,cache_hit=hit,usage=response.get('usage',{}),finish_reason=choice.get('finish_reason'),input_bound=bound,wall_seconds=time.monotonic()-started))
        if response.get('usage',{}).get('prompt_tokens',0)>self.ledger.limits.input_tokens_per_call:raise ModelFailure('Server reports context above configured cap')
        if choice.get('finish_reason')=='length':raise ModelFailure('Output truncated; no silent parser fallback')
        if not isinstance(content,str) or not content.strip():raise ModelFailure('Empty model content')
        return content

    def generate(self,prompt,temperature=.7,top_p=1.,max_tokens=512):
        # Compatibility for the existing seller and selected baseline APIs.
        return self.complete('Follow the negotiation protocol. Return only the requested message.',prompt,temperature,min(max_tokens,1024),'seller')
