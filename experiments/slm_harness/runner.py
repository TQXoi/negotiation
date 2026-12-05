"""Immutable, paired, budgeted experiment jobs. No real inference on import/plan."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from dataclasses import asdict, fields
import fcntl
import json
import os
from pathlib import Path
import threading
import time
import urllib.request
from .agent import ARMS, HarnessBuyer
from .core import public_talk
from .data import ROOT, atomic_json, immutable_json, source_hashes, split_plan
from .transport import Client, Ledger, Limits, digest, validate_owned_endpoint


@contextmanager
def run_lock(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with (out/'.arena.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another arena owns this output directory')
        yield


def buyer_call_bound(a,T):
    if a.policy=='os':return T*(2*a.k+1)
    if a.policy=='refine':return T*3
    if a.policy!='search':return T
    return T*(int(a.generator=='llm')+int(a.candidates!='structured')+int(a.response=='slm')+
              int(a.chooser!='ev'))+(T-1)*int(a.language!='none' and a.online)+int(a.prior=='self')


def buyer_output_bound(a,T):
    if a.policy=='os':return T*(a.k*(256+384)+192)
    if a.policy=='refine':return T*3*384
    if a.policy in ('direct','cot'):return T*384
    if a.policy!='search':return T*192
    return T*(192*int(a.generator=='llm')+320*int(a.candidates!='structured')+768*int(a.response=='slm')+
              96*int(a.chooser!='ev'))+160*(T-1)*int(a.language!='none' and a.online)+160*int(a.prior=='self')


def prepare(config,stage,backend):
    chosen,split=split_plan(config,stage);spec=config['stages'][stage]
    personas=spec.get('personas',config['personas']);T=config['max_turns']
    jobs=[]
    for row in chosen:
        for persona in personas:
            for rollout in range(spec['rollouts']):
                for name in spec['arms']:
                    if name not in ARMS:raise ValueError('Unknown arm '+name)
                    j=dict(item=str(row['item_id']),persona=persona,rollout=rollout,arm=name)
                    j['job_id']=digest(j)[:20];jobs.append(j)
    n=len(chosen)*len(personas)*spec['rollouts']
    calls={name:n*(buyer_call_bound(ARMS[name],T)+T) for name in spec['arms']}
    output=sum(n*(buyer_output_bound(ARMS[name],T)+T*512) for name in spec['arms'])
    manifest=dict(schema=1,backend=backend,config=config,stage=stage,split=split,jobs=jobs,
                  factors={name:asdict(ARMS[name]) for name in spec['arms']},source_hashes=source_hashes(),
                  upper_bounds=dict(episodes=len(jobs),calls_by_arm=calls,calls=sum(calls.values()),
                    output_tokens=output,reserved_tokens=sum(calls.values())*config['limits']['input_tokens_per_call']+output),
                  result_label='SYNTHETIC_PIPELINE_CHECK_NOT_RESEARCH' if backend=='mock' else 'DEVELOPMENT_EXPERIMENT')
    return manifest,{str(r['item_id']):r for r in chosen}


def verify_servers(config,ownership):
    for profile in config['models'].values():
        entry=validate_owned_endpoint(profile,ownership)
        os.kill(int(entry['pid']),0)
        # Check process identity to avoid accepting a stale manifest after PID reuse.
        proc=Path('/proc')/str(entry['pid'])
        if proc.stat().st_uid!=os.getuid():raise ValueError('Service process is not owned by this user')
        if (proc/'stat').read_text().split()[21]!=str(entry['start_ticks']):raise ValueError('Stale server process identity')
        req=urllib.request.Request(profile['endpoint'].rstrip('/')+'/models')
        with urllib.request.urlopen(req,timeout=10) as response:data=json.load(response)
        if profile['model'] not in {x['id'] for x in data['data']}:raise ValueError('Served model mismatch')
        if str(Path(profile['path']).resolve())!=entry['model_path']:raise ValueError('Weight path mismatch')


class PublicSeller:
    """Keep the existing regulated seller policy; remove private thoughts from history."""
    def __init__(self,client,persona):
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RegulatedLLMSeller
        self.client=client;self.inner=RegulatedLLMSeller(client,512,.7,1.,persona);self.guard_events=[]

    def act(self,*,scenario,history,round_id,max_turns):
        from dataclasses import replace
        clean=[]
        for i,row in enumerate(history):
            a=row['action'];kind=a['action'];tag={'offer':'BUY' if row['role']=='buyer' else 'SELL','accept':'DEAL','reject':'REJECT','walk_away':'QUIT'}.get(kind,'INVALID')
            talk=public_talk(row['message'])[:160] if i>=len(history)-4 else ''
            number=f" ${a['price']:.2f} (1x {scenario.item_id})" if a.get('price') is not None else ''
            message=f'Talk: {talk}\nAction: [{tag}]{number}'
            clean.append(dict(row,message=message,action=dict(a,raw=message)))
        self.client.context['round']=round_id
        parsed,raw=self.inner.act(scenario=scenario,history=clean,round_id=round_id,max_turns=max_turns)
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action
        with self.client.ledger.db() as db:
            saved=json.loads(db.execute('SELECT response FROM requests WHERE key=?',(self.client.stats[-1]['key'],)).fetchone()[0])
        original=parse_action('seller',saved['choices'][0]['message']['content'])
        self.guard_events.append(dict(round=round_id,changed=(original.action,original.price,original.valid)!=(parsed.action,parsed.price,parsed.valid),
                                      original_action=original.action,regulated_action=parsed.action))
        talk=public_talk(raw)[:500]
        action_line=next((line for line in reversed(raw.splitlines()) if line.strip().startswith('Action:')),'Action: [INVALID]')
        clean_raw=f'Talk: {talk}\n{action_line}'
        return replace(parsed,raw=clean_raw),clean_raw


def scenario_from_row(row):
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario
    # Explicit experiment protocol: both parties get the same short title, no rich description.
    return RLVRScenario(item_id=str(row['item_id']),title=str(row['title'])[:240],
                        buyer_budget=float(row['buyer_budget']),seller_cost=float(row['seller_cost']),
                        reference_price=float(row['reference_price']),category=row.get('category','general'),
                        codename=str(row['item_id']),description='',features='',quantity=1)


def execute_job(job,row,config,ledger,backend,ownership):
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import run_episode
    ctx=dict(campaign_seed=config['campaign_seed'],item=job['item'],persona=job['persona'],rollout=job['rollout'])
    buyer_client=Client(ledger,config['models']['buyer'],dict(ctx),backend,ownership)
    seller_client=Client(ledger,config['models']['seller'],dict(ctx),backend,ownership)
    started=time.monotonic()
    record=dict(job=job,backend=backend,result_label='MOCK_NOT_RESEARCH' if backend=='mock' else 'DEVELOPMENT')
    try:
        seller=PublicSeller(seller_client,job['persona'])
        ep=run_episode(variant=job['arm'],scenario=scenario_from_row(row),rollout=job['rollout'],
                       buyer=HarnessBuyer(job['arm'],buyer_client),seller=seller,max_turns=config['max_turns'])
        record.update(execution='complete',episode=asdict(ep),seller_guard_events=seller.guard_events)
    except Exception as exc:
        record.update(execution='infrastructure_or_code_error',error_type=type(exc).__name__,error=str(exc))
    record.update(buyer_calls=buyer_client.stats,seller_calls=seller_client.stats,wall_seconds=time.monotonic()-started)
    return record


def run(config,stage,backend,out,ownership=None):
    out=Path(out)
    with run_lock(out):
        manifest,rows=prepare(config,stage,backend)
        if backend=='live':
            for key in ('calls','reserved_tokens','output_tokens'):
                if manifest['upper_bounds'][key]>config['limits'][key]:
                    raise ValueError(f'Stage worst-case {key} exceeds the frozen budget; reduce stage or create an explicitly budgeted config before running')
            verify_servers(config,ownership)
        # Limits remain persistent across resume. Change a config only in a NEW output directory.
        immutable_json(out/'manifest.json',manifest)
        if backend=='live':immutable_json(out/'server_identity.json',ownership)
        ledger=Ledger(out/'requests.sqlite',Limits(**config['limits']))
        pending=[]
        for j in manifest['jobs']:
            path=out/'episodes'/f"{j['job_id']}.json"
            if path.exists():
                old=json.loads(path.read_text())
                if old['execution']!='complete':raise RuntimeError('Failed episode requires investigation; no automatic retry: '+str(path))
            else:pending.append(j)
        stop=False;it=iter(pending);completed=0
        with ThreadPoolExecutor(max_workers=config['concurrency']) as pool:
            running={}
            def submit():
                j=next(it,None)
                if j is not None:running[pool.submit(execute_job,j,rows[j['item']],config,ledger,backend,ownership)]=j
            for _ in range(config['concurrency']):submit()
            while running:
                done,_=wait(running,return_when=FIRST_COMPLETED)
                for future in done:
                    j=running.pop(future);record=future.result()
                    atomic_json(out/'episodes'/f"{j['job_id']}.json",record);completed+=1
                    if record['execution']!='complete':stop=True
                    print(json.dumps(dict(completed=completed,remaining=len(pending)-completed,arm=j['arm'],execution=record['execution']),ensure_ascii=False),flush=True)
                if not stop:
                    while len(running)<config['concurrency']:
                        size=len(running);submit()
                        if len(running)==size:break
        summary=dict(backend=backend,stopped_on_error=stop,ledger=ledger.summary(),expected_episodes=len(manifest['jobs']))
        atomic_json(out/'run_status.json',summary)
        return summary
