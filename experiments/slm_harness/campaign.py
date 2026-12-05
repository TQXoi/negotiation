"""Baseline-first bounded campaign with immutable manifests and live job state."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import signal
import time
from .data import ROOT,atomic_json,immutable_json,source_hashes,split_plan
from .formal import BASELINES,CURVES,SEARCH,execute
from .runner import run_lock,verify_servers
from .transport import Ledger,Limits,digest


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def model_queues(jobs):
    return {m:iter([j for j in jobs if j['model']==m]) for m in ('buyer','buyer30')}


def classify_record(record):
    """Record output-cap events separately; only actual failures stop a campaign."""
    events=[]
    for role in ('buyer','seller'):
        for call in record.get(role+'_calls',[]):
            if call.get('finish_reason')=='length':
                events.append(dict(role=role,**{k:call.get(k) for k in
                    ('key','task','round','cache_hit','max_tokens','usage')}))
    record['output_budget']=dict(truncated_calls=len(events),events=events,
        handling='evaluate_partial_output_with_existing_method_parser_and_validator; no_cap_retry; retain_in_main_metrics')
    reasons=[]
    if record['execution']!='complete':
        reasons.append('execution_error: '+record.get('error_type','unknown')+': '+record.get('error',''))
    ep=record.get('episode',{})
    if ep.get('status')=='deal' and ep['final_price']<ep['scenario']['seller_cost']-1e-9:
        reasons.append('seller_loss_invariant')
    record['campaign_stop_trigger']=bool(reasons)
    record['campaign_stop_reasons']=reasons
    return reasons


def release_owned_services(out):
    """Release only the supervisor whose PID and start time we recorded."""
    p=Path(out)/'service_owner_identity.json'
    if not p.exists():return
    identity=json.loads(p.read_text());proc=Path('/proc')/str(identity['pid'])
    try:
        if proc.stat().st_uid!=os.getuid():return
        if (proc/'stat').read_text().split()[21]!=identity['start_ticks']:return
        if b'experiments.slm_harness.serve' not in (proc/'cmdline').read_bytes():return
        os.kill(identity['pid'],signal.SIGTERM)
    except ProcessLookupError:pass
    except FileNotFoundError:pass


def plan(config):
    stages=[(name,spec['items'],spec['arms']) for name,spec in config['stages'].items()]
    if [s[0] for s in stages][:2]!=['baseline_smoke','baseline_dev16']:raise ValueError('Baseline stages must run first')
    if any(spec.get('rollouts')!=1 for spec in config['stages'].values()):raise ValueError('This first development batch uses one rollout')
    all_jobs=[];rows={};splits={}
    for stage,_,arms in stages:
        chosen,split=split_plan(config,stage);splits[stage]=split
        for row in chosen:
            rows[str(row['item_id'])]=row
            for persona in ('neutral','unyielding'):
                for name in arms:
                    for model in ('buyer','buyer30'):
                        j=dict(stage=stage,item=str(row['item_id']),persona=persona,rollout=0,arm=name,model=model)
                        j['job_id']=digest(j)[:20];all_jobs.append(j)
    sources=source_hashes()
    for folder in ('Simple_Env/buyer','Simple_Env/environment'):
        for p in sorted((ROOT/folder).glob('*.py')):sources[str(p.relative_to(ROOT))]=__import__('hashlib').sha256(p.read_bytes()).hexdigest()
    return dict(schema=1,protocol='rlvr_full_v1',config=config,stages=[s[0] for s in stages],splits=splits,jobs=all_jobs,
                source_hashes=sources,baseline_notes=dict(og='uniform parameters and shared full-context narrator; not historical OG v2',
                os='full context adaptation, inherited validator, simulated trajectory temperature 0.2',
                prompt='RLVR/Direct/CoT without action validator'),
                fairness='Same scenarios, seller, public information, narrator for A/B, generation ceilings; report all compute.'),rows


def run(config_path,out):
    out=Path(out).resolve();config=json.loads(Path(config_path).read_text())
    with run_lock(out):
        manifest,rows=plan(config);immutable_json(out/'manifest.json',manifest)
        deadline=time.monotonic()+1200
        ownership=None
        while time.monotonic()<deadline:
            p=out/'services/servers.json'
            if p.exists():
                ownership=json.loads(p.read_text())
                if ownership.get('status')=='stopped':raise RuntimeError('Owned services stopped during startup')
                if ownership.get('status')=='ready':break
            time.sleep(2)
        else:raise TimeoutError('Owned services not ready')
        verify_servers(config,ownership)
        ledger=Ledger(out/'requests.sqlite',Limits(**config['limits']))
        started=now();stop=False;stop_reasons=[]
        for stage in manifest['stages']:
            jobs=[j for j in manifest['jobs'] if j['stage']==stage]
            pending=[]
            for j in jobs:
                path=out/'episodes'/f"{j['job_id']}.json"
                if path.exists():
                    if json.loads(path.read_text())['execution']!='complete':raise RuntimeError('Existing failed job needs explicit audit')
                else:pending.append(j)
            # One serial job stream per buyer model; shared seller sees at most
            # two in-flight generations. No simultaneous callers to one buyer.
            queues=model_queues(pending)
            active={};finished=len(jobs)-len(pending)
            def status(state,reason=None):
                atomic_json(out/'campaign_status.json',dict(state=state,stage=stage,started=started,updated=now(),
                    stage_completed=finished,stage_expected=len(jobs),active_jobs=list(active.values()),reason=reason,pid=os.getpid()))
            with ThreadPoolExecutor(max_workers=2) as pool:
                def submit(model):
                    j=next(queues[model],None)
                    if j:active[pool.submit(execute,j,rows[j['item']],config,ledger,ownership)]=j
                for model in queues:submit(model)
                status('running')
                while active:
                    if (out/'STOP').exists():
                        stop=True
                        if 'user_stop_file' not in stop_reasons:stop_reasons.append('user_stop_file')
                    done,_=wait(active,timeout=15,return_when=FIRST_COMPLETED)
                    for future in done:
                        j=active.pop(future);record=future.result()
                        record['completed_at']=now();reasons=classify_record(record)
                        if reasons:
                            stop=True;stop_reasons.extend(f"{j['job_id']}: {reason}" for reason in reasons)
                        atomic_json(out/'episodes'/f"{j['job_id']}.json",record);finished+=1
                        ep=record.get('episode',{})
                        print(json.dumps(dict(time=now(),stage=stage,model=j['model'],arm=j['arm'],item=j['item'],persona=j['persona'],
                            execution=record['execution'],reward=ep.get('reward'),status=ep.get('status'),stage_completed=finished,
                            truncated_calls=record['output_budget']['truncated_calls'],stop_reasons=reasons),ensure_ascii=False),flush=True)
                        if not stop:submit(j['model'])
                    status('draining' if stop else 'running')
            if stop:
                status('stopped','; '.join(stop_reasons))
                break
            status('stage_complete')
        if not stop:status('complete')
        atomic_json(out/'ledger_summary.json',ledger.summary())


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--plan-only',action='store_true');a=p.parse_args()
    if a.plan_only:
        m,_=plan(json.loads(Path(a.config).read_text()));print(json.dumps(dict(episodes=len(m['jobs']),stages={s:sum(j['stage']==s for j in m['jobs']) for s in m['stages']}),indent=2));return
    try:run(a.config,a.out)
    except Exception as exc:
        atomic_json(Path(a.out)/'campaign_failure.json',dict(time=now(),type=type(exc).__name__,error=str(exc)));raise
    finally:
        # User can leave KEEP_SERVICES during an explicit audited restart.
        if not (Path(a.out)/'KEEP_SERVICES').exists():release_owned_services(a.out)


if __name__=='__main__':main()
