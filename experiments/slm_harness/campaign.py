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
import subprocess
import time
from .data import ROOT,atomic_json,immutable_json,source_hashes,split_plan
from .formal import NARRATOR_MODES,execute
from .agent import ARMS,P0_ARMS,FUSION_ARMS,DETERMINISTIC_ARMS,protocol_arms
from .runner import run_lock,verify_servers
from .transport import Ledger,Limits,digest


def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def model_queues(jobs):
    return {m:iter([j for j in jobs if j['model']==m]) for m in dict.fromkeys(j['model'] for j in jobs)}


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


def git_revision(require_clean=False):
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if require_clean:
        dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=ROOT,text=True)
        if dirty.strip():raise ValueError('Freeze a clean Git working tree before live execution')
    return revision


def plan(config,stage=None):
    if config.get('protocol') not in ('slm_dev78_v1','slm_ab_fusion_v1','slm_ab_unified_v1'):raise ValueError('Unknown formal protocol')
    fusion=config['protocol'] in ('slm_ab_fusion_v1','slm_ab_unified_v1')
    arms,deterministic=protocol_arms(config['protocol'])
    if config['protocol']=='slm_ab_unified_v1' and (set(config['stages'])!={'dev62'} or stage not in (None,'dev62')):
        raise ValueError('Unified stage A permits only Dev62')
    names=[stage] if stage else list(config['stages']);all_jobs=[];rows={};splits={}
    revision=git_revision()
    for name in names:
        spec=config['stages'][name]
        chosen,split=split_plan(config,name);splits[name]=split
        for row in chosen:
            rows[str(row['item_id'])]=row
            for persona in config['personas']:
                for arm in spec['arms']:
                    if arm not in arms:raise ValueError('Unknown arm '+arm)
                    models=('deterministic_buyer',) if fusion and arm in deterministic else ('buyer','buyer30')
                    for model in models:
                        for rollout in range(spec['rollouts']):
                            modes=['natural_v3' if arm=='ab_unified_read_gen' else 'natural_v2' if arm=='ab_slm_full' else 'minimal'] if fusion else (NARRATOR_MODES if name=='narrator' else [config.get('narrator_mode')])
                            for mode in modes:
                                j=dict(stage=name,item=str(row['item_id']),persona=persona,rollout=rollout,arm=arm,model=model,narrator_mode=mode)
                                j['job_id']=digest(j)[:20];all_jobs.append(j)
    # Complete Direct then OG before the harness arms within each rollout.
    order={name:i for i,name in enumerate(arms if fusion else [*ARMS,*P0_ARMS])}
    all_jobs.sort(key=lambda j:(j['rollout'],j['stage'],order[j['arm']],j['item'],j['persona'],str(j['narrator_mode']),j['model']))
    namespace=digest(dict(git_commit=revision,protocol=config['protocol'],configuration=config))
    return dict(schema=2,protocol=config['protocol'],git_commit=revision,cache_namespace=namespace,
                config=config,stages=names,splits=splits,jobs=all_jobs,source_hashes=source_hashes(),
                fairness='Paired items and rollouts; shared locked narrator except Direct; logical compute reported separately.'),rows


def validate_p0_evidence(evidence,revision,mode,personas=None):
    """No inference from elapsed time or a boolean claim of success."""
    if not isinstance(evidence,dict):raise ValueError('p0_evidence must give narrator/planner/probes paths')
    for stage in ('narrator','planner'):
        folder=Path(evidence[stage]);m=json.loads((folder/'manifest.json').read_text())
        if m.get('git_commit')!=revision or m.get('stages')!=[stage]:raise ValueError('P0 evidence commit/stage mismatch')
        if personas is not None and m['config'].get('personas')!=personas:raise ValueError('P0 persona mismatch')
        if stage=='planner' and m['config']['narrator_mode']!=mode:raise ValueError('Planner tested another narrator')
        for job in m['jobs']:
            path=folder/'episodes'/f"{job['job_id']}.json"
            if not path.exists():raise ValueError('Incomplete P0 '+stage)
            record=json.loads(path.read_text())
            if record['execution']!='complete' or record.get('campaign_stop_trigger'):raise ValueError('Failed P0 '+stage)
    probe=json.loads(Path(evidence['probes']).read_text())
    if personas is not None and (probe.get('personas')!=personas or probe.get('narrator_mode')!=mode):
        raise ValueError('Probe persona/narrator mismatch')
    if probe.get('git_commit')!=revision or not probe.get('complete'):
        raise ValueError('Counterfactual probe evidence is incomplete')
    # The user requested completing all variants before selecting architectures.
    # Predictive improvement (gate_pass) remains reported, not a filter on testing B.


def apply_review(config,path,stage):
    decision=json.loads(Path(path).read_text())
    if decision.get('git_commit')!=git_revision(require_clean=True):raise ValueError('Review must name the exact clean Git commit')
    if stage not in decision.get('approved_stages',[]):raise ValueError('This stage has not been approved')
    if config.get('protocol')=='slm_ab_unified_v1':
        from .unified_audit import validate_offline_gate
        validate_offline_gate(decision.get('offline_evidence'),decision['git_commit'],config)
        if stage!='dev62':raise ValueError('Unified stage A permits only Dev62')
        return config
    if config.get('protocol')=='slm_ab_fusion_v1':
        from .fusion_audit import validate_offline_gate
        validate_offline_gate(decision.get('offline_evidence'),decision['git_commit'])
        if stage=='dev62':
            from .pipeline import validate_dev16_gate
            validate_dev16_gate(decision.get('dev16_evidence'),decision['git_commit'])
        return config
    if stage!='narrator':
        mode=decision.get('narrator_mode')
        if mode not in NARRATOR_MODES:raise ValueError('Review must lock one narrator mode')
        config=dict(config,narrator_mode=mode)
    if stage in ('dev16','dev62'):
        if type(decision.get('counter_option')) is not bool:raise ValueError('Review must lock counter_option after P0')
        if not decision.get('p0_evidence'):raise ValueError('Review must cite P0 evidence, not assume it passed')
        validate_p0_evidence(decision['p0_evidence'],decision['git_commit'],config['narrator_mode'],config['personas'])
        config=dict(config,counter_option=decision['counter_option'])
    return config


def protect_archive(out):
    target=Path(out).resolve()
    for name in ('rlvr_20261204','dev78_20261205','ab_fusion_20261206','ab_fusion_v2_20261206'):
        old=(ROOT/'runs/slm_harness'/name).resolve()
        if target==old or old in target.parents:raise ValueError('Historical archive is read-only')


def run(config_path,out,stage,rollouts=1,review=None):
    protect_archive(out)
    config=json.loads(Path(config_path).read_text())
    if not review:raise ValueError("Live execution requires a reviewed decision file")
    config=apply_review(config,review,stage)
    if not 1<=rollouts<=config["stages"][stage]["rollouts"]:raise ValueError("Invalid rollout count")
    out=Path(out).resolve()/stage
    with run_lock(out):
        manifest,rows=plan(config,stage);immutable_json(out/'manifest.json',manifest)
        config=dict(config,git_commit=manifest['git_commit'],cache_namespace=manifest['cache_namespace'])
        deadline=time.monotonic()+1200
        ownership=None
        while time.monotonic()<deadline:
            p=out.parent/'services/servers.json'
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
            jobs=[j for j in manifest['jobs'] if j['stage']==stage and j['rollout']<rollouts]
            pending=[]
            if rollouts>1:
                for j in jobs:
                    if j['rollout']!=0:continue
                    first=out/'episodes'/f"{j['job_id']}.json"
                    if not first.exists() or json.loads(first.read_text())['execution']!='complete':
                        raise ValueError('Complete and review rollout 1 before requesting rollout 2')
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
                    j=None if (out/'STOP').exists() or (out.parent/'STOP').exists() else next(queues[model],None)
                    if j:
                        if config.get('protocol')=='slm_ab_fusion_v1' and j['arm']=='a_cap':
                            from .fusion_audit import reuse_a_cap
                            active[pool.submit(reuse_a_cap,j,config)]=j
                        else:active[pool.submit(execute,j,rows[j['item']],config,ledger,ownership)]=j
                for model in queues:submit(model)
                status('running')
                while active:
                    if (out/'STOP').exists() or (out.parent/'STOP').exists():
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
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='experiments/slm_harness/configs/ab_fusion.json')
    p.add_argument('--out',default='runs/slm_harness/ab_fusion_v2_20261206')
    p.add_argument('--stage',required=True,choices=['narrator','planner','dev16','dev62'])
    p.add_argument('--rollouts',type=int,default=1,help='Cumulative prefix; 2 resumes and adds rollout 2')
    p.add_argument('--execute',action='store_true');p.add_argument('--plan-only',action='store_true')
    p.add_argument('--review',help='Explicit review decision tied to the clean commit')
    a=p.parse_args()
    protect_archive(a.out)
    if not a.execute or a.plan_only:
        m,_=plan(json.loads(Path(a.config).read_text()),a.stage)
        selected=[j for j in m['jobs'] if j['rollout']<a.rollouts]
        print(json.dumps(dict(git_commit=m['git_commit'],stage=a.stage,episodes=len(selected),full_episodes=len(m['jobs']),gpu_calls=0),indent=2));return
    try:run(a.config,a.out,a.stage,a.rollouts,a.review)
    except Exception as exc:
        atomic_json(Path(a.out)/a.stage/'campaign_failure.json',dict(time=now(),type=type(exc).__name__,error=str(exc)));raise
    finally:
        if not (Path(a.out)/'KEEP_SERVICES').exists():release_owned_services(a.out)


if __name__=='__main__':main()
