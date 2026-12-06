"""User-authorized sequential evaluation with owned services and durable progress.

No architecture is eliminated or language evidence added. P0 chooses only the
shared narrator and counter option using declared, exploratory Dev16 criteria.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .campaign import git_revision,run,protect_archive
from .data import atomic_json,immutable_json
from .monitor import snapshot_campaign
from .runner import run_lock


def stage_records(out,stage,revision):
    folder=Path(out)/stage;m=json.loads((folder/'manifest.json').read_text())
    if m['git_commit']!=revision:raise ValueError('Stage source revision mismatch')
    result=[]
    for j in m['jobs']:
        p=folder/'episodes'/f"{j['job_id']}.json"
        if not p.exists():raise ValueError('Incomplete stage '+stage)
        r=json.loads(p.read_text())
        if r['job']!=j or r['execution']!='complete' or r.get('campaign_stop_trigger'):
            raise ValueError('Failed stage '+stage)
        result.append(r)
    return result


def choose_controls(records,field):
    """Equal model/persona mean reward; fallback fraction and fixed order break ties."""
    groups=defaultdict(lambda:defaultdict(list));traces=defaultdict(list)
    for r in records:
        j=r['job'];key=j[field];groups[key][j['model'],j['persona']].append(r['episode']['reward'])
        traces[key].extend(t for t in r['episode'].get('framework_trace',[]) if 'generator_problems' in t)
    metrics={k:dict(reward=sum(sum(v)/len(v) for v in cells.values())/len(cells),
        fallback_rate=sum(bool(t['generator_problems']) for t in traces[k])/len(traces[k]) if traces[k] else 0.)
        for k,cells in groups.items()}
    if field=='narrator_mode':
        preference=['natural_t10','firm_t03','minimal']
        if set(metrics)!=set(preference):raise ValueError('Incomplete narrator comparisons')
        selected=max(preference,key=lambda k:(metrics[k]['reward'],-metrics[k]['fallback_rate'],-preference.index(k)))
    else:
        if set(metrics)!={'p0_h1','p0_h6','p0_h6_counter'}:raise ValueError('Incomplete planner comparisons')
        selected=metrics['p0_h6_counter']['reward']>metrics['p0_h6']['reward']
    return dict(selected=selected,metrics=metrics,
        rule='Exploratory Dev16 shared-control choice; equal model/persona mean reward. Narrator ties: lower fallback, then natural/firm/minimal. Counter option on only if H6+counter mean exceeds H6. No architecture elimination.')


def fusion_health(records):
    """Dev16 preregistered gates, per AB arm/model; no averaging away a failure."""
    groups=defaultdict(list)
    for record in records:
        j=record['job'];groups[j['arm'],j['model']].append(record)
    base=groups.get(('a_cap','deterministic_buyer'),[])
    baseline=sum(r['episode']['reward'] for r in base)/len(base) if base else None
    proposal=[];forced_walks=0;details={}
    for (arm,model),rows in groups.items():
        traces=[t for r in rows for t in r['episode'].get('framework_trace',[])]
        if arm!='a_cap':forced_walks+=sum(t.get('decision_source') in ('cap_exhausted','protocol_no_feasible_action') for t in traces)
        if model=='buyer30':proposal.extend(t for t in traces if t.get('proposal_called'))
        if arm.startswith('ab_'):
            turns=[t for t in traces if 'material_adjustment' in t]
            rate=sum(t['material_adjustment'] for t in turns)/len(turns) if turns else 0.
            reward=sum(r['episode']['reward'] for r in rows)/len(rows)
            details[arm+'/'+model]=dict(turns=len(turns),material_adjustment_rate=rate,reward=reward,
                gate_pass=bool(turns and rate>=.30 and baseline is not None and reward>=baseline))
    failure=sum(bool(t.get('proposal_parse_error')) for t in proposal)/len(proposal) if proposal else None
    expected={'ab_trust_num/deterministic_buyer'}|{a+'/'+m for a in ('ab_slm_read','ab_slm_read_prop','ab_slm_full') for m in ('buyer','buyer30')}
    passed=forced_walks==0 and failure is not None and failure<.02 and set(details)==expected and all(d['gate_pass'] for d in details.values())
    return dict(gate_pass=passed,forced_cap_walks=forced_walks,proposal30_calls=len(proposal),proposal30_failure_rate=failure,
        a_cap_reward=baseline,arms=details,material_rule='Different action kind OR >= 0.01B price change versus A-cap evaluated at the SAME public state; not a paired trajectory effect.')


def validate_dev16_gate(path,revision):
    if not path:raise ValueError('Completed Dev16 evidence required')
    records=stage_records(path,'dev16',revision)
    result=fusion_health(records)
    if not result['gate_pass']:raise ValueError('Dev16 health gate failed; Dev62 is blocked')
    return result


def offline(out):
    from .fusion_audit import audit
    protect_archive(out);out=Path(out);folder=out/'offline';folder.mkdir(parents=True,exist_ok=True)
    tests=subprocess.run([sys.executable,'-m','pytest','experiments/slm_harness/tests','-q'],capture_output=True,text=True)
    (folder/'pytest.txt').write_text(tests.stdout+'\n'+tests.stderr)
    result=audit(folder)
    result['tests']=dict(passed=tests.returncode==0,returncode=tests.returncode,log=str(folder/'pytest.txt'))
    result['gate_pass']=result['mechanism_gate_pass'] and result['tests']['passed']
    atomic_json(folder/'offline_audit.json',result)
    return result


def execute(config_path,out,gpus,dashboard_port,review,selected_stage='dev16'):
    """Requires a human-supplied exact-commit review; never writes authorization."""
    from .campaign import apply_review
    from .report import write as write_report
    out=Path(out).resolve();protect_archive(out);revision=git_revision(require_clean=True)
    config_path=Path(config_path).resolve();config=json.loads(config_path.read_text())
    if config.get('protocol')!='slm_ab_fusion_v1':raise ValueError('Use archived Git tag to reproduce old pipeline')
    if not review:raise ValueError('A human-reviewed decision file is required; no experiments authorized by code generation')
    review=Path(review).resolve();decision=json.loads(review.read_text())
    apply_review(config,review,selected_stage)  # Check ALL gates before allocating any GPU.
    service=None;dashboard=None;done=threading.Event()
    def status(state,stage,**extra):
        atomic_json(out/'pipeline_status.json',dict(state=state,stage=stage,pid=os.getpid(),git_commit=revision,**extra))
    def refresh():
        while not done.is_set():
            try:snapshot_campaign(out)
            except Exception as exc:atomic_json(out/'monitor_error.json',dict(error=str(exc)))
            done.wait(60)
    def check():
        if (out/'STOP').exists():raise RuntimeError('User STOP requested')
        if git_revision(require_clean=True)!=revision:raise RuntimeError('Source changed during evaluation')
    with run_lock(out):
        immutable_json(out/'pipeline_manifest.json',dict(git_commit=revision,config=config,gpus=gpus,
            new_episodes=5616,total_records=6084,review=decision))
        status('starting_services',selected_stage)
        watcher=threading.Thread(target=refresh,daemon=True);watcher.start()
        try:
            with (out/'services_supervisor.log').open('ab') as log:
                service=subprocess.Popen([sys.executable,'-m','experiments.slm_harness.serve','--config',str(config_path),
                    '--out',str(out),'--stage',selected_stage,'--gpus',','.join(map(str,gpus)),
                    '--review',str(review),'--execute'],stdout=log,stderr=subprocess.STDOUT)
            with (out/'dashboard_server.log').open('ab') as log:
                dashboard=subprocess.Popen([sys.executable,'tools/experiment_dashboard/server.py','--run',str(out),
                    '--port',str(dashboard_port)],stdout=log,stderr=subprocess.STDOUT)
            atomic_json(out/'processes.json',dict(pipeline=os.getpid(),service=service.pid,dashboard=dashboard.pid,dashboard_port=dashboard_port))
            stages=[selected_stage]
            # Future automatic continuation only if the human explicitly approved both stages.
            if selected_stage=='dev16' and 'dev62' in decision.get('approved_stages',[]):stages.append('dev62')
            for stage in stages:
                if stage=='dev62':
                    check();health=validate_dev16_gate(out,revision);atomic_json(out/'dev16_health.json',health)
                    decision['dev16_evidence']=str(out)
                    review=out/'effective_review.json';atomic_json(review,decision)
                for rollout in (1,2):
                    check();status('running',stage,rollouts=rollout)
                    run(config_path,out,stage,rollout,review)
                    st=json.loads((out/stage/'campaign_status.json').read_text())
                    if st['state']!='complete':raise RuntimeError(f'{stage} stopped: {st.get("reason")}')
                    write_report(out,out/'report',pdf=False)
                stage_records(out,stage,revision)
                if stage=='dev16':atomic_json(out/'dev16_health.json',fusion_health(stage_records(out,stage,revision)))
            # Keep publication dependencies out of all pinned inference runtimes.
            pdfenv=dict(os.environ,PYTHONPATH='/tmp/bpg_pdf_deps_20261203:'+str(Path.cwd()))
            rendered=subprocess.run([sys.executable,'-m','experiments.slm_harness.report','--out',str(out),
                '--report-dir',str(out/'report'),'--pdf'],env=pdfenv,capture_output=True,text=True)
            if rendered.returncode:
                atomic_json(out/'report/pdf_pending.json',dict(returncode=rendered.returncode,error=rendered.stderr[-4000:]))
            status('complete',stages[-1],reason='Only reviewed development stages completed. First128 remains blocked.')
        except BaseException as exc:
            status('stopped' if (out/'STOP').exists() else 'failed',selected_stage,reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            done.set();watcher.join(timeout=5)
            if service is not None and service.poll() is None:
                service.terminate()
                try:service.wait(timeout=60)
                except subprocess.TimeoutExpired:pass
            snapshot_campaign(out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiments/slm_harness/configs/ab_fusion.json')
    p.add_argument('--out',default='runs/slm_harness/ab_fusion_20261206');p.add_argument('--gpus')
    p.add_argument('--stage',choices=['offline','dev16','dev62'],default='offline')
    p.add_argument('--review');p.add_argument('--dashboard-port',type=int,default=18747);p.add_argument('--execute',action='store_true');a=p.parse_args()
    protect_archive(a.out)
    if a.stage=='offline':
        result=offline(a.out);print(json.dumps(dict(gpu_calls=0,gate_pass=result['gate_pass'],matrix=result['matrix']),indent=2));return
    if not a.execute:
        from .campaign import plan
        m,_=plan(json.loads(Path(a.config).read_text()),a.stage)
        print(json.dumps(dict(stage=a.stage,records=len(m['jobs']),new=sum(j['arm']!='a_cap' for j in m['jobs']),gpu_calls=0),indent=2));return
    if not a.gpus or not a.review:p.error('Live execution requires --gpus and --review')
    def stop(signum,frame):raise KeyboardInterrupt('Pipeline interrupted')
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
    execute(a.config,a.out,tuple(map(int,a.gpus.split(','))),a.dashboard_port,a.review,a.stage)


if __name__=='__main__':main()
