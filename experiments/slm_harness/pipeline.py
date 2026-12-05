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


def execute(config_path,out,gpus,dashboard_port):
    from .probes import run as run_probes
    from .report import write as write_report
    out=Path(out).resolve();protect_archive(out);revision=git_revision(require_clean=True)
    config_path=Path(config_path).resolve();config=json.loads(config_path.read_text())
    review=out/'execution_review.json';service=None;dashboard=None;done=threading.Event()
    def status(state,stage,**extra):
        atomic_json(out/'pipeline_status.json',dict(state=state,stage=stage,pid=os.getpid(),git_commit=revision,**extra))
    def refresh():
        while not done.is_set():
            try:snapshot_campaign(out)
            except Exception as exc:
                atomic_json(out/'monitor_error.json',dict(error=str(exc)))
            done.wait(60)
    def check():
        if (out/'STOP').exists():raise RuntimeError('User STOP requested')
        if git_revision(require_clean=True)!=revision:raise RuntimeError('Source changed during evaluation')
    def stage(name,rollouts=1):
        check();status('running',name,rollouts=rollouts)
        run(config_path,out,name,rollouts,review)
        s=json.loads((out/name/'campaign_status.json').read_text())
        if s['state']!='complete':raise RuntimeError(f'{name} stopped: {s.get("reason")}')
    decision=dict(git_commit=revision,approved_stages=['narrator','planner','probes','dev16','dev62'],
        authorization='User: add B-belief-proposal and complete these variants before selecting architecture or adding language evidence.',
        narrator_mode=None,counter_option=None,p0_evidence={k:str(out/k) for k in ('narrator','planner')})
    decision['p0_evidence']['probes']=str(out/'probes/summary.json')
    with run_lock(out):
        immutable_json(out/'pipeline_manifest.json',dict(git_commit=revision,config=config,gpus=gpus,
            main_episodes=10296,selection_rule='choose_controls in frozen pipeline.py',authorization=decision['authorization']))
        if review.exists():
            decision=json.loads(review.read_text())
            if decision['git_commit']!=revision:raise ValueError('Cannot resume another revision')
        else:atomic_json(review,decision)
        status('starting_services','narrator');snapshot_campaign(out)
        watcher=threading.Thread(target=refresh,daemon=True);watcher.start()
        try:
            log=(out/'services_supervisor.log').open('ab')
            service=subprocess.Popen([sys.executable,'-m','experiments.slm_harness.serve','--config',str(config_path),
                '--out',str(out),'--stage','narrator','--gpus',','.join(map(str,gpus)),
                '--review',str(review),'--execute'],stdout=log,stderr=subprocess.STDOUT)
            log.close()
            dashlog=(out/'dashboard_server.log').open('ab')
            dashboard=subprocess.Popen([sys.executable,'tools/experiment_dashboard/server.py','--run',str(out),
                '--port',str(dashboard_port)],stdout=dashlog,stderr=subprocess.STDOUT)
            dashlog.close()
            atomic_json(out/'processes.json',dict(pipeline=os.getpid(),service=service.pid,dashboard=dashboard.pid,dashboard_port=dashboard_port))
            deadline=time.monotonic()+1000
            while True:
                check()
                if service.poll() is not None:raise RuntimeError('Service startup failed; see services_supervisor.log')
                p=out/'services/servers.json'
                if p.exists() and json.loads(p.read_text()).get('status')=='ready':break
                if time.monotonic()>deadline:raise TimeoutError('Services not ready')
                time.sleep(2)
            stage('narrator')
            choice=choose_controls(stage_records(out,'narrator',revision),'narrator_mode')
            atomic_json(out/'narrator_choice.json',choice);decision['narrator_mode']=choice['selected'];atomic_json(review,decision)
            stage('planner')
            choice=choose_controls(stage_records(out,'planner',revision),'arm')
            atomic_json(out/'planner_choice.json',choice);decision['counter_option']=choice['selected'];atomic_json(review,decision)
            check();status('running','probes')
            run_probes(config_path,out/'narrator',out,review)
            probe=json.loads((out/'probes/summary.json').read_text())
            if not probe['complete']:raise RuntimeError('Incomplete probes')
            for name in ('dev16','dev62'):
                for rollout in (1,2):
                    stage(name,rollout)
                    write_report(out,out/'report',pdf=False)
                stage_records(out,name,revision)
            # PDF-only dependencies may contain a different NumPy: isolate them
            # from the experiment process and all pinned model runtimes.
            pdfenv=dict(os.environ,PYTHONPATH='/tmp/bpg_pdf_deps_20261203:'+str(Path.cwd()))
            result=subprocess.run([sys.executable,'-m','experiments.slm_harness.report','--out',str(out),
                '--report-dir',str(out/'report'),'--pdf'],env=pdfenv,capture_output=True,text=True)
            if result.returncode:
                atomic_json(out/'report/pdf_pending.json',dict(reason=result.stderr[-4000:],returncode=result.returncode))
            status('complete','dev62',reason='All eleven variants complete; architecture and language-belief decisions deferred to trajectory review.')
        except BaseException as exc:
            status('stopped' if (out/'STOP').exists() else 'failed',
                json.loads((out/'pipeline_status.json').read_text()).get('stage','narrator'),reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            done.set();watcher.join(timeout=5)
            if service is not None and service.poll() is None:
                service.terminate()
                try:service.wait(timeout=60)
                except subprocess.TimeoutExpired:pass  # Never kill unrelated processes.
            snapshot_campaign(out)
            # Keep the read-only dashboard available after GPU services are released.
            if dashboard is not None and dashboard.poll() is not None:
                atomic_json(out/'dashboard_unavailable.json',dict(returncode=dashboard.returncode))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiments/slm_harness/configs/dev78.json')
    p.add_argument('--out',default='runs/slm_harness/dev78_20261205');p.add_argument('--gpus',required=True)
    p.add_argument('--dashboard-port',type=int,default=18746);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:p.error('Pipeline requires explicit --execute; use the campaign CLI for offline plans')
    def stop(signum,frame):raise KeyboardInterrupt('Pipeline interrupted')
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
    execute(a.config,a.out,tuple(map(int,a.gpus.split(','))),a.dashboard_port)


if __name__=='__main__':main()
