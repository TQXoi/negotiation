"""Bounded second research stage: single-dialogue learning, no offline fitting.
Waits for first diagnosis campaign and preserves existing 30B priority.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

import run_ap_research_20261103 as run

FIRST = run.OUT
run.OUT = run.ROOT / 'runs/ap_online_particles_20261103'
run.REPORT = run.ROOT / 'docs/shared/2026-11-03_BPG单局响应学习_持续更新_CN.md'
OUT = run.OUT
ARMS = ['context', 'og_context', 'online']


def job(phase, arm, seed, block, smoke=False):
    j = run.job(phase, arm, seed, block, smoke)
    if arm == 'online':
        j['argv'][1] = str(run.ROOT / 'tools/agenticpay_online_particles_repro_20261103.py')
        j['env'].pop('AP_RESEARCH_VARIANT', None)
        j['env'].pop('AP_RESEARCH_OPENING', None)
    return j


def first_running():
    p=FIRST/'status.json'
    if not p.exists():return True
    status=json.loads(p.read_text())
    if status['stage'] not in ('complete','needs_attention'):return True
    stat=Path('/proc')/str(status['pid'])/'stat'
    return stat.exists() and stat.read_text().split(') ')[1][0] != 'Z'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=dict(json.loads((run.ROOT/'configs/wrapup_focus_20261102/plan.json').read_text())['sources'])
    files=[Path(__file__),run.ROOT/'framework/ap_online_particles_20261103.py',
           run.ROOT/'framework/ap_research_20261103.py',run.ROOT/'tools/agenticpay_online_particles_repro_20261103.py',
           run.ROOT/'tools/agenticpay_research_repro_20261103.py',run.ROOT/'tools/run_ap_research_20261103.py',
           run.ROOT/'tools/run_ap_adapter_followups_20261102.py',run.ROOT/'tools/resume_ap_multproduct_20261102.py']
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    smoke=[job('smoke','online',202611035,'single_buyer_multi_product',True)]
    development=[job('development',a,202611035,b) for a in ARMS for b in run.BLOCKS]
    confirmation=[job('confirmation',a,seed,b) for seed in [202611036,202611037] for a in ARMS for b in run.BLOCKS]
    transfer=[job('transfer',a,202611038,'unseen_seller') for a in ARMS]
    manifest=dict(sources=sources,smoke=smoke,development=development,confirmation=confirmation,transfer=transfer,
                  gate='Continue if online development mean exceeds either context BPG or context OG on all 28 tasks; no parameter search.',
                  maximum_episodes=296,no_offline_fitting_for_online=True)
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:run.atomic(p,manifest)
    def check():
        for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    jobs=smoke+development;active=None
    def execute(j):
        nonlocal active
        check()
        try:run.audit(j);return
        except (AssertionError,FileNotFoundError,KeyError):pass
        run.ensure_services(jobs,transfer=j['block']=='unseen_seller')
        dest=Path(j['out']);dest.mkdir(parents=True,exist_ok=True)
        env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_'))}
        env.update(j['env']);env['OPENAI_API_KEY']='dummy'
        for attempt in range(2):
            with (dest/'driver.log').open('a') as log:
                active=subprocess.Popen(j['argv'],cwd=run.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while active.poll() is None:
                    run.publish('running',jobs,phase=j['phase'],block=j['block'],arm=j['arm'],seed=j['seed'],attempt=attempt)
                    time.sleep(15)
                rc=active.returncode;active=None
            if rc==0:run.audit(j);check();return
        raise RuntimeError('Failed after one retry: '+str(dest))
    try:
        while first_running():
            check();run.publish('queued_behind_first_diagnosis',jobs)
            if time.monotonic()>run.DEADLINE:raise TimeoutError('Seven-day queue deadline')
            time.sleep(30)
        for j in jobs:execute(j)
        means={a:sum(run.audit(j) for j in development if j['arm']==a)/2 for a in ARMS}
        passed=means['online']>min(means['context'],means['og_context'])
        run.atomic(OUT/'development_gate.json',dict(passed=passed,means=means,frozen_before_confirmation=True))
        if passed:
            run.atomic(OUT/'confirmation_manifest.json',dict(confirmation=confirmation,transfer=transfer))
            jobs+=confirmation+transfer
            for j in confirmation+transfer:execute(j)
        check();run.publish('complete',jobs,development_gate_passed=passed,
                            interpretation='Do not claim superiority from development alone; inspect paired confirmation results.' if passed else 'Stopped by prespecified negative development gate; retain all results.')
    except BaseException:
        run.publish('needs_attention',jobs,error=traceback.format_exc());raise
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid,signal.SIGTERM)
            try:active.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait()
        run.cleanup()


if __name__=='__main__':main()
