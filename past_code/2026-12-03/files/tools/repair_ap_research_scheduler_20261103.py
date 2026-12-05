"""One-time, audited scheduler-only revision at a complete job boundary.
Old supervisor detects changed scheduler hash AFTER its active batch, stops,
and cleans its server. No policy, candidate, artifact or task result is changed.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/ap_research_20261103'
PY='/work5/qixint/miniconda3/envs/research/bin/python'
RUNNER=ROOT/'tools/run_ap_research_20261103.py'


def alive(pid):
    p=Path('/proc')/str(pid)/'stat'
    return p.exists() and p.read_text().split(') ')[1][0]!='Z'


def spawn(script,root,name,args=()):
    p=root/(name+'.pid')
    if p.exists() and alive(int(p.read_text())):return int(p.read_text())
    with (root/(name+'.log')).open('a') as log:
        proc=subprocess.Popen([PY,'-u',str(ROOT/'tools'/script),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    p.write_text(str(proc.pid));return proc.pid


def main():
    deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        status=json.loads((OUT/'status.json').read_text())
        if status['stage']=='needs_attention':
            assert str(RUNNER) in status.get('error','') and 'AssertionError' in status['error'],status
            services=json.loads((OUT/'services.json').read_text())
            if not alive(status['pid']) and not any(alive(s['pid']) for s in services):break
        time.sleep(10)
    else:raise TimeoutError('Did not reach safe batch boundary in 2h')
    manifest=json.loads((OUT/'manifest.json').read_text())
    for p,h in manifest['sources'].items():
        if p!=str(RUNNER):assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    archive=OUT/'archive/scheduler_og_transfer_fix';archive.mkdir(parents=True,exist_ok=True)
    (archive/'manifest_before.json').write_text(json.dumps(manifest,indent=2))
    (archive/'boundary_status.json').write_text(json.dumps(status,indent=2))
    before=manifest['sources'][str(RUNNER)];after=hashlib.sha256(RUNNER.read_bytes()).hexdigest()
    manifest['sources'][str(RUNNER)]=after
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (archive/'revision.json').write_text(json.dumps(dict(reason='OG command was separate from original unseen_seller plan; reuse primary OG tasks and route explicitly to Llama.',before=before,after=after,policy_and_artifacts_unchanged=True,completed_batch_retained=True),indent=2))
    pid=spawn('run_ap_research_20261103.py',OUT,'supervisor')
    # Wait until resumed state replaces needs_attention, so a newly started
    # report watcher does not exit immediately on the old terminal marker.
    for _ in range(60):
        s=json.loads((OUT/'status.json').read_text())
        if s['pid']==pid and s['stage']!='needs_attention':break
        time.sleep(1)
    else:raise RuntimeError('Restart did not publish a healthy state')
    spawn('summarize_ap_research_20261103.py',OUT,'analysis_watcher',['--watch'])
    second=ROOT/'runs/ap_online_particles_20261103'
    spawn('queue_ap_online_particles_20261103.py',second,'supervisor')
    spawn('summarize_ap_research_20261103.py',second,'analysis_watcher',['--watch','--out',str(second),'--report',str(ROOT/'docs/shared/2026-11-03_BPG单局响应学习_配对分析_CN.md')])
    print('Scheduler revision completed; both campaigns and report watchers resumed.',flush=True)


if __name__=='__main__':main()
