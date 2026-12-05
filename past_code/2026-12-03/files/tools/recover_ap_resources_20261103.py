"""Resume authorized experiments after model-startup OOM; policies unchanged.

Serialize 30B buyer then online study. Exclude GPU 4, which was involved in both
startup failures, and record selected physical GPU UUIDs. Four bounded startup
retries; formal task failures are surfaced, not silently rerun as new results.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

import queue_buyer30b_20261102 as buyer
import queue_ap_online_particles_20261103 as online

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/ap_resource_recovery_20261103'
ORIGINAL_POPEN=subprocess.Popen


def inventory():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(v[0]):dict(uuid=v[1].strip(),total=int(v[2]),used=int(v[3]),util=int(v[4])) for line in raw.splitlines() if (v:=line.split(','))}


def idle():
    return {i for i,g in inventory().items() if i!=4 and g['total']>=40000 and g['used']<1000 and g['util']<5}


class PhysicalGpuPopen(ORIGINAL_POPEN):
    def __init__(self, args, *a, **kw):
        env=kw.get('env')
        if isinstance(args,(list,tuple)) and 'vllm.entrypoints.openai.api_server' in args and env:
            env=dict(env);chosen=[int(i) for i in env['CUDA_VISIBLE_DEVICES'].split(',')]
            devices=inventory()
            assert all(i!=4 and devices[i]['used']<1000 for i in chosen),'Selected GPU became busy before launch'
            # vLLM 0.8.5's NVML helper parses CUDA_VISIBLE_DEVICES as integers.
            # Keep its supported PCI-order index syntax and audit UUID mapping.
            env['CUDA_VISIBLE_DEVICES']=','.join(map(str,chosen));kw['env']=env
            with (OUT/'launches.jsonl').open('a') as f:
                f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),argv=args,gpus=chosen,gpu_uuids=[devices[i]['uuid'] for i in chosen],cuda_visible_devices=env['CUDA_VISIBLE_DEVICES'],inventory=devices))+'\n')
        super().__init__(args,*a,**kw)


def state(stage,**extra):
    tmp=OUT/'status.tmp';tmp.write_text(json.dumps(dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**extra),indent=2));tmp.replace(OUT/'status.json')


def watcher():
    base=ROOT/'runs/ap_online_particles_20261103'
    with (base/'analysis_watcher.log').open('a') as log:
        proc=ORIGINAL_POPEN([buyer.PY,'-u',str(ROOT/'tools/summarize_ap_research_20261103.py'),'--watch','--out',str(base),'--report',str(ROOT/'docs/shared/2026-11-03_BPG单局响应学习_配对分析_CN.md')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (base/'analysis_watcher.pid').write_text(str(proc.pid))


def main():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=dict(reason='Startup OOM / insufficient KV cache; exclude historically contended GPU 4, audit UUID mapping with compatible index syntax, serialize queues.',
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),max_startup_attempts_per_stage=4,
                  policy_changes=False,max_model_len=40960,gpu_memory_utilization=.92)
    if (OUT/'manifest.json').exists():
        (OUT/'manifest_previous.json').write_text((OUT/'manifest.json').read_text())
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    subprocess.Popen=PhysicalGpuPopen;buyer.idle_gpus=idle;online.run.idle_gpus=idle
    # Do not leave the second report looking as if its algorithm failed while
    # the prioritized buyer expansion owns the queue.
    jobs=online.run.groups([])
    p=online.OUT/'status.json';old=json.loads(p.read_text())
    archive=OUT/'online_startup_failure.json';archive.write_text(json.dumps(old,indent=2))
    old.update(stage='queued_behind_buyer30b',pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat())
    old.pop('error',None);p.write_text(json.dumps(old,indent=2));watcher()
    for name,func,path in [('buyer30b',buyer.main,buyer.OUT/'status.json'),('online',online.main,online.OUT/'status.json')]:
        for attempt in range(1,5):
            state('running_stage',active=name,attempt=attempt)
            try:
                func();break
            except Exception as exc:
                error=str(exc)
                startup=any(s in error for s in ('Model exited:', 'Owned service exited:', 'Model startup timeout', 'Selected GPU became busy'))
                state('retrying_startup' if startup and attempt<4 else 'needs_attention',active=name,attempt=attempt,error=error)
                if not startup or attempt==4:raise
                gc.collect();time.sleep(60)
        state('stage_complete',completed=name)
    state('complete')


if __name__=='__main__':main()
