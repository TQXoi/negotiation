"""Bounded recovery of the frozen 30B schema-v2 study after startup OOM.

Only resource scheduling changes: require 120 seconds of observed GPU idleness,
check again immediately before each server launch, and retry startup at most
four times. Protocol/task failures are never retried by this wrapper.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

import queue_buyer30b_protocol_v2_20261103 as queue

OUT = queue.RUN / 'resource_recovery'
Popen = subprocess.Popen
idle_since = {}


def inventory():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    return {int(v[0]): dict(uuid=v[1].strip(), total=int(v[2]), used=int(v[3]), util=int(v[4]))
            for line in raw.splitlines() if (v := line.split(','))}


def stable_idle():
    now = time.monotonic()
    current = {i for i, g in inventory().items() if i != 4 and g['total'] >= 40000 and g['used'] < 1000 and g['util'] < 5}
    for i in list(idle_since):
        if i not in current:
            del idle_since[i]
    for i in current:
        idle_since.setdefault(i, now)
    return {i for i in current if now - idle_since[i] >= 120}


class CheckedPopen(Popen):
    def __init__(self, args, *a, **kwargs):
        if isinstance(args, (list, tuple)) and 'vllm.entrypoints.openai.api_server' in args:
            selected = [int(x) for x in kwargs['env']['CUDA_VISIBLE_DEVICES'].split(',')]
            devices = inventory()
            if not all(i != 4 and devices[i]['used'] < 1000 and devices[i]['util'] < 5 for i in selected):
                raise RuntimeError('Selected GPU became busy before launch')
            with (OUT/'launches.jsonl').open('a') as sink:
                sink.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), argv=args,
                                          selected=selected, inventory=devices))+'\n')
        super().__init__(args, *a, **kwargs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'recovery.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((queue.CFG/'plan.json').read_text())
    for f, digest in plan['sources'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == digest, f
    queue.save(OUT/'manifest.json', dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               max_startup_attempts=4, observed_idle_seconds=120, policy_changes=False,
               model_configuration_changes=False))
    old = queue.OUT/'status.json'
    if old.exists():
        (OUT/f"prior_status_{time.time_ns()}.json").write_text(old.read_text())
    queue.save(old,dict(stage='queued_waiting_resources',pid=os.getpid(),
                       updated_utc=datetime.now(timezone.utc).isoformat(),block='buyer30b',
                       reason='Recovery requires 120 seconds of observed idleness on three GPUs.'))
    with (queue.RUN/'reporter.log').open('a') as log:
        watcher=Popen([queue.PY,'-u',str(queue.ROOT/'tools/report_buyer30b_protocol_v2_20261103.py'),'--watch'],
                      cwd=queue.ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (queue.RUN/'reporter.pid').write_text(str(watcher.pid))
    subprocess.Popen=CheckedPopen
    queue.idle_gpus=stable_idle
    for attempt in range(1,5):
        queue.save(OUT/'status.json',dict(stage='running',pid=os.getpid(),attempt=attempt))
        try:
            queue.main()
            queue.save(OUT/'status.json',dict(stage='complete',pid=os.getpid(),attempt=attempt))
            return
        except Exception as exc:
            startup=any(s in str(exc) for s in ['Model exited:', 'Model startup timeout:', 'Selected GPU became busy'])
            queue.save(OUT/f'failure_{attempt}.json',dict(error=str(exc),startup=startup))
            if not startup or attempt==4:
                queue.save(OUT/'status.json',dict(stage='needs_attention',pid=os.getpid(),error=str(exc),attempt=attempt))
                raise
            idle_since.clear()
            queue.save(old,dict(stage='retrying_startup',pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),
                               block='buyer30b',attempt=attempt,error=str(exc)))
            time.sleep(60)


if __name__=='__main__':
    main()
