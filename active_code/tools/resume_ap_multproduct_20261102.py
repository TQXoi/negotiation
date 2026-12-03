"""Resume original-policy expansion after a logging-path infrastructure failure.
Keep all valid prior task outputs; retry only missing/invalid expansion jobs.
Policy and environment hashes remain identical to the original study.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback
import urllib.request

from run_ap_adapter_followups_20261102 import ROOT, OUT, publish, atomic, audit


class YieldToBuyer30B(Exception):
    pass


def buyer30b_has_priority():
    run = ROOT / 'runs/wrapup_focus_20261102'
    buyer_path = run / 'buyer30b_service/status.json'
    if not buyer_path.exists():
        return False
    buyer = json.loads(buyer_path.read_text())['stage']
    if buyer in ('selected_blocks_complete', 'complete', 'needs_attention'):
        return False
    unseen_path = run / 'unseen_service/status.json'
    unseen = json.loads(unseen_path.read_text())['stage'] if unseen_path.exists() else None
    return buyer != 'queued_waiting_resources' or unseen in ('selected_blocks_complete', 'needs_attention')


def main():
    lock = (OUT / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((OUT / 'manifest.json').read_text())
    selected = json.loads((OUT / 'selection.json').read_text())['selected']
    expansion = manifest['expansion']
    for job in expansion:
        if job['arm'] == 'bpg':
            job['env']['BPG_AP_DECISIONS'] = str(Path(job['out']) / 'decisions.jsonl')
    jobs = manifest['development'] + manifest['replication_options'][selected] + expansion
    revision = dict(reason='Rebase BPG decision log to actual output directory; no policy changes',
                    expansion=expansion, source_sha256=manifest['source_sha256'],
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic(OUT / 'expansion_resume_manifest.json', revision)
    def check():
        for f, digest in manifest['source_sha256'].items():
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == digest, f
    pending = []
    for job in expansion:
        try:
            audit(job)
        except (AssertionError, FileNotFoundError, KeyError):
            pending.append(job)
    server = None
    try:
        check()
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 8007))
        publish('waiting_for_idle_gpu', jobs)
        prev = set()
        for _ in range(120):
            if buyer30b_has_priority():
                raise YieldToBuyer30B()
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
            current = {r[0] for line in raw.splitlines() if (r := list(map(int, line.split(',')))) and r[1] >= 40000 and r[2] < 1000 and r[3] < 5}
            stable = sorted(prev & current)
            if stable:
                break
            prev = current; time.sleep(30)
        else:
            raise RuntimeError('No idle GPU within one hour')
        old = json.loads((OUT / 'server.json').read_text())
        env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=str(stable[0]), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1')
        with (OUT / 'server.log').open('a') as log:
            server = subprocess.Popen(old['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(OUT / 'server.json', dict(pid=server.pid, gpu=stable[0], argv=old['argv']))
        publish('starting_model_service', jobs)
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError('Model exited')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8007/v1/models', timeout=3) as r:
                    assert any(x['id'] == 'Qwen3-14B' for x in json.load(r)['data'])
                break
            except Exception:
                time.sleep(5)
        else:
            raise RuntimeError('Model startup timeout')
        for job in pending:
            # Yield between complete seed/method batches, never cut a dialogue
            # short or shut down a service that still has a task using it.
            if buyer30b_has_priority():
                raise YieldToBuyer30B()
            check()
            dest = Path(job['out']); dest.mkdir(parents=True, exist_ok=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith('BPG_AP_')}
            env.update(job['env']); env['OPENAI_API_KEY'] = 'dummy'
            if job['arm'] == 'bpg':
                assert Path(env['BPG_AP_DECISIONS']).parent == dest
            with (dest / 'driver.log').open('a') as log:
                proc = subprocess.Popen(job['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    publish('running', jobs, phase=job['phase'], arm=job['arm'], seed=job['seed'])
                    time.sleep(30)
                if proc.returncode:
                    raise RuntimeError('Failed job: ' + str(dest))
            audit(job)
        check(); publish('complete', jobs)
    except YieldToBuyer30B:
        publish('queued_behind_buyer30b', jobs,
                reason='Release owned GPU at batch boundary; automatically resume after buyer30B.')
    except BaseException:
        publish('needs_attention', jobs, error=traceback.format_exc())
        raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == '__main__':
    while True:
        main()
        if json.loads((OUT / 'status.json').read_text())['stage'] != 'queued_behind_buyer30b':
            break
        while buyer30b_has_priority():
            time.sleep(30)
