"""Queue the frozen 30B-buyer/14B-seller study after three GPUs are idle.
Versioned OS schema repair; no reward-based tuning. Wait behind online study.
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
from datetime import datetime, timezone

from start_unseen_seller_20261102 import audit_smoke, idle_gpus as original_idle_gpus


def idle_gpus():
    return original_idle_gpus() - {4}


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/buyer30b_protocol_v2_20261103'
OUT = RUN / 'buyer30b_service'
CFG = ROOT / 'configs/buyer30b_protocol_v2_20261103'
PY = '/work5/qixint/miniconda3/envs/research/bin/python'


def save(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    own_lock = (OUT / 'queue.lock').open('a'); fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((CFG / 'plan.json').read_text())
    commands = json.loads((CFG / 'commands.json').read_text())
    def check():
        for f, h in plan['sources'].items():
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f
    def state(stage, active=False, **kwargs):
        data = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                    block='buyer30b', blocks=['buyer30b'], **kwargs)
        save(OUT / 'status.json', data)
        if active:
            save(RUN / 'status.json', data)
    smoke = []
    for arm in ['direct', 'os', 'bpg']:
        source = next(c for c in commands if c['block'] == 'buyer30b' and c['arm'] == arm)
        c = dict(source); c['argv'] = source['argv'].copy(); c['env'] = dict(source['env'])
        dest = RUN / 'buyer30b_protocol_smoke' / arm
        c['out'] = str(dest); c['expected'] = 2
        for flag, value in [('--out', str(dest)), ('--seed', '202611020'), ('--tasks',
                'only_multi_seller/Task1_parallel_two_seller_negotiation.py,'
                'only_multi_seller/Task2_parallel_three_seller_negotiation.py')]:
            c['argv'][c['argv'].index(flag) + 1] = value
        if arm == 'bpg':
            c['env']['BPG_AP_DECISIONS'] = str(dest / 'decisions.jsonl')
        smoke.append(c)
    manifest = dict(source_sha256=plan['sources'], smoke=smoke,
                    formal=[c for c in commands if c['block'] == 'buyer30b'],
                    no_new_fitting=True, buyer='Qwen3-30B-A3B-Instruct-2507-base', seller='Qwen3-14B',
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    p = OUT / 'manifest.json'
    if p.exists():
        assert json.loads(p.read_text()) == manifest
    save(p, manifest)
    services = []; guard = (RUN / 'supervisor.lock').open('a'); owns_guard = False
    try:
        previous = set(); deadline = time.monotonic() + 7 * 86400
        while time.monotonic() < deadline:
            check()
            online_path = ROOT / 'runs/ap_online_particles_20261103/status.json'
            online = json.loads(online_path.read_text()) if online_path.exists() else {}
            if online.get('stage') not in ('complete', 'needs_attention'):
                state('queued_behind_online', reason='Allow independently resumed online study to finish before acquiring three GPUs.')
                time.sleep(30)
                continue
            current = idle_gpus(); stable = sorted(current & previous)
            state('queued_waiting_resources', idle_gpu_indices=sorted(current), required_idle_gpus=3,
                  reason='Wait for three idle GPUs; do not stop other jobs.')
            if len(stable) >= 3:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB); owns_guard = True
                    for port in [8006, 8017]:
                        with socket.socket() as probe:
                            probe.bind(('127.0.0.1', port))
                    break
                except (BlockingIOError, OSError):
                    if owns_guard:
                        fcntl.flock(guard, fcntl.LOCK_UN); owns_guard = False
            previous = current; time.sleep(30)
        else:
            raise RuntimeError('No suitable idle resources within seven days')
        specs = [('Qwen3-14B', 'Qwen3-14B', 8006, stable[:1]),
                 ('Qwen3-30B-A3B-Instruct-2507', 'Qwen3-30B-A3B-Instruct-2507-base', 8017, stable[1:3])]
        metadata = []
        for folder, served, port, gpus in specs:
            env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, gpus)),
                                               CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1')
            argv = ['/work5/qixint/venvs/vllm-cu124/bin/python', '-m', 'vllm.entrypoints.openai.api_server',
                    '--model', '/work5/qixint/models/' + folder, '--served-model-name', served,
                    '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', str(len(gpus)),
                    '--dtype', 'bfloat16', '--max-model-len', '40960', '--gpu-memory-utilization', '0.92',
                    '--max-num-seqs', '4', '--enforce-eager', '--disable-log-requests']
            with (OUT / f'{folder}.log').open('a') as log:
                proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            services.append(proc); metadata.append(dict(pid=proc.pid, model=served, port=port, gpus=gpus, argv=argv))
        save(OUT / 'services.json', metadata)
        state('starting_model_services', active=True)
        for proc, spec in zip(services, metadata):
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError('Model exited: ' + spec['model'])
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{spec['port']}/v1/models", timeout=3) as r:
                        assert any(m['id'] == spec['model'] for m in json.load(r)['data'])
                    break
                except Exception:
                    time.sleep(5)
            else:
                raise RuntimeError('Model startup timeout: ' + spec['model'])
        audits = []
        for c in smoke:
            check(); dest = Path(c['out']); dest.mkdir(parents=True, exist_ok=True)
            if c['arm'] == 'bpg':
                assert Path(c['env']['BPG_AP_DECISIONS']).parent == dest
            env = {k: v for k, v in os.environ.items() if not k.startswith('BPG_AP_')}
            env.update(c['env']); env['OPENAI_API_KEY'] = 'dummy'
            state('buyer30b_protocol_smoke', active=True, arm=c['arm'])
            with (dest / 'driver.log').open('a') as log:
                subprocess.run(c['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            audits.append(dict(arm=c['arm'], **audit_smoke(dest)))
        save(OUT / 'protocol_gate.json', dict(passed=True, audits=audits, source_sha256=plan['sources']))
        save(RUN / 'smoke_gate.json', dict(passed=True, audits=audits, source_sha256=plan['sources']))
        fcntl.flock(guard, fcntl.LOCK_UN); owns_guard = False
        state('formal_running')
        with (RUN / 'supervisor.log').open('a') as log:
            proc = subprocess.Popen([PY, '-u', 'tools/run_buyer30b_protocol_v2_20261103.py', '--blocks', 'buyer30b'],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            (RUN / 'supervisor.pid').write_text(str(proc.pid))
            if proc.wait() != 0:
                raise RuntimeError('Buyer30B formal runner failed')
        check(); state('selected_blocks_complete', active=True, completed_block='buyer30b',
                       next_required='Inspect paired results and schema-v2 audit; do not pool OS versions.')
    except BaseException:
        state('needs_attention', active=bool(services), error=traceback.format_exc())
        raise
    finally:
        for proc in services:
            if proc.poll() is None:
                proc.terminate()
        for proc in services:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    main()
