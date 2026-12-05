"""Own two idle GPU services, validate protocol, then run the frozen unseen-seller block.

No strategy changes or fitting. Smoke rewards are never used for selection.
All model processes created here are stopped on completion or failure.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/wrapup_focus_20261102'
OUT = RUN / 'unseen_service'
CFG = ROOT / 'configs/wrapup_focus_20261102'
PYTHON = '/work5/qixint/miniconda3/envs/research/bin/python'
VLLM = '/work5/qixint/venvs/vllm-cu124/bin/python'


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def state(stage, **kwargs):
    data = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(),
                pid=os.getpid(), blocks=['unseen_seller'], block='unseen_seller', **kwargs)
    atomic(OUT / 'status.json', data)
    if stage != 'formal_running':
        atomic(RUN / 'status.json', data)
    print(json.dumps(data), flush=True)


def idle_gpus():
    data = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,memory.total,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    rows = [list(map(int, row.split(','))) for row in data.splitlines()]
    return {i for i, total, used, util in rows if total >= 40000 and used < 1000 and util < 5}


def check_sources(plan):
    for path, digest in plan['sources'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Frozen source changed: ' + path)


def audit_smoke(dest):
    rows = [json.loads(line) for line in (dest / 'tasks.jsonl').read_text().splitlines()]
    assert len(rows) == 2, 'Expected exactly two smoke tasks'
    for row in rows:
        assert row['returncode'] == 0 and 'buyer_score' in row['summary'], row['task']
        assert not row['summary'].get('error'), row['task']
        for role in ['buyer', 'seller']:
            assert row['inference'][role]['tokens'] > 0 and not row['inference'][role]['errors'], row['task']
    for path in (dest / 'traces').glob('*.baseline.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert all(score > -1e11 for score in row['scores']), 'Evaluator failure'
            assert all(c.get('repair') != 'parse_fallback' for c in row['candidates']), 'Candidate fallback'
    return {'tasks': len(rows), 'protocol_passed': True, 'reward_used_for_selection': False}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'launcher.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Do not race an existing supervisor. The formal runner acquires this lock later.
    guard = (RUN / 'supervisor.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((CFG / 'plan.json').read_text())
    commands = json.loads((CFG / 'commands.json').read_text())
    services = []
    try:
        check_sources(plan)
        for port in [8006, 8018]:
            import socket
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', port))
        state('waiting_for_idle_gpus')
        previous = set()
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            current = idle_gpus()
            stable = sorted(current & previous)
            if len(stable) >= 2:
                break
            previous = current
            time.sleep(30)
        else:
            raise RuntimeError('No two idle GPUs within one hour')
        specifications = [('Qwen3-14B', 8006, stable[0]),
                          ('Meta-Llama-3.1-8B-Instruct', 8018, stable[1])]
        metadata = []
        for model, port, gpu in specifications:
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            argv = [VLLM, '-m', 'vllm.entrypoints.openai.api_server',
                    '--model', '/work5/qixint/models/' + model,
                    '--served-model-name', model, '--host', '127.0.0.1', '--port', str(port),
                    '--tensor-parallel-size', '1', '--dtype', 'bfloat16',
                    '--max-model-len', '40960', '--gpu-memory-utilization', '0.92',
                    '--max-num-seqs', '4', '--enforce-eager', '--disable-log-requests']
            with (OUT / f'{model}.log').open('a') as log:
                process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            services.append(process)
            metadata.append(dict(model=model, port=port, gpu=gpu, pid=process.pid, argv=argv))
        atomic(OUT / 'services.json', metadata)
        state('starting_model_services', services=metadata)
        for entry, process in zip(metadata, services):
            ready = False
            for _ in range(180):
                if process.poll() is not None:
                    raise RuntimeError('Model exited: ' + entry['model'])
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{entry['port']}/v1/models", timeout=3) as response:
                        names = [r['id'] for r in json.load(response)['data']]
                    if entry['model'] in names:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(5)
            if not ready:
                raise RuntimeError('Startup timeout: ' + entry['model'])
        audits = []
        for arm in ['direct', 'os', 'bpg']:
            check_sources(plan)
            source = next(c for c in commands if c['block'] == 'unseen_seller' and c['arm'] == arm)
            argv = source['argv'].copy()
            dest = RUN / 'unseen_protocol_smoke' / arm
            dest.mkdir(parents=True, exist_ok=True)
            for key, value in [('--out', str(dest)), ('--seed', '202611020'), ('--tasks',
                    'only_multi_seller/Task1_parallel_two_seller_negotiation.py,'
                    'only_multi_seller/Task2_parallel_three_seller_negotiation.py')]:
                argv[argv.index(key) + 1] = value
            env = {k: v for k, v in os.environ.items() if not k.startswith('BPG_AP_')}
            env.update(source['env']); env['OPENAI_API_KEY'] = 'dummy'
            if arm == 'bpg':
                env['BPG_AP_DECISIONS'] = str(dest / 'decisions.jsonl')
            state('unseen_protocol_smoke', arm=arm, output=str(dest))
            with (dest / 'driver.log').open('a') as log:
                subprocess.run(argv, cwd=ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            audits.append({'arm': arm, **audit_smoke(dest)})
        check_sources(plan)
        atomic(OUT / 'protocol_gate.json', {'passed': True, 'audits': audits,
               'source_sha256': plan['sources'], 'no_fitting_or_reward_based_selection': True})
        # The OG add-on shares these services: finish it within this owner's
        # lifetime, before formal blocks, so cleanup cannot interrupt it.
        state('unseen_og_addon')
        addon = ROOT / 'runs/ap_unseen_og_20261102'
        addon.mkdir(exist_ok=True)
        with (addon / 'runner.log').open('a') as log:
            subprocess.run([PYTHON, '-u', 'tools/run_unseen_og_addon_20261102.py'],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        fcntl.flock(guard, fcntl.LOCK_UN)
        with (RUN / 'supervisor.log').open('a') as log:
            runner = subprocess.Popen([PYTHON, '-u', 'tools/run_wrapup_focus_20261102.py',
                                     '--blocks', 'unseen_seller'], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (RUN / 'supervisor.pid').write_text(str(runner.pid))
        state('formal_running', supervisor_pid=runner.pid)
        if runner.wait() != 0:
            raise RuntimeError('Unseen-seller supervisor failed; see supervisor.log')
        state('selected_blocks_complete', completed_block='unseen_seller',
              next_required='buyer30b, seller30b and external benchmark migration remain pending')
    except BaseException:
        state('needs_attention', error=traceback.format_exc())
        raise
    finally:
        for process in services:
            if process.poll() is None:
                process.terminate()
        for process in services:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == '__main__':
    main()
