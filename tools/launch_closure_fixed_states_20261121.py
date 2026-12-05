#!/usr/bin/env python
"""Operate the fixed-state test: replay checks, owned model servers, execution, cleanup.

Kept separate from tools/run_closure_fixed_states_20261121.py because that file's
hash is frozen in the manifest. This file changes no design decision.

  replay   run every state's replay check (zero inference, no server needed)
  run      start both servers on one idle 80GB GPU, execute the runner, analyze,
           and ALWAYS stop the servers this process started
  stop     stop servers recorded in services.json (only if still our own vLLM)

Server arguments are those recorded in runs/ap_action_repair_20261120/services.json:
Qwen3-14B first at .49, then Llama at an aggregate .82 on the same device (vLLM
0.8.5 counts the first service in the second one's budget). Never GPU 4, never a
device with any other process, never as root.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_closure_fixed_states_20261121 as runner  # noqa: E402

VLLM = '/work5/qixint/venvs/vllm-cu124/bin/python'
MODELS = [('Qwen3-14B', 8041, '.49'), ('Meta-Llama-3.1-8B-Instruct', 8042, '.82')]


def out_dir(revision='r0'):
    return runner.BASE/f'fixed_state_{revision}'


def replay(out):
    manifest = runner.prepare(out)
    for state in manifest['states']:
        r = runner.run_branch(state, 'replay_check', runner.SEEDS[0], out)
        print('replay ok', state['id'], r['score'], r['outcome'], flush=True)
    return manifest


def idle_gpu():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    busy = {line.split(',')[0].strip() for line in subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True).splitlines() if line.strip()}
    for line in raw.splitlines():
        index, uuid, used, total, util = [x.strip() for x in line.split(',')]
        if int(index) != 4 and uuid not in busy and int(used) < 1000 and int(total) >= 80000 and int(util) < 5:
            return int(index)
    raise SystemExit('No idle 80GB GPU without other processes. Nothing was started.')


def start(out):
    if os.geteuid() == 0:
        raise SystemExit('Refusing to start services as root')
    gpu = idle_gpu()
    services = []
    try:
        for model, port, fraction in MODELS:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
            argv = [VLLM, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(ROOT.parent/'models'/model),
                    '--served-model-name', model, '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', '1',
                    '--dtype', 'bfloat16', '--max-model-len', '40960', '--gpu-memory-utilization', fraction,
                    '--max-num-seqs', '4', '--enforce-eager', '--disable-log-requests']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1',
                       TMPDIR=str(ROOT.parent/'tmp_bpg20'))
            with (out/f'server_{port}.log').open('a') as log:
                proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            services.append((proc, dict(pid=proc.pid, model=model, port=port, gpu=gpu, vllm_fraction=fraction, argv=argv,
                                        started_epoch=time.time())))
            runner.save(out/'services.json', [m for _, m in services])
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f'{model} exited during startup; see server_{port}.log')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=3) as f:
                        if any(x['id'] == model for x in json.load(f)['data']):
                            break
                except Exception:
                    time.sleep(5)
            else:
                raise TimeoutError(f'{model} did not become ready')
            print('ready', model, 'gpu', gpu, 'pid', proc.pid, flush=True)
    except BaseException:
        stop_processes([p for p, _ in services])
        raise
    return services


def stop_processes(procs):
    for proc in procs:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    deadline = time.time()+60
    for proc in procs:
        try:
            proc.wait(timeout=max(1, deadline-time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def stop_recorded(out):
    for meta in json.loads((out/'services.json').read_text()) if (out/'services.json').exists() else []:
        try:
            cmdline = Path(f"/proc/{meta['pid']}/cmdline").read_bytes().replace(b'\0', b' ').decode()
        except FileNotFoundError:
            continue
        if 'vllm.entrypoints.openai.api_server' in cmdline and f"--port {meta['port']}" in cmdline \
                and os.stat(f"/proc/{meta['pid']}").st_uid == os.geteuid():
            os.killpg(meta['pid'], signal.SIGTERM)
            print('stopped', meta['model'], meta['pid'], flush=True)


def run(out):
    replay(out)
    services = start(out)
    try:
        rc = subprocess.run([sys.executable, str(ROOT/'tools/run_closure_fixed_states_20261121.py'), '--execute'], cwd=ROOT,
                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
    finally:
        stop_processes([p for p, _ in services])
        runner.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services]))
        print('servers stopped', flush=True)
    raise SystemExit(rc)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    out = out_dir()
    if command == 'replay':
        replay(out)
    elif command == 'run':
        run(out)
    elif command == 'stop':
        stop_recorded(out)
    else:
        raise SystemExit(__doc__)
