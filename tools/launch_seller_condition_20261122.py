#!/usr/bin/env python
"""Operate the seller-condition campaign: owned servers on two idle GPUs, both tracks in parallel, cleanup.

  run [REVISION]    start Qwen3-14B (port 8051) and Qwen3-30B-A3B-Instruct-2507 (port 8052),
                    each on its own idle 80GB GPU; run tools/run_seller_condition_20261122.py
                    for both tracks at once; ALWAYS stop the servers this process started
  stop [REVISION]   stop servers recorded in services.json (only if still our own vLLM)

Never GPU 4, never a device with any other process, never as root. Server
arguments follow runs/ap_action_repair_20261120/services.json except for one
model per device, a larger memory fraction and more concurrent sequences.
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_closure_fixed_states_20261121 as servers  # noqa: E402
import run_seller_condition_20261122 as runner  # noqa: E402

VLLM = servers.VLLM
MODELS = [('Qwen3-14B', 8051, '.90'), ('Qwen3-30B-A3B-Instruct-2507', 8052, '.90')]


def idle_gpus(n):
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    busy = {line.split(',')[0].strip() for line in subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True).splitlines() if line.strip()}
    found = []
    for line in raw.splitlines():
        index, uuid, used, total, util = [x.strip() for x in line.split(',')]
        if int(index) != 4 and uuid not in busy and int(used) < 1000 and int(total) >= 80000 and int(util) < 5:
            found.append(int(index))
    if len(found) < n:
        raise SystemExit(f'Need {n} idle 80GB GPUs without other processes, found {found}. Nothing was started.')
    return found[:n]


def start(out):
    if os.geteuid() == 0:
        raise SystemExit('Refusing to start services as root')
    gpus = idle_gpus(len(MODELS))
    services = []
    try:
        for (model, port, fraction), gpu in zip(MODELS, gpus):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
            argv = [VLLM, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(ROOT.parent/'models'/model),
                    '--served-model-name', model, '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', '1',
                    '--dtype', 'bfloat16', '--max-model-len', '40960', '--gpu-memory-utilization', fraction,
                    '--max-num-seqs', '8', '--enforce-eager', '--disable-log-requests']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1',
                       TMPDIR=str(ROOT.parent/'tmp_bpg20'))
            with (out/f'server_{port}.log').open('a') as log:
                proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            services.append((proc, dict(pid=proc.pid, model=model, port=port, gpu=gpu, vllm_fraction=fraction, argv=argv,
                                        started_epoch=time.time())))
            runner.fixed.save(out/'services.json', [m for _, m in services])
        for proc, meta in services:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"{meta['model']} exited during startup; see server_{meta['port']}.log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{meta['port']}/v1/models", timeout=3) as f:
                        if any(x['id'] == meta['model'] for x in json.load(f)['data']):
                            break
                except Exception:
                    time.sleep(5)
            else:
                raise TimeoutError(f"{meta['model']} did not become ready")
            print('ready', meta['model'], 'gpu', meta['gpu'], 'pid', proc.pid, flush=True)
    except BaseException:
        servers.stop_processes([p for p, _ in services])
        raise
    return services


def run(revision):
    out = runner.BASE/revision
    runner.prepare(out)
    services = start(out)
    rcs = {}
    try:
        procs = {}
        for track in runner.TRACKS:
            log = (out/f'driver_{track}.log').open('a')
            procs[track] = subprocess.Popen([sys.executable, str(ROOT/'tools/run_seller_condition_20261122.py'), '--execute',
                                             '--revision', revision, '--track', track], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        for track, proc in procs.items():
            rcs[track] = proc.wait()
            print(track, 'exit', rcs[track], flush=True)
    finally:
        servers.stop_processes([p for p, _ in services])
        runner.fixed.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services], exit_codes=rcs))
        print('servers stopped', flush=True)
    raise SystemExit(max(rcs.values()) if rcs else 1)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    revision = sys.argv[2] if len(sys.argv) > 2 else 'r0'
    if command == 'run':
        run(revision)
    elif command == 'stop':
        servers.stop_recorded(runner.BASE/revision)
    else:
        raise SystemExit(__doc__)
