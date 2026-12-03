#!/usr/bin/env python
"""Operate the family extension of 2026-11-23: owned servers, both seller conditions in parallel, cleanup.

  python tools/launch_family_extension_20261123.py check  [REVISION]   which GPU layout would be used; starts nothing
  python tools/launch_family_extension_20261123.py run    [REVISION]   start servers, run both tracks, ALWAYS stop the servers
  python tools/launch_family_extension_20261123.py staged [REVISION]   official-seller track first on one GPU (only Qwen3-14B
                                                                      is needed), then wait for GPUs and run the constrained track
  python tools/launch_family_extension_20261123.py stop   [REVISION]   stop servers recorded in services.json

Servers: Qwen3-14B on port 8051 (buyer narrator in both tracks, and the official
seller) and Qwen3-30B-A3B-Instruct-2507 on 8052 (the constrained seller). Two layouts:

  80gb   two idle 80GB GPUs, one model each (as in the 11/22 campaign)
  40gb   three idle 40GB GPUs: Qwen3-14B on one, Qwen3-30B-A3B split over two
         (tensor parallel 2). Used only when two idle 80GB GPUs are not available.

The layout actually used is recorded in services.json. All arms of a track talk to
the same servers, so the OG comparison stays matched within a track; numbers may
differ slightly from 11/22 runs made on another layout.

Never GPU 4, never a device with any other process, never as root. Server
arguments follow tools/launch_seller_condition_20261122.py.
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
import run_family_extension_20261123 as runner  # noqa: E402

VLLM = servers.VLLM
SMALL, LARGE = ('Qwen3-14B', 8051), ('Qwen3-30B-A3B-Instruct-2507', 8052)
FORBIDDEN = {4}


def gpu_table():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    busy = {line.split(',')[0].strip() for line in subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True).splitlines() if line.strip()}
    rows = []
    for line in raw.splitlines():
        index, uuid, used, total, util = [x.strip() for x in line.split(',')]
        rows.append(dict(index=int(index), total=int(total), idle=uuid not in busy and int(used) < 1000 and int(util) < 5))
    return rows


def layout(rows):
    """Pure: [(model, port, gpus, fraction)] or None. 80GB layout first."""
    idle = [r for r in rows if r['idle'] and r['index'] not in FORBIDDEN]
    big = [r['index'] for r in idle if r['total'] >= 80000]
    small = [r['index'] for r in idle if 40000 <= r['total'] < 80000]
    if len(big) >= 2:
        return '80gb', [(*SMALL, [big[0]], '.90'), (*LARGE, [big[1]], '.90')]
    if big and small:   # 30B alone on an 80GB device, as in the 11/22 g30 run; 14B on a 40GB device, as in r1's first stage
        return 'mixed', [(*SMALL, [small[0]], '.92'), (*LARGE, [big[0]], '.90')]
    if len(small) >= 3:
        return '40gb', [(*SMALL, [small[0]], '.92'), (*LARGE, small[1:3], '.92')]
    return None, None


def layout_for(rows, tracks):
    """Pure. The official-seller track needs only Qwen3-14B (buyer and seller); any other set needs both models."""
    if list(tracks) == ['official_seller']:
        idle = [r for r in rows if r['idle'] and r['index'] not in FORBIDDEN and r['total'] >= 40000]
        idle.sort(key=lambda r: r['total'])           # keep 80GB devices free for others when a 40GB one will do
        if idle:
            r = idle[0]
            return ('80gb' if r['total'] >= 80000 else '40gb')+'_14b_only', [(*SMALL, [r['index']], '.90' if r['total'] >= 80000 else '.92')]
        return None, None
    return layout(rows)


def start(out, tracks=None):
    if os.geteuid() == 0:
        raise SystemExit('Refusing to start services as root')
    name, plan = layout_for(gpu_table(), tracks or list(runner.TRACKS))
    if plan is None:
        raise SystemExit(f'No idle GPUs for {tracks or list(runner.TRACKS)} (GPU 4 excluded). Nothing was started.')
    services = []
    try:
        for model, port, gpus, fraction in plan:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
            argv = [VLLM, '-m', 'vllm.entrypoints.openai.api_server', '--model', str(ROOT.parent/'models'/model),
                    '--served-model-name', model, '--host', '127.0.0.1', '--port', str(port), '--tensor-parallel-size', str(len(gpus)),
                    '--dtype', 'bfloat16', '--max-model-len', '40960', '--gpu-memory-utilization', fraction,
                    '--max-num-seqs', '8', '--enforce-eager', '--disable-log-requests']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(map(str, gpus)), CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='1',
                       TMPDIR=str(ROOT.parent/'tmp_bpg20'))
            with (out/f'server_{port}.log').open('a') as log:
                proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            services.append((proc, dict(pid=proc.pid, model=model, port=port, gpus=gpus, layout=name, vllm_fraction=fraction,
                                        argv=argv, started_epoch=time.time())))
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
            print('ready', meta['model'], 'gpus', meta['gpus'], 'pid', proc.pid, flush=True)
    except BaseException:
        servers.stop_processes([p for p, _ in services])
        raise
    return services


def wait_for_layout(out, tracks, poll=300):
    while layout_for(gpu_table(), tracks)[1] is None:
        runner.fixed.save(out/'waiting.json', dict(waiting_for_gpus=tracks, updated_epoch=time.time()))
        time.sleep(poll)


def staged(revision, tracks=('official_seller', 'guarded_strong_seller')):
    """Tracks one after another (official seller first: one GPU), each once its GPUs are idle."""
    out = runner.BASE/revision
    runner.prepare(out)
    codes = {}
    for track in tracks:
        wait_for_layout(out, [track])
        for _ in range(30):                           # TIME-WAIT sockets of the previous stage (11/22 gotcha)
            try:
                for port in (SMALL[1], LARGE[1]):
                    with socket.socket() as sock:
                        sock.bind(('127.0.0.1', port))
                break
            except OSError:
                time.sleep(20)
        for attempt in range(5):
            try:
                codes[track] = run_tracks(out, [track])
                break
            except (RuntimeError, TimeoutError) as exc:
                # A server failed to start (e.g. another user took the GPU between the idle check and the start;
                # seen on 11/23). Nothing ran yet: wait for idle GPUs again and retry.
                print(track, 'server start failed, attempt', attempt, repr(exc), flush=True)
                runner.fixed.save(out/f'start_failure_{track}_{attempt}.json', dict(error=repr(exc), epoch=time.time()))
                time.sleep(120)
                wait_for_layout(out, [track])
        else:
            codes[track] = 1
        print(track, 'exit', codes[track], flush=True)
        if codes[track] != 0:
            break
    raise SystemExit(max(codes.values()))


def run(revision):
    out = runner.BASE/revision
    runner.prepare(out)
    raise SystemExit(run_tracks(out, list(runner.TRACKS)))


def run_tracks(out, tracks):
    services = start(out, tracks)
    rcs = {}
    try:
        procs = {}
        for track in tracks:
            log = (out/f'driver_{track}.log').open('a')
            procs[track] = subprocess.Popen([sys.executable, str(ROOT/'tools/run_family_extension_20261123.py'), '--execute',
                                             '--revision', revision, '--track', track], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        for track, proc in procs.items():
            rcs[track] = proc.wait()
            print(track, 'exit', rcs[track], flush=True)
    finally:
        servers.stop_processes([p for p, _ in services])
        stopped = dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services], exit_codes=rcs,
                       services=[m for _, m in services])
        runner.fixed.save(out/f"services_stopped_{'+'.join(tracks)}.json", stopped)
        runner.fixed.save(out/'services_stopped.json', stopped)
        print('servers stopped', flush=True)
    return max(rcs.values()) if len(rcs) == len(tracks) else 1


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    revision = sys.argv[2] if len(sys.argv) > 2 else 'r0'
    if command == 'check':
        name, plan = layout(gpu_table())
        print(json.dumps(dict(layout=name, plan=plan), indent=1))
    elif command == 'run':
        run(revision)
    elif command == 'staged':
        staged(revision)
    elif command == 'track':   # one track, waiting for its GPUs: track REVISION TRACK
        staged(revision, [sys.argv[3]])
    elif command == 'stop':
        servers.stop_recorded(runner.BASE/revision)
    else:
        raise SystemExit(__doc__)
