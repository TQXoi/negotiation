#!/usr/bin/env python
"""Operate the self-play SimpleEnv-seller ceiling of 2026-11-25: one owned server per model group, its personas one
after another (neutral, then unyielding; smoke gate on the first), cleanup.

  python tools/launch_simpleenv_selfplay_ceiling_20261125.py check [REVISION]
  python tools/launch_simpleenv_selfplay_ceiling_20261125.py run   [REVISION] GROUP      GROUP = 14b or 30b
  python tools/launch_simpleenv_selfplay_ceiling_20261125.py stop  [REVISION] GROUP

The two groups are independent processes; each needs one server:
  14b   Qwen3-14B on port 8051: the smallest idle device with at least 40GB
  30b   Qwen3-30B-A3B-Instruct-2507 on port 8052: one idle 80GB device, else two idle 40GB devices (tensor parallel 2)
GPU rules of tools/launch_family_extension_20261123.py: never GPU 4, never a device with any other process, never as
root, wait for idle devices, ALWAYS stop the server it started. A file lock is held from the idle check until the
server is ready, so the two groups never pick the same device.
"""
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_family_extension_20261123 as L  # noqa: E402
import run_simpleenv_selfplay_ceiling_20261125 as runner  # noqa: E402

L.runner = runner
SERVER = {'14b': L.SMALL, '30b': L.LARGE}


def group_layout(rows, group):
    """Pure: (name, [(model, port, gpus, fraction)]) or (None, None)."""
    idle = [r for r in rows if r['idle'] and r['index'] not in L.FORBIDDEN]
    big = [r['index'] for r in idle if r['total'] >= 80000]
    small = [r['index'] for r in idle if 40000 <= r['total'] < 80000]
    if group == '14b':
        if small:
            return '40gb_14b', [(*SERVER[group], [small[0]], '.92')]
        if big:
            return '80gb_14b', [(*SERVER[group], [big[0]], '.90')]
    elif group == '30b':
        if big:
            return '80gb_30b', [(*SERVER[group], [big[0]], '.90')]
        if len(small) >= 2:
            return '40gbx2_30b', [(*SERVER[group], small[:2], '.92')]
    else:
        raise ValueError(group)
    return None, None


def port_free(port):
    for _ in range(30):                               # TIME-WAIT sockets of an earlier campaign
        try:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
            return
        except OSError:
            time.sleep(20)
    raise RuntimeError(f'port {port} stays busy')


def start_locked(out, group, poll=60):
    """Wait for idle devices, then start the group's server while holding the lock."""
    L.layout_for = lambda rows, tracks: group_layout(rows, group)
    lock = open(runner.BASE/'.gpu_select.lock', 'w')
    while True:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if group_layout(L.gpu_table(), group)[1] is not None:
                port_free(SERVER[group][1])
                return L.start(out, runner.GROUPS[group])
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
        runner.fixed.save(out/'waiting.json', dict(waiting_for_gpus=group, updated_epoch=time.time()))
        time.sleep(poll)


def run(revision, group):
    root = runner.BASE/revision
    runner.prepare(root)
    out = root/f'servers_{group}'
    out.mkdir(parents=True, exist_ok=True)
    tracks = runner.GROUPS[group]
    for attempt in range(5):
        try:
            services = start_locked(out, group)
            break
        except (RuntimeError, TimeoutError) as exc:
            print('server start failed, attempt', attempt, repr(exc), flush=True)
            runner.fixed.save(out/f'start_failure_{attempt}.json', dict(error=repr(exc), epoch=time.time()))
            time.sleep(120)
    else:
        raise SystemExit(1)
    rcs = {}
    try:
        for i, track in enumerate(tracks):
            with (root/f'driver_{track}.log').open('a') as log:
                argv = [sys.executable, str(ROOT/'tools/run_simpleenv_selfplay_ceiling_20261125.py'), '--execute',
                        '--revision', revision, '--track', track] + (['--gate'] if i == 0 else [])
                rcs[track] = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
            print(track, 'exit', rcs[track], flush=True)
            if rcs[track] in (3, 4):                   # smoke gate or smoke batch failed: stop this group
                break
    finally:
        L.servers.stop_processes([p for p, _ in services])
        runner.fixed.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services],
                                                          exit_codes=rcs, services=[m for _, m in services]))
        print('servers stopped', flush=True)
    raise SystemExit(max(rcs.values()) if rcs else 1)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    revision = sys.argv[2] if len(sys.argv) > 2 else 'r0'
    if command == 'check':
        rows = L.gpu_table()
        print(json.dumps(dict(rows=rows, layouts={g: group_layout(rows, g) for g in SERVER}), indent=1))
    elif command == 'run' and len(sys.argv) > 3:
        run(revision, sys.argv[3])
    elif command == 'stop' and len(sys.argv) > 3:
        L.servers.stop_recorded(runner.BASE/revision/f'servers_{sys.argv[3]}')
    else:
        raise SystemExit(__doc__)
