#!/usr/bin/env python
"""Operate the SimpleEnv-seller ceiling campaign of 2026-11-24: one set of owned servers, the personas one
after another (neutral, unyielding, begging, insulting), cleanup.

  python tools/launch_simpleenv_seller_ceiling_20261124.py check [REVISION]
  python tools/launch_simpleenv_seller_ceiling_20261124.py run   [REVISION] [PERSONA,PERSONA,...]
  python tools/launch_simpleenv_seller_ceiling_20261124.py stop  [REVISION]

GPU rules of tools/launch_family_extension_20261123.py (never GPU 4, never a device with another process,
never as root, wait for idle devices, ALWAYS stop the servers it started), with one change: the layout with
Qwen3-14B on a 40GB device and the 30B seller on one 80GB device is preferred, so that 80GB devices stay
free for the SimpleEnv experiments (the user's priority).
The smoke gate (run_simpleenv_seller_ceiling_20261124.GATE) is applied to the first persona; if it fails, or
a smoke batch fails, nothing further runs.
"""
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
import run_simpleenv_seller_ceiling_20261124 as runner  # noqa: E402

L.runner = runner
_layout = L.layout


def layout(rows):
    idle = [r for r in rows if r['idle'] and r['index'] not in L.FORBIDDEN]
    big = [r['index'] for r in idle if r['total'] >= 80000]
    small = [r['index'] for r in idle if 40000 <= r['total'] < 80000]
    if big and small:
        return 'mixed', [(*L.SMALL, [small[0]], '.92'), (*L.LARGE, [big[-1]], '.90')]
    return _layout(rows)


L.layout = layout


def ports_free():
    for _ in range(30):                               # TIME-WAIT sockets of an earlier campaign
        try:
            for port in (L.SMALL[1], L.LARGE[1]):
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', port))
            return
        except OSError:
            time.sleep(20)
    raise RuntimeError('ports 8051/8052 stay busy')


def run(revision, personas):
    out = runner.BASE/revision
    runner.prepare(out)
    tracks = [f'simpleenv_{p}' for p in personas]
    assert all(t in runner.TRACKS for t in tracks), tracks
    for attempt in range(5):
        L.wait_for_layout(out, tracks, poll=60)
        ports_free()
        try:
            services = L.start(out, tracks)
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
            with (out/f'driver_{track}.log').open('a') as log:
                argv = [sys.executable, str(ROOT/'tools/run_simpleenv_seller_ceiling_20261124.py'), '--execute',
                        '--revision', revision, '--track', track] + (['--gate'] if i == 0 else [])
                rcs[track] = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
            print(track, 'exit', rcs[track], flush=True)
            if rcs[track] in (3, 4):                   # smoke gate or smoke batch failed: stop the campaign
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
        print(json.dumps(dict(rows=rows, layout=L.layout_for(rows, list(runner.TRACKS))), indent=1))
    elif command == 'run':
        run(revision, sys.argv[3].split(',') if len(sys.argv) > 3 else runner.PERSONA_ORDER)
    elif command == 'stop':
        L.servers.stop_recorded(runner.BASE/revision)
    else:
        raise SystemExit(__doc__)
