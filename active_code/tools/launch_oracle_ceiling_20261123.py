#!/usr/bin/env python
"""Operate the oracle-ceiling campaign of 2026-11-23: owned servers, one seller condition at a time, cleanup.

  python tools/launch_oracle_ceiling_20261123.py check  [REVISION]         GPU layout per track; starts nothing
  python tools/launch_oracle_ceiling_20261123.py staged [REVISION]         30B + constraint first, then the official seller
  python tools/launch_oracle_ceiling_20261123.py track  REVISION TRACK     one track
  python tools/launch_oracle_ceiling_20261123.py stop   [REVISION]

Same GPU rules, layouts and server arguments as tools/launch_family_extension_20261123.py
(never GPU 4, never a device with another process, never as root; wait for idle
GPUs; retry a failed server start up to five times; ALWAYS stop the servers it started).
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
import run_oracle_ceiling_20261123 as runner  # noqa: E402

L.runner = runner   # L.start and L.wait_for_layout record to this campaign's directory


def run_tracks(out, tracks):
    services = L.start(out, tracks)
    rcs = {}
    try:
        procs = {}
        for track in tracks:
            log = (out/f'driver_{track}.log').open('a')
            procs[track] = subprocess.Popen([sys.executable, str(ROOT/'tools/run_oracle_ceiling_20261123.py'), '--execute',
                                             '--revision', out.name, '--track', track], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
        for track, proc in procs.items():
            rcs[track] = proc.wait()
            print(track, 'exit', rcs[track], flush=True)
    finally:
        L.servers.stop_processes([p for p, _ in services])
        stopped = dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services], exit_codes=rcs, services=[m for _, m in services])
        runner.fixed.save(out/f"services_stopped_{'+'.join(tracks)}.json", stopped)
        runner.fixed.save(out/'services_stopped.json', stopped)
        print('servers stopped', flush=True)
    return max(rcs.values()) if len(rcs) == len(tracks) else 1


def staged(revision, tracks=tuple(runner.TRACKS)):
    out = runner.BASE/revision
    runner.prepare(out)
    codes = {}
    for track in tracks:
        L.wait_for_layout(out, [track], poll=60)
        for _ in range(30):                           # TIME-WAIT sockets of the previous stage
            try:
                for port in (L.SMALL[1], L.LARGE[1]):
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
                print(track, 'server start failed, attempt', attempt, repr(exc), flush=True)
                runner.fixed.save(out/f'start_failure_{track}_{attempt}.json', dict(error=repr(exc), epoch=time.time()))
                time.sleep(120)
                L.wait_for_layout(out, [track], poll=60)
        else:
            codes[track] = 1
        print(track, 'exit', codes[track], flush=True)
        if codes[track] != 0:
            break
    raise SystemExit(max(codes.values()))


def together(revision):
    """Both seller conditions at once on one set of servers (14B: buyer of both and the official seller; 30B: the
    constrained seller), as in the 11/22 campaign. Result directories are unique per process (no collisions)."""
    out = runner.BASE/revision
    runner.prepare(out)
    tracks = list(runner.TRACKS)
    for attempt in range(5):
        L.wait_for_layout(out, tracks, poll=60)
        try:
            raise SystemExit(run_tracks(out, tracks))
        except (RuntimeError, TimeoutError) as exc:
            print('server start failed, attempt', attempt, repr(exc), flush=True)
            runner.fixed.save(out/f'start_failure_together_{attempt}.json', dict(error=repr(exc), epoch=time.time()))
            time.sleep(120)
    raise SystemExit(1)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    revision = sys.argv[2] if len(sys.argv) > 2 else 'r0'
    if command == 'check':
        rows = L.gpu_table()
        print(json.dumps({t: L.layout_for(rows, [t]) for t in runner.TRACKS}, indent=1))
    elif command == 'staged':   # staged REVISION [TRACK,TRACK]: order of the seller conditions
        staged(revision, sys.argv[3].split(',') if len(sys.argv) > 3 else tuple(runner.TRACKS))
    elif command == 'track':
        staged(revision, [sys.argv[3]])
    elif command == 'together':
        together(revision)
    elif command == 'stop':
        L.servers.stop_recorded(runner.BASE/revision)
    else:
        raise SystemExit(__doc__)
