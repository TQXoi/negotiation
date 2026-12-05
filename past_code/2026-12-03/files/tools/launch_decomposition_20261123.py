#!/usr/bin/env python
"""Operate the oracle-gap decomposition of 2026-11-23: one owned Qwen3-14B server on port 8055.

  python tools/launch_decomposition_20261123.py check [REVISION]
  python tools/launch_decomposition_20261123.py run   [REVISION]   wait for one idle GPU, run, ALWAYS stop the server
  python tools/launch_decomposition_20261123.py stop  [REVISION]

GPU rules of tools/launch_family_extension_20261123.py (never GPU 4, never a device with
another process, never as root; a 40GB device is preferred). Port 8055 keeps it apart from
runs/ap_oracle_ceiling_20261123/r2, whose second stage uses 8051/8052.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_family_extension_20261123 as L  # noqa: E402
import run_decomposition_20261123 as runner  # noqa: E402

TRACK = 'official_seller'


def own_port():
    """Point the shared launcher helpers at this campaign (called by the commands, never at import)."""
    L.runner = runner
    L.SMALL = ('Qwen3-14B', runner.PORT)   # layout_for/start then serve Qwen3-14B on 8055


def run(revision):
    own_port()
    out = runner.BASE/revision
    runner.prepare(out)
    for attempt in range(5):
        L.wait_for_layout(out, [TRACK], poll=60)
        try:
            services = L.start(out, [TRACK])
        except (RuntimeError, TimeoutError) as exc:
            print('server start failed, attempt', attempt, repr(exc), flush=True)
            runner.fixed.save(out/f'start_failure_{attempt}.json', dict(error=repr(exc), epoch=time.time()))
            time.sleep(120)
            continue
        rc = None
        try:
            with (out/f'driver_{TRACK}.log').open('a') as log:
                rc = subprocess.run([sys.executable, str(ROOT/'tools/run_decomposition_20261123.py'), '--execute', '--revision', revision],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
        finally:
            L.servers.stop_processes([p for p, _ in services])
            runner.fixed.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services],
                                                               exit_code=rc, services=[m for _, m in services]))
            print('servers stopped', flush=True)
        raise SystemExit(rc if rc is not None else 1)
    raise SystemExit(1)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    revision = sys.argv[2] if len(sys.argv) > 2 else 'r0'
    if command == 'check':
        own_port()
        print(json.dumps(L.layout_for(L.gpu_table(), [TRACK])))
    elif command == 'run':
        run(revision)
    elif command == 'stop':
        own_port()
        L.servers.stop_recorded(runner.BASE/revision)
    else:
        raise SystemExit(__doc__)
