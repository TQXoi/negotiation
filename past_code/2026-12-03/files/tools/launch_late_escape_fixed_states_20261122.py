#!/usr/bin/env python
"""Operate the late-escape fixed-state test: replay checks, owned model servers, execution, cleanup.

Reuses the server handling of tools/launch_closure_fixed_states_20261121.py
unchanged (one idle 80GB GPU, never GPU 4, never a device with another process,
never as root). This file changes no design decision.

Usage: launch_late_escape_fixed_states_20261122.py COMMAND [REVISION]

  replay   run every state's replay check (zero inference, no server needed)
  run      start both servers, execute the runner, analyze, and ALWAYS stop the
           servers this process started
  stop     stop servers recorded in services.json (only if still our own vLLM)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_closure_fixed_states_20261121 as servers  # noqa: E402
import run_late_escape_fixed_states_20261122 as runner  # noqa: E402

REVISION = sys.argv[2] if len(sys.argv) > 2 else 'r0'
OUT = runner.BASE/f'fixed_state_{REVISION}'


def replay(out):
    manifest = runner.prepare(out)
    for state in manifest['states']:
        r = runner.run_branch(state, 'replay_check', runner.SEEDS[0], out)
        print('replay ok', state['id'], r['score'], r['outcome'], flush=True)
    return manifest


def run(out):
    replay(out)
    services = servers.start(out)
    try:
        rc = subprocess.run([sys.executable, str(ROOT/'tools/run_late_escape_fixed_states_20261122.py'), '--execute', '--revision', REVISION], cwd=ROOT,
                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
    finally:
        servers.stop_processes([p for p, _ in services])
        runner.fixed.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services]))
        print('servers stopped', flush=True)
    raise SystemExit(rc)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'replay':
        replay(OUT)
    elif command == 'run':
        run(OUT)
    elif command == 'stop':
        servers.stop_recorded(OUT)
    else:
        raise SystemExit(__doc__)
