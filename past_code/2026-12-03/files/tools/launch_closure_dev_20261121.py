#!/usr/bin/env python
"""Operate the closure-control development campaign: owned servers, execution, cleanup.

  run    start both servers on one idle 80GB GPU, execute tools/run_closure_dev_20261121.py,
         and ALWAYS stop the servers this process started
  stop   stop servers recorded in the campaign's services.json (only if still our own vLLM)

Server handling is the same code as tools/launch_closure_fixed_states_20261121.py.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_closure_fixed_states_20261121 as base  # noqa: E402
import run_closure_dev_20261121 as dev  # noqa: E402


def run(out):
    dev.prepare(out, dev.BASE/'fixed_state_r0')
    services = base.start(out)
    try:
        rc = subprocess.run([sys.executable, str(ROOT/'tools/run_closure_dev_20261121.py'), '--execute'], cwd=ROOT,
                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
    finally:
        base.stop_processes([p for p, _ in services])
        base.runner.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services]))
        print('servers stopped', flush=True)
    raise SystemExit(rc)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    out = dev.BASE/'development_r0'
    if command == 'run':
        run(out)
    elif command == 'stop':
        base.stop_recorded(out)
    else:
        raise SystemExit(__doc__)
