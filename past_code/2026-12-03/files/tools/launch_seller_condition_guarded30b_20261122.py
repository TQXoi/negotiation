#!/usr/bin/env python
"""Launch the guarded-30B track after revision r0 of the seller-condition campaign has released its GPUs.

  python tools/launch_seller_condition_guarded30b_20261122.py run      # waits for r0, then runs g30_r0
  python tools/launch_seller_condition_guarded30b_20261122.py stop

Waits until runs/ap_seller_condition_20261122/r0/services_stopped.json exists (r0's
launcher always writes it after stopping its own servers), then starts its OWN
Qwen3-14B and Qwen3-30B servers with the same server code and arguments
(tools/launch_seller_condition_20261122.py: two idle 80GB GPUs, never GPU 4, never a
device with another process, never as root), runs the one track, and ALWAYS stops
the servers it started.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_seller_condition_20261122 as launch  # noqa: E402
import run_seller_condition_guarded30b_20261122 as g30  # noqa: E402

REVISION = 'g30_r0'
TRACK = 'guarded_strong_seller'


def run():
    g30.install()
    runner = launch.runner
    out = runner.BASE/REVISION
    runner.prepare(out)
    r0_done = runner.BASE/'r0'/'services_stopped.json'
    while not r0_done.exists():
        runner.fixed.save(out/'waiting.json', dict(waiting_for=str(r0_done), updated_epoch=time.time()))
        time.sleep(60)
    services = launch.start(out)
    rc = None
    try:
        with (out/f'driver_{TRACK}.log').open('a') as log:
            rc = subprocess.run([sys.executable, str(ROOT/'tools/run_seller_condition_guarded30b_20261122.py'), '--execute',
                                 '--revision', REVISION, '--track', TRACK], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
    finally:
        launch.servers.stop_processes([p for p, _ in services])
        runner.fixed.save(out/'services_stopped.json', dict(stopped_epoch=time.time(), pids=[m['pid'] for _, m in services], exit_code=rc))
        print('servers stopped', flush=True)
    raise SystemExit(rc if rc is not None else 1)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'run':
        run()
    elif command == 'stop':
        launch.servers.stop_recorded(launch.runner.BASE/REVISION)
    else:
        raise SystemExit(__doc__)
