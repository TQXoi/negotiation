#!/usr/bin/env python
"""Pre-register and run the AgoraBench vanilla comparison (2026-11-24) on owned servers, then stop them.

  python tools/launch_agorabench_bpg_20261124.py prepare [REVISION]   write the frozen manifest only
  python tools/launch_agorabench_bpg_20261124.py run     [REVISION]   wait for idle GPUs, start Qwen3-14B (8051) and
                                                                      Qwen3-30B-A3B-Instruct-2507 (8052), run, stop
Same GPU rules and layout preference as tools/launch_simpleenv_seller_ceiling_20261124.py.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_simpleenv_seller_ceiling_20261124 as C  # noqa: E402  (sets the layout preference and the GPU rules)
import run_agorabench_bpg_20261124 as ab  # noqa: E402

L = C.L
SOURCES = ['tools/run_agorabench_bpg_20261124.py', 'tools/launch_agorabench_bpg_20261124.py',
           'framework/ap_information_ablation_20261119.py', 'framework/ap_belief_adaptive_20261111.py']
ARGS = ['--market', 'vanilla', '--epoch', '10', '--rounds', '10', '--arms', 'og_ab,og,bpg', '--seller-temperature', '0.7']
READING = dict(
    benchmark=f'AgoraBench {ab.AB_COMMIT} (no licence file: imported from its checkout, never copied), market vanilla: '
              '10 products x 10 sessions x 3 arms, at most 10 buyer turns',
    models='buyer narrator Qwen3-14B temperature 0 (all arms); seller Qwen3-30B-A3B-Instruct-2507 temperature 0.7 '
           '(the repo sets none); per-call seller seed from (product, session, call), the same for every arm',
    arms=dict(og_ab="AgoraBench's own OG method (paper baseline)", og='OG default of our BPG code', bpg='prior-free online BPG '
              '(uniform_online, unchanged; its objective is still the AgenticPay score, not refitted to AgoraBench)'),
    primary='bpg minus og on the valid-only AgoraBench metric (a deal below the seller cost counts as no deal), '
            'per product mean over sessions, 10 products, product bootstrap 95% interval. '
            'BPG is better than OG on AgoraBench vanilla only if the mean is above 0 and the lower bound above 0.',
    secondary=['og minus og_ab and bpg minus og_ab', 'the original AgoraBench metric', 'deal rate, price quality '
               '(B-p)/(B-C) over valid deals, below-cost and over-budget deals, how sessions end (deal / quit by whom / '
               'round limit / substring end)', 'Action overrides (the narrator did not write the decided action)',
               'BPG deviations from OG'],
    not_claimed='other markets; the paper tables (different models, no LLM extraction, our Action-line deal price)',
    frozen='arms, products, sessions, models, temperatures and this reading are fixed before any session runs; '
           'no product is rerun for its score')


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def prepare(revision):
    out = ab.BASE/revision
    path = out/'manifest.json'
    manifest = dict(purpose='AgoraBench vanilla: prior-free AgenticPay BPG versus OG (user choice 2026-11-24)',
                    args=ARGS, reading=READING, sources={f: sha(f) for f in SOURCES}, agorabench_commit=ab.AB_COMMIT)
    if path.exists():
        old = json.loads(path.read_text())
        assert old == manifest, f'{path} differs from this code: use a new revision'
        return out
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1))
    return out


def run(revision):
    out = prepare(revision)
    tracks = ['simpleenv_neutral']                      # any non-official track: both models
    for attempt in range(5):
        L.wait_for_layout(out, tracks, poll=60)
        C.ports_free()
        try:
            services = L.start(out, tracks)
            break
        except (RuntimeError, TimeoutError) as exc:
            (out/f'start_failure_{attempt}.json').write_text(json.dumps(dict(error=repr(exc), epoch=time.time())))
            time.sleep(120)
    else:
        raise SystemExit(1)
    try:
        with (out/'driver.log').open('a') as log:
            rc = subprocess.run([sys.executable, str(ROOT/'tools/run_agorabench_bpg_20261124.py'), '--revision', revision,
                                 '--execute', *ARGS], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS='1')).returncode
    finally:
        L.servers.stop_processes([p for p, _ in services])
        (out/'services_stopped.json').write_text(json.dumps(dict(stopped_epoch=time.time(), services=[m for _, m in services],
                                                                 exit_code=locals().get('rc'))))
        print('servers stopped', flush=True)
    raise SystemExit(rc)


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    revision = sys.argv[2] if len(sys.argv) > 2 else 'r0'
    if command == 'prepare':
        print(prepare(revision))
    elif command == 'run':
        run(revision)
    else:
        raise SystemExit(__doc__)
