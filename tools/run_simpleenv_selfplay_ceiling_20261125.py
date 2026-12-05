#!/usr/bin/env python
"""Self-play ceiling over OG on AgenticPay tasks with the SimpleEnv-style seller (2026-11-25). A MODIFIED BENCHMARK.

User, 2026-11-25: "你先分别试试 14B 对 14B 和 30B 对 30B，两个实验卖家都用...你按照 SimpleEnv 方式修改的更强的卖家".
Same design as tools/run_simpleenv_seller_ceiling_20261124.py (arms og / uniform_online / oracle_rollout, 27 tasks,
seed 2026112321, smoke gate, seller temperature 0), except that the buyer narrator and the seller are the SAME model,
served by ONE server:

  self14_{neutral,unyielding}   Qwen3-14B buyer and seller, port 8051
  self30_{neutral,unyielding}   Qwen3-30B-A3B-Instruct-2507 buyer and seller, port 8052

Only the neutral and unyielding personas (user, 2026-11-24). Within one model the personas run in that order and the
smoke gate is applied to the first. Arms are compared only within a track. The 14B self-play track is the
only one whose buyer matches earlier AgenticPay campaigns; the 30B buyer has not been used before.

This tool never starts a model server; tools/launch_simpleenv_selfplay_ceiling_20261125.py does.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import run_simpleenv_seller_ceiling_20261124 as sc  # noqa: E402

oc, fx, base, fixed = sc.oc, sc.fx, sc.base, sc.fixed
BASE = ROOT/'runs/ap_simpleenv_selfplay_ceiling_20261125'
PERSONAS = ['neutral', 'unyielding']
MODELS = {'14b': dict(model='Qwen3-14B', endpoint='http://127.0.0.1:8051/v1/chat/completions'),
          '30b': dict(model='Qwen3-30B-A3B-Instruct-2507', endpoint='http://127.0.0.1:8052/v1/chat/completions')}
TRACKS = {f'self{g[:2]}_{p}': dict(guard='off', group=g, buyer=m, seller=m, simpleenv=dict(sc.SIMPLEENV, persona=p),
                                   label=f'MODIFIED benchmark: AgenticPay tasks, SimpleEnv seller ({p}); buyer and seller both '
                                         f'{m["model"]}, temperature 0')
          for g, m in MODELS.items() for p in PERSONAS}
GROUPS = {g: [t for t, s in TRACKS.items() if s['group'] == g] for g in MODELS}
ARMS = sc.ARMS
ARM_IDS = sc.ARM_IDS
SOURCES = sorted(set(sc.SOURCES) | {'tools/run_simpleenv_selfplay_ceiling_20261125.py',
                                    'tools/launch_simpleenv_selfplay_ceiling_20261125.py'})
READING = dict(sc.READING,
               unit=sc.READING['unit']+'; paired within a track (one model, one persona)',
               model_comparison='14B and 30B self-play are separate experiments on separate servers; their difference mixes '
                                'buyer and seller model and is descriptive only',
               not_claimed=sc.READING['not_claimed']+'; a buyer-model effect separated from a seller-model effect')


def view(manifest, track):
    """The manifest as the shared helpers expect it: one buyer (this track's)."""
    return dict(manifest, buyer=manifest['tracks'][track]['buyer'])


def prepare(out):
    tasks = fx.task_list()
    manifest = dict(
        purpose='Room above OG on AgenticPay tasks with the SimpleEnv-style seller in self-play (14B vs 14B, 30B vs 30B).',
        tracks=TRACKS, groups=GROUPS, persona_order=PERSONAS, buyer='per track: tracks[*].buyer', arms=ARMS, seeds=sc.SEEDS,
        tasks=tasks, smoke=dict(seed=sc.SMOKE_SEED, tasks=sc.SMOKE_TASKS, arms=ARM_IDS), smoke_gate=sc.GATE,
        information_env=oc.INFORMATION_ENV, reading=READING, success=dict(min_gain=sc.BAR), reference=sc.REFERENCE,
        sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        oracle=dict(threads=oc.ORACLE_THREADS, task_timeout_s=oc.ORACLE_TASK_TIMEOUT, reads_true_minimum=True, queries_real_seller=True),
        deviations=['seller temperature 0 instead of SimpleEnv 0.7 (oracle rollouts must reproduce the live seller)',
                    'a below-minimum ask or deal is held at the last ask instead of SimpleEnv\'s cost-revealing overwrite',
                    'buyer narrator = seller model (self-play); earlier AgenticPay campaigns used a Qwen3-14B buyer throughout'],
        budget=dict(episodes_per_track=len(ARMS)*len(sc.SEEDS)*len(tasks), smoke_episodes_per_track=len(ARMS)*len(sc.SMOKE_TASKS)),
        servers='Started by tools/launch_simpleenv_selfplay_ceiling_20261125.py: one server per model group '
                '(Qwen3-14B on 8051, Qwen3-30B-A3B-Instruct-2507 on 8052), each stopped when its group ends.')
    assert len(tasks) == 27
    fixed.immutable(out/'manifest.json', manifest)
    for arm in ARMS:
        fixed.immutable(out/'versions'/arm['id']/'config.json', arm)
    return manifest


def plan(manifest, out, track):
    return sc.plan(view(manifest, track), out, track)


def analyze(manifest, out, track):
    a = sc.analyze(view(manifest, track), out, track)
    a['models'] = dict(buyer=TRACKS[track]['buyer']['model'], seller=TRACKS[track]['seller']['model'])
    fixed.save(out/f'analysis_{track}.json', a)
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--revision', default='r0')
    parser.add_argument('--track', choices=list(TRACKS))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--gate', action='store_true', help='apply the smoke gate after this track\'s smoke batches')
    args = parser.parse_args()
    out = BASE/args.revision
    manifest = prepare(out)
    tracks = [args.track] if args.track else list(TRACKS)
    for track in tracks:
        jobs = plan(manifest, out, track)
        print(json.dumps(dict(out=str(out), track=track, arms=ARM_IDS, tasks=len(manifest['tasks']), batches=len(jobs),
                              finished=sum((Path(j['dest'])/'passed.json').exists() for j in jobs)), indent=1), flush=True)
    if args.analyze:
        for track in tracks:
            a = analyze(manifest, out, track)
            print(json.dumps(dict(track=track, verdict=a['verdict'], gaps=a['gaps'], harder=a.get('harder_than_guarded30'),
                                  outcomes=a['outcomes_with_walkaway']), indent=1))
        return
    if not args.execute:
        print('Prepared only. Nothing was run.')
        return
    if len(tracks) != 1:
        raise SystemExit('--execute needs --track')
    track = tracks[0]
    v = view(manifest, track)
    oc.TRACKS = manifest['tracks']
    base.preflight(v, track)
    jobs = plan(manifest, out, track)
    fixed.save(out/f'jobs_{track}.json', jobs)
    failures = []
    for number, job in enumerate(jobs):
        if job['phase'] == 'development' and number == len(manifest['arms']) and args.gate:
            g = sc.smoke_gate(v, out, track)
            print('smoke gate', json.dumps(g), flush=True)
            if not g['passed']:
                fixed.save(out/f'status_{track}.json', dict(stage='stopped_at_smoke_gate', gate=g, updated_epoch=time.time()))
                raise SystemExit(3)
        fixed.save(out/f'status_{track}.json', dict(stage='running', batch=number, total=len(jobs), failures=failures,
                                                    current={k: job[k] for k in ['phase', 'arm', 'seed', 'dest']}, updated_epoch=time.time()))
        try:
            r = fx.run_batch(job)
        except AssertionError as exc:            # kept for inspection, reported, never rerun for its score
            failures.append(dict(phase=job['phase'], arm=job['arm'], error=str(exc)[:500]))
            print(track, job['phase'], job['arm'], 'FAILED', str(exc)[:300], flush=True)
            if job['phase'] == 'smoke':
                fixed.save(out/f'status_{track}.json', dict(stage='smoke_failed', failures=failures, updated_epoch=time.time()))
                raise SystemExit(4)
            continue
        print(track, job['phase'], job['arm'], job['seed'], round(r['mean'], 3), r['outcomes'], flush=True)
        if job['phase'] == 'development':
            analyze(manifest, out, track)
    a = analyze(manifest, out, track)
    fixed.save(out/f'status_{track}.json', dict(stage='complete', failures=failures, updated_epoch=time.time(), verdict=a['verdict']))


if __name__ == '__main__':
    main()
