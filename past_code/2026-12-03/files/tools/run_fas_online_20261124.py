#!/usr/bin/env python
"""Floor-anchored seller model (FAS, fitting level L1) online, official Qwen3-14B seller (2026-11-24).

The response model (framework/ap_floor_anchored_seller_20261124.py) was fitted offline with labels on
the 28 OTHER multi-seller tasks (runs/ap_floor_anchored_seller_20261124/fit_r0); the floor prior is
uniform; no arm reads hidden information. Offline replay on held-out logs: +4.3 vs OG, +3.6 vs the
prior-free BPG (matched seller model). This run tests it live.

Arms (one campaign, same server, one seed):
  og              fair OG schedule (reference)
  uniform_online  prior-free BPG (reference)
  fas             FAS, model fitted on the official 14B seller's other-task logs (matched seller type)
  fas_mixture     FAS, mixture of the 14B and the 30B+guard seller types, uniform type prior (seller-agnostic)
Both FAS arms: OG offers, belief-chosen accept rule, no observation gate, 0.25 margin.
Reading: each FAS arm minus og and minus uniform_online, paired by task, cluster-bootstrap intervals;
below-minimum deals; offline-replay prediction vs live result.

The same 27 tasks as the accept-fix campaign of 2026-11-23, seed 2026112421; smoke on the same four
tasks with seed 2026112420. Server: Qwen3-14B on port 8055. This tool never starts a server.
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import run_family_extension_20261123 as fx  # noqa: E402
import run_seller_condition_20261122 as base  # noqa: E402

fixed = fx.fixed
BASE = ROOT/'runs/ap_fas_online_20261124'
PORT = 8055
ENDPOINT = f'http://127.0.0.1:{PORT}/v1/chat/completions'
BUYER = dict(model='Qwen3-14B', endpoint=ENDPOINT)
TRACKS = dict(official_seller=dict(guard='off', seller=dict(model='Qwen3-14B', endpoint=ENDPOINT),
                                   label='official AgenticPay seller code, prompt and model (Qwen3-14B)'))
FIT = ROOT/'runs/ap_floor_anchored_seller_20261124/fit_r0'
PARAMS_14B = str(FIT/'params_official14b.json')
PARAMS_30B = str(FIT/'params_guarded30b.json')
DECOMP = [dict(id='fas', kind='adaptive', module='fas', params=PARAMS_14B, prior='uniform', min_obs=0, min_gain=.25),
          dict(id='fas_mixture', kind='adaptive', module='fas', params=[PARAMS_14B, PARAMS_30B], prior='uniform', min_obs=0, min_gain=.25)]
ARMS = list(fx.ARMS)+DECOMP
ARM_IDS = [a['id'] for a in ARMS]
INFORMATION_ENV = fx.INFORMATION_ENV
SEEDS = [2026112421]
SMOKE_SEED = 2026112420
SMOKE_TASKS = fx.SMOKE_TASKS
WRAPPER = 'tools/agenticpay_fas_repro_20261124.py'
SOURCES = sorted(set(fx.SOURCES) | {WRAPPER, 'tools/run_fas_online_20261124.py', 'framework/ap_floor_anchored_seller_20261124.py',
                                    'framework/ap_decomposition_20261123.py', 'framework/ap_oracle_rollout_20261123.py',
                                    'tools/agenticpay_oracle_repro_20261123.py', 'tools/agenticpay_family_extension_repro_20261123.py',
                                    'runs/ap_floor_anchored_seller_20261124/fit_r0/params_official14b.json',
                                    'runs/ap_floor_anchored_seller_20261124/fit_r0/params_guarded30b.json'})
OFFLINE_PREDICTION = dict(source='runs/ap_floor_anchored_seller_20261124/fit_r0/checks/official14b_on_test_official.json',
                          fas_minus_og=4.32, fas_minus_uniform_online=3.59,
                          mixture_source='runs/ap_floor_anchored_seller_20261124/fit_r0/checks/mixture_on_test_official.json',
                          fas_mixture_minus_og=2.06, fas_mixture_minus_uniform_online=1.32)
ORACLE_REF = dict(run='runs/ap_oracle_ceiling_20261123/r2', seller='official_seller', og=63.32, uniform_online=65.00, oracle_rollout=85.73)
READING = dict(
    unit='task (one seed); only_multi_products/Task1 scored as the mean over its two products',
    clusters='scenario group (basic, s1..s10): 11 clusters, cluster-bootstrap 95% interval',
    primary='each arm minus uniform_online and minus og, mean over the 27 tasks, with the interval',
    reference=f"the r2 oracle under the same seller: {ORACLE_REF['oracle_rollout']} (OG {ORACLE_REF['og']}); a different server "
              'session, so compared descriptively through each run\'s own OG',
    offline_prediction=OFFLINE_PREDICTION,
    not_claimed='confirmation (development tasks, one seed); the fas arm uses the knowledge of which seller model it faces',
    frozen='arms, tasks, seed and this reading are fixed before any episode runs; no task is rerun for its score')


def prepare(out):
    tasks = fx.task_list()
    manifest = dict(purpose='Does the L1-fitted floor-anchored seller model, used only to decide when to accept, beat OG and the prior-free BPG live?',
                    tracks=TRACKS, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=tasks, blocks=list(TRACKS),
                    smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=ARM_IDS), information_env=INFORMATION_ENV,
                    reading=READING, success=dict(min_gain=fx.SUCCESS['min_gain']), oracle_reference=ORACLE_REF,
                    sources={f: fixed.sha(ROOT/f) for f in SOURCES},
                    budget=dict(batches=len(ARMS)*len(SEEDS), episodes=len(ARMS)*len(SEEDS)*len(tasks), smoke_episodes=len(ARMS)*len(SMOKE_TASKS)),
                    servers=f'Started by tools/launch_fas_online_20261124.py: Qwen3-14B on port {PORT}.')
    assert len(tasks) == 27
    fixed.immutable(out/'manifest.json', manifest)
    for arm in ARMS:
        fixed.immutable(out/'versions'/arm['id']/'config.json', arm)
    return manifest


def batch(manifest, out, track, arm, seed, tasks=None, phase='development'):
    job = base.batch(manifest, out, track, arm, seed, tasks, phase)
    job['argv'][1] = str(ROOT/WRAPPER)
    return job


def plan(manifest, out, track):
    smoke = manifest['smoke']
    jobs = [batch(manifest, out, track, a, smoke['seed'], smoke['tasks'], 'smoke') for a in manifest['arms']]
    for seed in manifest['seeds']:
        for arm in manifest['arms']:
            jobs.append(batch(manifest, out, track, arm, seed))
    return jobs


def collect(manifest, out, track):
    episodes = []
    for job in plan(manifest, out, track):
        dest = Path(job['dest'])
        if job['phase'] != 'development' or not (dest/'passed.json').exists():
            continue
        decisions = collections.defaultdict(list)
        for x in fixed.rows(dest/'decisions.jsonl'):
            decisions[(x['family'], x['task'])].append(x)
        for r in fixed.rows(dest/'tasks.jsonl'):
            if r['returncode'] != 0 or not r['summary']:
                continue
            s, ds = r['summary'], decisions[(r['family'], r['task'])]
            value, source = fx.score(s)
            episodes.append(dict(block=track, arm=job['arm'], seed=job['seed'], family=r['family'], task=r['task'], score=value,
                                 score_source=source, outcome=fx.classify(s), rounds=fx.rounds(s), price_quality=fx.price_quality(s),
                                 triggers=[], deviated=any(d['decision'].get('deviated') for d in ds), first_accept=None,
                                 decisions=len(ds), deviations=sum(bool(d['decision'].get('deviated')) for d in ds),
                                 early_deviations=sum(bool(d['decision'].get('deviated')) and d['round'] <= 2 for d in ds)))
    return episodes


def pairwise(episodes, a, b):
    sa = {(e['family'], e['task']): e['score'] for e in episodes if e['arm'] == a}
    sb = {(e['family'], e['task']): e['score'] for e in episodes if e['arm'] == b}
    keys = sorted(set(sa) & set(sb))
    if not keys:
        return None
    diffs = [sa[k]-sb[k] for k in keys]
    return dict(tasks=len(keys), difference=sum(diffs)/len(diffs),
                interval=fx.dev.bootstrap_interval(diffs, [fx.dev.scenario_group(k[1]) for k in keys]),
                better=sum(d > 1 for d in diffs), worse=sum(d < -1 for d in diffs))


def analyze(manifest, out, track='official_seller'):
    episodes = collect(manifest, out, track)
    fixed.save(out/f'episodes_{track}.json', episodes)
    table = fx.summarise(manifest, episodes, track)
    pairs = {f'{a}_minus_{b}': pairwise(episodes, a, b) for a in ARM_IDS for b in ('og', 'uniform_online') if a != b and a != 'og'}
    means = {a: table[a]['mean'] for a in ARM_IDS if table.get(a, {}).get('complete')}
    oracle_view = None
    if 'og' in means:
        oracle_gap_over_og = ORACLE_REF['oracle_rollout']-ORACLE_REF['og']
        oracle_view = {a: dict(minus_own_og=means[a]-means['og'], share_of_oracle_gain=(means[a]-means['og'])/oracle_gap_over_og)
                       for a in means if a != 'og'}
    deviations = {a: dict(decisions=sum(e['decisions'] for e in episodes if e['arm'] == a),
                          deviations=sum(e['deviations'] for e in episodes if e['arm'] == a),
                          early_deviations=sum(e['early_deviations'] for e in episodes if e['arm'] == a)) for a in ARM_IDS}
    analysis = dict(track=track, arms=table, pairwise=pairs, against_oracle=oracle_view, deviations=deviations,
                    quality={a: fx.arm_quality(episodes, a) for a in ARM_IDS}, reading=manifest['reading'],
                    caveat='Development; one seed; the 27 tasks were seen in development (but never used to fit the FAS model).')
    fixed.save(out/f'analysis_{track}.json', analysis)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--revision', default='r0')
    parser.add_argument('--track', choices=list(TRACKS), default='official_seller')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    out = BASE/args.revision
    manifest = prepare(out)
    jobs = plan(manifest, out, args.track)
    print(json.dumps(dict(out=str(out), arms=ARM_IDS, batches=len(jobs), finished=sum((Path(j['dest'])/'passed.json').exists() for j in jobs)), indent=1), flush=True)
    if args.analyze:
        a = analyze(manifest, out, args.track)
        print(json.dumps(dict(pairwise=a['pairwise'], against_oracle=a['against_oracle']), indent=1))
        return
    if not args.execute:
        print('Prepared only. Nothing was run.')
        return
    base.preflight(manifest, args.track)
    fixed.save(out/f'jobs_{args.track}.json', jobs)
    for number, job in enumerate(jobs):
        fixed.save(out/f'status_{args.track}.json', dict(stage='running', batch=number, total=len(jobs),
                                                         current={k: job[k] for k in ['phase', 'arm', 'seed', 'dest']}, updated_epoch=time.time()))
        r = fx.run_batch(job)
        print(args.track, job['phase'], job['arm'], job['seed'], round(r['mean'], 3), r['outcomes'], r['score_sources'], flush=True)
        if job['phase'] == 'development':
            analyze(manifest, out, args.track)
    a = analyze(manifest, out, args.track)
    fixed.save(out/f'status_{args.track}.json', dict(stage='complete', updated_epoch=time.time(), pairwise=a['pairwise']))


if __name__ == '__main__':
    main()
