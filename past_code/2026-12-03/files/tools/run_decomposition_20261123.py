#!/usr/bin/env python
"""Decomposition of the oracle gap on AgenticPay (2026-11-23). DIAGNOSTIC arms, not methods.

Background: under the official Qwen3-14B seller, the oracle ceiling
(runs/ap_oracle_ceiling_20261123/r2: real seller as response model, true minimum as
belief) beat OG by +22.4 and the prior-free BPG by +20.7; in 23 of 26 tasks the two
diverged in rounds 1-2, where the prior-free BPG is held to OG.

Arms (one seller condition: the official Qwen3-14B seller; one campaign, same server):
  og                 fair OG schedule (reference)
  uniform_online     prior-free BPG (reference; gate 2, uniform prior, shared bank)
  nogate             as uniform_online, gate removed (min_obs 0)
  truefloor          as uniform_online, belief = point mass at the TRUE minimum, native bank
  truefloor_nogate   both changes
All keep the prior-free BPG's hand-written response model, update, candidate shapes,
0.25 margin and narrator (framework/ap_decomposition_20261123.py).

Reading: arm minus og and arm minus uniform_online per task, with cluster-bootstrap
intervals. Compared descriptively (different server session) with the r2 oracle
(85.7; +22.4 over OG). What the best arm leaves of the oracle gap is the part a better
seller response model would have to recover.

Tasks, scoring and seed: those of r2 (27 tasks, seed 2026112321; smoke on the same four
tasks, seed 2026112320). Server: Qwen3-14B on port 8055 (so it never collides with r2,
whose second stage uses 8051/8052). This tool never starts a server.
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
BASE = ROOT/'runs/ap_decomposition_20261123'
PORT = 8055
ENDPOINT = f'http://127.0.0.1:{PORT}/v1/chat/completions'
BUYER = dict(model='Qwen3-14B', endpoint=ENDPOINT)
TRACKS = dict(official_seller=dict(guard='off', seller=dict(model='Qwen3-14B', endpoint=ENDPOINT),
                                   label='official AgenticPay seller code, prompt and model (Qwen3-14B)'))
DECOMP = [dict(id='nogate', kind='adaptive', module='decomp', update=True, prior='uniform', bank='shared', min_obs=0),
          dict(id='truefloor', kind='adaptive', module='decomp', update=True, prior='true_minimum', bank='native', min_obs=2),
          dict(id='truefloor_nogate', kind='adaptive', module='decomp', update=True, prior='true_minimum', bank='native', min_obs=0)]
ARMS = list(fx.ARMS)+DECOMP
ARM_IDS = [a['id'] for a in ARMS]
INFORMATION_ENV = fx.INFORMATION_ENV
SEEDS = [2026112321]
SMOKE_SEED = fx.SMOKE_SEED
SMOKE_TASKS = fx.SMOKE_TASKS
WRAPPER = 'tools/agenticpay_decomposition_repro_20261123.py'
SOURCES = sorted(set(fx.SOURCES) | {WRAPPER, 'tools/run_decomposition_20261123.py', 'framework/ap_decomposition_20261123.py',
                                    'framework/ap_oracle_rollout_20261123.py', 'tools/agenticpay_oracle_repro_20261123.py',
                                    'tools/agenticpay_family_extension_repro_20261123.py'})
ORACLE_REF = dict(run='runs/ap_oracle_ceiling_20261123/r2', seller='official_seller', og=63.32, uniform_online=65.00, oracle_rollout=85.73)
READING = dict(
    unit='task (one seed); only_multi_products/Task1 scored as the mean over its two products',
    clusters='scenario group (basic, s1..s10): 11 clusters, cluster-bootstrap 95% interval',
    primary='each decomposition arm minus uniform_online and minus og, mean over the 27 tasks, with the interval',
    reference=f"the r2 oracle under the same seller: {ORACLE_REF['oracle_rollout']} (OG {ORACLE_REF['og']}); a different server "
              'session, so compared descriptively through each run\'s own OG',
    not_claimed='a deployable method (the true-minimum arms read hidden information)',
    frozen='arms, tasks, seed and this reading are fixed before any episode runs; no task is rerun for its score')


def prepare(out):
    tasks = fx.task_list()
    manifest = dict(purpose='Which part of the oracle gap comes from the observation gate, which from the belief about the minimum.',
                    tracks=TRACKS, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=tasks, blocks=list(TRACKS),
                    smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=ARM_IDS), information_env=INFORMATION_ENV,
                    reading=READING, success=dict(min_gain=fx.SUCCESS['min_gain']), oracle_reference=ORACLE_REF,
                    sources={f: fixed.sha(ROOT/f) for f in SOURCES},
                    budget=dict(batches=len(ARMS)*len(SEEDS), episodes=len(ARMS)*len(SEEDS)*len(tasks), smoke_episodes=len(ARMS)*len(SMOKE_TASKS)),
                    servers=f'Started by tools/launch_decomposition_20261123.py: Qwen3-14B on port {PORT}.')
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
                    caveat='Diagnostic; one seed; the true-minimum arms read hidden information.')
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
