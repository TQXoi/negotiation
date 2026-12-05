#!/usr/bin/env python
"""Accept-rule fix on AgenticPay (2026-11-23), official Qwen3-14B seller. DIAGNOSTIC development arms.

Finding that motivates it (runs/ap_decomposition_20261123/r1): every below-minimum deal of
every BPG arm, including the arm told the TRUE minimum, came from a model decision in which
the bank's early cap had removed all protected candidates (framework/ap_accept_fix_20261123.py).

Arms (one campaign, same server, one seed):
  og                   fair OG schedule (reference)
  uniform_online       prior-free BPG (reference: shared bank, floors dropped by the cap)
  native               uniform prior, native bank, floors dropped by the cap (isolates the bank switch)
  fixaccept            uniform prior, native bank, floors KEPT under the cap
  fixaccept_truefloor  exact true minimum, native bank, floors kept (diagnostic: hidden information)
  fixaccept_nogate     as fixaccept without the two-observation gate
Reading: each arm minus og and minus uniform_online, paired by task, cluster-bootstrap
intervals; below-minimum deals and where they arise; the user decides next steps.

Tasks and seed as runs/ap_decomposition_20261123/r1 (27 tasks, seed 2026112321; smoke on the
same four tasks). Server: Qwen3-14B on port 8055. This tool never starts a server.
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
BASE = ROOT/'runs/ap_accept_fix_20261123'
PORT = 8055
ENDPOINT = f'http://127.0.0.1:{PORT}/v1/chat/completions'
BUYER = dict(model='Qwen3-14B', endpoint=ENDPOINT)
TRACKS = dict(official_seller=dict(guard='off', seller=dict(model='Qwen3-14B', endpoint=ENDPOINT),
                                   label='official AgenticPay seller code, prompt and model (Qwen3-14B)'))
DECOMP = [dict(id='native', kind='adaptive', module='acceptfix', prior='uniform', keep_floors=False, min_obs=2),
          dict(id='fixaccept', kind='adaptive', module='acceptfix', prior='uniform', keep_floors=True, min_obs=2),
          dict(id='fixaccept_truefloor', kind='adaptive', module='acceptfix', prior='true_minimum', keep_floors=True, min_obs=2),
          dict(id='fixaccept_nogate', kind='adaptive', module='acceptfix', prior='uniform', keep_floors=True, min_obs=0)]
ARMS = list(fx.ARMS)+DECOMP
ARM_IDS = [a['id'] for a in ARMS]
INFORMATION_ENV = fx.INFORMATION_ENV
SEEDS = [2026112321]
SMOKE_SEED = fx.SMOKE_SEED
SMOKE_TASKS = fx.SMOKE_TASKS
WRAPPER = 'tools/agenticpay_accept_fix_repro_20261123.py'
SOURCES = sorted(set(fx.SOURCES) | {WRAPPER, 'tools/run_accept_fix_20261123.py', 'framework/ap_accept_fix_20261123.py',
                                    'framework/ap_decomposition_20261123.py',
                                    'framework/ap_oracle_rollout_20261123.py', 'tools/agenticpay_oracle_repro_20261123.py',
                                    'tools/agenticpay_family_extension_repro_20261123.py'})
ORACLE_REF = dict(run='runs/ap_oracle_ceiling_20261123/r2', seller='official_seller', og=63.32, uniform_online=65.00, oracle_rollout=85.73)
READING = dict(
    unit='task (one seed); only_multi_products/Task1 scored as the mean over its two products',
    clusters='scenario group (basic, s1..s10): 11 clusters, cluster-bootstrap 95% interval',
    primary='each arm minus uniform_online and minus og, mean over the 27 tasks, with the interval',
    reference=f"the r2 oracle under the same seller: {ORACLE_REF['oracle_rollout']} (OG {ORACLE_REF['og']}); a different server "
              'session, so compared descriptively through each run\'s own OG',
    not_claimed='a deployable method (the true-minimum arms read hidden information)',
    frozen='arms, tasks, seed and this reading are fixed before any episode runs; no task is rerun for its score')


def prepare(out):
    tasks = fx.task_list()
    manifest = dict(purpose='Does keeping the protected floors under the early cap remove the below-minimum deals, and what does it do to the score?',
                    tracks=TRACKS, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=tasks, blocks=list(TRACKS),
                    smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=ARM_IDS), information_env=INFORMATION_ENV,
                    reading=READING, success=dict(min_gain=fx.SUCCESS['min_gain']), oracle_reference=ORACLE_REF,
                    sources={f: fixed.sha(ROOT/f) for f in SOURCES},
                    budget=dict(batches=len(ARMS)*len(SEEDS), episodes=len(ARMS)*len(SEEDS)*len(tasks), smoke_episodes=len(ARMS)*len(SMOKE_TASKS)),
                    servers=f'Started by tools/launch_accept_fix_20261123.py: Qwen3-14B on port {PORT}.')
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
                    caveat='Development; one seed; tasks seen in development; fixaccept_truefloor reads hidden information.')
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
