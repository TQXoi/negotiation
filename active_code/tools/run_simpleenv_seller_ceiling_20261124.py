#!/usr/bin/env python
"""Ceiling over OG on AgenticPay tasks with the SimpleEnv-style seller (2026-11-24). A MODIFIED BENCHMARK.

Question (user, 2026-11-24): with a harder, rule-following seller (the SimpleEnv / RLVR-protocol seller with
its four personas, framework/ap_simpleenv_seller_20261124), how much room is there above OG? Under the
official seller most of the oracle's +22.4 came from seller mistakes; under the guarded 30B seller the
ceiling was +5.45 because the seller conceded to its floor by its 4th reply.

Arms (as runs/ap_oracle_ceiling_20261123/r2, matched within a persona):
  og               fair OG schedule
  uniform_online   prior-free online BPG
  oracle_rollout   DIAGNOSTIC: true minimum as belief, the real seller (copied) as response model, every
                   bank candidate played out to the end, best simulated BuyerScore played
Seller conditions ("tracks"): Qwen3-30B-A3B-Instruct-2507 with the SimpleEnv seller prompt/protocol, one
track per persona, run in this order: neutral, unyielding, begging, insulting. Seller temperature 0 (the
AgenticPay v1 setting; SimpleEnv uses 0.7), so oracle rollouts reproduce the live seller; this is a
deliberate deviation from SimpleEnv, recorded in the manifest.
Buyer, tasks (27), seed (2026112321, one seed), scoring: as runs/ap_oracle_ceiling_20261123/r2.

Smoke gate (frozen): after the first persona's smoke batches, the run stops unless the seller produced a
parseable action in at least 90% of its model calls and no batch failed. The gate never looks at scores.

This tool never starts a model server; tools/launch_simpleenv_seller_ceiling_20261124.py does.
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
import run_oracle_ceiling_20261123 as oc  # noqa: E402

fx, base, fixed = oc.fx, oc.base, oc.fixed
BASE = ROOT/'runs/ap_simpleenv_seller_ceiling_20261124'
PERSONA_ORDER = ['neutral', 'unyielding', 'begging', 'insulting']
SELLER = dict(model='Qwen3-30B-A3B-Instruct-2507', endpoint='http://127.0.0.1:8052/v1/chat/completions')
SIMPLEENV = dict(temperature=0.0, max_tokens=2048, accept_closes_deal=True)
TRACKS = {f'simpleenv_{p}': dict(guard='off', seller=SELLER, simpleenv=dict(SIMPLEENV, persona=p),
                                 label=f'MODIFIED benchmark: AgenticPay tasks with the SimpleEnv seller ({p}), '
                                       'Qwen3-30B-A3B-Instruct-2507, temperature 0')
          for p in PERSONA_ORDER}
BUYER = oc.BUYER
ARMS = oc.ARMS
ARM_IDS = [a['id'] for a in ARMS]
SEEDS = oc.SEEDS
SMOKE_SEED, SMOKE_TASKS = oc.SMOKE_SEED, oc.SMOKE_TASKS
WRAPPER = 'tools/agenticpay_simpleenv_ceiling_repro_20261124.py'
SOURCES = sorted(set(oc.SOURCES) | {WRAPPER, 'tools/run_simpleenv_seller_ceiling_20261124.py',
                                    'framework/ap_simpleenv_seller_20261124.py', 'tools/agenticpay_oracle_repro_20261123.py'})
BAR = oc.BAR
GATE = dict(min_parse_rate=0.90)
REFERENCE = dict(run='runs/ap_oracle_ceiling_20261123/r2 (guarded_strong_seller) and runs/ap_family_extension_20261123/r1',
                 guarded30_oracle_minus_og=5.45, guarded30_og_price_quality=0.962, guarded30_og_rounds=6.9)
READING = dict(
    unit='task (27; only_multi_products/Task1 scored as the mean over its two products); one seed; paired within a persona',
    clusters='scenario group (basic, s1..s10): cluster-bootstrap 95% interval; a task bootstrap is reported too',
    primary=f'per persona: oracle_rollout minus og. Room above OG = at least +{BAR:g} with the lower bound above 0.',
    harder_seller='the SimpleEnv seller counts as harder than the guarded 30B seller for a persona if OG price quality on '
                  'valid deals is at most 0.90 (guarded 30B: 0.962) or OG ends without a deal in at least 15% of tasks',
    secondary=['uniform_online minus og', 'oracle_rollout minus uniform_online',
               'outcomes per arm: valid / no deal at the round limit / no deal before it (seller walked away)',
               'seller events: parse failures, held below-minimum asks or deals, quits, confirmations',
               'median ask / minimum by seller reply in OG episodes (concession speed, as in the 11/24 report)'],
    not_claimed='a deployable method (the oracle reads the minimum and queries the real seller); the official benchmark; '
                'the SimpleEnv seller at temperature 0.7',
    frozen='tracks, persona order, arms, tasks, seed, smoke gate and this reading are fixed before any episode runs; '
           'no task or seed is rerun for its score; a failed batch is kept and reported, not replaced')


def prepare(out):
    tasks = fx.task_list()
    manifest = dict(
        purpose='Room above OG on AgenticPay tasks with the SimpleEnv-style seller, per persona.',
        tracks=TRACKS, persona_order=PERSONA_ORDER, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=tasks,
        smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=ARM_IDS), smoke_gate=GATE,
        information_env=oc.INFORMATION_ENV, reading=READING, success=dict(min_gain=BAR), reference=REFERENCE,
        sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        oracle=dict(threads=oc.ORACLE_THREADS, task_timeout_s=oc.ORACLE_TASK_TIMEOUT, reads_true_minimum=True, queries_real_seller=True),
        deviations=['seller temperature 0 instead of SimpleEnv 0.7 (oracle rollouts must reproduce the live seller)',
                    'a below-minimum ask or deal is held at the last ask instead of SimpleEnv\'s cost-revealing overwrite'],
        budget=dict(episodes_per_track=len(ARMS)*len(SEEDS)*len(tasks), smoke_episodes_per_track=len(ARMS)*len(SMOKE_TASKS)),
        servers='Started by tools/launch_simpleenv_seller_ceiling_20261124.py: Qwen3-14B (buyer) on 8051, '
                'Qwen3-30B-A3B-Instruct-2507 (seller) on 8052; stopped at the end.')
    assert len(tasks) == 27
    fixed.immutable(out/'manifest.json', manifest)
    for arm in ARMS:
        fixed.immutable(out/'versions'/arm['id']/'config.json', arm)
    return manifest


def batch(manifest, out, track, arm, seed, tasks=None, phase='development'):
    job = oc.batch(manifest, out, track, arm, seed, tasks, phase)
    job['argv'][1] = str(ROOT/WRAPPER)
    assert job['env']['AP_SELLER_GUARD'] == 'off'
    job['env']['AP_SIMPLEENV_SELLER'] = json.dumps(dict(manifest['tracks'][track]['simpleenv'], log=str(Path(job['dest'])/'simpleenv_seller.jsonl')))
    return job


def plan(manifest, out, track):
    smoke = manifest['smoke']
    jobs = [batch(manifest, out, track, a, smoke['seed'], smoke['tasks'], 'smoke') for a in manifest['arms']]
    for seed in manifest['seeds']:
        for arm in manifest['arms']:
            jobs.append(batch(manifest, out, track, arm, seed))
    return jobs


def seller_events(dest):
    rows = fixed.rows(Path(dest)/'simpleenv_seller.jsonl') if (Path(dest)/'simpleenv_seller.jsonl').exists() else []
    events = collections.Counter(r['event'] or 'ask' for r in rows)
    calls = sum(r['raw'] is not None for r in rows)
    return dict(replies=len(rows), model_calls=calls, events=dict(events),
                parse_rate=(1-events.get('unparseable_held', 0)/calls) if calls else None)


def smoke_gate(manifest, out, track):
    jobs = [j for j in plan(manifest, out, track) if j['phase'] == 'smoke']
    failed = [j['arm'] for j in jobs if not (Path(j['dest'])/'passed.json').exists()]
    ev = [seller_events(j['dest']) for j in jobs]
    calls = sum(e['model_calls'] for e in ev)
    bad = sum(e['events'].get('unparseable_held', 0) for e in ev)
    rate = 1-bad/calls if calls else 0.
    result = dict(track=track, failed_batches=failed, seller_model_calls=calls, parse_rate=rate,
                  events=dict(sum((collections.Counter(e['events']) for e in ev), collections.Counter())),
                  passed=bool(not failed and calls and rate >= GATE['min_parse_rate']))
    fixed.save(out/f'smoke_gate_{track}.json', result)
    return result


def no_deal_kind(summary, rounds, horizon=20):
    """'round_limit' or 'before_limit' (the seller walked away) for a no-deal episode."""
    return 'round_limit' if (rounds or 0) >= horizon else 'before_limit'


def concession(out, track, arm='og'):
    """Median emitted ask / minimum by seller reply, from the seller log of a NON-oracle arm (no rollout calls).
    Replies of one negotiation share (process id, minimum); deals and confirmations are not asks."""
    import statistics
    by = collections.defaultdict(list)
    for path in sorted((out/'development'/track/arm).glob('*/attempt_00/simpleenv_seller.jsonl')):
        seen = collections.Counter()
        for r in fixed.rows(path):
            if r['event'] in ('deal', 'buyer_met_ask_confirmed'):
                continue
            key = (r.get('pid'), r['seller'], r['minimum'])
            seen[key] += 1
            by[min(seen[key], 5)].append(r['price']/r['minimum'])
    return {k: dict(n=len(v), median=statistics.median(v)) for k, v in sorted(by.items())}


def analyze(manifest, out, track):
    oc.TRACKS = manifest['tracks']
    analysis = oc.analyze(manifest, out, track)
    episodes = json.loads((out/f'episodes_{track}.json').read_text())
    kinds = collections.defaultdict(collections.Counter)
    for e in episodes:
        kinds[e['arm']][e['outcome'] if e['outcome'] != 'timeout' else 'no_deal_'+no_deal_kind(None, e['rounds'])] += 1
    analysis['outcomes_with_walkaway'] = {a: dict(c) for a, c in kinds.items()}
    analysis['seller_events'] = {j['arm']: seller_events(j['dest']) for j in plan(manifest, out, track)
                                 if j['phase'] == 'development' and Path(j['dest']).exists()}
    og = [e for e in episodes if e['arm'] == 'og']
    if len(og) == len(manifest['tasks']):
        pq = [e['price_quality'] for e in og if e['price_quality'] is not None]
        no_deal = sum(e['outcome'] == 'timeout' for e in og)/len(og)
        analysis['harder_than_guarded30'] = dict(og_price_quality=(sum(pq)/len(pq) if pq else None), og_no_deal_share=no_deal,
                                                 harder=bool((pq and sum(pq)/len(pq) <= .90) or no_deal >= .15))
    analysis['concession_og'] = concession(out, track, 'og')
    analysis['concession_uniform_online'] = concession(out, track, 'uniform_online')
    analysis['note'] ='oracle seller_events include rollout calls (rollouts call the same seller); live outcomes are in outcomes_with_walkaway'
    fixed.save(out/f'analysis_{track}.json', analysis)
    return analysis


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
    oc.TRACKS = manifest['tracks']
    base.preflight(manifest, track)
    jobs = plan(manifest, out, track)
    fixed.save(out/f'jobs_{track}.json', jobs)
    failures = []
    for number, job in enumerate(jobs):
        if job['phase'] == 'development' and number == len(manifest['arms']) and args.gate:
            g = smoke_gate(manifest, out, track)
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
