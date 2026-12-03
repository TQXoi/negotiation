#!/usr/bin/env python
"""Seller-condition campaign of 2026-11-22: does BPG beat OG when the seller behaves better?

Question (from the user's tracks 1 and 2). BPG's belief assumes the seller acts
consistently with its hidden minimum. The two sellers used so far (Qwen3-14B and
Llama-3.1-8B, the weakest models in the AgenticPay paper) often do not. This
campaign changes ONLY the seller and asks whether BPG then gains over a matched OG.

  strong_seller   (track 2) official seller code and prompt, seller model
                  Qwen3-30B-A3B-Instruct-2507. Still the official benchmark; the
                  model is not in the paper's list and was never an AgenticPay
                  seller during development (a held-out seller).
  guarded_seller  (track 1) seller model Qwen3-14B with the official no-below-
                  minimum line restored and a guard that replaces below-minimum
                  prices with the seller's own last valid ask
                  (framework/ap_seller_guard_20261122.py). A MODIFIED benchmark.

Buyer narrator: Qwen3-14B in both tracks, as in every earlier campaign.

Arms (each runs exactly the code of its original campaign):
  og                  fair OG schedule (11/21 closure module, kind og)
  uniform_online      prior-free online BPG (11/19 information ablation)
  prior_online        BPG with the offline-fitted historical prior (11/19)
  r1_semantic_online  prior-free BPG of the 11/20 action-repair campaign

Tasks: the 28 single-buyer multi-seller tasks, as in the 11/21 development
campaign. Seeds 2026112261 and 2026112262 (temperature 0, so the seeds are a
sensitivity check; the unit is the task). Smoke first: Task5 of both families,
all four arms, seed 2026112260, in each track.

This tool never starts a model server; tools/launch_seller_condition_20261122.py does.
DEVELOPMENT, not confirmation: all 28 tasks were seen during development.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_closure_control_20261121 as c  # noqa: E402
import run_closure_fixed_states_20261121 as fixed  # noqa: E402
import run_closure_dev_20261121 as dev  # noqa: E402

BASE = ROOT/'runs/ap_seller_condition_20261122'
BUYER = dict(model='Qwen3-14B', endpoint='http://127.0.0.1:8051/v1/chat/completions')
TRACKS = dict(
    strong_seller=dict(track=2, guard='off', seller=dict(model='Qwen3-30B-A3B-Instruct-2507',
                                                         endpoint='http://127.0.0.1:8052/v1/chat/completions'),
                       label='official AgenticPay seller code and prompt; seller model Qwen3-30B-A3B-Instruct-2507'),
    guarded_seller=dict(track=1, guard='on', seller=dict(model='Qwen3-14B', endpoint='http://127.0.0.1:8051/v1/chat/completions'),
                        label='MODIFIED benchmark: Qwen3-14B seller, official no-below-minimum line restored, below-minimum guard'))
ARTIFACTS = str(ROOT/'configs/wrapup_focus_20261102/artifacts')
INFORMATION_ENV = dict(BPG_AP_MODE='full', BPG_AP_GEN='llm', BPG_AP_ARTIFACTS=ARTIFACTS,
                       AP_RESEARCH_OPENING=str(ROOT/'runs/ap_research_20261103/opening_model'))
ARMS = [dict(id='og', kind='og', module='closure'),
        dict(id='uniform_online', kind='adaptive', update=True, bank='shared', module='information'),
        dict(id='prior_online', kind='adaptive', update=True, bank='shared', prior='historical', prior_dir=ARTIFACTS, module='information'),
        dict(id='r1_semantic_online', kind='semantic', update=True, min_gain=.25, module='repair')]
SEEDS = [2026112261, 2026112262]
SMOKE_SEED = 2026112260
WRAPPER = 'tools/agenticpay_seller_condition_repro_20261122.py'
SOURCES = [WRAPPER, 'tools/run_seller_condition_20261122.py', 'framework/ap_seller_guard_20261122.py',
           'framework/ap_closure_control_20261121.py', 'framework/ap_information_ablation_20261119.py',
           'framework/ap_action_repair_20261120.py', 'framework/ap_belief_adaptive_20261111.py',
           'framework/ap_request_cache_20261111.py', 'tools/agenticpay_baseline_repro.py', 'tools/agenticpay_paper_repro.py',
           'tools/run_closure_dev_20261121.py', 'tools/run_closure_fixed_states_20261121.py']
SUCCESS = dict(min_gain=3.)
READING = dict(
    unit='task; a task score per arm is the mean official BuyerScore over the two seeds',
    clusters='scenario group shared by the two task families (11 clusters), for a cluster-bootstrap 95% interval',
    primary='per track and per BPG arm: arm minus og, mean over 28 tasks, with the interval',
    success=f"An arm counts as beating OG under a seller only if its mean difference is at least +{SUCCESS['min_gain']:g} and the "
            "interval's lower bound is above 0. All three BPG arms are reported; none is picked afterwards. Three arms per track "
            'means some chance of a false positive; a positive arm is development evidence, not a confirmation.',
    seller_quality='from the og arm: valid / below-minimum / timeout counts, rounds, and the share of first buyer accepts the seller '
                   'confirmed; for the guarded seller also the number of guard events. Compared descriptively with the official '
                   'Qwen3-14B and Llama sellers of runs/ap_closure_control_20261121/development_r0.',
    not_claimed='generalisation to unseen tasks; anything about the paper tables; results of the guarded seller as the official benchmark',
    frozen='tracks, arms, tasks, seeds, the success rule and this reading are fixed before any episode runs; no task or seed is rerun for its score')


def prepare(out):
    manifest = dict(
        purpose='Does BPG beat a matched OG when the seller behaves better? Tracks 2 (stronger seller) and 1 (constrained seller).',
        tracks=TRACKS, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=dev.task_list(), blocks=list(TRACKS),
        smoke=dict(seed=SMOKE_SEED, tasks=dev.SMOKE_TASKS, arms=[a['id'] for a in ARMS]),
        information_env=INFORMATION_ENV, reading=READING, success=SUCCESS, sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        budget=dict(batches_per_track=len(ARMS)*len(SEEDS), episodes_per_track=len(ARMS)*len(SEEDS)*28),
        known_tasks=True, offline_artifacts=dict(prior_online=ARTIFACTS),
        servers='Started by tools/launch_seller_condition_20261122.py: Qwen3-14B on port 8051, Qwen3-30B-A3B-Instruct-2507 on 8052.')
    assert len(manifest['tasks']) == 28, manifest['tasks']
    fixed.immutable(out/'manifest.json', manifest)
    for arm in ARMS:
        fixed.immutable(out/'versions'/arm['id']/'config.json', arm)
    return manifest


def batch(manifest, out, track, arm, seed, tasks=None, phase='development'):
    spec = manifest['tracks'][track]
    dest = out/phase/track/arm['id']/str(seed)/'attempt_00'
    argv = [sys.executable, str(ROOT/WRAPPER), '--buyer-impl', 'bpg', '--served-model', manifest['buyer']['model'],
            '--endpoint', manifest['buyer']['endpoint'], '--seller-served-model', spec['seller']['model'],
            '--seller-endpoint', spec['seller']['endpoint'], '--tasks', ','.join('/'+t for t in (tasks or manifest['tasks'])),
            '--seed', str(seed), '--workers', '2', '--n', '5', '--out', str(dest), '--task-timeout', '3600']
    env = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', AP_BASELINE_CAP='0.615', OPENAI_API_KEY='dummy',
               AP_ADAPTIVE_CONFIG=str(out/'versions'/arm['id']/'config.json'), AP_RESPONSE_CACHE=str(out/'response_cache'/track),
               AP_CACHE_AUDIT=str(dest/'cache_audit.jsonl'), BPG_AP_DECISIONS=str(dest/'decisions.jsonl'),
               AP_SELLER_GUARD=spec['guard'], AP_SELLER_GUARD_LOG=str(dest/'seller_guard.jsonl'))
    if arm['module'] == 'information':
        env.update(manifest['information_env'])
    return dict(phase=phase, arm=arm['id'], block=track, seed=seed, expected=len(tasks or manifest['tasks']), dest=str(dest),
                argv=argv, env=env)


def plan(manifest, out, track):
    smoke = manifest['smoke']
    jobs = [batch(manifest, out, track, a, smoke['seed'], smoke['tasks'], 'smoke') for a in manifest['arms']]
    for seed in manifest['seeds']:
        for arm in manifest['arms']:  # OG first within each seed
            jobs.append(batch(manifest, out, track, arm, seed))
    return jobs


def first_accept(decisions, outcome):
    """'confirmed' / 'not_confirmed' / None for the first ACCEPT of an episode (public decisions only)."""
    for i, d in enumerate(decisions):
        if d['decision']['action'] != 'ACCEPT':
            continue
        if i+1 == len(decisions):
            return 'confirmed' if outcome != 'timeout' else 'not_confirmed'
        ask = c.thread_state(decisions[i+1]['public_history'])['ask']
        return 'confirmed' if ask is not None and abs(ask-d['decision']['price']) < .01 else 'not_confirmed'
    return None


def collect(manifest, out, track):
    episodes = []
    for job in plan(manifest, out, track):
        dest = Path(job['dest'])
        if job['phase'] != 'development' or not (dest/'passed.json').exists():
            continue
        decisions = collections.defaultdict(list)
        for x in fixed.rows(dest/'decisions.jsonl'):
            decisions[(x['family'], x['task'])].append(x)
        guard_events = sum(1 for x in fixed.rows(dest/'seller_guard.jsonl') if x.get('guarded')) if (dest/'seller_guard.jsonl').exists() else 0
        for r in fixed.rows(dest/'tasks.jsonl'):
            if r['returncode'] != 0 or not r['summary']:
                continue
            ds = decisions[(r['family'], r['task'])]
            outcome = fixed.classify(r['summary'])
            episodes.append(dict(block=track, arm=job['arm'], seed=job['seed'], family=r['family'], task=r['task'],
                                 score=r['summary']['buyer_score'], outcome=outcome, rounds=r['summary'].get('total_rounds'),
                                 triggers=[t for d in ds for t in d['decision'].get('triggers', [])],
                                 deviated=any(d['decision'].get('deviated') for d in ds), first_accept=first_accept(ds, outcome),
                                 batch_guard_events=guard_events))
    return episodes


def seller_quality(episodes, arm='og'):
    rows = [e for e in episodes if e['arm'] == arm]
    if not rows:
        return None
    fa = collections.Counter(e['first_accept'] for e in rows if e['first_accept'])
    return dict(episodes=len(rows), outcomes=dict(collections.Counter(e['outcome'] for e in rows)),
                mean_rounds=sum(e['rounds'] or 0 for e in rows)/len(rows),
                first_accept_confirmed=fa['confirmed'], first_accept_total=sum(fa.values()))


def analyze(manifest, out, track):
    episodes = collect(manifest, out, track)
    fixed.save(out/f'episodes_{track}.json', episodes)
    m = dict(manifest, blocks=[track], arms=[{k: v for k, v in a.items()} for a in manifest['arms']])
    table = dev.summarise(m, episodes)['blocks'].get(track, {})
    verdict = {}
    for arm in [a['id'] for a in manifest['arms'] if a['id'] != 'og']:
        e = table.get(arm)
        if e and e.get('complete'):
            verdict[arm] = dict(difference=e['difference'], interval=e['interval'],
                                beats_og=bool(e['difference'] >= SUCCESS['min_gain'] and e['interval'][0] > 0))
    guard = None
    if manifest['tracks'][track]['guard'] == 'on':
        logs = [x for p in sorted((out/'development'/track).glob('*/*/attempt_00/seller_guard.jsonl')) for x in fixed.rows(p)]
        guard = dict(seller_turns=len(logs), guarded=sum(bool(x['guarded']) for x in logs),
                     prompt_patched=sum(x['prompt_patched'] is True for x in logs),
                     prompt_not_patched=sum(x['prompt_patched'] is False for x in logs))
    analysis = dict(track=track, label=manifest['tracks'][track]['label'], arms=table, verdict=verdict,
                    seller_quality={a['id']: seller_quality(episodes, a['id']) for a in manifest['arms']}, guard=guard,
                    reading=manifest['reading'], caveat='Development-visible tasks; temperature 0; not a confirmation.')
    fixed.save(out/f'analysis_{track}.json', analysis)
    return analysis


def preflight(manifest, track):
    spec = manifest['tracks'][track]
    for endpoint, model in sorted({(manifest['buyer']['endpoint'], manifest['buyer']['model']),
                                   (spec['seller']['endpoint'], spec['seller']['model'])}):
        url = endpoint.replace('/chat/completions', '/models')
        import urllib.request
        served = [m['id'] for m in json.loads(urllib.request.urlopen(url, timeout=10).read())['data']]
        if model not in served:
            raise SystemExit(f'{url} serves {served}, not {model}.')
    for filename, digest in manifest['sources'].items():
        assert fixed.sha(ROOT/filename) == digest, f'{filename} changed after the manifest was prepared: use a new --revision'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--revision', default='r0')
    parser.add_argument('--track', choices=list(TRACKS))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    out = BASE/args.revision
    manifest = prepare(out)
    tracks = [args.track] if args.track else list(TRACKS)
    for track in tracks:
        jobs = plan(manifest, out, track)
        print(json.dumps(dict(out=str(out.relative_to(ROOT)), track=track, arms=[a['id'] for a in ARMS], batches=len(jobs),
                              finished=sum((Path(j['dest'])/'passed.json').exists() for j in jobs)), indent=1), flush=True)
    if args.analyze:
        for track in tracks:
            a = analyze(manifest, out, track)
            print(json.dumps(dict(track=track, verdict=a['verdict'], seller_quality=a['seller_quality'], guard=a['guard']), indent=1))
        return
    if not args.execute:
        print('Prepared only. Nothing was run.')
        return
    if len(tracks) != 1:
        raise SystemExit('--execute needs --track')
    track = tracks[0]
    preflight(manifest, track)
    jobs = plan(manifest, out, track)
    fixed.save(out/f'jobs_{track}.json', jobs)
    for number, job in enumerate(jobs):
        fixed.save(out/f'status_{track}.json', dict(stage='running', batch=number, total=len(jobs),
                                                    current={k: job[k] for k in ['phase', 'arm', 'seed', 'dest']}, updated_epoch=time.time()))
        r = dev.run_batch(job)
        print(track, job['phase'], job['arm'], job['seed'], round(r['mean'], 3), r['outcomes'], flush=True)
        if job['phase'] == 'development':
            analyze(manifest, out, track)
    a = analyze(manifest, out, track)
    fixed.save(out/f'status_{track}.json', dict(stage='complete', updated_epoch=time.time(), verdict=a['verdict']))


if __name__ == '__main__':
    main()
