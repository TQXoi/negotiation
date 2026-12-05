#!/usr/bin/env python
"""Oracle ceiling of the BPG planner structure on AgenticPay (2026-11-23). A DIAGNOSTIC, not a method.

Question (user): with the REAL seller as the response model and the TRUE seller
minimum as the belief, how far above OG can BPG's planner structure get? If it
cannot clear the +3 bar, the limit lies in the structure / the environment, not in
how the seller is modelled or fitted.

Arms (all in one campaign, same servers, matched):
  og               fair OG schedule (as in r1)
  uniform_online   prior-free online BPG (as in r1)
  oracle_rollout   framework/ap_oracle_rollout_20261123.py: the candidate bank of
                   uniform_online with floors at the true minimum; every candidate is
                   played out against the real seller in a copy of the live environment
                   and the highest simulated BuyerScore is played; no gate, no margin
An LLM-proposal oracle (oracle_llm_rollout: 5 plans from the buyer's LLM added to the
bank) is implemented and tested; the user chose to run the code-only oracle first.

Tasks and scoring rules: exactly those of runs/ap_family_extension_20261123/r1
(27 tasks of single_buyer_product_seller and only_multi_products; Task1 of
only_multi_products scored as the mean over its two products). ONE seed, 2026112321
(r1's first seed), chosen by the user to halve the cost; the unit is the task and the
comparison is paired within the seed. Seller conditions: 30B + constraint (modified
benchmark) and the official Qwen3-14B seller, run one after the other. The og and uniform_online arms repeat r1 on new servers; their
agreement with r1 measures run-to-run reproducibility.

This tool never starts a model server; tools/launch_oracle_ceiling_20261123.py does.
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
BASE = ROOT/'runs/ap_oracle_ceiling_20261123'
TRACKS = dict(guarded_strong_seller=fx.TRACKS['guarded_strong_seller'], official_seller=fx.TRACKS['official_seller'])
BUYER = fx.BUYER
ORACLE = dict(id='oracle_rollout', kind='oracle', module='oracle', proposals='bank')
ORACLE_LLM = dict(id='oracle_llm_rollout', kind='oracle', module='oracle', proposals='bank+llm', n_llm=5)
# Run the code-only oracle first (user, 2026-11-23: "先跑只用代码候选的 oracle"). The LLM-proposal arm
# (ORACLE_LLM) is implemented and tested but not part of this revision; it can be added as a later revision.
ORACLE_ARMS = ['oracle_rollout']
ARMS = list(fx.ARMS)+[ORACLE]
ARM_IDS = [a['id'] for a in ARMS]
INFORMATION_ENV = fx.INFORMATION_ENV
SEEDS = fx.SEEDS[:1]   # one seed (user, 2026-11-23): paired within the seed; temperature 0, so seeds are a sensitivity check
SMOKE_SEED = fx.SMOKE_SEED
SMOKE_TASKS = fx.SMOKE_TASKS
WRAPPER = 'tools/agenticpay_oracle_repro_20261123.py'
ORACLE_THREADS = 8
ORACLE_TASK_TIMEOUT = 6*3600
SOURCES = sorted(set(fx.SOURCES) | {WRAPPER, 'tools/run_oracle_ceiling_20261123.py', 'framework/ap_oracle_rollout_20261123.py',
                                    'tools/agenticpay_family_extension_repro_20261123.py'})
BAR = fx.SUCCESS['min_gain']
READING = dict(
    unit='task; a task score per arm is the mean BuyerScore over the two seeds (only_multi_products/Task1: mean over its products)',
    clusters='scenario group (basic, s1..s10): 11 clusters, cluster-bootstrap 95% interval',
    primary='per seller condition: oracle_rollout minus og, mean over the 27 tasks, with the interval',
    ceiling=f'If oracle_rollout minus og is below +{BAR:g}, then even with the true minimum and the real seller as the model, '
            "the code candidate bank of BPG cannot clear the bar used for every BPG arm: the limit is the candidates / the environment. "
            f'If it is at least +{BAR:g} with the lower bound above 0, the structure has room, and oracle_rollout minus '
            'uniform_online is the part a better seller model or belief could at most recover.',
    secondary=['uniform_online minus og (repeat of r1)', 'og and uniform_online against r1 (reproducibility)',
               'how often the oracle leaves OG, which candidates it plays; how often no code candidate can reach the true '
               'minimum early because of the bank cap',
               'oracle decisions: how often it leaves OG, which candidates, predicted versus realised next seller price',
               'each family separately; without only_multi_products/Task1'],
    not_claimed='a deployable method (the oracle reads the hidden minimum and queries the real seller); anything about the paper tables',
    frozen='arms, tasks, seeds, seller conditions and this reading are fixed before any episode runs; no task or seed is rerun for its score')


def prepare(out):
    tasks = fx.task_list()
    manifest = dict(
        purpose='Oracle ceiling of the BPG planner structure: real seller as response model, true minimum as belief.',
        tracks=TRACKS, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=tasks, blocks=list(TRACKS),
        smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=ARM_IDS),
        information_env=INFORMATION_ENV, reading=READING, success=dict(min_gain=BAR), sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        oracle=dict(threads=ORACLE_THREADS, task_timeout_s=ORACLE_TASK_TIMEOUT, reads_true_minimum=True, queries_real_seller=True),
        budget=dict(batches_per_track=len(ARMS)*len(SEEDS), episodes_per_track=len(ARMS)*len(SEEDS)*len(tasks),
                    smoke_episodes_per_track=len(ARMS)*len(SMOKE_TASKS)),
        reference='runs/ap_family_extension_20261123/r1 (same tasks and seeds; og and uniform_online)',
        servers='Started by tools/launch_oracle_ceiling_20261123.py: Qwen3-14B on port 8051, Qwen3-30B-A3B-Instruct-2507 on 8052.')
    assert len(tasks) == 27
    fixed.immutable(out/'manifest.json', manifest)
    for arm in ARMS:
        fixed.immutable(out/'versions'/arm['id']/'config.json', arm)
    return manifest


def batch(manifest, out, track, arm, seed, tasks=None, phase='development'):
    job = base.batch(manifest, out, track, arm, seed, tasks, phase)
    job['argv'][1] = str(ROOT/WRAPPER)
    if arm['module'] == 'oracle':
        job['argv'][job['argv'].index('--task-timeout')+1] = str(ORACLE_TASK_TIMEOUT)
        job['env']['AP_ORACLE_THREADS'] = str(ORACLE_THREADS)
    return job


def plan(manifest, out, track):
    smoke = manifest['smoke']
    jobs = [batch(manifest, out, track, a, smoke['seed'], smoke['tasks'], 'smoke') for a in manifest['arms']]
    for seed in manifest['seeds']:
        for arm in manifest['arms']:   # OG first within each seed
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
            s = r['summary']
            ds = decisions[(r['family'], r['task'])]
            value, source = fx.score(s)
            episodes.append(dict(block=track, arm=job['arm'], seed=job['seed'], family=r['family'], task=r['task'],
                                 score=value, score_source=source, outcome=fx.classify(s), rounds=fx.rounds(s),
                                 price_quality=fx.price_quality(s), triggers=[], deviated=any(d['decision'].get('deviated') for d in ds),
                                 oracle_decisions=sum(bool(d['decision'].get('oracle_used')) for d in ds),
                                 oracle_deviations=sum(bool(d['decision'].get('oracle_used') and d['decision'].get('deviated')) for d in ds),
                                 llm_chosen=sum(d['decision'].get('chosen_source') == 'llm' for d in ds),
                                 llm_unusable=sum((d['decision'].get('llm_proposals') or {}).get('parsed', 1) == 0 for d in ds),
                                 simulated_calls=sum(d['decision'].get('simulated_calls', 0) for d in ds)))
    return episodes


def oracle_forecasts(out, track, arm='oracle_rollout'):
    """Predicted next seller price of the played candidate against the price the live seller then gave."""
    hit = total = 0
    for path in sorted((out/'development'/track/arm).glob('*/attempt_00/decisions.jsonl')):
        rows = collections.defaultdict(list)
        for x in fixed.rows(path):
            rows[(x['family'], x['task'])].append(x)
        for ds in rows.values():
            for a, b in zip(ds, ds[1:]):
                pred = a['decision'].get('predicted_next_seller_price')
                if a['decision'].get('oracle_used') and pred is not None:
                    actual = fx.base.c.thread_state(b['public_history'])['ask']
                    total += 1
                    hit += actual is not None and abs(actual-pred) < .011
    return dict(compared=total, exact=hit)


def llm_versus_bank(out, track, arm='oracle_llm_rollout'):
    """Per simulated decision: best LLM plan against the best code candidate, by simulated BuyerScore."""
    rows = []
    for path in sorted((out/'development'/track/arm).glob('*/attempt_00/decisions.jsonl')):
        for x in fixed.rows(path):
            cs = x['decision'].get('candidates') or []
            bank = [c['score'] for c in cs if c.get('source') == 'bank']
            llm = [c['score'] for c in cs if c.get('source') == 'llm']
            if x['decision'].get('oracle_used') and bank:
                rows.append((max(llm) if llm else None, max(bank)))
    with_llm = [(a, b) for a, b in rows if a is not None]
    gains = [a-b for a, b in with_llm]
    return dict(decisions=len(rows), decisions_with_llm_plans=len(with_llm),
                llm_better=sum(g > 1e-9 for g in gains), llm_tied=sum(abs(g) <= 1e-9 for g in gains),
                llm_worse=sum(g < -1e-9 for g in gains),
                mean_gain_when_better=(sum(g for g in gains if g > 1e-9)/max(1, sum(g > 1e-9 for g in gains))),
                mean_gain_all=(sum(max(g, 0.) for g in gains)/len(gains) if gains else None))


def analyze(manifest, out, track):
    episodes = collect(manifest, out, track)
    fixed.save(out/f'episodes_{track}.json', episodes)
    table = fx.summarise(manifest, episodes, track)
    without = fx.summarise(manifest, [e for e in episodes if f"{e['family']}/{e['task']}.py" != fx.PER_PRODUCT_TASK], track,
                           [t for t in manifest['tasks'] if t != fx.PER_PRODUCT_TASK])
    verdict = {}
    for arm in [a for a in ARM_IDS if a != 'og']:
        e = table.get(arm)
        if e and e.get('complete'):
            verdict[arm] = dict(difference=e['difference'], interval=e['interval'], by_family=e['by_family'],
                                clears_bar=bool(e['difference'] >= BAR and e['interval'][0] > 0))
    means = {a: table[a]['mean'] for a in ARM_IDS if table.get(a, {}).get('complete')}
    gap = {f'{a}_minus_{b}': means[a]-means[b] for a, b in [('oracle_rollout', 'uniform_online'), ('oracle_llm_rollout', 'uniform_online'),
                                                         ('oracle_llm_rollout', 'oracle_rollout')] if a in means and b in means}
    if 'oracle_llm_rollout' in means and 'oracle_rollout' in means:
        llm_rows = {(e['family'], e['task'], e['seed']): e['score'] for e in episodes if e['arm'] == 'oracle_llm_rollout'}
        bank_rows = {(e['family'], e['task'], e['seed']): e['score'] for e in episodes if e['arm'] == 'oracle_rollout'}
        diffs = [llm_rows[k]-bank_rows[k] for k in sorted(llm_rows) if k in bank_rows]
        gap['llm_minus_bank_interval'] = fx.dev.bootstrap_interval(diffs, [fx.dev.scenario_group(k[1]) for k in sorted(llm_rows) if k in bank_rows])
    oracle = {}
    for arm in ORACLE_ARMS:
        rows = [e for e in episodes if e['arm'] == arm]
        oracle[arm] = dict(decisions=sum(e['oracle_decisions'] for e in rows), deviations=sum(e['oracle_deviations'] for e in rows),
                           llm_chosen=sum(e['llm_chosen'] for e in rows), llm_unusable=sum(e['llm_unusable'] for e in rows),
                           simulated_calls=sum(e['simulated_calls'] for e in rows), forecasts=oracle_forecasts(out, track, arm),
                           llm_versus_bank=llm_versus_bank(out, track, arm))
    analysis = dict(track=track, label=manifest['tracks'][track]['label'], arms=table, verdict=verdict, gaps=gap,
                    without_per_product_task=without, quality={a: fx.arm_quality([dict(e, first_accept=None) for e in episodes], a) for a in ARM_IDS},
                    oracle=oracle,
                    reading=manifest['reading'], caveat='Diagnostic upper bound; reads hidden information; temperature 0; not a method.')
    fixed.save(out/f'analysis_{track}.json', analysis)
    return analysis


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
        print(json.dumps(dict(out=str(out), track=track, arms=ARM_IDS, tasks=len(manifest['tasks']), batches=len(jobs),
                              finished=sum((Path(j['dest'])/'passed.json').exists() for j in jobs)), indent=1), flush=True)
    if args.analyze:
        for track in tracks:
            a = analyze(manifest, out, track)
            print(json.dumps(dict(track=track, verdict=a['verdict'], gaps=a['gaps'], oracle=a['oracle']), indent=1))
        return
    if not args.execute:
        print('Prepared only. Nothing was run.')
        return
    if len(tracks) != 1:
        raise SystemExit('--execute needs --track')
    track = tracks[0]
    base.preflight(manifest, track)
    jobs = plan(manifest, out, track)
    fixed.save(out/f'jobs_{track}.json', jobs)
    for number, job in enumerate(jobs):
        fixed.save(out/f'status_{track}.json', dict(stage='running', batch=number, total=len(jobs),
                                                    current={k: job[k] for k in ['phase', 'arm', 'seed', 'dest']}, updated_epoch=time.time()))
        r = fx.run_batch(job)
        print(track, job['phase'], job['arm'], job['seed'], round(r['mean'], 3), r['outcomes'], r['score_sources'], flush=True)
        if job['phase'] == 'development':
            analyze(manifest, out, track)
    a = analyze(manifest, out, track)
    fixed.save(out/f'status_{track}.json', dict(stage='complete', updated_epoch=time.time(), verdict=a['verdict']))


if __name__ == '__main__':
    main()
