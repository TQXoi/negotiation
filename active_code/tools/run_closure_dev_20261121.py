#!/usr/bin/env python
"""Development campaign for the 2026-11-21 closure-control policy: full episodes versus matched OG.

Which triggers enter is decided ONLY by the frozen keep rule of the fixed-state
test (runs/ap_closure_control_20261121/fixed_state_r0/analysis.json). This file
fixes everything else before that analysis exists: tasks, sellers, seeds, arms
as a function of the kept triggers, and how the result is read.

Tasks: the 28 single-buyer multi-seller tasks of the official snapshot
(only_multi_seller and multi_products_multi_seller). The multi-buyer families
use different thread keys that the shared adapter does not handle; they are
not run and nothing is claimed about them.

This tool never starts a model server. Without --execute it only prepares the
manifest and prints the plan.

DEVELOPMENT, not confirmation: both sellers and all tasks have been seen during
earlier development, and the trigger thresholds were set on logs of the 14
only_multi_seller tasks. Temperature is 0, so the two seeds are a sensitivity
check; the unit of analysis is the task.
"""
import argparse
import collections
import glob
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_closure_control_20261121 as c  # noqa: E402
import run_closure_fixed_states_20261121 as fixed  # noqa: E402

BASE = fixed.BASE
PAPER = Path('/work5/qixint/benchmarks/AgenticPay_paper_1a347cf')
FAMILIES = ['only_multi_seller', 'multi_products_multi_seller']
BLOCKS = ['unseen_seller', 'primary']
SEEDS = [2026112141, 2026112142]
SMOKE_SEED = 2026112140
SMOKE_TASKS = ['only_multi_seller/Task5_s1_used_smartphone_negotiation.py',
               'multi_products_multi_seller/Task5_s1_used_smartphone_negotiation.py']
TRIGGER_SETTING = dict(switch_after_unconfirmed_accepts='switch', accept_rising_ask='rising_accept')
R1 = dict(id='r1_semantic_online', kind='semantic', update=True, min_gain=.25)
WRAPPER = dict(closure='tools/agenticpay_closure_control_repro_20261121.py',
               repair='tools/agenticpay_action_repair_repro_20261120.py')
SOURCES = fixed.SOURCES+['tools/run_closure_dev_20261121.py', 'tools/agenticpay_closure_control_repro_20261121.py',
                         'tools/agenticpay_action_repair_repro_20261120.py', 'framework/ap_action_repair_20261120.py']
SUCCESS = dict(llama_min_gain=5., qwen_min_gain=-2.)
READING = dict(
    unit='task; a task score per arm is the mean official BuyerScore over the two seeds',
    clusters='scenario group (Task1-4 = basic, s1..s10), shared by the two task families: 11 clusters',
    primary='closure minus og on the Llama seller: mean over 28 tasks with a cluster-bootstrap 95% interval',
    success=f"Counted as a positive DEVELOPMENT result only if the Llama mean difference is at least +{SUCCESS['llama_min_gain']:g} with the "
            f"interval's lower bound above 0, and the Qwen mean difference is at least {SUCCESS['qwen_min_gain']:g}. Anything else is reported as "
            'negative or inconclusive in those words.',
    secondary=['the same difference on the Qwen seller (expected near 0: few triggers fire)', 'each task family separately',
               'single-trigger ablations when both triggers were kept', 'r1_semantic_online minus og (previous version, same batch)',
               'valid-deal / below-minimum / timeout counts per arm', 'episodes in which a trigger fired, and the paired difference inside them',
               'episodes with no trigger must equal OG exactly; any that do not measure server nondeterminism'],
    not_claimed='generalisation to unseen tasks or sellers; a confirmed advantage; anything about multi-buyer tasks',
    frozen='tasks, seeds, arms rule, thresholds and this reading are fixed before the fixed-state analysis is complete; no task or seed is rerun for its score')


def task_list():
    tasks = []
    for family in FAMILIES:
        tasks += sorted(f'{family}/{Path(p).name}' for p in glob.glob(str(PAPER/'agenticpay/examples'/family/'Task*.py')))
    return tasks


def arms_from_fixed_state(analysis):
    """Arm configurations implied by the frozen keep rule. Raises if the rule kept nothing."""
    if not analysis.get('complete'):
        raise SystemExit('The fixed-state analysis is not complete; the development arms are not defined yet.')
    kept = sorted(TRIGGER_SETTING[key.split('/', 1)[1]] for key, entry in analysis['summary'].items()
                  if key.startswith('unseen_seller/') and entry.get('keep'))
    if not kept:
        raise SystemExit('The keep rule retained no trigger. By the frozen design there is nothing to develop; report the negative result.')
    base = dict(kind='closure', switch_after=c.DEFAULTS['switch_after'], rising_k=c.DEFAULTS['rising_k'])
    arms = [dict(id='og', kind='og', wrapper='closure'),
            dict(id='closure', wrapper='closure', **base, switch='switch' in kept, rising_accept='rising_accept' in kept)]
    if len(kept) == 2:
        arms += [dict(id='closure_switch_only', wrapper='closure', **base, switch=True, rising_accept=False),
                 dict(id='closure_rising_only', wrapper='closure', **base, switch=False, rising_accept=True)]
    arms.append(dict(R1, wrapper='repair'))
    return kept, arms


def prepare(out, fixed_out):
    analysis = json.loads((fixed_out/'analysis.json').read_text())
    kept, arms = arms_from_fixed_state(analysis)
    manifest = dict(
        purpose='Full-episode development comparison of the closure-control policy against matched OG.',
        kept_triggers=kept, fixed_state_summary=analysis['summary'], arms=arms, blocks=BLOCKS, seeds=SEEDS,
        smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=['og', 'closure'], block='unseen_seller'),
        tasks=task_list(), buyer=fixed.BUYER, sellers=fixed.SELLERS, reading=READING,
        sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        budget=dict(batches=len(arms)*len(BLOCKS)*len(SEEDS), episodes=len(arms)*len(BLOCKS)*len(SEEDS)*len(task_list())),
        known_tasks_models=True, no_offline_artifacts=True,
        servers='Not started by this tool; same arguments as runs/ap_action_repair_20261120/services.json.')
    assert len(manifest['tasks']) == 28, manifest['tasks']
    fixed.immutable(out/'manifest.json', manifest)
    for arm in arms:
        fixed.immutable(out/'versions'/arm['id']/'config.json', {k: v for k, v in arm.items() if k != 'wrapper'})
    return manifest


def batch(manifest, out, arm, block, seed, tasks=None, phase='development'):
    dest = out/phase/block/arm['id']/str(seed)/'attempt_00'
    seller = manifest['sellers'][block]
    # Task keys get a leading slash: the shared runner matches by substring, and 'multi_products_multi_seller/'
    # is also a substring of the multi-buyer family 'multi_buyer_multi_products_multi_seller/'.
    argv = [sys.executable, str(ROOT/WRAPPER[arm['wrapper']]), '--buyer-impl', 'bpg',
            '--served-model', manifest['buyer']['model'], '--endpoint', manifest['buyer']['endpoint'],
            '--seller-served-model', seller['model'], '--seller-endpoint', seller['endpoint'],
            '--tasks', ','.join('/'+t for t in (tasks or manifest['tasks'])), '--seed', str(seed), '--workers', '2', '--n', '5',
            '--out', str(dest), '--task-timeout', '3600']
    env = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', AP_BASELINE_CAP='0.615', OPENAI_API_KEY='dummy',
               AP_ADAPTIVE_CONFIG=str(out/'versions'/arm['id']/'config.json'), AP_RESPONSE_CACHE=str(out/'response_cache'),
               AP_CACHE_AUDIT=str(dest/'cache_audit.jsonl'), BPG_AP_DECISIONS=str(dest/'decisions.jsonl'))
    return dict(phase=phase, arm=arm['id'], block=block, seed=seed, expected=len(tasks or manifest['tasks']), dest=str(dest), argv=argv, env=env)


def plan(manifest, out):
    smoke = manifest['smoke']
    by_id = {a['id']: a for a in manifest['arms']}
    jobs = [batch(manifest, out, by_id[a], smoke['block'], smoke['seed'], smoke['tasks'], 'smoke') for a in smoke['arms']]
    # Seed by seed, OG first, so that an interim descriptive look never depends on which arm happened to finish.
    for seed in manifest['seeds']:
        for block in manifest['blocks']:
            for arm in manifest['arms']:
                jobs.append(batch(manifest, out, arm, block, seed))
    return jobs


def run_batch(job):
    dest = Path(job['dest'])
    if (dest/'passed.json').exists():
        return json.loads((dest/'passed.json').read_text())
    dest.mkdir(parents=True, exist_ok=True)
    fixed.immutable(dest/'job.json', {k: job[k] for k in ['phase', 'arm', 'block', 'seed', 'expected', 'argv', 'env']})
    with (dest/'driver.log').open('a') as log:
        rc = subprocess.run(job['argv'], cwd=ROOT, env={**os.environ, **job['env']}, stdout=log, stderr=subprocess.STDOUT).returncode
    done = {(r['family'], r['task']): r for r in fixed.rows(dest/'tasks.jsonl') if r['returncode'] == 0 and r['summary']}
    assert rc == 0 and len(done) == job['expected'], f"{dest}: rc={rc}, {len(done)}/{job['expected']} valid tasks; attempt kept for inspection"
    for r in done.values():
        assert not r['summary'].get('error') and 'buyer_score' in r['summary'], (dest, r['task'])
    result = dict(phase=job['phase'], arm=job['arm'], block=job['block'], seed=job['seed'], tasks=len(done),
                  mean=sum(r['summary']['buyer_score'] for r in done.values())/len(done),
                  outcomes=dict(collections.Counter(fixed.classify(r['summary']) for r in done.values())))
    fixed.save(dest/'passed.json', result)
    return result


def scenario_group(task):
    return c.p.core.scenario_group(task)


def bootstrap_interval(diffs, clusters, draws=10000, seed=20261121):
    """Percentile interval for the mean task difference, resampling whole scenario clusters."""
    groups = collections.defaultdict(list)
    for d, g in zip(diffs, clusters):
        groups[g].append(d)
    names = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        values = [d for g in (rng.choice(names) for _ in names) for d in groups[g]]
        means.append(sum(values)/len(values))
    means.sort()
    return [means[int(.025*draws)], means[int(.975*draws)-1]]


def summarise(manifest, episodes):
    """episodes: list of dict(block, arm, seed, family, task, score, outcome, triggers, deviated). Pure."""
    table = collections.defaultdict(dict)
    for e in episodes:
        table[(e['block'], e['arm'])][(e['family'], e['task'], e['seed'])] = e
    seeds, tasks = manifest['seeds'], [tuple(t[:-3].split('/')) for t in manifest['tasks']]
    out = {}
    for block in manifest['blocks']:
        og = table.get((block, 'og'), {})
        block_out = {}
        for arm in [a['id'] for a in manifest['arms']]:
            rows = table.get((block, arm), {})
            have = [t for t in tasks if all((t[0], t[1], s) in rows and (t[0], t[1], s) in og for s in seeds)]
            if not have:
                continue
            score = lambda src, t: sum(src[(t[0], t[1], s)]['score'] for s in seeds)/len(seeds)
            eps = [rows[(t[0], t[1], s)] for t in have for s in seeds]
            entry = dict(tasks=len(have), complete=len(have) == len(tasks), mean=sum(score(rows, t) for t in have)/len(have),
                         outcomes=dict(collections.Counter(e['outcome'] for e in eps)),
                         episodes_with_trigger=sum(bool(e['triggers']) for e in eps),
                         trigger_counts=dict(collections.Counter(t for e in eps for t in sorted(set(e['triggers'])))),
                         episodes_deviating=sum(bool(e['deviated']) for e in eps))
            if arm != 'og':
                diffs = [score(rows, t)-score(og, t) for t in have]
                entry.update(difference=sum(diffs)/len(diffs), interval=bootstrap_interval(diffs, [scenario_group(t[1]) for t in have]),
                             improved=sum(d > 1 for d in diffs), worsened=sum(d < -1 for d in diffs), unchanged=sum(abs(d) <= 1 for d in diffs),
                             by_family={f: sum(d for d, t in zip(diffs, have) if t[0] == f)/max(1, sum(t[0] == f for t in have)) for f in FAMILIES})
                pairs = [(rows[(t[0], t[1], s)], og[(t[0], t[1], s)]) for t in have for s in seeds]
                fired = [a['score']-b['score'] for a, b in pairs if a['deviated']]
                quiet = [a['score']-b['score'] for a, b in pairs if not a['deviated']]
                entry.update(deviating_mean_difference=sum(fired)/len(fired) if fired else None,
                             non_deviating_episodes=len(quiet), non_deviating_not_equal_to_og=sum(abs(d) > 1e-9 for d in quiet))
            block_out[arm] = entry
        out[block] = block_out
    verdict = None
    llama, qwen = out.get('unseen_seller', {}).get('closure'), out.get('primary', {}).get('closure')
    if llama and qwen and llama['complete'] and qwen['complete']:
        verdict = dict(positive_development_result=bool(llama['difference'] >= SUCCESS['llama_min_gain'] and llama['interval'][0] > 0
                                                        and qwen['difference'] >= SUCCESS['qwen_min_gain']),
                       llama_difference=llama['difference'], llama_interval=llama['interval'], qwen_difference=qwen['difference'])
    return dict(blocks=out, verdict=verdict, reading=manifest['reading'],
                caveat='Development-visible tasks and sellers; temperature 0; not a confirmation.')


def collect(manifest, out):
    episodes = []
    for job in plan(manifest, out):
        dest = Path(job['dest'])
        if job['phase'] != 'development' or not (dest/'passed.json').exists():
            continue
        decisions = collections.defaultdict(list)
        for x in fixed.rows(dest/'decisions.jsonl'):
            decisions[(x['family'], x['task'])].append(x['decision'])
        for r in fixed.rows(dest/'tasks.jsonl'):
            if r['returncode'] != 0 or not r['summary']:
                continue
            ds = decisions[(r['family'], r['task'])]
            episodes.append(dict(block=job['block'], arm=job['arm'], seed=job['seed'], family=r['family'], task=r['task'],
                                 score=r['summary']['buyer_score'], outcome=fixed.classify(r['summary']), rounds=r['summary'].get('total_rounds'),
                                 selected_seller=r['summary'].get('selected_seller'),
                                 triggers=[t for d in ds for t in d.get('triggers', [])], deviated=any(d.get('deviated') for d in ds)))
    return episodes


def analyze(manifest, out):
    episodes = collect(manifest, out)
    fixed.save(out/'episodes.json', episodes)
    analysis = summarise(manifest, episodes)
    fixed.save(out/'analysis.json', analysis)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--revision', default='r0')
    parser.add_argument('--fixed-revision', default='r0')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    out = BASE/f'development_{args.revision}'
    manifest = prepare(out, BASE/f'fixed_state_{args.fixed_revision}')
    jobs = plan(manifest, out)
    print(json.dumps(dict(out=str(out.relative_to(ROOT)), kept_triggers=manifest['kept_triggers'], arms=[a['id'] for a in manifest['arms']],
                          **manifest['budget'], finished_batches=sum((Path(j['dest'])/'passed.json').exists() for j in jobs)), indent=1), flush=True)
    if args.analyze:
        print(json.dumps(analyze(manifest, out), indent=1)[:6000])
        return
    if not args.execute:
        print('Prepared only. Nothing was run.')
        return
    fixed.preflight(dict(states=[dict(block=b) for b in manifest['blocks']], sources=manifest['sources']))
    fixed.save(out/'jobs.json', jobs)
    for number, job in enumerate(jobs):
        fixed.save(out/'status.json', dict(stage='running', batch=number, total=len(jobs),
                                           current={k: job[k] for k in ['phase', 'arm', 'block', 'seed', 'dest']}, updated_epoch=time.time()))
        r = run_batch(job)
        print(job['phase'], job['block'], job['arm'], job['seed'], round(r['mean'], 3), r['outcomes'], flush=True)
        if job['phase'] == 'development':
            analyze(manifest, out)
    analysis = analyze(manifest, out)
    fixed.save(out/'status.json', dict(stage='complete', updated_epoch=time.time(), verdict=analysis['verdict']))
    print(json.dumps(analysis['verdict'], indent=1))


if __name__ == '__main__':
    main()
