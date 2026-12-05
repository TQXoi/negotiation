#!/usr/bin/env python
"""Family extension of 2026-11-23: OG versus prior-free BPG on the two single-buyer families not used so far.

Question. All recent AgenticPay comparisons used the 28 single-buyer multi-seller
tasks, which in practice are one-to-one negotiations with seller 1. Does the
picture (BPG no better than OG under the official seller; a small edge from
faster closing under a stronger, constrained seller) hold on the other
single-buyer families of the same snapshot?

Tasks (27, official snapshot 1a347cf, never run with the current OG/BPG code):
  single_buyer_product_seller   13 one-to-one tasks. Run in September 2026 with an
                                older framework (V60), so "less seen", not unseen.
  only_multi_products           14 tasks, one buyer and one seller, several products.
                                Task2-14 report one official BuyerScore. Task1
                                negotiates two products in a row and reports one
                                BuyerScore per product; its score here is their mean
                                (the rule of tools/agenticpay_paper_summary.py), and
                                every result is also reported without Task1.

Seller conditions (buyer narrator Qwen3-14B in both, as in every campaign):
  official_seller         official seller code, prompt and model (Qwen3-14B, a paper v1 model)
  guarded_strong_seller   Qwen3-30B-A3B-Instruct-2507 with the official no-below-minimum
                          line restored and the below-minimum guard of 11/22, plus a
                          per-negotiation reset of the guard (A MODIFIED benchmark)

Arms (each runs exactly the code of its original campaign, via the 11/22 wrapper):
  og               fair OG schedule (11/21 closure module, kind og)
  uniform_online   prior-free online BPG (11/19 information ablation)
The fitted-prior arm is not run: its prior is fitted per scenario group of the
multi-seller families and has no defined counterpart for bundles; in every
earlier condition it equalled uniform_online. r1_semantic_online is not run: it
was worse than OG under all three seller conditions of 11/22.

Seeds 2026112321 and 2026112322 (temperature 0, a sensitivity check; the unit is
the task). Smoke first, seed 2026112320, both arms, four tasks chosen to exercise
every result format: a one-to-one task, a bundle, Task1 (two negotiations) and
Task4 (select three of five).

This tool never starts a model server; tools/launch_family_extension_20261123.py does.
DEVELOPMENT, not confirmation.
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
import run_closure_fixed_states_20261121 as fixed  # noqa: E402
import run_closure_dev_20261121 as dev  # noqa: E402
import run_seller_condition_20261122 as base  # noqa: E402

BASE = ROOT/'runs/ap_family_extension_20261123'
PAPER = dev.PAPER
FAMILIES = ['single_buyer_product_seller', 'only_multi_products']
EXPECTED_TASKS = dict(single_buyer_product_seller=13, only_multi_products=14)
PER_PRODUCT_TASK = 'only_multi_products/Task1_multi_product_negotiation.py'
BUYER = base.BUYER
TRACKS = dict(
    official_seller=dict(guard='off', seller=dict(model='Qwen3-14B', endpoint='http://127.0.0.1:8051/v1/chat/completions'),
                         label='official AgenticPay seller code, prompt and model (Qwen3-14B)'),
    guarded_strong_seller=dict(guard='on', seller=dict(model='Qwen3-30B-A3B-Instruct-2507',
                                                       endpoint='http://127.0.0.1:8052/v1/chat/completions'),
                               label='MODIFIED benchmark: Qwen3-30B-A3B-Instruct-2507 seller, official no-below-minimum line '
                                     'restored, below-minimum guard with a per-negotiation reset'))
ARM_IDS = ['og', 'uniform_online']
ARMS = [a for a in base.ARMS if a['id'] in ARM_IDS]
INFORMATION_ENV = base.INFORMATION_ENV
SEEDS = [2026112321, 2026112322]
SMOKE_SEED = 2026112320
SMOKE_TASKS = ['single_buyer_product_seller/Task4_s1_used_smartphone_negotiation.py',
               'only_multi_products/Task5_s1_used_smartphone_bundle_negotiation.py',
               PER_PRODUCT_TASK,
               'only_multi_products/Task4_select_three_from_five_negotiation.py']
WRAPPER = 'tools/agenticpay_family_extension_repro_20261123.py'
SOURCES = sorted(set(base.SOURCES) | {WRAPPER, 'tools/run_family_extension_20261123.py',
                                      'framework/ap_seller_guard_reset_20261123.py', 'tools/agenticpay_seller_condition_repro_20261122.py'})
SUCCESS = dict(base.SUCCESS)
READING = dict(
    unit='task; a task score per arm is the mean BuyerScore over the two seeds (Task1 of only_multi_products: mean over its two products)',
    clusters='scenario group (basic, s1..s10) shared by the two families: 11 clusters, for a cluster-bootstrap 95% interval',
    primary='per seller condition: uniform_online minus og, mean over the 27 tasks, with the interval',
    success=f"uniform_online counts as beating OG under a seller only if its mean difference is at least +{SUCCESS['min_gain']:g} and "
            "the interval's lower bound is above 0 (the rule of 11/22, unchanged).",
    secondary=['each family separately', 'all results without only_multi_products/Task1',
               'valid / below-minimum / no-deal counts, rounds and price quality per arm',
               'guard events for the constrained seller'],
    price_quality='(budget - deal price) / (budget - seller minimum) over valid deals; for Task1 the mean over its products',
    not_claimed='generalisation beyond these 27 tasks; anything about the paper tables; the constrained seller as the official benchmark',
    frozen='seller conditions, arms, tasks, seeds, the success rule and this reading are fixed before any episode runs; '
           'no task or seed is rerun for its score')


def task_list():
    tasks = []
    for family in FAMILIES:
        tasks += sorted(f'{family}/{Path(p).name}' for p in (PAPER/'agenticpay/examples'/family).glob('Task*.py'))
    return tasks


# ---------- result formats (pure) ----------

def products(summary):
    return [p for p in summary.get('product_results') or [] if isinstance(p, dict)]


def score(summary):
    """(BuyerScore, source). Top-level score when the task reports one, else the mean over products."""
    if summary.get('buyer_score') is not None:
        return float(summary['buyer_score']), 'official'
    values = [p.get('buyer_score') for p in products(summary)]
    if values and all(isinstance(v, (int, float)) for v in values):
        return sum(values)/len(values), 'mean_over_products'
    return None, None


def classify(summary):
    """valid_deal / below_minimum_deal / timeout (= no deal), as fixed.classify, product by product for Task1."""
    if summary.get('buyer_score') is not None:
        return fixed.classify(summary)
    ps = products(summary)
    if not ps or any(p.get('status') != 'agreed' for p in ps):
        return 'timeout'
    return 'valid_deal' if all((p.get('buyer_score') or 0) > 0 for p in ps) else 'below_minimum_deal'


def rounds(summary):
    if summary.get('total_rounds') is not None:
        return summary['total_rounds']
    ps = products(summary)
    return sum(p.get('rounds') or 0 for p in ps) if ps else None


def price_quality(summary):
    """Share of the bargaining range the buyer kept, for a valid deal; None otherwise."""
    if classify(summary) != 'valid_deal':
        return None
    budget = summary.get('buyer_max_price')
    k = summary.get('selected_seller')
    minimum = summary.get(f'seller{k}_min_price') if k else None
    minimum = minimum if minimum is not None else summary.get('seller_min_price')
    if budget is None or minimum is None or budget <= minimum:
        return None
    ps = products(summary)
    prices = ([p.get('agreed_price') for p in ps] if ps and summary.get('buyer_score') is None
              else [summary.get('final_deal_price', summary.get('agreed_price'))])
    if not prices or any(x is None for x in prices):
        return None
    return sum((budget-x)/(budget-minimum) for x in prices)/len(prices)


# ---------- campaign ----------

def prepare(out):
    tasks = task_list()
    manifest = dict(
        purpose='OG versus prior-free BPG on single_buyer_product_seller and only_multi_products, under the official seller and '
                'under a stronger constrained seller.',
        tracks=TRACKS, buyer=BUYER, arms=ARMS, seeds=SEEDS, tasks=tasks, blocks=list(TRACKS),
        smoke=dict(seed=SMOKE_SEED, tasks=SMOKE_TASKS, arms=ARM_IDS),
        information_env=INFORMATION_ENV, reading=READING, success=SUCCESS, sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        budget=dict(batches_per_track=len(ARMS)*len(SEEDS), episodes_per_track=len(ARMS)*len(SEEDS)*len(tasks),
                    smoke_episodes_per_track=len(ARMS)*len(SMOKE_TASKS)),
        known_tasks='single_buyer_product_seller was run with the September V60 framework; neither family with the current code',
        offline_artifacts=None,
        servers='Started by tools/launch_family_extension_20261123.py: Qwen3-14B on port 8051, Qwen3-30B-A3B-Instruct-2507 on 8052.')
    for family, n in EXPECTED_TASKS.items():
        assert sum(t.startswith(family+'/') for t in tasks) == n, (family, tasks)
    assert all(t in tasks for t in SMOKE_TASKS)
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
        for arm in manifest['arms']:  # OG first within each seed
            jobs.append(batch(manifest, out, track, arm, seed))
    return jobs


def shared_result_dirs(root):
    """Official result directories that more than one task row under ``root`` read its summary from."""
    seen = collections.defaultdict(list)
    for path in sorted(Path(root).glob('**/tasks.jsonl')):
        for r in fixed.rows(path):
            if r.get('returncode') == 0 and r.get('summary_dir'):
                seen[r['summary_dir']].append(str(path))
    return {d: paths for d, paths in seen.items() if len(paths) > 1}


def run_batch(job):
    """dev.run_batch with this campaign's score: Task1 has no top-level BuyerScore."""
    dest = Path(job['dest'])
    if (dest/'passed.json').exists():
        return json.loads((dest/'passed.json').read_text())
    dest.mkdir(parents=True, exist_ok=True)
    fixed.immutable(dest/'job.json', {k: job[k] for k in ['phase', 'arm', 'block', 'seed', 'expected', 'argv', 'env']})
    import os
    import subprocess
    with (dest/'driver.log').open('a') as log:
        rc = subprocess.run(job['argv'], cwd=ROOT, env={**os.environ, **job['env']}, stdout=log, stderr=subprocess.STDOUT).returncode
    done = {(r['family'], r['task']): r for r in fixed.rows(dest/'tasks.jsonl') if r['returncode'] == 0 and r['summary']}
    assert rc == 0 and len(done) == job['expected'], f"{dest}: rc={rc}, {len(done)}/{job['expected']} valid tasks; attempt kept for inspection"
    for r in done.values():
        assert not r['summary'].get('error') and score(r['summary'])[0] is not None, (dest, r['task'])
        assert r['summary_dir'] and '_pid' in Path(r['summary_dir']).name, (dest, r['summary_dir'])
    shared = shared_result_dirs(dest.parents[4])   # the revision: both phases, both tracks
    assert not shared, f'{dest}: result directories shared with another batch, results unusable: {shared}'
    scored = [score(r['summary']) for r in done.values()]
    result = dict(phase=job['phase'], arm=job['arm'], block=job['block'], seed=job['seed'], tasks=len(done),
                  mean=sum(s for s, _ in scored)/len(done), score_sources=dict(collections.Counter(src for _, src in scored)),
                  outcomes=dict(collections.Counter(classify(r['summary']) for r in done.values())))
    fixed.save(dest/'passed.json', result)
    return result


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
            outcome = classify(s)
            value, source = score(s)
            episodes.append(dict(block=track, arm=job['arm'], seed=job['seed'], family=r['family'], task=r['task'],
                                 score=value, score_source=source, outcome=outcome, rounds=rounds(s), price_quality=price_quality(s),
                                 triggers=[t for d in ds for t in d['decision'].get('triggers', [])],
                                 deviated=any(d['decision'].get('deviated') for d in ds),
                                 first_accept=base.first_accept(ds, outcome) if r['task'] != Path(PER_PRODUCT_TASK).stem else None))
    return episodes


def summarise(manifest, episodes, track, tasks=None):
    """dev.summarise over this campaign's families (its by_family reads dev.FAMILIES at call time)."""
    m = dict(manifest, blocks=[track], tasks=tasks or manifest['tasks'])
    saved = dev.FAMILIES
    dev.FAMILIES = FAMILIES
    try:
        return dev.summarise(m, episodes)['blocks'].get(track, {})
    finally:
        dev.FAMILIES = saved


def arm_quality(episodes, arm):
    rows = [e for e in episodes if e['arm'] == arm]
    if not rows:
        return None
    pq = [e['price_quality'] for e in rows if e['price_quality'] is not None]
    fa = collections.Counter(e['first_accept'] for e in rows if e['first_accept'])
    return dict(episodes=len(rows), outcomes=dict(collections.Counter(e['outcome'] for e in rows)),
                mean_rounds=sum(e['rounds'] or 0 for e in rows)/len(rows),
                price_quality=sum(pq)/len(pq) if pq else None, price_quality_n=len(pq),
                first_accept_confirmed=fa['confirmed'], first_accept_total=sum(fa.values()))


def analyze(manifest, out, track):
    episodes = collect(manifest, out, track)
    fixed.save(out/f'episodes_{track}.json', episodes)
    table = summarise(manifest, episodes, track)
    without = summarise(manifest, [e for e in episodes if f"{e['family']}/{e['task']}.py" != PER_PRODUCT_TASK], track,
                        [t for t in manifest['tasks'] if t != PER_PRODUCT_TASK])
    verdict = {}
    for arm in [a['id'] for a in manifest['arms'] if a['id'] != 'og']:
        e = table.get(arm)
        if e and e.get('complete'):
            verdict[arm] = dict(difference=e['difference'], interval=e['interval'], by_family=e['by_family'],
                                beats_og=bool(e['difference'] >= SUCCESS['min_gain'] and e['interval'][0] > 0))
    guard = None
    if manifest['tracks'][track]['guard'] == 'on':
        logs = [x for p in sorted((out/'development'/track).glob('*/*/attempt_00/seller_guard.jsonl')) for x in fixed.rows(p)]
        guard = dict(seller_turns=len(logs), guarded=sum(bool(x['guarded']) for x in logs),
                     prompt_patched=sum(x['prompt_patched'] is True for x in logs),
                     prompt_not_patched=sum(x['prompt_patched'] is False for x in logs))
    analysis = dict(track=track, label=manifest['tracks'][track]['label'], arms=table, verdict=verdict,
                    without_per_product_task=without, quality={a['id']: arm_quality(episodes, a['id']) for a in manifest['arms']},
                    guard=guard, reading=manifest['reading'], caveat='Development; temperature 0; not a confirmation.')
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
        print(json.dumps(dict(out=str(out.relative_to(ROOT)), track=track, arms=ARM_IDS, tasks=len(manifest['tasks']), batches=len(jobs),
                              finished=sum((Path(j['dest'])/'passed.json').exists() for j in jobs)), indent=1), flush=True)
    if args.analyze:
        for track in tracks:
            a = analyze(manifest, out, track)
            print(json.dumps(dict(track=track, verdict=a['verdict'], quality=a['quality'], guard=a['guard']), indent=1))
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
        r = run_batch(job)
        print(track, job['phase'], job['arm'], job['seed'], round(r['mean'], 3), r['outcomes'], r['score_sources'], flush=True)
        if job['phase'] == 'development':
            analyze(manifest, out, track)
    a = analyze(manifest, out, track)
    fixed.save(out/f'status_{track}.json', dict(stage='complete', updated_epoch=time.time(), verdict=a['verdict']))


if __name__ == '__main__':
    main()
