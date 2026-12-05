#!/usr/bin/env python
"""Fixed-state causal test of the 2026-11-22 late-escape actions (option B).

State: the first buyer turn of a logged OG episode against the Llama seller at
which the thread OG is using has `escape_after` unconfirmed accepts. The public
prefix is replayed without inference and the real official environment is then
continued under each arm (og / switch / hold / plain). States are selected by
the public rule only, never by outcome; identical prefixes are used once.

This tool NEVER starts a model server. `--execute` refuses to run unless the
endpoints already answer. Without it, it writes the immutable manifest and
prints the plan. Use a new --revision for any change of design.

  python tools/run_late_escape_fixed_states_20261122.py             # prepare + print plan
  python tools/run_late_escape_fixed_states_20261122.py --execute   # run (servers must be up)
  python tools/run_late_escape_fixed_states_20261122.py --analyze   # summarise finished branches

Not a performance estimate: these are states where OG is known to be stuck, all
from development-visible tasks and one development-visible seller. Temperature
is 0, so the two suffix seeds are a sensitivity check. The unit of the decision
rule is the TASK, not the state (the 11/21 rule counted states and was too lenient).
"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_late_escape_20261122 as e  # noqa: E402
import run_closure_fixed_states_20261121 as fixed  # noqa: E402  (helpers only)

BASE = ROOT/'runs/ap_late_escape_20261122'
SEEDS = [2026112231, 2026112232]
SETTINGS = dict(escape_after=e.DEFAULTS['escape_after'])
BLOCK = 'unseen_seller'
ESCAPES = ['switch', 'hold', 'plain']
OG_SOURCES = ['runs/ap_information_ablation_20261119/formal/unseen_seller/og',
              'runs/ap_action_repair_20261120/development/unseen_seller/og',
              'runs/ap_closure_control_20261121/development_r0/development/unseen_seller/og']
SOURCES = ['framework/ap_late_escape_20261122.py', 'framework/ap_late_escape_counterfactual_20261122.py',
           'framework/ap_closure_control_20261121.py', 'framework/ap_counterfactual_20261119.py',
           'framework/ap_request_cache_20261111.py', 'framework/ap_information_ablation_20261119.py',
           'framework/ap_belief_adaptive_20261111.py', 'framework/ap_og_residual_20261111_r1.py',
           'framework/ap_research_20261103.py', 'framework/ap_refinement_20261104.py',
           'framework/bpg/agenticpay_paper.py', 'framework/bpg/agenticpay_baselines.py',
           'tools/agenticpay_baseline_repro.py', 'tools/agenticpay_paper_repro.py',
           'tools/run_closure_fixed_states_20261121.py', 'tools/run_late_escape_fixed_states_20261122.py']
KEEP = dict(min_task_mean_gain=20., min_improved_tasks=4, improved_over_worsened=2, min_leave_one_task_out_gain=10., change=1.)
READING = dict(
    unit='task (family, task name). A state score per arm is the mean official BuyerScore over the suffix seeds; '
         'a task difference is the mean of its states\' paired differences (arm minus og).',
    keep_rule=f"An escape action goes forward to a development campaign only if ALL hold on its tasks: the mean task difference is at "
              f"least +{KEEP['min_task_mean_gain']:g}; at least {KEEP['min_improved_tasks']} tasks improve; improved tasks are at least "
              f"{KEEP['improved_over_worsened']} times the worsened ones; and the mean stays at least +{KEEP['min_leave_one_task_out_gain']:g} "
              f"when any single task is left out (a change counts when it exceeds {KEEP['change']:g} point). If several actions pass, only the "
              'one with the largest mean task difference goes forward. If none passes, option B is dropped and the negative result is kept.',
    why_20='The trigger covers about one in five Llama episodes; a campaign-level gain of +5 needs roughly +23 per triggered episode.',
    secondary=['outcome classes per arm: valid deal / below-minimum deal / timeout', 'round of the deal',
               'the switch arm exists only for sequential multi-seller tasks'],
    frozen='escape_after, the three actions, the seeds and this rule are fixed before any branch runs; no state is added, removed or rerun for its score',
    not_claimed='benchmark-level gain, generalisation to unseen tasks or sellers, or statistical significance')


def family_of(row):
    return row.get('family') or 'only_multi_seller'


def og_episodes():
    for source in OG_SOURCES:
        for batch in sorted((ROOT/source).glob('*/attempt_00')):
            summaries = {(family_of(r), r['task']): r['summary'] for r in fixed.rows(batch/'tasks.jsonl')
                         if r['returncode'] == 0 and r['summary']}
            decisions = collections.defaultdict(list)
            for x in fixed.rows(batch/'decisions.jsonl'):
                decisions[(family_of(x), x['task'])].append(x)
            for key in sorted(summaries):
                yield dict(source=source, seed=batch.parts[-2], family=key[0], task=key[1], batch=batch, rows=decisions[key])


def sellers_in(row, task):
    if row.get('public_threads'):
        return len(row['public_threads'])
    return 1 if task.startswith(('Task1_', 'Task2_')) else 3 if 'three_seller' in task else 2


def expected_actions(history, sellers, budget, t, horizon):
    legacy = None if sellers == 1 else 1
    dialogues = {legacy: history} if sellers == 1 else {i: history if i == 1 else [] for i in range(1, sellers+1)}
    out = {}
    for arm in ['og']+ESCAPES:
        config = dict(kind='og') if arm == 'og' else dict(kind='late_escape', action=arm, **SETTINGS)
        d = e.choose(config, dialogues, legacy, budget, t, horizon)
        out[arm] = dict(action=d['action'], price=d['price'], plain_message=d['plain_message'],
                        leaves_thread=d['seller'] != legacy, escape_state=d['escape_state'])
    return out


def build_states():
    """First state per OG episode with `escape_after` unconfirmed accepts; identical prefixes kept once."""
    states, seen = [], {}
    for ep in og_episodes():
        for index, x in enumerate(ep['rows']):
            n = sellers_in(x, ep['task'])
            if x.get('public_threads'):
                assert all(not v for k, v in x['public_threads'].items() if str(k) != '1'), 'OG used more than one thread'
            if e.c.thread_state(x['public_history'])['unconfirmed_accepts'] < SETTINGS['escape_after']:
                continue
            digest = hashlib.sha256(json.dumps([ep['family'], ep['task'], x['round'], x['public_history']]).encode()).hexdigest()
            if digest in seen:
                seen[digest]['identical_prefix_in'].append(f"{ep['source']}/{ep['seed']}")
                break
            trace = ep['batch']/'traces'/f"{ep['family']}__{ep['task']}.jsonl"
            buyer_rows = [i for i, r in enumerate(fixed.rows(trace)) if r['role'] == 'buyer']
            call_index = buyer_rows[index]
            assert fixed.rows(trace)[call_index]['output'] == x['output'], f'{trace} does not match the decision log'
            expected = expected_actions(x['public_history'], n, x['pmax'], x['round'], x.get('horizon', 20))
            assert expected['hold']['escape_state'] and expected['plain']['escape_state']
            # The switch arm exists only where a switch is possible; an arm identical to OG would add nothing.
            arms = ['og']+[a for a in ESCAPES if a != 'switch' or expected[a]['leaves_thread']]
            state = dict(
                id=f"{ep['family'].split('_')[0]}_{ep['task'].split('_')[0]}_{ep['seed']}_r{x['round']}",
                block=BLOCK, family=ep['family'], task=ep['task'], source=ep['source'], source_seed=ep['seed'],
                source_trace=str(trace.relative_to(ROOT)), source_trace_sha256=fixed.sha(trace),
                source_tasks=str((ep['batch']/'tasks.jsonl').relative_to(ROOT)), call_index=call_index, round=x['round'],
                budget=x['pmax'], sellers=n, public_history=x['public_history'], prefix_sha256=digest,
                expected_first_action={a: expected[a] for a in arms}, arms=arms, identical_prefix_in=[],
                oracle_input_to_policy=False)
            seen[digest] = state
            states.append(state)
            break
    assert len({s['id'] for s in states}) == len(states)
    return states


def manifest_for(states):
    tasks = sorted({(s['family'], s['task']) for s in states})
    return dict(
        purpose='Causal test of three late-escape actions on rule-selected stuck states before any campaign (option B).',
        states=states, seeds=SEEDS, settings=SETTINGS, buyer=fixed.BUYER, seller=fixed.SELLERS[BLOCK], reading=READING, keep=KEEP,
        sources={f: fixed.sha(ROOT/f) for f in SOURCES},
        budget=dict(states=len(states), tasks=len(tasks), live_branches=sum(len(s['arms']) for s in states)*len(SEEDS),
                    states_per_task={f'{f}/{t}': sum((s['family'], s['task']) == (f, t) for s in states) for f, t in tasks}),
        selection='Every OG episode against the Llama seller in the three listed sources, at the first buyer turn with '
                  f"{SETTINGS['escape_after']} unconfirmed accepts in its thread. No state chosen or excluded by outcome.",
        og_sources=OG_SOURCES,
        limitations=['States come from development-visible tasks and one development-visible seller (Llama).',
                     'Temperature 0: suffix seeds are a sensitivity check, not replicates.',
                     'Selecting states where OG is stuck inflates any gain relative to a full benchmark run.',
                     'The Qwen seller never reaches this state in the logs, so nothing here speaks about it.'],
        servers='Not started by this tool. Expected: Qwen3-14B on 8041 (buyer narrator), Meta-Llama-3.1-8B-Instruct on 8042 (seller).')


def prepare(out):
    manifest = manifest_for(build_states())
    fixed.immutable(out/'manifest.json', manifest)
    return manifest


def jobs(manifest, out):
    plan = []
    for state in manifest['states']:
        plan.append(dict(state=state['id'], arm='replay_check', seed=SEEDS[0], dest=str(out/state['id']/'replay_check')))
        for seed in manifest['seeds']:
            for arm in state['arms']:
                plan.append(dict(state=state['id'], arm=arm, seed=seed, dest=str(out/state['id']/arm/f'seed_{seed}')))
    return plan


def branch_command(state, seed, dest, out):
    seller = fixed.SELLERS[state['block']]
    # A leading slash keeps 'multi_products_multi_seller/' from matching the multi-buyer family of the same suffix.
    argv = [sys.executable, str(Path(__file__).resolve()), '--child', '--buyer-impl', 'bpg',
            '--endpoint', fixed.BUYER['endpoint'], '--served-model', fixed.BUYER['model'],
            '--seller-endpoint', seller['endpoint'], '--seller-served-model', seller['model'],
            '--tasks', f"/{state['family']}/{state['task']}.py", '--out', str(dest), '--workers', '1',
            '--seed', str(seed), '--thinking', 'off', '--task-timeout', '3600']
    env = dict(AP_COUNTERFACTUAL_FILE=str(dest/'branch.json'), BPG_AP_DECISIONS=str(dest/'decisions.jsonl'),
               AP_RESPONSE_CACHE=str(out/'response_cache'), AP_CACHE_AUDIT=str(dest/'cache_audit.jsonl'),
               OPENAI_API_KEY='dummy', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return argv, env


def branch_config(state, arm):
    replay = arm == 'replay_check'
    config = dict(source_trace=str(ROOT/state['source_trace']), call_index=state['call_index'],
                  public_history=state['public_history'], budget=state['budget'], round=state['round'],
                  replay_all=replay, settings=SETTINGS)
    if not replay:
        config.update(arm=arm, expected_first_action=state['expected_first_action'][arm])
    return config


def run_branch(state, arm, seed, out):
    replay = arm == 'replay_check'
    dest = out/state['id']/(arm if replay else f'{arm}/seed_{seed}')
    if (dest/'passed.json').exists():
        return json.loads((dest/'passed.json').read_text())
    if (dest/'tasks.jsonl').exists():
        raise RuntimeError('Incomplete attempt retained, inspect before anything else: '+str(dest))
    assert fixed.sha(ROOT/state['source_trace']) == state['source_trace_sha256'], 'Source trace changed'
    fixed.immutable(dest/'branch.json', branch_config(state, arm))
    argv, extra = branch_command(state, seed, dest, out)
    fixed.immutable(dest/'job.json', dict(argv=argv, env=extra, seed=seed, arm=arm))
    with (dest/'driver.log').open('w') as log:
        rc = subprocess.run(argv, cwd=ROOT, env={**os.environ, **extra}, stdout=log, stderr=subprocess.STDOUT).returncode
    done = fixed.rows(dest/'tasks.jsonl')
    assert rc == 0 and len(done) == 1 and done[0]['returncode'] == 0, str(dest)
    assert (family_of(done[0]), done[0]['task']) == (state['family'], state['task']), 'Wrong task was run'
    summary = done[0]['summary']
    assert summary and not summary.get('error') and 'buyer_score' in summary
    decisions = fixed.rows(dest/'decisions.jsonl')
    if replay:
        logged = next(r['summary'] for r in fixed.rows(ROOT/state['source_tasks'])
                      if (family_of(r), r['task']) == (state['family'], state['task']))
        for key in ['buyer_score', 'success', 'total_rounds', 'final_deal_price', 'selected_seller']:
            assert summary.get(key) == logged.get(key), (key, summary.get(key), logged.get(key))
        assert sum(v['calls'] for v in done[0]['inference'].values()) == 0, 'Replay check performed inference'
    else:
        first = decisions[0]['decision']
        assert first['counterfactual'] == dict(arm=arm, live_call=0)
        if arm == 'og':
            assert all(not d['decision']['triggers'] and not d['decision']['plain_message'] for d in decisions)
    result = dict(state=state['id'], arm=arm, seed=seed, score=summary['buyer_score'], outcome=fixed.classify(summary),
                  rounds=summary.get('total_rounds'), final_price=summary.get('final_deal_price'),
                  selected_seller=summary.get('selected_seller'), prefix_verified=True,
                  triggers=[] if replay else [t for d in decisions for t in d['decision']['triggers']],
                  route_guard_used=False if replay else any(d['decision'].get('route_guard') for d in decisions),
                  source_trace_sha256=state['source_trace_sha256'])
    fixed.save(dest/'passed.json', result)
    return result


def verdict(diffs):
    """diffs: {task key: mean paired difference}. Pure; the frozen keep rule."""
    values = list(diffs.values())
    if not values:
        return dict(tasks=0, keep=False)
    mean = sum(values)/len(values)
    improved, worsened = sum(v > KEEP['change'] for v in values), sum(v < -KEEP['change'] for v in values)
    loo = min((sum(values)-v)/(len(values)-1) for v in values) if len(values) > 1 else float('-inf')
    checks = dict(mean_gain=mean >= KEEP['min_task_mean_gain'], improved_tasks=improved >= KEEP['min_improved_tasks'],
                  improved_over_worsened=improved >= KEEP['improved_over_worsened']*worsened,
                  leave_one_task_out=loo >= KEEP['min_leave_one_task_out_gain'])
    return dict(tasks=len(values), mean_task_difference=mean, improved=improved, worsened=worsened,
                unchanged=len(values)-improved-worsened, min_leave_one_task_out_mean=loo, checks=checks, keep=all(checks.values()))


def summarise(manifest, results):
    """results: {(state id, arm): [branch results]}. Pure; used by --analyze and by the tests."""
    per_state = []
    for state in manifest['states']:
        arms = {}
        for arm in state['arms']:
            rr = sorted(results.get((state['id'], arm), []), key=lambda r: r['seed'])
            if len(rr) == len(manifest['seeds']):
                arms[arm] = dict(mean=sum(r['score'] for r in rr)/len(rr), scores=[r['score'] for r in rr],
                                 outcomes=[r['outcome'] for r in rr], rounds=[r['rounds'] for r in rr])
        if set(arms) == set(state['arms']):
            per_state.append(dict(id=state['id'], family=state['family'], task=state['task'], round=state['round'], arms=arms,
                                  minus_og={a: arms[a]['mean']-arms['og']['mean'] for a in arms if a != 'og'}))
    summary = {}
    for arm in ESCAPES:
        rows = [r for r in per_state if arm in r['arms']]
        by_task = collections.defaultdict(list)
        for r in rows:
            by_task[f"{r['family']}/{r['task']}"].append(r['minus_og'][arm])
        diffs = {k: sum(v)/len(v) for k, v in sorted(by_task.items())}
        entry = verdict(diffs)
        entry.update(states=len(rows), by_task=diffs,
                     og_state_mean=sum(r['arms']['og']['mean'] for r in rows)/max(1, len(rows)),
                     arm_state_mean=sum(r['arms'][arm]['mean'] for r in rows)/max(1, len(rows)),
                     outcomes={a: dict(collections.Counter(o for r in rows for o in r['arms'][a]['outcomes'])) for a in ['og', arm]})
        summary[arm] = entry
    passing = [a for a in ESCAPES if summary[a]['keep']]
    forward = max(passing, key=lambda a: summary[a]['mean_task_difference']) if passing else None
    planned = len(manifest['states'])
    return dict(completed_states=len(per_state), planned_states=planned, complete=len(per_state) == planned,
                goes_forward=forward if len(per_state) == planned else None, summary=summary, states=per_state,
                reading=manifest['reading'],
                caveat='Rule-selected stuck states from development-visible tasks and one seller; not a benchmark-level estimate.')


def analyze(manifest, out):
    results = collections.defaultdict(list)
    for state in manifest['states']:
        for arm in state['arms']:
            for path in (out/state['id']/arm).glob('seed_*/passed.json'):
                results[(state['id'], arm)].append(json.loads(path.read_text()))
    analysis = summarise(manifest, results)
    fixed.save(out/'analysis.json', analysis)
    return analysis


def preflight(manifest):
    fixed.preflight(dict(states=manifest['states'], sources=manifest['sources']))


def child_main():
    import agenticpay_baseline_repro as b
    original = b.child

    def child():
        s = original()
        anchor = 'import threading as _threading'
        assert s.count(anchor) == 1
        s = s.replace(anchor, 'sys.path.insert(0, repo_root)\n'
                      'from framework.ap_request_cache_20261111 import install as install_cache\n'
                      'install_cache(os.environ["AP_RESPONSE_CACHE"])\n'
                      'from framework.ap_late_escape_counterfactual_20261122 import install_policy, install_replay\n'
                      'install_policy()\n'+anchor)
        anchor = '_sa.SellerAgent.respond = _seller_respond'
        assert s.count(anchor) == 1
        return s.replace(anchor, anchor+'\ninstall_replay(globals())')
    b.child = child
    b.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--revision', default='r0')
    parser.add_argument('--execute', action='store_true', help='run branches; model servers must already be up')
    parser.add_argument('--analyze', action='store_true', help='only summarise finished branches')
    args = parser.parse_args()
    out = BASE/f'fixed_state_{args.revision}'
    manifest = prepare(out)
    plan = jobs(manifest, out)
    print(json.dumps(dict(out=str(out.relative_to(ROOT)), **manifest['budget'], seeds=manifest['seeds'],
                          finished=sum((Path(j['dest'])/'passed.json').exists() for j in plan), total_jobs=len(plan)), indent=1), flush=True)
    if args.analyze:
        a = analyze(manifest, out)
        print(json.dumps(dict(goes_forward=a['goes_forward'], summary=a['summary']), indent=1))
        return
    if not args.execute:
        print('Prepared only. Nothing was run. Add --execute once the model servers are up.')
        return
    preflight(manifest)
    by_id = {s['id']: s for s in manifest['states']}
    for number, j in enumerate(plan):
        fixed.save(out/'status.json', dict(stage='running', job=number, total=len(plan), current=j, updated_epoch=time.time()))
        try:
            r = run_branch(by_id[j['state']], j['arm'], j['seed'], out)
        except AssertionError as exc:
            if j['arm'] != 'replay_check':
                raise
            # A state whose prefix cannot be replayed exactly is recorded and the run stops; it is never patched.
            fixed.save(out/j['state']/'replay_failed.json', dict(error=repr(exc)))
            raise SystemExit(f"Replay check failed for {j['state']}; recorded. Stop and inspect before continuing.")
        print(j['state'], j['arm'], j['seed'], r['score'], r['outcome'], flush=True)
    analysis = analyze(manifest, out)
    fixed.save(out/'status.json', dict(stage='complete', updated_epoch=time.time(), complete=analysis['complete']))
    print(json.dumps(dict(goes_forward=analysis['goes_forward'], summary=analysis['summary']), indent=1))


if __name__ == '__main__':
    if '--child' in sys.argv:
        sys.argv.remove('--child')
        child_main()
    else:
        main()
