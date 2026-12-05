#!/usr/bin/env python
"""Fixed-state causal test of the 2026-11-21 closure-control triggers.

For every logged OG episode in which a trigger would first fire, the public
prefix is replayed without inference and the real official environment is then
continued under each arm (og / closure / first_action_then_og). The states are
selected by the public trigger rule only, never by outcome.

This tool NEVER starts a model server. `--execute` refuses to run unless the
buyer and seller endpoints already answer. Without `--execute` it only writes
the immutable manifest (states, branches, prespecified reading) and prints the
plan. Use a new --revision for any change of design; a prepared manifest is
never overwritten.

  python tools/run_closure_fixed_states_20261121.py                 # prepare + print plan
  python tools/run_closure_fixed_states_20261121.py --execute       # run (servers must be up)
  python tools/run_closure_fixed_states_20261121.py --analyze       # summarise finished branches

Not a performance estimate: these are states where OG is known to be at risk,
all from development-visible tasks and sellers. Buyer and seller decode at
temperature 0, so the two suffix seeds are a sensitivity check, not independent
replicates. The unit of analysis is the state.
"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from framework import ap_closure_control_20261121 as c  # noqa: E402
import inventory_closure_triggers_20261121 as inventory  # noqa: E402

BASE = ROOT/'runs/ap_closure_control_20261121'
SEEDS = [2026112131, 2026112132]
SETTINGS = dict(c.DEFAULTS)
BUYER = dict(model='Qwen3-14B', endpoint='http://127.0.0.1:8041/v1/chat/completions')
SELLERS = dict(primary=dict(model='Qwen3-14B', endpoint='http://127.0.0.1:8041/v1/chat/completions'),
               unseen_seller=dict(model='Meta-Llama-3.1-8B-Instruct', endpoint='http://127.0.0.1:8042/v1/chat/completions'))
SOURCES = ['framework/ap_closure_control_20261121.py', 'framework/ap_closure_counterfactual_20261121.py',
           'framework/ap_counterfactual_20261119.py', 'framework/ap_request_cache_20261111.py',
           'framework/ap_information_ablation_20261119.py', 'framework/ap_belief_adaptive_20261111.py',
           'framework/ap_og_residual_20261111_r1.py', 'framework/ap_research_20261103.py',
           'framework/ap_refinement_20261104.py', 'framework/bpg/agenticpay_paper.py',
           'framework/bpg/agenticpay_baselines.py', 'tools/agenticpay_baseline_repro.py',
           'tools/agenticpay_paper_repro.py', 'tools/inventory_closure_triggers_20261121.py',
           'tools/run_closure_fixed_states_20261121.py']
KEEP_MEAN_GAIN = 10.
READING = dict(
    unit='state; a state score per arm is the mean official BuyerScore over the suffix seeds',
    primary='closure minus og, paired by state, reported separately for each trigger on unseen_seller (Llama) states',
    keep_rule=f'A trigger goes forward to a development campaign only if, on its Llama states, the mean paired difference '
              f'is at least +{KEEP_MEAN_GAIN:g} AND more states improve than worsen (a change counts when it exceeds 1 point). '
              'Otherwise the trigger is dropped and the negative result is kept.',
    secondary=['first_action_then_og minus og on rising-ask states (one intervention versus persistent control)',
               'outcome classes per arm: valid deal / below-minimum deal / timeout',
               'whether the first accept under the rising-ask trigger was confirmed in the same round',
               'Qwen states: descriptive only, too few to decide anything'],
    frozen='switch_after, rising_k and this rule are fixed before any branch runs; no state is added, removed or rerun for its score',
    not_claimed='benchmark-level gain, generalisation to unseen tasks or sellers, or statistical significance')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.replace(path)


def immutable(path, obj):
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(obj)), f'{path} differs: use a new --revision'
    else:
        save(path, obj)


def build_states():
    """Rule-selected first-trigger states, each tied to an exact call in a hashed source trace."""
    config = dict(SETTINGS, kind='closure')
    states = []
    for ep in inventory.episodes():
        hit = inventory.first_trigger(config, ep)
        if hit is None:
            continue
        index, x, d = hit
        batch = ROOT/ep['batch']
        trace = batch/'traces'/f"only_multi_seller__{ep['task']}.jsonl"
        buyer_rows = [i for i, r in enumerate(rows(trace)) if r['role'] == 'buyer']
        call_index = buyer_rows[index]
        assert rows(trace)[call_index]['output'] == x['output'], f'{trace} does not match the decision log'
        legacy = d['og_reference']['seller']
        intervention = dict(action=d['action'], price=d['price'], seller=d['seller'])
        og = dict(action=d['og_reference']['action'], price=d['og_reference']['price'], seller=legacy)
        expected = dict(og=og, closure=intervention)
        if intervention['seller'] == legacy:
            expected['first_action_then_og'] = intervention
        trigger = '+'.join(d['triggers'])
        states.append(dict(
            id=f"{ep['seller_arm']}_{ep['seed']}_{ep['task'].split('_')[0]}_r{x['round']}_{d['triggers'][0].split('_')[0]}",
            block=ep['seller_arm'], source=ep['source'], source_seed=ep['seed'], task=ep['task'], trigger=trigger,
            source_trace=str(trace), source_trace_sha256=sha(trace), source_tasks=str(batch/'tasks.jsonl'),
            call_index=call_index, round=x['round'], budget=x['pmax'], public_history=x['public_history'],
            expected_first_action=expected, arms=list(expected), oracle_input_to_policy=False))
    assert len({s['id'] for s in states}) == len(states)
    return states


def manifest_for(states):
    live = sum(len(s['arms']) for s in states)*len(SEEDS)
    return dict(
        purpose='Causal test of each public trigger on rule-selected states before any campaign.',
        states=states, seeds=SEEDS, settings=SETTINGS, buyer=BUYER, sellers=SELLERS, reading=READING,
        sources={f: sha(ROOT/f) for f in SOURCES},
        version_archive='checkpoints/bpg_version_archive_20261104/closure_control_20261121_r0 (policy files)',
        budget=dict(states=len(states), replay_checks=len(states), live_branches=live,
                    by_trigger=dict(collections.Counter(f"{s['block']}/{s['trigger']}" for s in states))),
        selection='Every OG episode of runs/ap_information_ablation_20261119/formal and runs/ap_action_repair_20261120/development '
                  'in which a trigger fires, at its first firing. No state chosen or excluded by outcome.',
        limitations=['States come from 14 development-visible tasks and two development-visible sellers.',
                     'Temperature 0: suffix seeds are a sensitivity check, not replicates.',
                     'A seller that was never addressed is first contacted mid-episode; this path has no logged precedent.',
                     'Selecting states where OG is at risk inflates any gain relative to a full benchmark run.'],
        servers='Not started by this tool. Expected: Qwen3-14B on 8041, Meta-Llama-3.1-8B-Instruct on 8042, '
                'same vLLM arguments as runs/ap_action_repair_20261120/services.json. Check GPU ownership first.')


def prepare(out):
    states = build_states()
    manifest = manifest_for(states)
    immutable(out/'manifest.json', manifest)
    return manifest


def jobs(manifest, out):
    plan = []
    for state in manifest['states']:
        plan.append(dict(state=state['id'], arm='replay_check', seed=SEEDS[0], dest=str(out/state['id']/'replay_check')))
        for seed in manifest['seeds']:
            for arm in state['arms']:
                plan.append(dict(state=state['id'], arm=arm, seed=seed, dest=str(out/state['id']/arm/f'seed_{seed}')))
    return plan


def branch_command(state, arm, seed, dest, out):
    seller = SELLERS[state['block']]
    argv = [sys.executable, str(Path(__file__).resolve()), '--child', '--buyer-impl', 'bpg',
            '--endpoint', BUYER['endpoint'], '--served-model', BUYER['model'],
            '--seller-endpoint', seller['endpoint'], '--seller-served-model', seller['model'],
            '--tasks', 'only_multi_seller/'+state['task']+'.py', '--out', str(dest), '--workers', '1',
            '--seed', str(seed), '--thinking', 'off', '--task-timeout', '3600']
    env = dict(AP_COUNTERFACTUAL_FILE=str(dest/'branch.json'), BPG_AP_DECISIONS=str(dest/'decisions.jsonl'),
               AP_RESPONSE_CACHE=str(out/'response_cache'), AP_CACHE_AUDIT=str(dest/'cache_audit.jsonl'),
               OPENAI_API_KEY='dummy', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return argv, env


def branch_config(state, arm):
    replay = arm == 'replay_check'
    config = {k: state[k] for k in ['source_trace', 'call_index', 'public_history', 'budget', 'round']}
    config.update(replay_all=replay, settings=SETTINGS)
    if not replay:
        config.update(arm=arm, expected_first_action=state['expected_first_action'][arm])
    return config


def classify(summary):
    return 'timeout' if summary.get('status') != 'agreed' else 'valid_deal' if summary['buyer_score'] > 0 else 'below_minimum_deal'


def run_branch(state, arm, seed, out):
    replay = arm == 'replay_check'
    dest = out/state['id']/(arm if replay else f'{arm}/seed_{seed}')
    if (dest/'passed.json').exists():
        return json.loads((dest/'passed.json').read_text())
    if (dest/'tasks.jsonl').exists():
        raise RuntimeError('Incomplete attempt retained, inspect before anything else: '+str(dest))
    assert sha(state['source_trace']) == state['source_trace_sha256'], 'Source trace changed'
    immutable(dest/'branch.json', branch_config(state, arm))
    argv, extra = branch_command(state, arm, seed, dest, out)
    immutable(dest/'job.json', dict(argv=argv, env=extra, seed=seed, arm=arm))
    with (dest/'driver.log').open('w') as log:
        rc = subprocess.run(argv, cwd=ROOT, env={**os.environ, **extra}, stdout=log, stderr=subprocess.STDOUT).returncode
    done = rows(dest/'tasks.jsonl')
    assert rc == 0 and len(done) == 1 and done[0]['returncode'] == 0, str(dest)
    summary = done[0]['summary']
    assert summary and not summary.get('error') and 'buyer_score' in summary
    decisions = rows(dest/'decisions.jsonl')
    if replay:
        logged = next(r['summary'] for r in rows(state['source_tasks']) if r['task'] == state['task'])
        for key in ['buyer_score', 'success', 'total_rounds', 'final_deal_price', 'selected_seller']:
            assert summary.get(key) == logged.get(key), (key, summary.get(key), logged.get(key))
        assert sum(v['calls'] for v in done[0]['inference'].values()) == 0, 'Replay check performed inference'
    else:
        first = decisions[0]['decision']
        assert first['counterfactual'] == dict(arm=arm, live_call=0, kind='og' if arm == 'og' else 'closure')
        got = dict(action=first['action'], price=first['price'], seller=first['seller'])
        assert got == state['expected_first_action'][arm], (got, state['expected_first_action'][arm])
        if arm != 'closure':
            assert all(d['decision']['counterfactual']['kind'] == 'og' and not d['decision']['triggers'] for d in decisions[1:])
    result = dict(state=state['id'], arm=arm, seed=seed, score=summary['buyer_score'], outcome=classify(summary),
                  rounds=summary.get('total_rounds'), final_price=summary.get('final_deal_price'),
                  selected_seller=summary.get('selected_seller'), prefix_verified=True,
                  later_triggers=[] if replay else sorted({t for d in decisions[1:] for t in d['decision']['triggers']}),
                  route_guard_used=False if replay else any(d['decision'].get('route_guard') for d in decisions),
                  source_trace_sha256=state['source_trace_sha256'])
    save(dest/'passed.json', result)
    return result


def summarise(manifest, results):
    """results: {(state id, arm): [branch results]}. Pure; used by --analyze and by the tests."""
    per_state, groups = [], collections.defaultdict(list)
    for state in manifest['states']:
        arms = {}
        for arm in state['arms']:
            rr = results.get((state['id'], arm), [])
            if len(rr) == len(manifest['seeds']):
                arms[arm] = dict(mean=sum(r['score'] for r in rr)/len(rr), scores=[r['score'] for r in sorted(rr, key=lambda r: r['seed'])],
                                 outcomes=[r['outcome'] for r in sorted(rr, key=lambda r: r['seed'])],
                                 rounds=[r['rounds'] for r in sorted(rr, key=lambda r: r['seed'])])
        if set(arms) != set(state['arms']):
            continue
        row = dict(id=state['id'], block=state['block'], trigger=state['trigger'], task=state['task'], round=state['round'], arms=arms,
                   closure_minus_og=arms['closure']['mean']-arms['og']['mean'])
        if 'first_action_then_og' in arms:
            row['first_action_minus_og'] = arms['first_action_then_og']['mean']-arms['og']['mean']
            row['first_accept_confirmed'] = [o != 'timeout' and r == state['round']+1
                                             for o, r in zip(arms['closure']['outcomes'], arms['closure']['rounds'])]
        per_state.append(row)
        groups[(state['block'], state['trigger'])].append(row)
    summary = {}
    for (block, trigger), rr in sorted(groups.items()):
        diffs = [r['closure_minus_og'] for r in rr]
        entry = dict(states=len(rr), og_mean=sum(r['arms']['og']['mean'] for r in rr)/len(rr),
                     closure_mean=sum(r['arms']['closure']['mean'] for r in rr)/len(rr), mean_difference=sum(diffs)/len(diffs),
                     improved=sum(d > 1 for d in diffs), worsened=sum(d < -1 for d in diffs), unchanged=sum(abs(d) <= 1 for d in diffs),
                     outcomes={arm: dict(collections.Counter(o for r in rr if arm in r['arms'] for o in r['arms'][arm]['outcomes']))
                               for arm in ['og', 'closure', 'first_action_then_og']})
        once = [r['first_action_minus_og'] for r in rr if 'first_action_minus_og' in r]
        if once:
            entry['first_action_mean_difference'] = sum(once)/len(once)
        if block == 'unseen_seller':
            entry['keep'] = bool(entry['mean_difference'] >= KEEP_MEAN_GAIN and entry['improved'] > entry['worsened'])
        summary[f'{block}/{trigger}'] = entry
    planned = len(manifest['states'])
    return dict(completed_states=len(per_state), planned_states=planned, complete=len(per_state) == planned,
                summary=summary, states=per_state, reading=manifest['reading'],
                caveat='Rule-selected at-risk states from development-visible tasks and sellers; not a benchmark-level estimate.')


def analyze(manifest, out):
    results = collections.defaultdict(list)
    for state in manifest['states']:
        for arm in state['arms']:
            for path in (out/state['id']/arm).glob('seed_*/passed.json'):
                results[(state['id'], arm)].append(json.loads(path.read_text()))
    analysis = summarise(manifest, results)
    save(out/'analysis.json', analysis)
    return analysis


def preflight(manifest):
    needed = {(BUYER['endpoint'], BUYER['model'])}
    needed |= {(SELLERS[s['block']]['endpoint'], SELLERS[s['block']]['model']) for s in manifest['states']}
    for endpoint, model in sorted(needed):
        url = endpoint.replace('/chat/completions', '/models')
        try:
            served = [m['id'] for m in json.loads(urllib.request.urlopen(url, timeout=10).read())['data']]
        except Exception as exc:
            raise SystemExit(f'{model} is not reachable at {url} ({exc}). This tool does not start servers.')
        if model not in served:
            raise SystemExit(f'{url} serves {served}, not {model}.')
    for filename, digest in manifest['sources'].items():
        assert sha(ROOT/filename) == digest, f'{filename} changed after the manifest was prepared: use a new --revision'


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
                      'from framework.ap_closure_counterfactual_20261121 import install_policy, install_replay\n'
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
        print(json.dumps(analyze(manifest, out)['summary'], indent=1))
        return
    if not args.execute:
        print('Prepared only. Nothing was run. Add --execute once the model servers are up.')
        return
    preflight(manifest)
    by_id = {s['id']: s for s in manifest['states']}
    for number, j in enumerate(plan):
        save(out/'status.json', dict(stage='running', job=number, total=len(plan), current=j, updated_epoch=time.time()))
        try:
            r = run_branch(by_id[j['state']], j['arm'], j['seed'], out)
        except AssertionError as exc:
            if j['arm'] != 'replay_check':
                raise
            # A state whose prefix cannot be replayed exactly is recorded and skipped, never patched.
            save(out/by_id[j['state']]['id']/'replay_failed.json', dict(error=repr(exc)))
            raise SystemExit(f"Replay check failed for {j['state']}; recorded. Stop and inspect before continuing.")
        print(j['state'], j['arm'], j['seed'], r['score'], r['outcome'], flush=True)
    analysis = analyze(manifest, out)
    save(out/'status.json', dict(stage='complete', updated_epoch=time.time(), complete=analysis['complete']))
    print(json.dumps(analysis['summary'], indent=1))


if __name__ == '__main__':
    if '--child' in sys.argv:
        sys.argv.remove('--child')
        child_main()
    else:
        main()
