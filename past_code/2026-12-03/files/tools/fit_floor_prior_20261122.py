#!/usr/bin/env python
"""Fit the offline floor prior of framework/ap_floor_prior_20261122.py and replay it on logged OG runs. No GPU.

  python tools/fit_floor_prior_20261122.py            # writes runs/ap_floor_prior_20261122/fit_r0/{prior,replay}.json

THE PRIOR (offline-fitted; uses hidden seller minimums of OTHER tasks only).
For each of the 28 single-buyer multi-seller tasks, two estimates of
(first seller's minimum / buyer budget), read from the official task files:

  scenario   the same scenario in the OTHER task family (only_multi_seller <->
             multi_products_multi_seller). Uses scenario identity: the buyer
             is assumed to know the product category's usual floor.
  pooled     the median over all tasks of all OTHER scenario groups. Uses no
             scenario identity; one number per held-out group.

A task's own minimum never enters its own estimate (asserted).

THE REPLAY (an optimistic estimate, not a result). Logged OG episodes are
re-read: at the first buyer turn where the rule would accept earlier than OG,
the episode is scored as a deal at that ask in that round. Up to that turn the
dialogue is exactly the logged OG one. Assumption: the seller confirms the
accept. Qwen confirmed 96% of first accepts in the logs, Llama 29%, so the
Llama column is NOT a forecast. Only a live run can test the rule.

The margin is hand-set (0.15) after looking at this replay on development
tasks; the grid is printed so its sensitivity is visible. Nothing here is a
confirmation.
"""
import argparse
import collections
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework import ap_closure_control_20261121 as c  # noqa: E402
from framework import ap_floor_prior_20261122 as floor_policy  # noqa: E402

PAPER = ROOT.parent/'benchmarks/AgenticPay_paper_1a347cf'
FAMILIES = ['only_multi_seller', 'multi_products_multi_seller']
LOGGED_OG = 'runs/ap_closure_control_20261121/development_r0/development/{block}/og/*/attempt_00'
MARGINS = [.05, .1, .15, .2, .3]
NUMBER = r'=\s*([0-9][0-9_]*\.?[0-9]*)'


def task_files():
    return {f'{family}/{path.stem}': path for family in FAMILIES
            for path in sorted((PAPER/'agenticpay/examples'/family).glob('Task*.py'))}


def read_task(path):
    """Budget and first seller's minimum as written in the official task file."""
    text = path.read_text()
    budget = re.findall(r'^\s*buyer_max_price\s*'+NUMBER, text, re.M)
    minimum = re.findall(r'^\s*seller1_min_price\s*'+NUMBER, text, re.M)
    assert len(set(budget)) == 1 and len(set(minimum)) == 1, path
    return float(budget[0].replace('_', '')), float(minimum[0].replace('_', ''))


def number(key):
    return int(re.search(r'/Task(\d+)_', key).group(1))


def group(key):
    return c.p.core.scenario_group(key.split('/')[1])


def fit():
    files = task_files()
    assert len(files) == 28, len(files)
    ratio = {}
    for key, path in files.items():
        budget, minimum = read_task(path)
        ratio[key] = minimum/budget
    prior = {}
    for key in files:
        family = key.split('/')[0]
        sibling = [k for k in files if k.split('/')[0] != family and number(k) == number(key)]
        assert len(sibling) == 1 and group(sibling[0]) == group(key), key
        others = [k for k in files if group(k) != group(key)]
        assert key not in sibling and key not in others
        prior[key] = dict(scenario=ratio[sibling[0]], scenario_source=sibling[0],
                          pooled=statistics.median(ratio[k] for k in others), pooled_sources=len(others),
                          scenario_group=group(key))
    return dict(
        purpose='Offline floor prior for framework/ap_floor_prior_20261122.py. NOT training-free.',
        definition='floor ratio = first seller minimum / buyer budget, from official task files of other tasks',
        families=FAMILIES, prior=prior,
        tables={kind: {k: v[kind] for k, v in prior.items()} for kind in ('scenario', 'pooled')},
        task_files_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
        analysis_only_own_ratio=ratio,
        note='analysis_only_own_ratio is each task\'s own hidden ratio. It is here to audit the fit and must never be passed to a policy.')


def og_offer(budget, t, horizon=20):
    return budget*(.5+.5*t/(horizon-1))


def score(price, budget, minimum, t):
    return None if price < minimum-1e-9 else .99**t*(45+55*(budget-price)/(budget-minimum))


def logged_episodes(block):
    for batch in sorted(ROOT.glob(LOGGED_OG.format(block=block))):
        decisions = collections.defaultdict(list)
        for line in (batch/'decisions.jsonl').read_text().splitlines():
            x = json.loads(line)
            decisions[f"{x['family']}/{x['task']}"].append(x)
        for line in (batch/'tasks.jsonl').read_text().splitlines():
            r = json.loads(line)
            s = r['summary']
            key = f"{r['family']}/{r['task']}"
            turns = [(x['round'], c.thread_state(x['public_history'])['ask']) for x in decisions[key]]
            yield dict(key=key, seed=batch.parts[-2], budget=s['buyer_max_price'], minimum=s['seller1_min_price'],
                       turns=turns, score=s['buyer_score'])


def replay(episode, ratio, margin):
    """(score, what happened) under the floor-window rule on a logged OG episode; see the module caveat."""
    budget, low = episode['budget'], ratio*episode['budget']
    for t, ask in episode['turns']:
        if ask is None or ask > budget:
            continue
        if ask <= og_offer(budget, t)+1e-9:
            return episode['score'], 'same_as_og'
        if low-floor_policy.EPS <= ask <= min(budget, low*(1+margin))+floor_policy.EPS:
            s = score(ask, budget, episode['minimum'], t)
            return (s, 'earlier_valid') if s is not None else (-1., 'earlier_below_minimum')
    return episode['score'], 'same_as_og'


def replay_table(fitted):
    out = {}
    for block in ('primary', 'unseen_seller'):
        episodes = list(logged_episodes(block))
        assert len(episodes) == 56, len(episodes)
        for e in episodes:
            budget, minimum = read_task(task_files()[e['key']])
            assert (budget, minimum) == (e['budget'], e['minimum']), e['key']
        og = statistics.mean(e['score'] for e in episodes)
        entry = dict(episodes=len(episodes), og_mean=og)
        tables = dict(fitted['tables'], oracle_own_floor_analysis_only=fitted['analysis_only_own_ratio'])
        for kind, table in tables.items():
            rows = {}
            for margin in MARGINS:
                results = [(e, replay(e, table[e['key']], margin)) for e in episodes]
                by_task = collections.defaultdict(list)
                for e, (s, _) in results:
                    by_task[e['key']].append(s-e['score'])
                diffs = {k: statistics.mean(v) for k, v in by_task.items()}
                rows[f'{margin:g}'] = dict(
                    difference=statistics.mean(diffs.values()), events=dict(collections.Counter(what for _, (_, what) in results)),
                    tasks_improved=sum(d > 1 for d in diffs.values()), tasks_worsened=sum(d < -1 for d in diffs.values()),
                    largest={k: round(d, 1) for k, d in sorted(diffs.items(), key=lambda kv: -abs(kv[1]))[:6] if abs(d) > 1})
            entry[kind] = rows
        out[block] = entry
    return dict(caveat='Optimistic replay on logged OG episodes: assumes the earlier accept is confirmed. Qwen confirmed 96% of first '
                       'accepts in the logs, Llama 29%; the unseen_seller block is not a forecast. Development-visible tasks.',
                margins=MARGINS, blocks=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='runs/ap_floor_prior_20261122/fit_r0')
    args = parser.parse_args()
    out = ROOT/args.out
    out.mkdir(parents=True, exist_ok=True)
    fitted = fit()
    for name, obj in (('prior.json', fitted), ('replay.json', replay_table(fitted))):
        path = out/name
        if path.exists():
            assert json.loads(path.read_text()) == json.loads(json.dumps(obj)), f'{path} differs: use a new --out'
        else:
            path.write_text(json.dumps(obj, indent=1))
    table = json.loads((out/'replay.json').read_text())
    for block, entry in table['blocks'].items():
        print(block, 'OG mean', round(entry['og_mean'], 2))
        for kind in ('scenario', 'pooled', 'oracle_own_floor_analysis_only'):
            print('  %-32s' % kind, '  '.join(f"margin {m}: {v['difference']:+.1f} ({v['tasks_improved']}/{v['tasks_worsened']})"
                                              for m, v in entry[kind].items()))
    print(table['caveat'])


if __name__ == '__main__':
    main()
