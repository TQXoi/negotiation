#!/usr/bin/env python
"""Read-only inventory: where would the 2026-11-21 closure triggers first fire on logged OG runs?

No model call, no environment step. For every OG episode of the completed 11/19
formal and 11/20 development campaigns it replays the logged public states
through framework.ap_closure_control_20261121.choose and records the FIRST state
at which a trigger fires. After that point the logged trajectory is no longer
what the new policy would have produced, so later states are not counted.

These rule-selected states are the intended inputs of a later fixed-state
counterfactual test (OG continuation versus the intervention). The fields under
`analysis_only_private` use the hidden seller minimum and the logged outcome;
they describe the states and must never reach a deployed policy.

Usage: python tools/inventory_closure_triggers_20261121.py [--out PATH] [--config JSON]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework import ap_closure_control_20261121 as c  # noqa: E402

SOURCES = ['runs/ap_information_ablation_20261119/formal', 'runs/ap_action_repair_20261120/development']


def sellers_in(task):
    return 1 if task.startswith(('Task1_', 'Task2_')) else 3 if 'three_seller' in task else 2


def episodes():
    for source in SOURCES:
        for batch in sorted((ROOT/source).glob('*/og/*/attempt_00')):
            summaries = {}
            for line in (batch/'tasks.jsonl').read_text().splitlines():
                r = json.loads(line)
                if r['returncode'] == 0 and r['summary']:
                    summaries[r['task']] = r['summary']
            rows = collections.defaultdict(list)
            for line in (batch/'decisions.jsonl').read_text().splitlines():
                x = json.loads(line)
                rows[x['task']].append(x)
            for task, summary in sorted(summaries.items()):
                yield dict(source=source, seller_arm=batch.parts[-4], seed=batch.parts[-2], task=task,
                           batch=str(batch.relative_to(ROOT)), summary=summary, rows=rows[task])


def first_trigger(config, ep):
    n = sellers_in(ep['task'])
    legacy = None if n == 1 else 1
    for index, x in enumerate(ep['rows']):
        dialogues = {legacy: x['public_history']} if n == 1 else {
            i: x['public_history'] if i == 1 else [] for i in range(1, n+1)}
        d = c.choose(config, dialogues, legacy, x['pmax'], x['round'], x.get('horizon', 20))
        if d['triggers']:
            return index, x, d
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='runs/ap_closure_control_20261121/offline_trigger_inventory.json')
    parser.add_argument('--config', default='{"kind": "closure"}')
    args = parser.parse_args()
    config = json.loads(args.config)
    states, table = [], collections.defaultdict(lambda: collections.Counter())
    for ep in episodes():
        s = ep['summary']
        outcome = 'timeout' if s['status'] != 'agreed' else 'valid_deal' if s['buyer_score'] > 0 else 'below_minimum_deal'
        key = (ep['seller_arm'], 'parallel' if sellers_in(ep['task']) == 1 else 'sequential')
        table[key]['episodes'] += 1
        table[key]['og_'+outcome] += 1
        hit = first_trigger(config, ep)
        if hit is None:
            continue
        index, x, d = hit
        name = '+'.join(d['triggers'])
        table[key][name] += 1
        table[key][name+'|og_'+outcome] += 1
        ask = d['threads'][d['og_reference']['seller']]['ask']
        minimum = s.get('seller1_min_price')
        states.append(dict(
            source=ep['source'], seller_arm=ep['seller_arm'], seed=ep['seed'], task=ep['task'], batch=ep['batch'],
            buyer_call_index=index, round=x['round'], budget=x['pmax'], trigger=name,
            og_action=d['og_reference'], intervention=dict(action=d['action'], price=d['price'], seller=d['seller']),
            thread=d['threads'][d['og_reference']['seller']], public_history=x['public_history'],
            analysis_only_private=dict(
                og_outcome=outcome, og_buyer_score=s['buyer_score'], og_total_rounds=s.get('total_rounds'),
                og_deal_price_over_budget=None if s.get('final_deal_price') is None else s['final_deal_price']/x['pmax'],
                ask_over_budget=None if ask is None else ask/x['pmax'],
                thread_seller_minimum_over_budget=None if minimum is None else minimum/x['pmax'],
                ask_below_thread_minimum=None if ask is None or minimum is None else bool(ask < minimum-1e-9))))
    out = ROOT/args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {f'{a}/{b}': dict(v) for (a, b), v in sorted(table.items())}
    out.write_text(json.dumps(dict(
        purpose='Offline, read-only inventory of first trigger states on logged OG runs. Not a performance result.',
        config=c.settings(config), sources=SOURCES, summary=summary, states=states), indent=1))
    print(json.dumps(summary, indent=1))
    print(f'{len(states)} first-trigger states written to {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
