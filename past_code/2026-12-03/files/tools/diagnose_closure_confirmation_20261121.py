"""No-GPU diagnosis: when does the seller confirm a buyer price, in logged episodes?

Reads only logged public dialogue and the final outcome. For every buyer turn it
records the buyer price, how it relates to the seller's standing ask and to the
buyer's own previous price in that thread, and what the seller said next.

A turn is CONFIRMED when the seller's next message in the same round states
exactly the buyer's price (the environment's deal condition).

Descriptive only. Episodes are not independent (temperature 0, repeated tasks).
"""
import argparse, collections, glob, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUYER = re.compile(r'BUYER_PRICE\(\$?([0-9][0-9,]*\.?[0-9]*)\)')
SELLER = re.compile(r'SELLER_PRICE\(\$?([0-9][0-9,]*\.?[0-9]*)\)')


def price(pattern, text):
    found = pattern.findall(text or '')
    return float(found[-1].replace(',', '')) if found else None


def threads_of(row):
    if row.get('public_threads'):
        return {str(k): v for k, v in row['public_threads'].items()}
    return {'1': row.get('public_history') or []}


def turns(decisions, summary):
    """One record per buyer decision of one episode."""
    out = []
    for i, row in enumerate(decisions):
        d = row['decision'] if isinstance(row.get('decision'), dict) else row
        sid = str(d.get('seller') or 1)
        hist = threads_of(row).get(sid, [])
        asks = [price(SELLER, m['content']) for m in hist if m['role'] == 'seller']
        asks = [a for a in asks if a is not None]
        bids = [price(BUYER, m['content']) for m in hist if m['role'] == 'buyer']
        bids = [b for b in bids if b is not None]
        # unconfirmed accepts so far in this thread: buyer price equal to the ask standing before it
        unconfirmed, standing = 0, None
        for m in hist:
            if m['role'] == 'seller':
                standing = price(SELLER, m['content']) or standing
            elif standing is not None and price(BUYER, m['content']) == standing:
                unconfirmed += 1
        p = float(d['price'])
        reply = None
        for later in decisions[i + 1:]:
            h = threads_of(later).get(sid, [])
            replies = [m for m in h if m['role'] == 'seller' and m['round'] == row['round']]
            if replies:
                reply = price(SELLER, replies[-1]['content'])
                break
        last = i == len(decisions) - 1
        if reply is None and last and summary.get('status') not in ('timeout', None) and summary.get('final_deal_price') is not None:
            reply = float(summary['final_deal_price'])
        if reply is None:
            continue
        ask = asks[-1] if asks else None
        out.append(dict(
            round=row['round'], price=p, ask=ask,
            relation=None if ask is None else 'accept' if abs(p - ask) < 1e-6 else 'below' if p < ask else 'above',
            repeat=bool(bids) and abs(bids[-1] - p) < 1e-6,
            unconfirmed=unconfirmed,
            ask_move=None if len(asks) < 2 else 'up' if asks[-1] > asks[-2] else 'down' if asks[-1] < asks[-2] else 'same',
            confirmed=abs(reply - p) < 1e-6,
            reply_move='same' if abs(reply - p) < 1e-6 else 'up' if reply > p else 'down',
            reply_step=None if not p else (reply - p) / p,
        ))
    return out


def episodes(pattern):
    for directory in sorted(glob.glob(str(ROOT / pattern))):
        directory = Path(directory)
        if not (directory / 'decisions.jsonl').exists() or not (directory / 'tasks.jsonl').exists():
            continue
        by_task = collections.defaultdict(list)
        for line in (directory / 'decisions.jsonl').open():
            row = json.loads(line)
            by_task[(row.get('family'), row['task'])].append(row)
        for line in (directory / 'tasks.jsonl').open():
            task = json.loads(line)
            key = (task.get('family'), task['task'])
            if key in by_task and task.get('summary'):
                yield str(directory.relative_to(ROOT)), task['task'], by_task[key], task['summary']


SOURCES = {
    'llama': [
        'runs/ap_information_ablation_20261119/formal/unseen_seller/*/*/attempt_00',
        'runs/ap_action_repair_20261120/development/unseen_seller/*/*/attempt_00',
        'runs/ap_closure_control_20261121/fixed_state_r0/unseen_seller_*/*/seed_*',
        'runs/ap_closure_control_20261121/development_r0/development/unseen_seller/*/*/attempt_00',
    ],
    'qwen': [
        'runs/ap_information_ablation_20261119/formal/primary/*/*/attempt_00',
        'runs/ap_action_repair_20261120/development/primary/*/*/attempt_00',
        'runs/ap_closure_control_20261121/fixed_state_r0/primary_*/*/seed_*',
        'runs/ap_closure_control_20261121/development_r0/development/primary/*/*/attempt_00',
    ],
}


def table(rows, key):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    result = {}
    for k in sorted(groups, key=str):
        g = groups[k]
        result[str(k)] = dict(n=len(g), confirmed=sum(r['confirmed'] for r in g),
                              rate=round(sum(r['confirmed'] for r in g) / len(g), 3),
                              reply_up=sum(r['reply_move'] == 'up' for r in g),
                              reply_down=sum(r['reply_move'] == 'down' for r in g))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='runs/ap_closure_control_20261121/confirmation_diagnosis.json')
    args = parser.parse_args()
    report = {}
    for seller, patterns in SOURCES.items():
        rows, n = [], 0
        for pattern in patterns:
            for directory, task, decisions, summary in episodes(pattern):
                n += 1
                for r in turns(decisions, summary):
                    rows.append(dict(r, dir=directory, task=task.split('_')[0]))
        accepts = [r for r in rows if r['relation'] == 'accept']
        report[seller] = dict(
            episodes=n, buyer_turns=len(rows),
            by_relation=table(rows, lambda r: r['relation']),
            accept_by_unconfirmed=table(accepts, lambda r: min(r['unconfirmed'], 3)),
            accept_by_ask_move=table(accepts, lambda r: r['ask_move']),
            accept_by_round=table(accepts, lambda r: '%02d-%02d' % (r['round'] // 5 * 5, r['round'] // 5 * 5 + 4)),
            first_accept_by_ask_move=table([r for r in accepts if r['unconfirmed'] == 0], lambda r: r['ask_move']),
            repeat_same_price=table([r for r in rows if r['repeat']], lambda r: r['relation']),
            below_by_gap=table([r for r in rows if r['relation'] == 'below'],
                               lambda r: '<1%' if (r['ask'] - r['price']) / r['ask'] < .01 else '<5%' if (r['ask'] - r['price']) / r['ask'] < .05 else '>=5%'),
            accept_by_task=table(accepts, lambda r: r['task']),
        )
    out = ROOT / args.out
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    sys.exit(main())
