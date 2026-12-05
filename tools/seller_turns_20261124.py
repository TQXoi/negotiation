"""Seller turns from logged AgenticPay traces, with the seller's hidden minimum as a label (2026-11-24).

Used OFFLINE ONLY: to fit and to check framework/ap_floor_anchored_seller_20261124.py. The label (the
trace field ``limit`` on seller rows) never reaches a policy.

A trace is cut into segments, one per (seller, product) negotiation: a new segment starts when the
seller row's ``limit`` or ``initial_price`` changes or the round counter goes back. Within a segment,
seller reply j answers buyer offer j. Fields per reply:

  j       reply index in the segment (0 = the seller's first reply)
  m       the seller's minimum (label)            b   the buyer's budget (buyer row ``limit``)
  a0      the seller's previous ask (None for j = 0)
  x       the buyer offer this reply answers       x0  the buyer's previous offer (None for j = 0)
  a1      the seller's new ask                     buyer_accept  the buyer row has make_deal
"""
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'runs'

# Official Qwen3-14B seller, no guard, the 28 single-buyer multi-seller tasks (TRAINING).
TRAIN_OFFICIAL = ['ap_information_ablation_20261119/*/primary',
                  'ap_action_repair_20261120/development/primary',
                  'ap_closure_control_20261121/*/development/primary']
# The same seller on the 27 evaluation tasks (HELD OUT; checks only).
TEST_OFFICIAL = ['ap_family_extension_20261123/r1/development/official_seller',
                 'ap_oracle_ceiling_20261123/r2/development/official_seller',
                 'ap_decomposition_20261123/r1/development/official_seller',
                 'ap_accept_fix_20261123/r0/development/official_seller']
# Qwen3-30B seller with the minimum guard (transfer checks only).
TRAIN_GUARDED30 = ['ap_seller_condition_20261122/g30_r0/development/guarded_strong_seller']
TEST_GUARDED30 = ['ap_family_extension_20261123/r1/development/guarded_strong_seller',
                  'ap_oracle_ceiling_20261123/r2/development/guarded_strong_seller']
TRAIN_FAMILIES = {'only_multi_seller', 'multi_products_multi_seller'}
TEST_FAMILIES = {'single_buyer_product_seller', 'only_multi_products'}


def trace_files(patterns):
    out = []
    for pat in patterns:
        for base in sorted(glob.glob(str(RUNS/pat/'*/*/attempt_*'))):
            for f in sorted(glob.glob(base+'/traces/*.jsonl')):
                if not f.endswith(('usage.jsonl', 'baseline.jsonl')):
                    out.append(f)
    return out


def segments(rows):
    """Split trace rows into per-negotiation segments of (buyer row, seller row) pairs."""
    segs, cur, key, last_round, pending = [], [], None, -1, None
    for r in rows:
        rnd = int(r.get('round') or 0)
        if r['role'] == 'buyer':
            if rnd < last_round and cur:
                segs.append(cur); cur, key = [], None
            pending, last_round = r, rnd
        elif r['role'] == 'seller' and pending is not None:
            k = (r.get('limit'), r.get('initial_price'))
            if key is not None and k != key and cur:
                segs.append(cur); cur = []
            key = k
            cur.append((pending, r)); pending = None
    if cur:
        segs.append(cur)
    return segs


def replies(files, families):
    out = []
    for f in files:
        fam, task = os.path.basename(f)[:-6].split('__')
        if fam not in families:
            continue
        rows = [json.loads(l) for l in open(f)]
        run = f.split('/runs/')[1].split('/traces/')[0]
        for s, seg in enumerate(segments(rows)):
            for j, (b, sr) in enumerate(seg):
                if sr.get('limit') is None or b.get('limit') is None:
                    continue
                prev = seg[j-1] if j else None
                out.append(dict(run=run, family=fam, task=task, seg=s, j=j, m=float(sr['limit']), b=float(b['limit']),
                                a0=prev[1]['price'] if prev else None, x=b['price'], x0=prev[0]['price'] if prev else None,
                                a1=sr['price'], buyer_accept=bool(b.get('make_deal')), initial=sr.get('initial_price'),
                                list_price=b.get('list_price')))
    return out


def load(split):
    pats, fams = dict(train_official=(TRAIN_OFFICIAL, TRAIN_FAMILIES), test_official=(TEST_OFFICIAL, TEST_FAMILIES),
                      train_guarded30=(TRAIN_GUARDED30, TRAIN_FAMILIES), test_guarded30=(TEST_GUARDED30, TEST_FAMILIES))[split]
    return replies(trace_files(pats), fams)


if __name__ == '__main__':
    for split in ['train_official', 'test_official', 'train_guarded30', 'test_guarded30']:
        r = load(split)
        print(split, len(r), 'replies', len({(x['run'], x['task'], x['seg']) for x in r}), 'segments',
              len({x['task'] for x in r}), 'tasks')
