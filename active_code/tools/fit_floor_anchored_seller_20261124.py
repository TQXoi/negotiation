#!/usr/bin/env python
"""Fit the floor-anchored seller model (framework/ap_floor_anchored_seller_20261124.py). Offline, no GPU.

  python tools/fit_floor_anchored_seller_20261124.py --out runs/ap_floor_anchored_seller_20261124/fit_r0 --split train_official
  python tools/fit_floor_anchored_seller_20261124.py --out runs/ap_floor_anchored_seller_20261124/fit_r0 --split train_guarded30

FITTING LEVEL L1: labelled (seller minimum = trace field ``limit``), the 28 single-buyer
multi-seller tasks only. One file per seller condition (= one seller TYPE of the mixture):
  train_official   official Qwen3-14B seller, no guard        -> params_official14b.json
  train_guarded30  Qwen3-30B seller with the minimum guard     -> params_guarded30b.json
Closed-form maximum likelihood: category frequencies (+0.5 smoothing), Beta by moments,
LogNormal / Normal by the mean and sd of logs. The evaluation tasks are never read here.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import seller_turns_20261124 as st  # noqa: E402
from framework import ap_floor_anchored_seller_20261124 as fas  # noqa: E402


SPLITS = dict(train_official=('params_official14b.json', 'official14b', 'Qwen3-14B official, no guard'),
              train_guarded30=('params_guarded30b.json', 'guarded30b', 'Qwen3-30B-A3B-Instruct-2507 with the minimum guard'))


def lognorm(x, default=(-3., .5)):
    if len(x) < 3:
        return list(default)                    # too few cases: a weak default, recorded in counts
    x = np.log(np.asarray(x, float))
    return [float(x.mean()), float(max(x.std(), .05))]


def beta_moments(r):
    r = np.clip(np.asarray(r, float), 1e-3, 1-1e-3)
    mu, var = r.mean(), r.var()
    k = max(mu*(1-mu)/max(var, 1e-6)-1, .5)
    return [float(mu*k), float((1-mu)*k)]


def usable(r):
    return r['a1'] is not None and r['x'] is not None and r['m'] > 0


def took_offer(r):
    return r['a0'] is not None and r['x'] < r['a0']-fas.TOL and abs(r['a1']-r['x']) < fas.TOL


def fit(replies):
    R = [r for r in replies if usable(r)]
    first = [r for r in R if r['j'] == 0 and not r['buyer_accept']]
    later = [r for r in R if r['j'] >= 1 and r['a0'] is not None and not r['buyer_accept'] and not took_offer(r)]
    cnt_first = np.full(3, .5)
    open_u, dip0 = [], []
    for r in first:
        c = fas.category(0, None, r['a1'], r['m'])
        cnt_first[fas.FIRST.index(c)] += 1
        u = r['a1']/r['m']-1
        (open_u if c == 'open' else dip0 if c == 'dip' else []).append(abs(u))
    above = np.full((fas.N_BUCKETS, len(fas.ABOVE)), .5)
    floor = np.full(len(fas.FLOOR), .5)
    below = np.full(len(fas.BELOW), .5)
    conc, up, dip, bmove, upb = [], [], [], [], []
    for r in later:
        a0, a1, m = r['a0'], r['a1'], r['m']
        s, c = int(fas.state_of(a0, m)), fas.category(r['j'], a0, a1, m)
        u0, u1 = a0/m-1, a1/m-1
        if s == 0:
            above[fas.bucket(r['j']), fas.ABOVE.index(c)] += 1
        elif s == 1:
            floor[fas.FLOOR.index(c)] += 1
        else:
            below[fas.BELOW.index(c)] += 1
        if c == 'concede':
            conc.append((u1-fas.TAU)/(u0-fas.TAU))
        elif c == 'up' and s < 2:
            up.append(u1-max(u0, 0))
        elif c == 'up':
            upb.append(u1)
        elif c == 'dip':
            dip.append(-u1)
        elif c == 'below_move':
            bmove.append(math.log((-u1)/(-u0)))
    acc = [r for r in R if r['buyer_accept']]
    offers = [r for r in R if r['j'] >= 1 and r['a0'] is not None and not r['buyer_accept'] and r['x'] < r['a0']-fas.TOL]
    valid_offers = [r for r in offers if r['x'] >= r['m']-1e-6]
    params = dict(
        p_first=(cnt_first/cnt_first.sum()).tolist(), open=lognorm(open_u), dip0=lognorm(dip0),
        p_above=(above/above.sum(axis=1, keepdims=True)).tolist(), p_floor=(floor/floor.sum()).tolist(),
        p_below=(below/below.sum()).tolist(), concede=beta_moments(conc), up=lognorm(up), dip=lognorm(dip),
        below_move=[float(np.mean(bmove)), float(max(np.std(bmove), .05))] if len(bmove) >= 3 else [0., .3], up_from_below=lognorm(upb),
        confirm=float((sum(abs(r['a1']-r['x']) < fas.TOL for r in acc)+.5)/(len(acc)+1)),
        take_valid=float((sum(abs(r['a1']-r['x']) < fas.TOL for r in valid_offers)+.5)/(len(valid_offers)+1)))
    counts = dict(replies=len(R), first=len(first), transitions=len(later), first_by_category=cnt_first.tolist(),
                  above_by_bucket=above.tolist(), floor=floor.tolist(), below=below.tolist(), concede=len(conc), up=len(up),
                  dip=len(dip), below_move=len(bmove), up_from_below=len(upb), buyer_accepts=len(acc),
                  offers_below_ask=len(offers), valid_offers_below_ask=len(valid_offers))
    return params, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', required=True, choices=sorted(SPLITS))
    a = ap.parse_args()
    target = ROOT/a.out/SPLITS[a.split][0]
    if target.exists():
        raise SystemExit(f'{target} exists; use a new revision directory')
    replies = st.load(a.split)
    assert {r['family'] for r in replies} <= st.TRAIN_FAMILIES
    params, counts = fit(replies)
    n_params = sum(np.size(v) for v in params.values())
    blob = dict(purpose='Floor-anchored seller response model, fitting level L1 (labelled, other tasks). NOT training-free.',
                seller_type=SPLITS[a.split][1],
                training=dict(split=a.split, patterns=getattr(st, a.split.upper()), families=sorted(st.TRAIN_FAMILIES), seller=SPLITS[a.split][2],
                              tasks=sorted({f"{r['family']}/{r['task']}" for r in replies}),
                              label='seller minimum (trace field limit), training tasks only'),
                evaluation_families_never_read=sorted(st.TEST_FAMILIES), constants=dict(TAU=fas.TAU, TOL=fas.TOL),
                n_free_numbers=int(n_params), counts=counts, params=params,
                source_sha256={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
                               ['framework/ap_floor_anchored_seller_20261124.py', 'tools/seller_turns_20261124.py',
                                'tools/fit_floor_anchored_seller_20261124.py']})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(blob, indent=1))
    print(json.dumps(dict(n_free_numbers=blob['n_free_numbers'], counts=counts, params=params), indent=1))


if __name__ == '__main__':
    main()
