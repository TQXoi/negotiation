#!/usr/bin/env python
"""Offline checks of the floor-anchored seller model on HELD-OUT logs. No GPU, no model call.

  python tools/check_floor_anchored_seller_20261124.py --params runs/ap_floor_anchored_seller_20261124/fit_r0/params.json \
         --split test_official --out runs/ap_floor_anchored_seller_20261124/fit_r0/check_test_official.json

1. Category frequencies, training vs this split (does the fitted dynamics transfer?).
2. Calibration of P(current ask >= seller minimum), FAS belief vs the hand-written belief of
   the prior-free BPG (framework/ap_belief_adaptive_20261111.belief, uniform prior), at every
   logged seller ask.
3. Policy replay on LOGGED seller ask sequences. Each policy faces the seller's logged asks in
   order; when it accepts, the deal is scored with the official formula at that round and the
   true minimum. Approximations, stated in the output: (a) the logged seller answered the
   logged buyer's offers, not the policy's (FAS and OG make the same offers; the other arms do
   not); (b) when a policy waits past the end of the logged sequence the seller is assumed to
   repeat its last ask (``imputed``); (c) the seller always confirms an accept.
   Replaying OG on the OG arm's own sequences must reproduce the logged OG scores (checked).
"""
import argparse
import collections
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import seller_turns_20261124 as st  # noqa: E402
import fit_floor_anchored_seller_20261124 as fit  # noqa: E402
from framework import ap_floor_anchored_seller_20261124 as fas  # noqa: E402
from framework import ap_accept_fix_20261123 as af  # noqa: E402
from framework import ap_decomposition_20261123 as dm  # noqa: E402
from framework import ap_information_ablation_20261119 as info_mod  # noqa: E402

p = fas.p
HORIZON = 20
UNIFORM = dict(id='uniform_online', kind='adaptive', update=True, bank='shared', module='information')
MODEL = None


def history(offers, asks):
    h = []
    for r, x in enumerate(offers):
        h.append(dict(role='buyer', content=f'### BUYER_PRICE(${x:.2f}) ###', round=r))
        if r < len(asks):
            h.append(dict(role='seller', content=f'### SELLER_PRICE(${asks[r]:.2f}) ###', round=r))
    return h


def policies():
    return {
        'og': lambda h, b, t, s, m: p.action(p.og_offer(b, t, HORIZON), b, last_ask(h)),
        'uniform_online': lambda h, b, t, s, m: info_mod.choose(UNIFORM, h, b, t, HORIZON, s, None),
        'fixaccept': lambda h, b, t, s, m: af.choose(dict(prior='uniform', keep_floors=True, min_obs=2), h, b, t, HORIZON, s, None),
        'fas': lambda h, b, t, s, m: fas.choose(dict(min_obs=0, min_gain=.25), h, b, t, HORIZON, s, MODEL),
        'fas_gain0': lambda h, b, t, s, m: fas.choose(dict(min_obs=0, min_gain=0.), h, b, t, HORIZON, s, MODEL),
        'ref_fixaccept_truefloor': lambda h, b, t, s, m: af.choose(dict(prior='true_minimum', keep_floors=True, min_obs=2), h, b, t,
                                                                   HORIZON, s, dm.point_prior(m, s)[0], m),
        'ref_fas_truefloor': lambda h, b, t, s, m: fas.choose(dict(min_obs=0, min_gain=.25), h, b, t, HORIZON, s, MODEL, truth=m),
    }


def last_ask(h):
    a = [p.base.price(x['content']) for x in h if x['role'] == 'seller']
    return a[-1] if a else None


def replay(seg):
    asks, m, b, s = seg['asks'], seg['m'], seg['b'], seg['scale']
    out = {}
    for name, pol in policies().items():
        offers = [p.og_offer(b, 0, HORIZON)]
        res = None
        for t in range(1, HORIZON+1):
            seen = [asks[min(k, len(asks)-1)] for k in range(t)]
            h = history(offers, seen)
            d = pol(h, b, t, s, m)
            if d['action'] == 'ACCEPT':
                price = seen[-1]
                score = float(fas.official_score(np.array(price), np.array(m), b, t))
                res = dict(outcome='valid' if price >= m-1e-6 else 'below_minimum', price=price, round=t, score=score,
                           imputed=t > len(asks))
                break
            offers.append(d['price'])
        out[name] = res or dict(outcome='timeout', price=None, round=HORIZON, score=float(fas.core.NO_DEAL), imputed=True)
    return out


def calibration(seg):
    asks, m, b, s = seg['asks'], seg['m'], seg['b'], seg['scale']
    rows = []
    offers = [p.og_offer(b, k, HORIZON) for k in range(len(asks))]
    for k in range(len(asks)):
        h = history(offers[:k+1], asks[:k+1])
        mh, w, _ = fas.posterior(MODEL, h, s)
        hm, _, _, hw, _, _ = p.belief(h, b, s, None, True)
        rows.append(dict(k=k, valid=asks[k] >= m-1e-6, fas=fas.p_valid(mh, w, asks[k]),
                         hand=float(hw[hm <= asks[k]+1e-9].sum()),
                         fas_median_err=abs(fas.summary(mh, w)['cost_q25_q50_q75'][1]/m-1)))
    return rows


def init(params):
    """params: one params.json, or several joined by commas (a Mixture of seller types, uniform type prior)."""
    global MODEL
    paths = [Path(x) for x in str(params).split(',')]
    MODEL = fas.SellerModel.load(paths[0]) if len(paths) == 1 else fas.Mixture.load(paths)


def segments_of(split):
    """One logged ask sequence per (run attempt, task, segment); logged arm and logged outcome kept."""
    R = [r for r in st.load(split) if r['a1'] is not None]
    by = collections.defaultdict(list)
    for r in R:
        by[(r['run'], r['family'], r['task'], r['seg'])].append(r)
    segs = []
    for (run, fam, task, seg), rs in sorted(by.items()):
        rs.sort(key=lambda r: r['j'])
        segs.append(dict(run=run, arm=run.split('/')[-3], family=fam, task=task, seg=seg, m=rs[0]['m'], b=rs[0]['b'],
                         scale=rs[0]['list_price'] or rs[0]['b']/.8, asks=[r['a1'] for r in rs],
                         offers=[r['x'] for r in rs], accepted=[r['buyer_accept'] for r in rs]))
    return segs


def logged_og_score(seg):
    """The logged OG outcome of a segment (to validate the replay on OG's own sequences)."""
    for k, acc in enumerate(seg['accepted']):
        if acc:
            price = seg['offers'][k]
            return float(fas.official_score(np.array(price), np.array(seg['m']), seg['b'], k))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'{out} exists')
    params = ','.join(str(ROOT/x) for x in a.params.split(','))
    blob = json.loads(Path(params.split(',')[0]).read_text())
    init(params)
    segs = segments_of(a.split)
    if a.limit:
        segs = segs[:a.limit]
    report = dict(split=a.split, params=a.params, segments=len(segs), approximations=__doc__.split('3.')[1].strip())

    # 1. category frequencies
    _, counts = fit.fit(st.load(a.split))
    def norm(v):
        v = np.asarray(v, float)
        return (v/v.sum(axis=-1, keepdims=True)).round(3).tolist()
    report['categories'] = dict(
        order=dict(first=fas.FIRST, above=fas.ABOVE, floor=fas.FLOOR, below=fas.BELOW),
        train=dict(first=norm(blob['counts']['first_by_category']), above=norm(blob['counts']['above_by_bucket']),
                   floor=norm(blob['counts']['floor']), below=norm(blob['counts']['below'])),
        this_split=dict(first=norm(counts['first_by_category']), above=norm(counts['above_by_bucket']),
                        floor=norm(counts['floor']), below=norm(counts['below'])))

    with mp.Pool(a.workers, initializer=init, initargs=(params,)) as pool:
        cal = [r for rows in pool.map(calibration, segs, chunksize=4) for r in rows]
        rep = pool.map(replay, segs, chunksize=2)

    # 2. calibration
    def cal_stats(key):
        y = np.array([r['valid'] for r in cal], float)
        q = np.clip(np.array([r[key] for r in cal]), 1e-4, 1-1e-4)
        inv = y == 0
        return dict(brier=float(np.mean((q-y)**2)), log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log(1-q))),
                    mean_p_valid_on_below_min_asks=float(q[inv].mean()) if inv.any() else None,
                    mean_p_valid_on_valid_asks=float(q[~inv].mean()),
                    below_min_asks_given_p_valid_over_0_9=int(((q > .9) & inv).sum()), below_min_asks=int(inv.sum()), asks=len(y))
    report['calibration'] = dict(fas=cal_stats('fas'), hand_written=cal_stats('hand'),
                                 fas_median_floor_abs_rel_error=float(np.median([r['fas_median_err'] for r in cal])))

    # 3. replay
    names = list(rep[0])
    def agg(sel):
        res = {}
        for n in names:
            v = [r[n] for r, sg in zip(rep, segs) if sel(sg)]
            res[n] = dict(mean=float(np.mean([x['score'] for x in v])), n=len(v),
                          outcomes=dict(collections.Counter(x['outcome'] for x in v)),
                          imputed=int(sum(x['imputed'] for x in v)))
        return res
    report['replay_all'] = agg(lambda s: True)
    report['replay_by_logged_arm'] = {arm: agg(lambda s, arm=arm: s['arm'] == arm) for arm in sorted({s['arm'] for s in segs})}
    # paired differences with a bootstrap interval, all segments
    rng = np.random.default_rng(0)
    pairs = {}
    for x, y in [('fas', 'og'), ('fas', 'uniform_online'), ('fas', 'fixaccept'), ('fas_gain0', 'og'), ('ref_fas_truefloor', 'og'),
                 ('ref_fixaccept_truefloor', 'og'), ('fixaccept', 'og'), ('uniform_online', 'og')]:
        d = np.array([r[x]['score']-r[y]['score'] for r in rep])
        bs = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
        pairs[f'{x} - {y}'] = dict(mean=float(d.mean()), ci95=[float(bs[100]), float(bs[3899])],
                                   better=int((d > 1e-6).sum()), worse=int((d < -1e-6).sum()))
    report['replay_paired'] = pairs
    # validation: OG replayed on the OG arm's own sequences vs the logged score
    chk = [(r['og']['score'], logged_og_score(sg)) for r, sg in zip(rep, segs) if sg['arm'] == 'og' and logged_og_score(sg) is not None]
    report['replay_validation_og_on_og'] = dict(n=len(chk), exact=int(sum(abs(a_-b_) < 1e-6 for a_, b_ in chk)),
                                               max_abs_diff=float(max((abs(a_-b_) for a_, b_ in chk), default=0.)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ['segments', 'calibration', 'replay_paired', 'replay_validation_og_on_og']}, indent=1))
    print(json.dumps(report['replay_all'], indent=1))


if __name__ == '__main__':
    main()
