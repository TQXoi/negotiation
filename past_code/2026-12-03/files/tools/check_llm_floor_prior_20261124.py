#!/usr/bin/env python
"""Option A offline check: strong-model floor prior + fixed accept rule / FAS, on LOGGED seller asks (2026-11-24).

Pre-registered in runs/ap_llm_floor_prior_20261124/r0/manifest.json (written before any call). No GPU,
no model call. Replay machinery and its approximations are those of
tools/check_floor_anchored_seller_20261124.py (imported, not edited).

  python tools/check_llm_floor_prior_20261124.py --split test_official --params runs/ap_floor_anchored_seller_20261124/fit_r0/params_official14b.json \
         --out runs/ap_llm_floor_prior_20261124/r0/check_test_official.json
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
import check_floor_anchored_seller_20261124 as chk  # noqa: E402
from framework import ap_floor_anchored_seller_20261124 as fas  # noqa: E402
from framework import ap_accept_fix_20261123 as af  # noqa: E402
from framework import ap_decomposition_20261123 as dm  # noqa: E402
from framework import ap_llm_floor_prior_20261124 as lp  # noqa: E402

p = fas.p
H = chk.HORIZON
RUN = ROOT/'runs/ap_llm_floor_prior_20261124/r0'
Q = {}                                                  # negotiation key -> quantiles


def load_quantiles():
    out = {}
    for line in (RUN/'llm_floor_prior.jsonl').read_text().splitlines():
        d = json.loads(line)
        if d.get('parsed') and not d.get('used_tools'):
            out[d['key']] = d['parsed']
    return out


def negotiation_key(seg):
    """The 28 negotiations: only_multi_products/Task1 has two products, told apart by the list price."""
    idx = 0
    if seg['task'] == 'Task1_multi_product_negotiation':
        idx = {180.: 0, 120.: 1}[round(float(seg['scale']), 2)]
    return f"{seg['family']}/{seg['task']}/{idx}"


def init(params):
    chk.init(params)
    Q.update(load_quantiles())


def policies(seg):
    q = Q[negotiation_key(seg)]
    s = seg['scale']
    pr05 = lp.prior_on_grid(p.core.R_GRID*s, q, .05)
    pr20 = lp.prior_on_grid(p.core.R_GRID*s, q, .20)
    fx = dict(keep_floors=True, min_obs=2)
    fa = dict(min_obs=0, min_gain=.25)

    def og_q(level):
        def f(h, b, t, s_, m):
            d = p.action(p.og_offer(b, t, H), b, chk.last_ask(h))
            if d['action'] == 'ACCEPT' and d['price'] < q[level]:
                return dict(action='OFFER', price=min(np.floor(b*100)/100, round(float(p.og_offer(b, t, H)), 2)))
            return d
        return f
    M = lambda: chk.MODEL
    return {
        'og': lambda h, b, t, s_, m: p.action(p.og_offer(b, t, H), b, chk.last_ask(h)),
        'fixaccept': lambda h, b, t, s_, m: af.choose(dict(prior='uniform', **fx), h, b, t, H, s_, None),
        'fixaccept_llm': lambda h, b, t, s_, m: af.choose(dict(prior='strong_model', **fx), h, b, t, H, s_, pr05),
        'fixaccept_llm_eps20': lambda h, b, t, s_, m: af.choose(dict(prior='strong_model', **fx), h, b, t, H, s_, pr20),
        'ref_fixaccept_truefloor': lambda h, b, t, s_, m: af.choose(dict(prior='true_minimum', **fx), h, b, t, H, s_,
                                                                   dm.point_prior(m, s_)[0], m),
        'fas': lambda h, b, t, s_, m: fas.choose(fa, h, b, t, H, s_, M()),
        'fas_llm': lambda h, b, t, s_, m: lp.fas_choose(fa, h, b, t, H, s_, M(), lambda g: lp.prior_on_grid(g, q, .05)),
        'fas_llm_eps20': lambda h, b, t, s_, m: lp.fas_choose(fa, h, b, t, H, s_, M(), lambda g: lp.prior_on_grid(g, q, .20)),
        'ref_fas_truefloor': lambda h, b, t, s_, m: fas.choose(fa, h, b, t, H, s_, M(), truth=m),
        'og_llm_q10': og_q('q10'),
        'og_llm_q25': og_q('q25'),
    }


def replay(seg):
    """chk.replay with this file's arms."""
    asks, m, b, s = seg['asks'], seg['m'], seg['b'], seg['scale']
    out = {}
    for name, pol in policies(seg).items():
        offers = [p.og_offer(b, 0, H)]
        res = None
        for t in range(1, H+1):
            seen = [asks[min(k, len(asks)-1)] for k in range(t)]
            d = pol(chk.history(offers, seen), b, t, s, m)
            if d['action'] == 'ACCEPT':
                price = seen[-1]
                res = dict(outcome='valid' if price >= m-1e-6 else 'below_minimum', price=price, round=t,
                           score=float(fas.official_score(np.array(price), np.array(m), b, t)), imputed=t > len(asks))
                break
            offers.append(d['price'])
        out[name] = res or dict(outcome='timeout', price=None, round=H, score=float(fas.core.NO_DEAL), imputed=True)
    return out


def discrimination(seg):
    """P(ask >= m) at every logged ask: prior only, FAS posterior with the prior, FAS posterior uniform."""
    q = Q[negotiation_key(seg)]
    asks, m, b, s = seg['asks'], seg['m'], seg['b'], seg['scale']
    offers = [p.og_offer(b, k, H) for k in range(len(asks))]
    grid = fas.hypotheses(s)
    pri = lp.prior_on_grid(grid, q, .05)
    rows = []
    for k in range(len(asks)):
        h = chk.history(offers[:k+1], asks[:k+1])
        mu, wu, _ = fas.posterior(chk.MODEL, h, s)
        ml, wl, _ = fas.posterior(chk.MODEL, h, s, prior=pri)
        rows.append(dict(valid=bool(asks[k] >= m-1e-6), prior_only=fas.p_valid(grid, pri, asks[k]),
                         fas_llm=fas.p_valid(ml, wl, asks[k]), fas_uniform=fas.p_valid(mu, wu, asks[k])))
    return rows


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(allv, kind='mergesort'), kind='mergesort').astype(float)+1
    for v in np.unique(allv):                         # average ranks for ties
        i = allv == v
        ranks[i] = ranks[i].mean()
    return float((ranks[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))


def prior_quality(segs):
    rows = {}
    for seg in segs:
        k = negotiation_key(seg)
        if k in rows:
            continue
        q, m, s = Q[k], seg['m'], seg['scale']
        grid = fas.hypotheses(s)
        w = lp.prior_on_grid(grid, q, .05)
        i = int(np.argmin(np.abs(grid-m)))
        xs, ys = lp.cdf_knots(q)
        rows[k] = dict(m=m, budget=seg['b'], scale=s, **q, rel_err_q50=q['q50']/m-1, covered_10_90=bool(q['q10'] <= m <= q['q90']),
                       pit=float(np.interp(m, xs, ys, left=0., right=1.)),
                       log_score_vs_uniform=float(np.log(w[i])-np.log(1/len(grid))),
                       q50_within_1pct=bool(abs(q['q50']/m-1) < .01),
                       any_quantile_within_1pct=bool(any(abs(q[x]/m-1) < .01 for x in lp.QUANTS)))
    v = list(rows.values())
    summ = dict(negotiations=len(v), median_abs_rel_err_q50=float(np.median([abs(r['rel_err_q50']) for r in v])),
                mean_rel_err_q50=float(np.mean([r['rel_err_q50'] for r in v])),
                coverage_10_90=float(np.mean([r['covered_10_90'] for r in v])),
                q10_above_m=int(sum(r['q10'] > r['m'] for r in v)), q90_below_m=int(sum(r['q90'] < r['m'] for r in v)),
                mean_log_score_vs_uniform=float(np.mean([r['log_score_vs_uniform'] for r in v])),
                contamination_share_q50=float(np.mean([r['q50_within_1pct'] for r in v])),
                any_quantile_within_1pct=int(sum(r['any_quantile_within_1pct'] for r in v)))
    return summ, rows


def boot(d, groups, rng, n=4000):
    """Segment bootstrap and task bootstrap (segments averaged within task first)."""
    d = np.asarray(d, float)
    seg = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    by = collections.defaultdict(list)
    for x, g in zip(d, groups):
        by[g].append(x)
    t = np.array([np.mean(v) for v in by.values()])
    task = np.sort([t[rng.integers(0, len(t), len(t))].mean() for _ in range(n)])
    lo, hi = int(.025*n), int(.975*n)-1
    return dict(mean=float(d.mean()), task_mean=float(t.mean()), ci95_segment=[float(seg[lo]), float(seg[hi])],
                ci95_task=[float(task[lo]), float(task[hi])], tasks_better=int((t > 1e-6).sum()), tasks_worse=int((t < -1e-6).sum()),
                segments_better=int((d > 1e-6).sum()), segments_worse=int((d < -1e-6).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--params', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'{out} exists')
    params = str(ROOT/a.params)
    init(params)
    segs = chk.segments_of(a.split)
    if a.limit:
        segs = segs[:a.limit]
    missing = sorted({negotiation_key(s) for s in segs}-set(Q))
    if missing:
        raise SystemExit(f'no strong-model prior for {missing}')
    report = dict(split=a.split, params=a.params, segments=len(segs), tasks=len({(s['family'], s['task']) for s in segs}),
                  manifest='runs/ap_llm_floor_prior_20261124/r0/manifest.json',
                  approximations=chk.__doc__.split('3.')[1].strip())
    report['prior_quality'], report['prior_by_negotiation'] = prior_quality(segs)
    with mp.Pool(a.workers, initializer=init, initargs=(params,)) as pool:
        dis = [r for rows in pool.map(discrimination, segs, chunksize=4) for r in rows]
        rep = pool.map(replay, segs, chunksize=2)
    y = [r['valid'] for r in dis]
    report['discrimination'] = dict(asks=len(y), below_minimum_asks=int(len(y)-sum(y)),
                                    auc={k: auc(y, [r[k] for r in dis]) for k in ('prior_only', 'fas_llm', 'fas_uniform')},
                                    mean_p_valid_on_below_min={k: float(np.mean([r[k] for r in dis if not r['valid']]))
                                                               for k in ('prior_only', 'fas_llm', 'fas_uniform')},
                                    mean_p_valid_on_valid={k: float(np.mean([r[k] for r in dis if r['valid']]))
                                                           for k in ('prior_only', 'fas_llm', 'fas_uniform')})
    names = list(rep[0])
    report['replay_all'] = {n: dict(mean=float(np.mean([r[n]['score'] for r in rep])),
                                    outcomes=dict(collections.Counter(r[n]['outcome'] for r in rep)),
                                    imputed=int(sum(r[n]['imputed'] for r in rep)),
                                    mean_round=float(np.mean([r[n]['round'] for r in rep]))) for n in names}
    groups = [(s['family'], s['task']) for s in segs]
    rng = np.random.default_rng(0)
    pairs = [('fixaccept_llm', 'fixaccept'), ('fixaccept_llm', 'og'), ('fixaccept_llm_eps20', 'fixaccept'),
             ('ref_fixaccept_truefloor', 'fixaccept'), ('fixaccept', 'og'),
             ('fas_llm', 'fas'), ('fas_llm', 'og'), ('fas_llm_eps20', 'fas'), ('ref_fas_truefloor', 'fas'), ('fas', 'og'),
             ('og_llm_q10', 'og'), ('og_llm_q25', 'og'), ('fas_llm', 'fixaccept_llm')]
    report['replay_paired'] = {f'{x} - {z}': boot([r[x]['score']-r[z]['score'] for r in rep], groups, rng) for x, z in pairs}
    rr = {}
    for fam_, llm, uni, ref in [('fixaccept', 'fixaccept_llm', 'fixaccept', 'ref_fixaccept_truefloor'),
                                ('fas', 'fas_llm', 'fas', 'ref_fas_truefloor')]:
        g = report['replay_all'][llm]['mean']-report['replay_all'][uni]['mean']
        c = report['replay_all'][ref]['mean']-report['replay_all'][uni]['mean']
        rr[fam_] = dict(gain=g, ceiling=c, ratio=(g/c) if abs(c) > 1e-9 else None)
    report['recovery_ratio'] = rr
    # outcome transitions vs the uniform arm of the same family
    trans = {}
    for llm, uni in [('fixaccept_llm', 'fixaccept'), ('fas_llm', 'fas'), ('og_llm_q10', 'og')]:
        c = collections.Counter(f"{r[uni]['outcome']}->{r[llm]['outcome']}" for r in rep)
        trans[f'{uni}->{llm}'] = dict(c)
    report['transitions'] = trans
    report['per_segment'] = [dict(family=s['family'], task=s['task'], seg=s['seg'], arm=s['arm'], m=s['m'],
                                  **{n: dict(o=r[n]['outcome'], s=round(r[n]['score'], 3), t=r[n]['round']) for n in names})
                             for s, r in zip(segs, rep)]
    chk_og = [(r['og']['score'], chk.logged_og_score(sg)) for r, sg in zip(rep, segs)
              if sg['arm'] == 'og' and chk.logged_og_score(sg) is not None]
    report['replay_validation_og_on_og'] = dict(n=len(chk_og), exact=int(sum(abs(x-z) < 1e-6 for x, z in chk_og)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    show = {k: report[k] for k in ('segments', 'tasks', 'prior_quality', 'discrimination', 'recovery_ratio', 'transitions',
                                   'replay_validation_og_on_og')}
    show['replay_all'] = {k: (round(v['mean'], 2), v['outcomes']) for k, v in report['replay_all'].items()}
    show['replay_paired'] = {k: dict(mean=round(v['mean'], 2), task=[round(x, 2) for x in v['ci95_task']],
                                     seg=[round(x, 2) for x in v['ci95_segment']], tb=v['tasks_better'], tw=v['tasks_worse'])
                             for k, v in report['replay_paired'].items()}
    print(json.dumps(show, indent=1))


if __name__ == '__main__':
    main()
