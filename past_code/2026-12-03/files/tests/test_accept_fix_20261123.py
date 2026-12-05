"""Accept-rule fix of 2026-11-23: equivalence when the fix is off, the r1 below-minimum accepts replayed with
floors kept, child source, plan and port. No model is called."""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import agenticpay_accept_fix_repro_20261123 as wrapper  # noqa: E402
import agenticpay_baseline_repro as baseline  # noqa: E402
import agenticpay_family_extension_repro_20261123 as fxw  # noqa: E402
import agenticpay_oracle_repro_20261123 as orw  # noqa: E402
import run_accept_fix_20261123 as ar  # noqa: E402
from framework import ap_accept_fix_20261123 as af  # noqa: E402
from framework import ap_decomposition_20261123 as dm  # noqa: E402
from framework import ap_information_ablation_20261119 as info_mod  # noqa: E402

R1 = ROOT/'runs/ap_decomposition_20261123/r1/development/official_seller'


def ask_of(history):
    s = [h for h in history if h['role'] == 'seller']
    f = re.findall(r'SELLER_PRICE\(\$([\d.,]+)\)', s[-1]['content']) if s else []
    return float(f[-1].replace(',', '')) if f else None


def r1_rows(arm):
    base = glob.glob(str(R1/arm/'*/attempt_00'))[0]
    tasks = {json.loads(l)['task']: json.loads(l)['summary'] for l in open(f'{base}/tasks.jsonl')}
    return tasks, [json.loads(l) for l in open(f'{base}/decisions.jsonl')]


def test_without_the_fix_the_rows_are_the_native_bank():
    tasks, rows = r1_rows('truefloor')
    for x in rows[:80]:
        info = dict(cost_q25_q50_q75=[1., 2., 3.])
        args = (x['public_history'], x['pmax'], x['round'], x['horizon'], x['scale'])
        a = info_mod.candidate_rows(*args, info, 'native')
        b = af.candidate_rows(*args, info, keep_floors=False)
        assert [(n, list(pth), f) for n, pth, f in a] == [(n, list(pth), f) for n, pth, f in b]


def test_with_the_fix_protected_candidates_survive_the_cap():
    budget, t, horizon = 380., 1, 20
    history = [dict(role='buyer', content='### BUYER_PRICE($190.00) ###', round=0), dict(role='seller', content='### SELLER_PRICE($300.00) ###', round=0)]
    info = dict(cost_q25_q50_q75=[279., 279., 279.])                    # r0 smoke: floor 279 above the round-1 cap 219
    kept = af.candidate_rows(history, budget, t, horizon, budget/.8, info, keep_floors=True)
    dropped = af.candidate_rows(history, budget, t, horizon, budget/.8, info, keep_floors=False)
    assert not any(r[0].startswith('protected') for r in dropped)
    prot = [r for r in kept if r[0].startswith('protected')]
    assert prot and all(r[2] == 279. and r[1][0] <= 219.01 for r in prot)   # offers still capped, floor kept


def test_r1_below_minimum_accepts_are_refused_when_floors_are_kept():
    """Every decision in which r1's true-floor arm ACCEPTED an ask below the true minimum, replayed with floors kept."""
    tasks, rows = r1_rows('truefloor')
    cases = [x for x in rows if x['decision']['action'] == 'ACCEPT' and ask_of(x['public_history']) is not None
             and ask_of(x['public_history']) < tasks[x['task']]['seller_min_price']-1e-6]
    assert len(cases) == 4
    config = dict(prior='true_minimum', keep_floors=True, min_obs=2)
    for x in cases:
        truth = tasks[x['task']]['seller_min_price']
        prior, _ = dm.point_prior(truth, x['scale'])
        before = af.choose(dict(config, keep_floors=False), x['public_history'], x['pmax'], x['round'], x['horizon'], x['scale'], prior, truth)
        after = af.choose(config, x['public_history'], x['pmax'], x['round'], x['horizon'], x['scale'], prior, truth)
        assert before['action'] == 'ACCEPT'                                   # reproduces r1
        assert not (after['action'] == 'ACCEPT' and after['price'] < truth-1e-6), (x['task'], x['round'], after['policy'])


def test_child_source():
    original = baseline.child()
    for cfg in ar.DECOMP:
        s = wrapper.child_source(original, cfg, False)
        compile(s, 'child', 'exec')
        assert wrapper.ACCEPTFIX_IMPORT in s and orw.HOOKS in s and orw.CLOSURE_IMPORT not in s
    for cfg in ar.ARMS[:2]:
        assert wrapper.child_source(original, cfg, False) == fxw.child_source(original, cfg, False)


def test_plan_and_port(tmp_path):
    manifest = ar.prepare(tmp_path)
    assert [a['id'] for a in manifest['arms']] == ['og', 'uniform_online', 'native', 'fixaccept', 'fixaccept_truefloor', 'fixaccept_nogate']
    jobs = ar.plan(manifest, tmp_path, 'official_seller')
    assert len(jobs) == 12 and all(j['argv'][1] == str(ROOT/ar.WRAPPER) for j in jobs)
    assert all(ar.ENDPOINT in j['argv'] for j in jobs) and '8055' in ar.ENDPOINT
    assert 'framework/ap_accept_fix_20261123.py' in manifest['sources']
    assert str(ar.BASE).endswith('runs/ap_accept_fix_20261123')
