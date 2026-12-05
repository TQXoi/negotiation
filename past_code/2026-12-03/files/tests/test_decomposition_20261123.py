"""Oracle-gap decomposition of 2026-11-23: equivalence with the prior-free BPG, the gate and true-floor switches,
child source, plan and port. No model is called."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import agenticpay_baseline_repro as baseline  # noqa: E402
import agenticpay_decomposition_repro_20261123 as wrapper  # noqa: E402
import agenticpay_family_extension_repro_20261123 as fxw  # noqa: E402
import agenticpay_oracle_repro_20261123 as orw  # noqa: E402
import run_decomposition_20261123 as dr  # noqa: E402
from framework import ap_decomposition_20261123 as dm  # noqa: E402
from framework import ap_information_ablation_20261119 as info_mod  # noqa: E402

R2 = ROOT/'runs/ap_oracle_ceiling_20261123/r2/development/official_seller/uniform_online'
UNIFORM = dict(id='uniform_online', kind='adaptive', update=True, bank='shared', module='information')


def logged_states():
    rows = []
    for path in glob.glob(str(R2/'*/attempt_00/decisions.jsonl')):
        rows += [json.loads(l) for l in open(path)]
    return rows


def test_with_the_gate_and_a_uniform_prior_it_is_the_prior_free_bpg():
    rows = logged_states()
    assert len(rows) > 100
    config = dict(prior='uniform', bank='shared', min_obs=2, update=True)
    for x in rows:
        args = (x['public_history'], x['pmax'], x['round'], x['horizon'], x['scale'], None)
        old, new = info_mod.choose(UNIFORM, *args), dm.choose(config, *args)
        assert (old['action'], old['price'], old['deviated']) == (new['action'], new['price'], new['deviated'])
        assert old['policy'] == new['policy'] or (old['policy'] == 'og' and new['policy'] == 'og')
        # and it reproduces what the arm actually logged in r2
        assert (x['decision']['action'], x['decision']['price']) == (new['action'], new['price'])


def test_without_the_gate_the_search_runs_from_the_first_seller_ask():
    rows = [x for x in logged_states() if x['decision'].get('reason') == 'og_or_shared_observation_gate'
            and any(h['role'] == 'seller' for h in x['public_history'])]
    assert rows
    searched = 0
    for x in rows:
        d = dm.choose(dict(prior='uniform', bank='shared', min_obs=0), x['public_history'], x['pmax'], x['round'], x['horizon'], x['scale'])
        searched += d['reason'] == 'bounded_policy_search'
    assert searched == len(rows)
    opening = dm.choose(dict(min_obs=0), [], 100., 0, 20, 125.)
    assert opening['reason'] == 'og_or_observation_gate'          # no seller ask yet: still OG


def test_true_floor_prior_pins_the_belief():
    prior, used = dm.point_prior(7000., 9500/.8*1.0)
    assert prior.sum() == 1. and abs(used-7000.) <= (dm.p.core.R_GRID[1]-dm.p.core.R_GRID[0])*9500/.8/2+1e-9
    history = [dict(role='buyer', content='### BUYER_PRICE($4750.00) ###', round=0),
               dict(role='seller', content='### SELLER_PRICE($8500.00) ###', round=0),
               dict(role='buyer', content='### BUYER_PRICE($5000.00) ###', round=1),
               dict(role='seller', content='### SELLER_PRICE($6000.00) ###', round=1)]
    m, rate, soft, w, agree, info = dm.p.belief(history, 9500., 9500/.8, prior, True)
    assert info['cost_q25_q50_q75'] == [used, used, used]
    d = dm.choose(dict(prior='true_minimum', bank='native', min_obs=0), history, 9500., 2, 20, 9500/.8, prior)
    floors = {c['floor'] for c in d['candidates'] if c['policy'].startswith('protected')}
    assert floors <= {used}


def test_exact_true_minimum_accepts_the_seller_at_its_minimum():
    # r0 bug: grid point 6802 for a true minimum of 6800 -> the protected floor refused the valid ask 6800 until timeout.
    path = ROOT/'runs/ap_decomposition_20261123/r0/development/official_seller/truefloor_nogate/2026112321/attempt_00/decisions.jsonl'
    rows = [json.loads(l) for l in open(path)]
    x = next(r for r in rows if r['task'] == 'Task13_s9_luxury_watch_bundle_negotiation' and r['round'] == 8)
    assert x['decision']['action'] == 'OFFER' and x['decision']['price'] > 6800      # what r0 did
    config = dict(prior='true_minimum', bank='native', min_obs=0, update=True)
    prior, used = dm.point_prior(6800., x['scale'])
    assert used > 6800                                                                  # the rounding that caused it
    args = (x['public_history'], x['pmax'], x['round'], x['horizon'], x['scale'], prior)
    buggy, fixed = dm.choose(config, *args), dm.choose(config, *args, truth=6800.)
    assert buggy['action'] == 'OFFER' and buggy['price'] > 6800
    assert fixed['action'] == 'ACCEPT' and fixed['price'] == 6800.
    assert fixed['belief']['cost_q25_q50_q75'] == [6800.]*3


def test_child_source():
    original = baseline.child()
    for cfg in dr.DECOMP:
        s = wrapper.child_source(original, cfg, False)
        compile(s, 'child', 'exec')
        assert wrapper.DECOMP_IMPORT in s and orw.CLOSURE_IMPORT not in s and orw.HOOKS in s
        assert s.index(orw.HOOKS)+len(orw.HOOKS) == s.index(fxw.SELLER_ANCHOR)
    for cfg in dr.ARMS[:2]:
        assert wrapper.child_source(original, cfg, False) == fxw.child_source(original, cfg, False)


def test_plan_and_port(tmp_path):
    manifest = dr.prepare(tmp_path)
    assert [a['id'] for a in manifest['arms']] == ['og', 'uniform_online', 'nogate', 'truefloor', 'truefloor_nogate']
    assert manifest['budget'] == dict(batches=5, episodes=135, smoke_episodes=20)
    jobs = dr.plan(manifest, tmp_path, 'official_seller')
    assert len(jobs) == 10
    for j in jobs:
        assert j['argv'][1] == str(ROOT/dr.WRAPPER) and j['env']['AP_SELLER_GUARD'] == 'off'
        assert j['argv'][j['argv'].index('--endpoint')+1] == j['argv'][j['argv'].index('--seller-endpoint')+1] == dr.ENDPOINT
        assert ('BPG_AP_MODE' in j['env']) == (j['arm'] == 'uniform_online')
    assert '8055' in dr.ENDPOINT


def test_launcher_serves_on_its_own_port(monkeypatch):
    import launch_decomposition_20261123 as ld
    assert ld.L.SMALL == ('Qwen3-14B', 8051)                      # importing changes nothing
    monkeypatch.setattr(ld.L, 'SMALL', ld.L.SMALL)
    monkeypatch.setattr(ld.L, 'runner', ld.L.runner)
    ld.own_port()
    rows = [dict(index=5, total=40960, idle=True)]
    assert ld.L.layout_for(rows, ['official_seller'])[1] == [('Qwen3-14B', 8055, [5], '.92')]
