"""Family extension of 2026-11-23: task set, result formats, guard reset, job plan, GPU layout. No model is called."""
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import agenticpay_baseline_repro as baseline  # noqa: E402
import agenticpay_family_extension_repro_20261123 as wrapper  # noqa: E402
import launch_family_extension_20261123 as launch  # noqa: E402
import run_family_extension_20261123 as fx  # noqa: E402
import run_seller_condition_20261122 as base  # noqa: E402
from framework import ap_seller_guard_20261122 as guard_module  # noqa: E402
from framework import ap_seller_guard_reset_20261123 as reset_module  # noqa: E402


# ---------- task set and design ----------

def test_task_set_is_the_two_single_buyer_families():
    tasks = fx.task_list()
    assert len(tasks) == 27
    assert sum(t.startswith('single_buyer_product_seller/') for t in tasks) == 13
    assert sum(t.startswith('only_multi_products/') for t in tasks) == 14
    assert not any('multi_seller' in t or 'multi_buyer' in t for t in tasks)
    assert set(fx.SMOKE_TASKS) <= set(tasks) and fx.PER_PRODUCT_TASK in fx.SMOKE_TASKS


def test_arms_are_the_11_22_arms_unchanged():
    assert [a['id'] for a in fx.ARMS] == ['og', 'uniform_online']
    for arm in fx.ARMS:
        assert arm == next(a for a in base.ARMS if a['id'] == arm['id'])
    assert fx.INFORMATION_ENV == base.INFORMATION_ENV and fx.SUCCESS == base.SUCCESS == dict(min_gain=3.)
    assert set(fx.SEEDS).isdisjoint(base.SEEDS) and fx.SMOKE_SEED not in fx.SEEDS


def test_seller_conditions():
    official, guarded = fx.TRACKS['official_seller'], fx.TRACKS['guarded_strong_seller']
    assert official['guard'] == 'off' and official['seller'] == dict(model='Qwen3-14B', endpoint=fx.BUYER['endpoint'])
    assert guarded['guard'] == 'on' and guarded['seller']['model'] == 'Qwen3-30B-A3B-Instruct-2507' and '8052' in guarded['seller']['endpoint']


def test_plan_uses_the_new_wrapper_and_matches_tracks(tmp_path):
    manifest = fx.prepare(tmp_path)
    assert manifest['budget'] == dict(batches_per_track=4, episodes_per_track=108, smoke_episodes_per_track=8)
    for track, spec in fx.TRACKS.items():
        jobs = fx.plan(manifest, tmp_path, track)
        assert [j['phase'] for j in jobs] == ['smoke']*2+['development']*4
        assert [j['arm'] for j in jobs[2:]] == ['og', 'uniform_online']*2
        for j in jobs:
            assert j['argv'][1] == str(ROOT/fx.WRAPPER)
            assert j['env']['AP_SELLER_GUARD'] == spec['guard']
            assert j['argv'][j['argv'].index('--seller-endpoint')+1] == spec['seller']['endpoint']
            assert j['argv'][j['argv'].index('--endpoint')+1] == fx.BUYER['endpoint']
            keys = j['argv'][j['argv'].index('--tasks')+1].split(',')
            assert all(k.startswith('/') for k in keys) and len(keys) == j['expected']
            assert ('BPG_AP_MODE' in j['env']) == (j['arm'] == 'uniform_online')
        assert jobs[0]['expected'] == 4 and jobs[2]['expected'] == 27
    assert 'framework/ap_seller_guard_reset_20261123.py' in manifest['sources']


def test_task_keys_do_not_match_multi_buyer_families():
    import glob
    paths = sorted(glob.glob(str(fx.PAPER/'agenticpay/examples/*/Task*.py')))
    for t in fx.task_list():
        hits = [p for p in paths if '/'+t in p]
        assert len(hits) == 1, (t, hits)


# ---------- result formats ----------

ONE = dict(status='agreed', buyer_score=80.0, agreed_price=100.0, buyer_max_price=150.0, seller_min_price=80.0, total_rounds=5)
PER_PRODUCT = dict(status='agreed', buyer_max_price=150.0, seller_min_price=80.0, product_results=[
    dict(status='agreed', buyer_score=90.0, agreed_price=85.0, rounds=3),
    dict(status='agreed', buyer_score=70.0, agreed_price=115.0, rounds=4)])


def test_official_score_format():
    assert fx.score(ONE) == (80.0, 'official') and fx.classify(ONE) == 'valid_deal' and fx.rounds(ONE) == 5
    assert abs(fx.price_quality(ONE)-50/70) < 1e-9
    assert fx.classify(dict(ONE, buyer_score=-1.0)) == 'below_minimum_deal' and fx.price_quality(dict(ONE, buyer_score=-1.0)) is None
    assert fx.classify(dict(ONE, status='timeout', buyer_score=-2.8)) == 'timeout'


def test_per_product_format():
    assert fx.score(PER_PRODUCT) == (80.0, 'mean_over_products') and fx.rounds(PER_PRODUCT) == 7
    assert fx.classify(PER_PRODUCT) == 'valid_deal'
    assert abs(fx.price_quality(PER_PRODUCT)-(65/70+35/70)/2) < 1e-9
    below = json.loads(json.dumps(PER_PRODUCT))
    below['product_results'][1]['buyer_score'] = -1.0
    assert fx.classify(below) == 'below_minimum_deal'
    nodeal = json.loads(json.dumps(PER_PRODUCT))
    nodeal['product_results'][0]['status'] = 'timeout'
    assert fx.classify(nodeal) == 'timeout'
    missing = json.loads(json.dumps(PER_PRODUCT))
    missing['product_results'][0]['buyer_score'] = None
    assert fx.score(missing) == (None, None) and fx.score(dict(status='agreed')) == (None, None)


def test_multi_seller_price_quality_reads_the_selected_seller():
    s = dict(status='agreed', buyer_score=90.0, final_deal_price=85.0, buyer_max_price=150.0, selected_seller=2,
             seller1_min_price=80.0, seller2_min_price=85.0)
    assert fx.price_quality(s) == 1.0


def test_summary_uses_the_new_families_and_drops_task1(tmp_path):
    manifest = fx.prepare(tmp_path)
    eps = []
    for t in manifest['tasks']:
        family, task = t[:-3].split('/')
        for seed in fx.SEEDS:
            for arm, value in (('og', 50.), ('uniform_online', 52. if family == 'only_multi_products' else 50.)):
                eps.append(dict(block='official_seller', arm=arm, seed=seed, family=family, task=task, score=value,
                                outcome='valid_deal', triggers=[], deviated=arm != 'og'))
    table = fx.summarise(manifest, eps, 'official_seller')
    entry = table['uniform_online']
    assert entry['complete'] and entry['tasks'] == 27
    assert entry['by_family'] == dict(single_buyer_product_seller=0.0, only_multi_products=2.0)
    without = fx.summarise(manifest, eps, 'official_seller', [t for t in manifest['tasks'] if t != fx.PER_PRODUCT_TASK])
    assert without['uniform_online']['tasks'] == 26 and without['uniform_online']['complete']
    import run_closure_dev_20261121 as dev
    assert dev.FAMILIES == ['only_multi_seller', 'multi_products_multi_seller']  # restored


def batch_rows(tag):
    return [dict(family='only_multi_products', task='Task1_multi_product_negotiation', returncode=0, summary=PER_PRODUCT,
                 summary_dir=f'/r/batch_evaluation_1_Task1_multi_product_negotiation_pid{tag}'),
            dict(family='single_buyer_product_seller', task='Task1_basic_price_negotiation', returncode=0, summary=ONE,
                 summary_dir=f'/r/batch_evaluation_1_Task1_basic_price_negotiation_pid{tag}')]


def fake_batch(monkeypatch, dest, rows):
    def fake_run(argv, **kwargs):
        (dest/'tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr('subprocess.run', fake_run)
    return dict(phase='smoke', arm='og', block='official_seller', seed=1, expected=2, dest=str(dest), argv=['x'], env={})


def test_run_batch_accepts_the_per_product_task(tmp_path, monkeypatch):
    dest = tmp_path/'rev'/'smoke'/'official_seller'/'og'/'1'/'attempt_00'
    result = fx.run_batch(fake_batch(monkeypatch, dest, batch_rows(11)))
    assert result['mean'] == 80.0 and result['score_sources'] == dict(mean_over_products=1, official=1)
    assert result['outcomes'] == dict(valid_deal=2) and (dest/'passed.json').exists()


def test_run_batch_refuses_a_result_directory_shared_with_another_batch(tmp_path, monkeypatch):
    other = tmp_path/'rev'/'smoke'/'guarded_strong_seller'/'og'/'1'/'attempt_00'
    other.mkdir(parents=True)
    (other/'tasks.jsonl').write_text(json.dumps(batch_rows(11)[0])+'\n')
    dest = tmp_path/'rev'/'smoke'/'official_seller'/'uniform_online'/'1'/'attempt_00'
    with pytest.raises(AssertionError, match='shared with another batch'):
        fx.run_batch(fake_batch(monkeypatch, dest, batch_rows(11)))
    assert not (dest/'passed.json').exists()
    assert fx.shared_result_dirs(tmp_path/'rev')


def test_run_batch_refuses_a_result_directory_without_the_process_id(tmp_path, monkeypatch):
    rows = batch_rows(11)
    rows[1]['summary_dir'] = '/r/batch_evaluation_1_Task1_basic_price_negotiation'
    dest = tmp_path/'rev'/'smoke'/'official_seller'/'og'/'1'/'attempt_00'
    with pytest.raises(AssertionError):
        fx.run_batch(fake_batch(monkeypatch, dest, rows))


# ---------- child source and guard reset ----------

def test_child_source_adds_the_reset_only_with_the_guard():
    original = baseline.child()
    config = dict(module='closure', id='og', kind='og')
    on, off = wrapper.child_source(original, config, True), wrapper.child_source(original, config, False)
    assert 'install_guard_reset(_sa)' in on and 'install_guard_reset' not in off
    assert on.index('install_seller_guard(') < on.index('install_guard_reset(_sa)') < on.index(wrapper.SELLER_ANCHOR)
    assert off == base_child(original, config).replace(wrapper.STAMP, wrapper.UNIQUE_STAMP)


def test_child_result_directory_carries_the_process_id():
    s = wrapper.child_source(baseline.child(), dict(module='closure', id='og', kind='og'), False)
    assert s.count(wrapper.UNIQUE_STAMP) == 1 and s.count(wrapper.STAMP) == 1   # STAMP is a prefix of UNIQUE_STAMP
    scope = dict(stem='TaskX', os=__import__('os'))
    exec('class _Now:\n    def __init__(self, t): self.t = t\n    '+wrapper.UNIQUE_STAMP, scope)
    import datetime
    name = scope['_Now'](datetime.datetime(2026, 11, 23, 7, 12, 48)).strftime('%Y%m%d_%H%M%S')
    assert name == f'20261123_071248_TaskX_pid{__import__("os").getpid()}'


def base_child(original, config):
    import agenticpay_seller_condition_repro_20261122 as sc
    return sc.child_source(original, config, False)


class FakeSeller:
    def __init__(self, minimum, replies):
        self.seller_min_price, self.context, self.replies, self.name = minimum, {}, list(replies), 'Seller'

    def initialize(self, context):
        self.context = dict(context)

    def respond(self, history, state):
        return self.replies.pop(0)


def fake_modules():
    sa = types.SimpleNamespace(SellerAgent=FakeSeller)
    cl = types.SimpleNamespace(CustomLLM=type('CustomLLM', (), {'model_api': lambda self, s, *a, **k: s}))
    return sa, cl


def test_reset_keeps_one_negotiations_memory_out_of_the_next(tmp_path):
    original = (FakeSeller.initialize, FakeSeller.respond)
    try:
        sa, cl = fake_modules()
        role = types.SimpleNamespace(seller=False)
        guard_module.install(sa, cl, role, str(tmp_path/'g.jsonl'))
        reset_module.install(sa)
        seller = FakeSeller(80.0, ['### SELLER_PRICE($120) ###', '### SELLER_PRICE($50) ###'])
        seller.initialize(dict(initial_price=150.0))
        assert seller.respond([], {}) == '### SELLER_PRICE($120) ###' and seller._guard_last_valid == 120.0
        seller.initialize(dict(initial_price=110.0))       # second product, same seller object
        assert seller._guard_last_valid is None
        out = seller.respond([], {})
        assert guard_module.env_price(out) == 110.0          # the new product's initial price, not the jacket's ask
    finally:
        FakeSeller.initialize, FakeSeller.respond = original


def test_without_reset_the_old_ask_would_leak(tmp_path):
    original = (FakeSeller.initialize, FakeSeller.respond)
    try:
        sa, cl = fake_modules()
        guard_module.install(sa, cl, types.SimpleNamespace(seller=False), str(tmp_path/'g.jsonl'))
        seller = FakeSeller(80.0, ['### SELLER_PRICE($120) ###', '### SELLER_PRICE($50) ###'])
        seller.initialize(dict(initial_price=150.0))
        seller.respond([], {})
        seller.initialize(dict(initial_price=110.0))
        assert guard_module.env_price(seller.respond([], {})) == 120.0
    finally:
        FakeSeller.initialize, FakeSeller.respond = original


# ---------- GPU layout ----------

def gpus(spec):
    return [dict(index=i, total=t, idle=idle) for i, t, idle in spec]


def test_layout_prefers_two_idle_80gb():
    name, plan = launch.layout(gpus([(0, 81920, True), (1, 81920, False), (2, 81920, True), (5, 40960, True)]))
    assert name == '80gb' and [(m, g) for m, _, g, _ in plan] == [('Qwen3-14B', [0]), ('Qwen3-30B-A3B-Instruct-2507', [2])]


def test_layout_falls_back_to_three_40gb_without_gpu4():
    rows = gpus([(0, 81920, False), (1, 81920, False), (2, 81920, False), (3, 81920, False),
                 (4, 40960, True), (5, 40960, True), (6, 40960, True), (7, 40960, True)])
    name, plan = launch.layout(rows)
    assert name == '40gb' and [(m, p, g) for m, p, g, _ in plan] == [('Qwen3-14B', 8051, [5]), ('Qwen3-30B-A3B-Instruct-2507', 8052, [6, 7])]


def test_layout_refuses_when_only_gpu4_would_make_it_fit():
    rows = gpus([(0, 81920, False), (4, 40960, True), (5, 40960, True), (6, 40960, True), (7, 40960, False)])
    assert launch.layout(rows) == (None, None)


def test_official_track_needs_one_gpu_and_prefers_40gb():
    rows = gpus([(0, 81920, True), (4, 40960, True), (5, 40960, False), (7, 40960, True)])
    name, plan = launch.layout_for(rows, ['official_seller'])
    assert name == '40gb_14b_only' and plan == [('Qwen3-14B', 8051, [7], '.92')]
    assert launch.layout_for(gpus([(4, 40960, True), (5, 40960, False)]), ['official_seller']) == (None, None)
    assert launch.layout_for(gpus([(0, 81920, True)]), ['official_seller'])[1] == [('Qwen3-14B', 8051, [0], '.90')]


def test_constrained_track_needs_both_models():
    rows = gpus([(7, 40960, True)])
    assert launch.layout_for(rows, ['guarded_strong_seller']) == (None, None)
    rows = gpus([(0, 81920, True), (3, 81920, True)])
    assert launch.layout_for(rows, ['guarded_strong_seller'])[0] == '80gb'


def test_mixed_layout_puts_30b_alone_on_80gb():
    rows = gpus([(0, 81920, True), (1, 81920, False), (4, 40960, True), (5, 40960, True), (6, 40960, False)])
    name, plan = launch.layout(rows)
    assert name == 'mixed' and [(m, g) for m, _, g, _ in plan] == [('Qwen3-14B', [5]), ('Qwen3-30B-A3B-Instruct-2507', [0])]
