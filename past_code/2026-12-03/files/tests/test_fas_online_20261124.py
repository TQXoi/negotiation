"""FAS online campaign of 2026-11-24: child source, plan and port, configs, and the policy on REAL logged
public histories (official seller, OG arm of the accept-fix run). No model is called."""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
import agenticpay_baseline_repro as baseline  # noqa: E402
import agenticpay_fas_repro_20261124 as wrapper  # noqa: E402
import agenticpay_family_extension_repro_20261123 as fxw  # noqa: E402
import agenticpay_oracle_repro_20261123 as orw  # noqa: E402
import run_fas_online_20261124 as fr  # noqa: E402
from framework import ap_floor_anchored_seller_20261124 as fas  # noqa: E402

OG_R0 = ROOT/'runs/ap_accept_fix_20261123/r0/development/official_seller/og'


def test_child_source():
    original = baseline.child()
    for cfg in fr.DECOMP:
        s = wrapper.child_source(original, cfg, False)
        compile(s, 'child', 'exec')
        assert wrapper.FAS_IMPORT in s and orw.CLOSURE_IMPORT not in s and orw.HOOKS not in s
        assert fxw.UNIQUE_STAMP in s
    for cfg in fr.ARMS[:2]:
        assert wrapper.child_source(original, cfg, False) == fxw.child_source(original, cfg, False)


def test_plan_and_port(tmp_path):
    manifest = fr.prepare(tmp_path)
    assert [a['id'] for a in manifest['arms']] == ['og', 'uniform_online', 'fas', 'fas_mixture']
    jobs = fr.plan(manifest, tmp_path, 'official_seller')
    assert len(jobs) == 8 and all(j['argv'][1] == str(ROOT/fr.WRAPPER) for j in jobs)
    for j in jobs:
        assert j['env']['AP_SELLER_GUARD'] == 'off'
        assert j['argv'][j['argv'].index('--endpoint')+1] == j['argv'][j['argv'].index('--seller-endpoint')+1] == fr.ENDPOINT
    assert '8055' in fr.ENDPOINT and list(fr.TRACKS) == ['official_seller']
    assert str(fr.BASE).endswith('runs/ap_fas_online_20261124')
    assert 'runs/ap_floor_anchored_seller_20261124/fit_r0/params_official14b.json' in manifest['sources']
    assert manifest['seeds'] == [2026112421] and len(manifest['tasks']) == 27


def test_configs_load_and_read_no_hidden_information():
    for cfg in fr.DECOMP:
        assert cfg['prior'] == 'uniform' and cfg['min_obs'] == 0
        model = fas.load_model(cfg)
        assert isinstance(model, fas.Mixture) == isinstance(cfg['params'], list)
    one = json.loads(Path(fr.PARAMS_14B).read_text())
    assert one['training']['split'] == 'train_official'


def test_policy_on_real_logged_histories():
    """Real public histories from the live harness: FAS parses them, and when it does not accept it makes OG's offer."""
    rows = []
    for path in glob.glob(str(OG_R0/'*/attempt_00/decisions.jsonl')):
        rows += [json.loads(l) for l in open(path)]
    rows = [x for x in rows if any(h['role'] == 'seller' for h in x['public_history'])][:60]
    assert len(rows) == 60
    for cfg in fr.DECOMP:
        model = fas.load_model(cfg)
        for x in rows:
            d = fas.choose(cfg, x['public_history'], x['pmax'], x['round'], x['horizon'], x.get('scale'), model)
            assert d['reason'] == 'bounded_policy_search'
            if d['action'] == 'OFFER':
                assert abs(d['price']-round(fas.p.og_offer(x['pmax'], x['round'], x['horizon']), 2)) < .011
            else:
                asks = [fas.p.base.price(h['content']) for h in x['public_history'] if h['role'] == 'seller']
                assert d['price'] == [a for a in asks if a is not None][-1]
