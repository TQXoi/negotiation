"""The guarded-30B track reuses the r0 design and changes only the seller condition."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_seller_condition_20261122 as base  # noqa: E402
import run_seller_condition_guarded30b_20261122 as g30  # noqa: E402


def test_only_the_seller_condition_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(base, 'TRACKS', base.TRACKS)
    monkeypatch.setattr(base, 'SOURCES', base.SOURCES)
    arms, seeds, success = base.ARMS, base.SEEDS, dict(base.SUCCESS)
    g30.install()
    spec = base.TRACKS['guarded_strong_seller']
    assert list(base.TRACKS) == ['guarded_strong_seller']
    assert spec['guard'] == 'on' and spec['seller']['model'] == 'Qwen3-30B-A3B-Instruct-2507'
    assert base.ARMS is arms and base.SEEDS is seeds and base.SUCCESS == success
    manifest = dict(tracks=base.TRACKS, buyer=base.BUYER, arms=base.ARMS, seeds=base.SEEDS, tasks=['f/T1.py'] * 28,
                    smoke=dict(seed=1, tasks=['f/T5.py'], arms=[]), information_env=base.INFORMATION_ENV)
    jobs = base.plan(manifest, tmp_path, 'guarded_strong_seller')
    assert all(j['env']['AP_SELLER_GUARD'] == 'on' for j in jobs)
    assert all('8052' in j['argv'][j['argv'].index('--seller-endpoint')+1] for j in jobs)
    assert 'tools/run_seller_condition_guarded30b_20261122.py' in base.SOURCES
