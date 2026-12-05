"""Tests for the self-play SimpleEnv-seller ceiling (2026-11-25): no server, no GPU."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import launch_simpleenv_selfplay_ceiling_20261125 as launch  # noqa: E402
import run_simpleenv_selfplay_ceiling_20261125 as sp  # noqa: E402


def rows(*spec):
    return [dict(index=i, total=t, idle=idle) for i, (t, idle) in enumerate(spec)]


def test_layouts_never_use_gpu4_or_busy_devices():
    # only GPU 0 (80GB) idle: both groups could take it; 30B needs it
    r = rows((81920, True), (81920, False), (81920, False), (81920, False), (40960, True), (40960, False), (40960, False), (40960, False))
    assert launch.group_layout(r, '30b')[1] == [('Qwen3-30B-A3B-Instruct-2507', 8052, [0], '.90')]
    assert launch.group_layout(r, '14b')[1] == [('Qwen3-14B', 8051, [0], '.90')]        # GPU 4 is idle but forbidden
    r = rows((81920, False), (81920, False), (81920, False), (81920, False), (40960, True), (40960, True), (40960, True), (40960, False))
    assert launch.group_layout(r, '14b')[1] == [('Qwen3-14B', 8051, [5], '.92')]
    assert launch.group_layout(r, '30b')[1] == [('Qwen3-30B-A3B-Instruct-2507', 8052, [5, 6], '.92')]
    r = rows((81920, False), (81920, False), (81920, False), (81920, False), (40960, True), (40960, True), (40960, False), (40960, False))
    assert launch.group_layout(r, '30b') == (None, None)


def test_tracks_are_self_play_with_the_simpleenv_seller(tmp_path):
    assert sp.GROUPS == {'14b': ['self14_neutral', 'self14_unyielding'], '30b': ['self30_neutral', 'self30_unyielding']}
    manifest = sp.prepare(tmp_path)
    for track, spec in sp.TRACKS.items():
        assert spec['buyer'] == spec['seller'] and spec['guard'] == 'off' and spec['simpleenv']['temperature'] == 0.0
        jobs = sp.plan(manifest, tmp_path, track)
        assert [j['arm'] for j in jobs] == ['og', 'uniform_online', 'oracle_rollout']*2
        for job in jobs:
            a = job['argv']
            assert a[1].endswith('agenticpay_simpleenv_ceiling_repro_20261124.py')
            assert a[a.index('--served-model')+1] == a[a.index('--seller-served-model')+1] == spec['buyer']['model']
            assert a[a.index('--endpoint')+1] == a[a.index('--seller-endpoint')+1] == spec['buyer']['endpoint']
            cfg = json.loads(job['env']['AP_SIMPLEENV_SELLER'])
            assert cfg['persona'] == track.split('_')[1] and cfg['log'].startswith(str(tmp_path/job['phase']/track))
    assert json.loads((tmp_path/'manifest.json').read_text())['buyer'] == 'per track: tracks[*].buyer'
