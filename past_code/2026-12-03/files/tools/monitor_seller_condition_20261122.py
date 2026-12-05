#!/usr/bin/env python
"""Live outcome rates of the seller-condition campaign (read-only; safe while it runs).

  python tools/monitor_seller_condition_20261122.py [REVISION]

For every track and arm: finished episodes, valid / below-minimum / timeout
rates and mean BuyerScore, from tasks.jsonl of finished AND running batches
(smoke included, marked). Reference lines: OG with the official Qwen3-14B and
Llama sellers in runs/ap_closure_control_20261121/development_r0. Guard events
for the guarded seller. Descriptive only; the frozen reading is in the manifest.
"""
import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_closure_fixed_states_20261121 as fixed  # noqa: E402


def rows(pattern):
    out = []
    for p in sorted(glob.glob(str(ROOT/pattern))):
        for r in fixed.rows(Path(p)):
            if r.get('returncode') == 0 and r.get('summary') and 'buyer_score' in r['summary']:
                out.append(r)
    return out


def line(name, rs):
    if not rs:
        return f'{name:44s} n=0'
    c = collections.Counter(fixed.classify(r['summary']) for r in rs)
    n = len(rs)
    return (f"{name:44s} n={n:3d}  valid {c['valid_deal']/n:5.1%}  below_min {c['below_minimum_deal']/n:5.1%}  "
            f"timeout {c['timeout']/n:5.1%}  mean {sum(r['summary']['buyer_score'] for r in rs)/n:6.1f}")


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else 'r0'
    base = f'runs/ap_seller_condition_20261122/{revision}'
    print(line('REF official Qwen3-14B seller, OG (11/21)', rows('runs/ap_closure_control_20261121/development_r0/development/primary/og/*/attempt_00/tasks.jsonl')))
    print(line('REF official Llama-8B seller, OG (11/21)', rows('runs/ap_closure_control_20261121/development_r0/development/unseen_seller/og/*/attempt_00/tasks.jsonl')))
    manifest = json.loads((ROOT/base/'manifest.json').read_text())
    for track in manifest['tracks']:
        for arm in [a['id'] for a in manifest['arms']]:
            print(line(f'{track} / {arm}', rows(f'{base}/development/{track}/{arm}/*/attempt_00/tasks.jsonl')))
        smoke = rows(f'{base}/smoke/{track}/*/*/attempt_00/tasks.jsonl')
        if smoke:
            print(line(f'{track} / smoke (all arms)', smoke))
        if manifest['tracks'][track]['guard'] == 'on':
            logs = [x for p in glob.glob(str(ROOT/base/'*'/track/'*'/'*'/'attempt_00'/'seller_guard.jsonl')) for x in fixed.rows(Path(p))]
            if logs:
                print(f"{track} guard: seller turns {len(logs)}, guarded {sum(bool(x['guarded']) for x in logs)}, "
                      f"prompt patched {sum(x['prompt_patched'] is True for x in logs)}, not patched {sum(x['prompt_patched'] is False for x in logs)}")


if __name__ == '__main__':
    main()
