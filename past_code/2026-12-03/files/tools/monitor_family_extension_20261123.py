#!/usr/bin/env python
"""Live outcome rates of the family extension of 2026-11-23 (read-only; safe while it runs).

  python tools/monitor_family_extension_20261123.py [REVISION]

For every seller condition and arm, from tasks.jsonl of finished AND running
batches: episodes, valid / below-minimum / no-deal (timeout) rates, mean
BuyerScore, mean price quality of valid deals; smoke separately; guard events.
Scores and outcomes use the campaign's own rules (Task1 of only_multi_products:
mean over its products). Descriptive only; the frozen reading is in the manifest.
"""
import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_family_extension_20261123 as runner  # noqa: E402

fixed = runner.fixed


def rows(pattern):
    return [r for p in sorted(glob.glob(str(ROOT/pattern))) for r in fixed.rows(Path(p))
            if r.get('returncode') == 0 and r.get('summary') and runner.score(r['summary'])[0] is not None]


def line(name, rs):
    if not rs:
        return f'{name:46s} n=0'
    c = collections.Counter(runner.classify(r['summary']) for r in rs)
    n = len(rs)
    pq = [x for x in (runner.price_quality(r['summary']) for r in rs) if x is not None]
    return (f"{name:46s} n={n:3d}  valid {c['valid_deal']/n:5.1%}  below_min {c['below_minimum_deal']/n:5.1%}  "
            f"no_deal {c['timeout']/n:5.1%}  mean {sum(runner.score(r['summary'])[0] for r in rs)/n:6.1f}  "
            f"price_q {sum(pq)/len(pq) if pq else float('nan'):.3f}")


def main():
    revision = sys.argv[1] if len(sys.argv) > 1 else 'r0'
    base = runner.BASE/revision
    manifest = json.loads((base/'manifest.json').read_text())
    rel = base.relative_to(ROOT)
    for track in manifest['tracks']:
        for arm in [a['id'] for a in manifest['arms']]:
            print(line(f'{track} / {arm}', rows(f'{rel}/development/{track}/{arm}/*/attempt_00/tasks.jsonl')))
            for family in runner.FAMILIES:
                rs = [r for r in rows(f'{rel}/development/{track}/{arm}/*/attempt_00/tasks.jsonl') if r['family'] == family]
                print(line(f'   {family}', rs))
        smoke = rows(f'{rel}/smoke/{track}/*/*/attempt_00/tasks.jsonl')
        if smoke:
            print(line(f'{track} / smoke (all arms)', smoke))
        if manifest['tracks'][track]['guard'] == 'on':
            logs = [x for p in glob.glob(str(base/'*'/track/'*'/'*'/'attempt_00'/'seller_guard.jsonl')) for x in fixed.rows(Path(p))]
            if logs:
                print(f"{track} guard: seller turns {len(logs)}, guarded {sum(bool(x['guarded']) for x in logs)}, "
                      f"prompt patched {sum(x['prompt_patched'] is True for x in logs)}, not patched {sum(x['prompt_patched'] is False for x in logs)}")


if __name__ == '__main__':
    main()
