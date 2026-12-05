"""Bounded infrastructure-only continuation of the missing OS 30B-buyer cell.

Preserve the 7200s failure. Increase only the external task process timeout to
21600s, never dialogue turns, tokens, sampling settings, prompts, or model weights.
"""
import hashlib
from pathlib import Path
import run_wrapup_gaps_20261105 as base

ORIGINAL_BUILD = base.build_manifest
ORIGINAL_FREEZE = base.freeze
OUT = base.ROOT/'runs/buyer30b_os_timeout_20261105'


def build_manifest():
    m = ORIGINAL_BUILD()
    for phase in ['formal','smoke']:
        m[phase] = [c for c in m[phase] if c['block']=='buyer30b' and c['arm']=='os']
        for c in m[phase]:
            dest = OUT/phase/c['block']/c['arm']/str(c['seed'])
            c['out'] = str(dest); base.setarg(c['argv'],'--out',dest)
            c['argv'] += ['--task-timeout','21600']
    m['reused'] = []
    m['expected_new_formal'] = 42
    m['expected_smoke'] = 2
    m['continuation_of'] = str(base.ROOT/'runs/wrapup_gaps_20261105')
    m['infrastructure_change'] = dict(task_timeout_before=7200, task_timeout_after=21600,
        reason='Task2 smoke reached 47 decisions / round15 with no observed parse or transport failures before timeout.',
        preserve_failed_attempt=True, policy_changes=False, dialogue_budget_changes=False)
    p=Path(__file__).resolve(); m['sources'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return m


def main():
    base.OUT = OUT
    base.REPORT = base.ROOT/'docs/shared/2026-11-05_30B买方OS超时补跑_实时结果_CN.md'
    base.build_manifest = build_manifest
    base.freeze = lambda version,sources,metadata: ORIGINAL_FREEZE('buyer30b_os_timeout_20261105_v1',sources,metadata)
    base.main()


if __name__=='__main__':main()
