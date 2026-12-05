#!/usr/bin/env python
"""Seller-condition campaign, added track (user request of 2026-11-22): Qwen3-30B seller WITH the constraint.

Same design as tools/run_seller_condition_20261122.py (arms, tasks, seeds, smoke,
success rule, reading); only the seller condition differs:

  guarded_strong_seller   seller model Qwen3-30B-A3B-Instruct-2507 with the official
                          no-below-minimum line restored and the below-minimum guard
                          of framework/ap_seller_guard_20261122.py. A MODIFIED benchmark.

Why: in revision r0 the unconstrained 30B seller still dropped below its own
minimum in 5 of 28 OG episodes (seed 1), as often as the official Qwen3-14B seller.
This track asks whether BPG gains over OG when a stronger seller is also held to
its minimum. Kept in its own file and revision (g30_r0) so the r0 manifest and its
source hashes stay untouched.

  python tools/run_seller_condition_guarded30b_20261122.py --revision g30_r0 [--execute --track guarded_strong_seller | --analyze]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_seller_condition_20261122 as base  # noqa: E402

TRACKS = dict(guarded_strong_seller=dict(
    track='1+2', guard='on', seller=dict(model='Qwen3-30B-A3B-Instruct-2507', endpoint='http://127.0.0.1:8052/v1/chat/completions'),
    label='MODIFIED benchmark: Qwen3-30B-A3B-Instruct-2507 seller, official no-below-minimum line restored, below-minimum guard'))


def install():
    base.TRACKS = TRACKS
    if 'tools/run_seller_condition_guarded30b_20261122.py' not in base.SOURCES:
        base.SOURCES = base.SOURCES+['tools/run_seller_condition_guarded30b_20261122.py']


if __name__ == '__main__':
    install()
    if '--revision' not in sys.argv:
        sys.argv += ['--revision', 'g30_r0']
    base.main()
