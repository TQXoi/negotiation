#!/usr/bin/env python
"""Launcher for the SimpleEnv baseline runs of 2026-11-26.

Identical to tools/launch_threshold_online_20261123.py (same arguments, GPU rules, server, smoke check, cleanup), except
that episodes are produced by tools/simple_baselines_eval_20261126.py, which also registers ``icl_aif`` and ``procot``.
The old launcher is recorded in earlier manifests, so it is wrapped rather than edited.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))

OLD, NEW = 'tools/simple_threshold_eval_20261123.py', 'tools/simple_baselines_eval_20261126.py'


def main():
    gpu = None
    if '--gpu' in sys.argv:
        gpu = int(sys.argv[sys.argv.index('--gpu')+1])
    # bpg_rl_loop reads BPG_RL_GPUS at import; set it the way the old launcher does before importing it here.
    os.environ['BPG_RL_GPUS'] = str(max(gpu, 0) if gpu is not None else 0)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    import bpg_rl_loop as L
    inner = L.sh

    def sh(cmd, *args, **kwargs):
        cmd = [NEW if str(c) == OLD else c for c in cmd]
        return inner(cmd, *args, **kwargs)

    L.sh = sh
    import launch_threshold_online_20261123 as base
    base.main()


if __name__ == '__main__':
    main()
