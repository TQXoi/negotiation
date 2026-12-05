#!/usr/bin/env python
"""Serve Qwen3-30B-A3B on GPUs 0-1 (or BPG_RL_GPUS; tensor parallel = number of GPUs) and run the OS-vs-BPG repeated-game comparison (tools/os_repeated_simple.py)."""
import os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

out = L.ROOT / "runs/os_repeated"
out.mkdir(parents=True, exist_ok=True)
srv = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 32768, 0.90, out / "vllm_base.log", max_seqs=128,
              tp=len(L.GPUS.split(",")))
try:
    L.sh([L.PY, "tools/os_repeated_simple.py", "--workers", 96, *sys.argv[1:]],
         env={"OMP_NUM_THREADS": "1"}, log=out / "run.log")
finally:
    L.stop(srv)
