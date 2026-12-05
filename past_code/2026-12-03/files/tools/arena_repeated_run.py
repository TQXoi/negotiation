#!/usr/bin/env python
"""Serve Qwen3-30B-A3B on GPU 1 (or BPG_RL_GPUS; tensor parallel = number of GPUs) at port 8005 and run the
NegotiationArena OS-vs-BPG repeated comparison (tools/arena_repeated_compare.py); the server is stopped afterwards."""
import os
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

out = L.ROOT / "runs/arena_repeated"
out.mkdir(parents=True, exist_ok=True)
srv = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8005, 32768, 0.90, out / "vllm_arena.log", max_seqs=128,
              tp=len(L.GPUS.split(",")))
try:
    L.sh([L.PY, "tools/arena_repeated_compare.py", "--base-url", "http://127.0.0.1:8005/v1", *sys.argv[1:]],
         env={"OMP_NUM_THREADS": "1"}, log=out / "run.log")
finally:
    L.stop(srv)
