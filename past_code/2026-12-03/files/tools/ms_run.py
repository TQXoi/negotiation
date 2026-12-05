#!/usr/bin/env python
"""Multi-seller Simple_Env (docs/shared/2026-10-12_SimpleEnv多卖家版_设计_CN.md) on one GPU or a pair.

  1. serve Qwen3-30B-A3B on BPG_RL_GPUS (tensor parallel = number of GPUs)
  2. first-128 x 4 = 512 episodes per arm: ms_mono, ms_og, ms_bpg_indep, ms_bpg_joint, ms_cano
  3. stop the server
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="ms_mono,ms_og,ms_bpg_indep,ms_bpg_joint,ms_cano")
ap.add_argument("--out", default="runs/bpg/multi_seller")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
out = L.ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
       "NEGOTIATION_BPG_CACHE": str(out / "llm_cache.jsonl")}
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.90, out / "vllm_base.log",
               max_seqs=128, tp=len(L.GPUS.split(",")))
try:
    L.sh([L.PY, "Simple_Env/multi_seller/env.py", "--arms", a.arms, "--seller-model", L.BASE_SPEC,
          "--rollouts", 4, "--limit", a.limit, "--concurrency", 64, "--out", out / "episodes"],
         env=env, log=out / "run.log")
finally:
    L.stop(base)
