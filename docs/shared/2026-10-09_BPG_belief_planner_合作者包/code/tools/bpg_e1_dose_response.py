#!/usr/bin/env python
"""E1: does the score grow with the accuracy of the belief the planner is given?  (Simple_Env, RLVR protocol)

Design and pre-registered criteria: docs/shared/2026-10-07_E1E4_设计_CN.md.  Same DT planner, generator and seller model
(bpgF = first-128 artifacts) in every arm; only the belief differs:
  bpgF_dt_frozen        prior only (never updated)
  bpgF_dt_action_only   updated from the seller's actions and counters
  bpgF_dt               updated from actions, counters and words (the full belief)
  bpgF_dt_noisy20/10/05 calibrated "noisy oracle": centre = true r + sigma * z (z fixed per item), width sigma
  bpgF_dt_oracle        the true seller cost
first-128 x 4 = 512 games per arm, neutral Qwen3-30B-A3B seller, one GPU (BPG_RL_GPUS), server stopped at the end.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
ARMS = "bpgF_dt_frozen,bpgF_dt_action_only,bpgF_dt,bpgF_dt_noisy20,bpgF_dt_noisy10,bpgF_dt_noisy05,bpgF_dt_oracle"
ap = argparse.ArgumentParser()
ap.add_argument("--variants", default=ARMS)
ap.add_argument("--out", default="runs/bpg/e1_dose_response")
args = ap.parse_args()
out = L.ROOT / args.out
out.mkdir(parents=True, exist_ok=True)
env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
       "NEGOTIATION_BPG_CACHE": str(out / "llm_cache.jsonl")}
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.90, out / "vllm_base.log",
               max_seqs=128, tp=len(L.GPUS.split(",")))
try:
    L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", L.BASE_SPEC, "--seller-model", L.BASE_SPEC,
          "--buyer-variants", args.variants, "--num-test-instances", 128, "--rollouts-per-instance", 4,
          "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7, "--max-tokens", 4000,
          "--scenarios-jsonl", TEST, "--require-scenarios-jsonl", "--redact-private-thought", "--concurrency", 64,
          "--seed", 20260929, "--output-dir", out], env=env, log=out / "eval.log")
finally:
    L.stop(base)
