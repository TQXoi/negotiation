#!/usr/bin/env python
"""Reader + per-turn calibration on Simple_Env: fit on validation items, then the online test (one GPU).

Design and pre-registered criteria: docs/shared/2026-10-09_读话模块与后期校准_设计_CN.md.
  1. serve Qwen3-30B-A3B on BPG_RL_GPUS (one GPU)
  2. tools/bpg_reader_calibration_fit.py extract,fit,report  (the reader refit -- stage "probe" -- runs on CPU beforehand)
  3. first-128 x 4 = 512 games per arm, neutral seller: bpgF_dt, bpgF_dt_reader, bpgF_dt_cal, bpgF_dt_reader_cal
  4. stop the server
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
ARMS = "bpgF_dt,bpgF_dt_reader,bpgF_dt_cal,bpgF_dt_reader_cal"
out = L.ROOT / "runs/bpg/reader_cal"
out.mkdir(parents=True, exist_ok=True)
env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
       "NEGOTIATION_BPG_CACHE": str(out / "online_llm_cache.jsonl")}
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.90, out / "vllm_base.log",
               max_seqs=128, tp=len(L.GPUS.split(",")))
try:
    L.sh([L.PY, "tools/bpg_reader_calibration_fit.py", "--stages", "extract,fit,report"], env=env, log=out / "fit.log")
    L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", L.BASE_SPEC, "--seller-model", L.BASE_SPEC,
          "--buyer-variants", ARMS, "--num-test-instances", 128, "--rollouts-per-instance", 4,
          "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7, "--max-tokens", 4000,
          "--scenarios-jsonl", TEST, "--require-scenarios-jsonl", "--redact-private-thought", "--concurrency", 64,
          "--seed", 20260929, "--output-dir", out / "online"], env=env, log=out / "eval.log")
finally:
    L.stop(base)
