#!/usr/bin/env python
"""Test-set evaluation of a monolithic RL checkpoint (first-128 x 4, paper protocol), GPUs 0-1."""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
out = L.ROOT / args.out
out.parent.mkdir(parents=True, exist_ok=True)
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.46, f"{out}_vllm_base.log")
try:
    pol = L.serve(args.policy, "policy", 8010, 8192, 0.92, f"{out}_vllm_policy.log", eager=True)
except BaseException:
    L.stop(base); raise
try:
    L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", "openai@http://127.0.0.1:8010/v1:policy", "--seller-model", L.BASE_SPEC,
          "--buyer-variants", "rlvr_paper_untrained_novalidator", "--num-test-instances", 128, "--rollouts-per-instance", 4,
          "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7, "--max-tokens", 4000,
          "--scenarios-jsonl", "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl",
          "--require-scenarios-jsonl", "--redact-private-thought", "--concurrency", 48, "--seed", 20260929,
          "--output-dir", out], env={"OMP_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy"}, log=f"{out}.log")
finally:
    L.stop(pol); L.stop(base)
