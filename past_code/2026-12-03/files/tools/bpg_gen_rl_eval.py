#!/usr/bin/env python
"""Test-set evaluation of an RL-trained generator (first-128, paper protocol), GPUs 0-1.

(a) end to end, first-128 x 4: DT planner + full belief with the zero-shot gen_firm generator
    (bpgF_dt, re-run in the same session) vs the trained generator (bpgF_dt_genrl);
(b) same-price test on first-128 states: minimal / zero-shot gen_firm / trained generator,
    4 seller samples per (state, variant).
"""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
ap = argparse.ArgumentParser()
ap.add_argument("--generator", required=True, help="merged generator model dir")
ap.add_argument("--out", required=True)
ap.add_argument("--skip-e2e", action="store_true")
args = ap.parse_args()
out = L.ROOT / args.out
out.mkdir(parents=True, exist_ok=True)
spec = "openai@http://127.0.0.1:8010/v1:genpol_eval"
env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
       "BPG_GEN_SPEC": spec, "BPG_GEN_CACHE": str(out / "gen_cache.jsonl"),
       "NEGOTIATION_BPG_CACHE": str(out / "llm_cache.jsonl")}
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.46, out / "vllm_base.log")
try:
    gen = L.serve(args.generator, "genpol_eval", 8010, 4096, 0.92, out / "vllm_gen.log", eager=True)
except BaseException:
    L.stop(base); raise
try:
    if not args.skip_e2e:
        L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", L.BASE_SPEC, "--seller-model", L.BASE_SPEC,
              "--buyer-variants", "bpgF_dt,bpgF_dt_genrl", "--num-test-instances", 128, "--rollouts-per-instance", 4,
              "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7, "--max-tokens", 4000,
              "--scenarios-jsonl", TEST, "--require-scenarios-jsonl", "--redact-private-thought",
              "--concurrency", 48, "--seed", 20260929, "--output-dir", out / "e2e"], env=env, log=out / "e2e.log")
    L.sh([L.PY, "tools/bpg_language_counterfactual.py", "--source", "runs/bpg/paper_aligned_first128x4",
          "--split", TEST, "--n-states", 300, "--samples", 4, "--variants", "minimal,gen_firm,genrl",
          "--policy-spec", spec, "--out", out / "same_price"], env=env, log=out / "same_price.log")
finally:
    L.stop(gen); L.stop(base)
