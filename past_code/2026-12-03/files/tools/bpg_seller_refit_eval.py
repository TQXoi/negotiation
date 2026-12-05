#!/usr/bin/env python
"""Seller shift, step 2: adapt BPG to each new seller persona with a few games, then re-test.

Per persona (begging / insulting / unyielding):
  1. collect: bpgF_dt (fitted on the neutral seller) plays 64 training items x 2 against the persona;
  2. refit: tools/bpg_refit_for_seller.py (seller model + language calibration, new games x20);
  3. test: first-128 x 4 against the persona, bpgF_dt (old model) and bpgS_<persona>_dt (refitted)
     in the same run, so the comparison is paired and free of run-to-run drift.
GPUs 0-1, one base server.
"""
import os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
PERSONAS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["begging", "insulting", "unyielding"]
out = L.ROOT / "runs/bpg/seller_refit"
out.mkdir(parents=True, exist_ok=True)
env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
       "NEGOTIATION_BPG_CACHE": str(out / "llm_cache.jsonl")}
common = ["--buyer-model", L.BASE_SPEC, "--seller-model", L.BASE_SPEC, "--max-turns", 6, "--buyer-temperature", 1.0,
          "--seller-temperature", 0.7, "--max-tokens", 4000, "--require-scenarios-jsonl", "--redact-private-thought",
          "--concurrency", 48]
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.90, out / "vllm_base.log")
try:
    for p in PERSONAS:
        coll = out / p / "collect"
        L.sh([L.PY, "Simple_Env/eval.py", *common, "--buyer-variants", "bpgF_dt", "--seller-persona", p,
              "--num-test-instances", 64, "--rollouts-per-instance", 2, "--scenarios-jsonl", L.TRAIN,
              "--seed", 20261001, "--output-dir", coll], env={**env, "BPG_RANDOM_SEEDS": "1"}, log=f"{coll}.log")
        L.sh([L.PY, "tools/bpg_refit_for_seller.py", "--new-seller-runs", coll,
              "--out", f"checkpoints/bpg/simple_first128_v2b_{p}"], env=env, log=out / p / "refit.log")
        L.sh([L.PY, "Simple_Env/eval.py", *common, "--buyer-variants", f"bpgF_dt,bpgS_{p}_dt", "--seller-persona", p,
              "--num-test-instances", 128, "--rollouts-per-instance", 4, "--scenarios-jsonl", TEST,
              "--seed", 20260929, "--output-dir", out / p / "test"], env=env, log=out / p / "test.log")
finally:
    L.stop(base)
