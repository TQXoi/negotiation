#!/usr/bin/env python
"""Seller shift on Simple_Env: does the BPG buyer, fitted on games against the neutral seller, still work
when the seller changes?  (RLVR paper protocol: first-128 x 4, the paper's seller personas.)

Every BPG component (prior, seller-response model, language calibration) was fitted on games against the
neutral Qwen3-30B-A3B seller.  Arms, per persona:
  bpgF_dt                            DT planner, belief updated in-game (the fitted model is kept fixed)
  bpgF_dt_frozen                     same planner, belief frozen at the opening guess
  rlvr_paper_untrained_novalidator   the paper's untrained prompt (reference; not run for neutral, which exists)
If the fitted model stops matching the seller, in-game updating is the only thing that can adapt, so
bpgF_dt - bpgF_dt_frozen is the quantity of interest.  Reference (RLVR paper, trained 30B): neutral 0.766,
begging 0.695, insulting 0.499, unyielding 0.117.  GPUs 0-1, one base server.
"""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
ap = argparse.ArgumentParser()
ap.add_argument("--personas", default="begging,insulting,unyielding,neutral")
ap.add_argument("--out", default="runs/bpg/seller_shift")
args = ap.parse_args()
out = L.ROOT / args.out
out.mkdir(parents=True, exist_ok=True)
env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
       "NEGOTIATION_BPG_CACHE": str(out / "llm_cache.jsonl")}
base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.90, out / "vllm_base.log")
try:
    for persona in args.personas.split(","):
        variants = "bpgF_dt,bpgF_dt_frozen" + ("" if persona == "neutral" else ",rlvr_paper_untrained_novalidator")
        L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", L.BASE_SPEC, "--seller-model", L.BASE_SPEC,
              "--buyer-variants", variants, "--seller-persona", persona, "--num-test-instances", 128,
              "--rollouts-per-instance", 4, "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7,
              "--max-tokens", 4000, "--scenarios-jsonl", TEST, "--require-scenarios-jsonl", "--redact-private-thought",
              "--concurrency", 48, "--seed", 20260929, "--output-dir", out / persona], env=env, log=out / f"{persona}.log")
finally:
    L.stop(base)
