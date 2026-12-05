#!/usr/bin/env python
"""Evaluate a policy checkpoint on the paper-aligned test protocol (first-128 x 4, redaction on).

Base model (seller / generator / evidence extractor) and the policy are co-hosted on
GPUs 0-1 (ports 8014 / 8020) so this can run while the RL loop uses GPUs 2-3 on its
own ports.  Buyer temperature 1.0 as in the RLVR paper's evaluation protocol.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="merged policy model dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--persona", default="neutral", choices=["neutral", "begging", "insulting", "unyielding"],
                    help="seller persona (RLVR paper's generalisation test)")
    args = ap.parse_args()
    out = L.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8014, 10240, 0.46, f"{out}_vllm_base.log")
    try:
        pol = L.serve(args.policy, "policy", 8020, 2048, 0.92, f"{out}_vllm_policy.log", eager=True)
    except BaseException:
        L.stop(base)
        raise
    spec = "openai@http://127.0.0.1:8014/v1:Qwen3-30B-A3B-Instruct-2507-base"
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
           "NEGOTIATION_BPG_CACHE": f"{out}_llm_cache.jsonl", "NEGOTIATION_BPG_MODEL": spec,
           "BPG_POLICY_ENDPOINT": "http://127.0.0.1:8020/v1/chat/completions", "BPG_POLICY_MODEL": "policy",
           "BPG_POLICY_TEMPERATURE": str(args.temperature)}
    try:
        L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", spec, "--seller-model", spec, "--buyer-variants", "bpgF_policy",
              "--num-test-instances", 128, "--rollouts-per-instance", args.rollouts, "--max-turns", 6,
              "--buyer-temperature", 1.0, "--seller-temperature", 0.7, "--max-tokens", 4000, "--scenarios-jsonl", TEST,
              "--require-scenarios-jsonl", "--redact-private-thought", "--concurrency", 48, "--seed", 20260929,
              "--seller-persona", args.persona, "--output-dir", out], env=env, log=f"{out}.log")
    finally:
        L.stop(pol)
        L.stop(base)


if __name__ == "__main__":
    main()
