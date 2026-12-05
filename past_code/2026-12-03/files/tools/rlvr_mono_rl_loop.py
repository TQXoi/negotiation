#!/usr/bin/env python
"""Equal-budget control for C3: RLVR-style end-to-end RL of a monolithic LLM buyer.

Same budget and recipe as the BPG planner run (docs/simple/2026-09-29_BPG_RL_planner_GRPO结果_CN.md):
9 iterations x 64 training items x 8 rollouts = 4,608 episodes (BPG: 512 distillation episodes
+ 8 x 512), the same item order, seller, protocol, LoRA (attention-only r=16), lr 1e-5, effective
batch 16, one epoch (~90 minibatch steps) per iteration, KL 0, episode-normalised group advantages.  The only
difference is what is trained: here the whole buyer (paper prompt -> Thought/Talk/Action),
starting from the untrained Qwen3-30B-A3B-Instruct-2507.

GPUs 0-1 only: seller (base) and policy are co-hosted during rollouts, both stopped for training.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

VARIANT = "rlvr_paper_untrained_novalidator"
POLICY_SPEC = "openai@http://127.0.0.1:8010/v1:policy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/rlvr_mono/grpo")
    ap.add_argument("--adapters", default="checkpoints/rlvr_mono")
    ap.add_argument("--models", default="/work5/qixint/models/rlvr_mono")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--iters", type=int, default=9)
    ap.add_argument("--items", type=int, default=64)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()
    work, adapters, models = L.ROOT / args.work, L.ROOT / args.adapters, Path(args.models)
    work.mkdir(parents=True, exist_ok=True); models.mkdir(parents=True, exist_ok=True)
    for k in range(args.start, args.start + args.iters):
        t0 = time.time()
        policy_dir = L.BASE if k == 0 else models / f"it{k}"
        out = work / f"it{k}_rollouts"
        offset = (k * args.items) % 802
        ep_file = out / f"{VARIANT}_episodes.jsonl"
        done = sum(1 for _ in open(ep_file)) if ep_file.exists() else 0
        if done < 0.95 * args.items * args.rollouts:     # a few failed episodes do not force a re-collection
            base = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.46, work / f"vllm_base_it{k}.log")
            try:
                pol = L.serve(policy_dir, "policy", 8010, 8192, 0.92, work / f"vllm_policy_it{k}.log", eager=True)
            except BaseException:
                L.stop(base)
                raise
            env = {"OMP_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy"}
            try:
                L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", POLICY_SPEC, "--seller-model", L.BASE_SPEC,
                      "--buyer-variants", VARIANT, "--num-test-instances", args.items, "--scenario-offset", offset,
                      "--rollouts-per-instance", args.rollouts, "--max-turns", 6, "--buyer-temperature", 1.0,
                      "--seller-temperature", 0.7, "--max-tokens", 4000, "--scenarios-jsonl", L.TRAIN,
                      "--require-scenarios-jsonl", "--redact-private-thought", "--concurrency", 48,
                      "--seed", 20261200 + k, "--output-dir", out], env=env, log=f"{out}.log")
            finally:
                L.stop(pol); L.stop(base)
        data = work / f"it{k}_grpo.jsonl"
        L.sh([L.PY, "tools/rlvr_mono_build_dataset.py", "--run", out, "--out", data], log=work / f"it{k}_build.log")
        stats = json.loads(open(work / f"it{k}_build.log").read().strip().splitlines()[-1])
        # Effective batch 16.  A smaller micro-batch gives identical optimizer batches (the row
        # permutation does not depend on the micro-batch size), only lower activation memory.
        micro = int(os.environ.get("RLVR_TRAIN_MICRO", "4"))
        cmd = [L.PY, "tools/train_lora_pg.py", "--model", L.BASE, "--train-file", data,
               "--output-dir", adapters / f"it{k + 1}", "--lr", args.lr, "--epochs", 1, "--batch-size", micro,
               "--grad-accum", 16 // micro, "--max-seq-len", 2560, "--gradient-checkpointing"]
        if k > 0:
            cmd += ["--init-adapter", adapters / f"it{k}"]
        if os.environ.get("RLVR_TRAIN_MAX_MEMORY"):
            cmd += ["--max-memory", os.environ["RLVR_TRAIN_MAX_MEMORY"]]
        # Training may use other GPUs than the rollouts (GPU 0 developed an uncorrectable ECC
        # error that deterministically crashes training, see the infrastructure-traps doc).
        L.sh(cmd, env={"CUDA_VISIBLE_DEVICES": os.environ.get("RLVR_TRAIN_GPUS", L.GPUS),
                      "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, log=work / f"it{k}_train.log")
        L.sh([L.PY, "tools/merge_attn_lora_safetensors.py", "--base-model", L.BASE, "--adapter", adapters / f"it{k + 1}",
              "--output-dir", models / f"it{k + 1}"], log=work / f"it{k}_merge.log")
        if k >= 1 and (models / f"it{k}").exists():
            shutil.rmtree(models / f"it{k}")                    # keep only the newest merged policy
        rec = {"iter": k, "offset": offset, **stats, "minutes": round((time.time() - t0) / 60, 1)}
        with (work / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
