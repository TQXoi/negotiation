#!/usr/bin/env python
"""GRPO for the BPG generator on Simple_Env training items, price locked.

System: DT planner + full belief (first-128-complement artifacts) + generator with the
gen_firm prompt; only the generator's weights are trained (attention-only LoRA r16 on
Qwen3-30B-A3B, starting from the base model = the zero-shot gen_firm generator).

Per iteration k:
  1. serve the base model (seller, belief extractor; port 8004) and generator_k (port 8010);
     generator_0 is the base model itself;
  2. rollouts: 64 training items (offset 64k, the item order of the planner RL) x 2, deployed
     settings (generator T=0.7 with check_talk retries) -> the on-policy OFFER states;
  3. rewards (tools/bpg_gen_rl_rewards.py): up to 256 states x K=8 talks (T=1.0) x M=2 seller
     replies, critic re-fitted on all on-policy episodes so far;
  4. stop both servers; train adapter_{k+1} from adapter_k (effective batch 32, lr 1e-5, KL 0);
  5. merge for serving; keep only the newest merged generator.
First-128 test items are never used.  GPUs 0-1 only (training on 1,0: GPU 0 has an ECC fault).
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

VARIANT = "bpgF_dt_genrl"
DISTILL = "runs/bpg/rl/distill_train256x2/bpgF_dt_distill_episodes.jsonl"   # DT + gen_firm on training items


def gen_spec(k):
    return L.BASE_SPEC if k == 0 else f"openai@http://127.0.0.1:8010/v1:genpol_it{k}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/bpg/gen_rl")
    ap.add_argument("--adapters", default="checkpoints/bpg/gen_rl")
    ap.add_argument("--models", default="/work5/qixint/models/bpg_gen_rl")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--items", type=int, default=64)
    ap.add_argument("--rollouts", type=int, default=2)
    ap.add_argument("--max-states", type=int, default=256)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()
    work, adapters, models = L.ROOT / args.work, L.ROOT / args.adapters, Path(args.models)
    work.mkdir(parents=True, exist_ok=True); models.mkdir(parents=True, exist_ok=True)
    for k in range(args.start, args.start + args.iters):
        t0 = time.time()
        out = work / f"it{k}_rollouts"
        data = work / f"it{k}_grpo.jsonl"
        ep_file = out / f"{VARIANT}_episodes.jsonl"
        done = sum(1 for _ in open(ep_file)) if ep_file.exists() else 0
        need_rollouts = done < 0.95 * args.items * args.rollouts
        if need_rollouts or not data.exists():
            procs = [L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.46, work / f"vllm_base_it{k}.log")]
            try:
                if k > 0:
                    procs.append(L.serve(models / f"it{k}", f"genpol_it{k}", 8010, 4096, 0.92,
                                         work / f"vllm_gen_it{k}.log", eager=True))
                env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                       "OPENAI_API_KEY": "dummy", "BPG_RANDOM_SEEDS": "1", "BPG_GEN_SPEC": gen_spec(k),
                       "BPG_GEN_CACHE": str(work / "gen_cache.jsonl"), "NEGOTIATION_BPG_CACHE": str(work / "llm_cache.jsonl")}
                if need_rollouts:
                    L.sh([L.PY, "Simple_Env/eval.py", "--buyer-model", L.BASE_SPEC, "--seller-model", L.BASE_SPEC,
                          "--buyer-variants", VARIANT, "--num-test-instances", args.items,
                          "--scenario-offset", (k * args.items) % 802, "--rollouts-per-instance", args.rollouts,
                          "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7,
                          "--max-tokens", 4000, "--scenarios-jsonl", L.TRAIN, "--require-scenarios-jsonl",
                          "--redact-private-thought", "--concurrency", 48, "--seed", 20261300 + k,
                          "--output-dir", out], env=env, log=f"{out}.log")
                critic_runs = [DISTILL] + sorted(glob.glob(str(work / f"it*_rollouts/{VARIANT}_episodes.jsonl")))
                L.sh([L.PY, "tools/bpg_gen_rl_rewards.py", "--runs", out, "--variant", VARIANT,
                      "--critic-runs", *critic_runs, "--gen-spec", gen_spec(k), "--k", args.k, "--m", args.m,
                      "--max-states", args.max_states, "--seed", k, "--out", data],
                     env=env, log=work / f"it{k}_rewards.log")
            finally:
                for p in procs:
                    L.stop(p)
        stats = json.loads(open(work / f"it{k}_rewards.log").read().strip().splitlines()[-1])
        cmd = [L.PY, "tools/train_lora_pg.py", "--model", L.BASE, "--train-file", data,
               "--output-dir", adapters / f"it{k + 1}", "--lr", args.lr, "--epochs", 1, "--batch-size", 4,
               "--grad-accum", 8, "--max-seq-len", 2048, "--gradient-checkpointing"]
        if k > 0:
            cmd += ["--init-adapter", adapters / f"it{k}"]
        L.sh(cmd, env={"CUDA_VISIBLE_DEVICES": os.environ.get("GEN_TRAIN_GPUS", "1,0"),
                       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, log=work / f"it{k}_train.log")
        L.sh([L.PY, "tools/merge_attn_lora_safetensors.py", "--base-model", L.BASE, "--adapter", adapters / f"it{k + 1}",
              "--output-dir", models / f"it{k + 1}"], log=work / f"it{k}_merge.log")
        if k >= 1 and (models / f"it{k}").exists():
            shutil.rmtree(models / f"it{k}")                    # keep only the newest merged generator
        rec = {"iter": k, **stats, "minutes": round((time.time() - t0) / 60, 1)}
        with (work / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
