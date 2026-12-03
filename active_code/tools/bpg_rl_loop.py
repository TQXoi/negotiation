#!/usr/bin/env python
"""GRPO loop for the BPG policy planner on Simple_Env training items (paper-aligned split).

Per iteration k (policy_k = base + adapter_k, merged for serving):
  1. serve policy_k (port 8010) and the base model (seller, generator, evidence
     extractor; port 8004) together on GPUs 2-3 at ~44% memory each;
  2. rollouts: 64 training items x 8 rollouts with the policy planner sampling at T=1.0;
  3. stop the policy server; group-normalised advantages -> weighted rows;
  4. stop both servers; train adapter_{k+1} from adapter_k on GPUs 2-3 (one pass, lr 2e-5, KL 0);
  5. merge adapter_{k+1} into the base weights for serving.
Items rotate through the 802-item training pool; the first-128 test items are never used.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = "/work5/qixint/miniconda3/envs/research/bin/python"
VLLM = "/work5/qixint/venvs/vllm-cu124/bin/python"
BASE = "/work5/qixint/models/Qwen3-30B-A3B-Instruct-2507"
TRAIN = "Simple_Env/research_splits/amazonhistoryprice_train802_first128complement_budget0.8.jsonl"
BASE_SPEC = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"


def sh(cmd, env=None, log=None):
    print(f"$ {' '.join(map(str, cmd))[:300]}", flush=True)
    with open(log, "a") if log else open(os.devnull, "w") as fh:
        r = subprocess.run(list(map(str, cmd)), cwd=ROOT, env={**os.environ, **(env or {})},
                           stdout=fh if log else None, stderr=subprocess.STDOUT if log else None)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {cmd[:4]}")


GPUS = os.environ.get("BPG_RL_GPUS", "2,3")


def serve(model_dir, name, port, max_len, util, log, eager=False, max_seqs=48, tp=2):
    """Base (seller/generator/extractor) and policy are co-hosted on the same two GPUs at ~44% each."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": GPUS}
    proc = subprocess.Popen([VLLM, "-m", "vllm.entrypoints.openai.api_server", "--model", str(model_dir),
                             "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port),
                             "--tensor-parallel-size", str(tp), "--max-model-len", str(max_len),
                             "--gpu-memory-utilization", str(util), "--max-num-seqs", str(max_seqs)]
                            + (["--enforce-eager"] if eager else []),
                            env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    import urllib.request
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise SystemExit(f"{name} server died; see {log}")
            time.sleep(10)
    raise SystemExit(f"{name} server did not come up")


def serve_pair(policy_dir, work, k):
    base = serve(BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 10240, 0.46, work / f"vllm_base_it{k}.log")
    try:
        pol = serve(policy_dir, "policy", 8010, 2048, 0.92, work / f"vllm_policy_it{k}.log", eager=True)  # cumulative: vLLM 0.8 counts the other server's memory
    except BaseException:
        stop(base)                                      # never leave an orphaned server behind
        raise
    return [base, pol]


def stop(proc):
    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    proc.wait(timeout=120)
    time.sleep(10)


def rollouts(out_dir, n_items, rollouts, offset, scen, temperature, seed, cache):
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
           "NEGOTIATION_BPG_CACHE": str(cache), "BPG_POLICY_ENDPOINT": "http://127.0.0.1:8010/v1/chat/completions",
           "BPG_POLICY_MODEL": "policy", "BPG_POLICY_TEMPERATURE": str(temperature), "BPG_RANDOM_SEEDS": "1",
           "BPG_POLICY_EXPLORE_SIGMA": os.environ.get("BPG_POLICY_EXPLORE_SIGMA", "0.08")}
    sh([PY, "Simple_Env/eval.py", "--buyer-model", BASE_SPEC, "--seller-model", BASE_SPEC,
        "--buyer-variants", "bpgF_policy", "--num-test-instances", n_items, "--scenario-offset", offset,
        "--rollouts-per-instance", rollouts, "--max-turns", 6, "--buyer-temperature", 1.0,
        "--seller-temperature", 0.7, "--max-tokens", 4000, "--scenarios-jsonl", scen, "--require-scenarios-jsonl",
        "--redact-private-thought", "--concurrency", 48, "--seed", seed, "--output-dir", out_dir],
       env=env, log=f"{out_dir}.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/bpg/rl/grpo")
    ap.add_argument("--adapters", default="checkpoints/bpg/rl_policy")
    ap.add_argument("--models", default="/work5/qixint/models/bpg_rl_policy")
    ap.add_argument("--start", type=int, default=0, help="iteration whose adapter/merged model already exist")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--items", type=int, default=64)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()
    work, adapters, models = ROOT / args.work, ROOT / args.adapters, Path(args.models)
    work.mkdir(parents=True, exist_ok=True)
    metrics = work / "metrics.jsonl"
    for k in range(args.start, args.start + args.iters):
        t0 = time.time()
        merged = models / f"it{k}"
        out = work / f"it{k}_rollouts"
        offset = (k * args.items) % 802
        ep_file = out / "bpgF_policy_episodes.jsonl"
        done = sum(1 for _ in open(ep_file)) if ep_file.exists() else 0
        if done >= args.items * args.rollouts:
            print(f"iteration {k}: {done} rollouts already on disk, skipping collection", flush=True)
        else:
            procs = serve_pair(merged, work, k)
            try:
                rollouts(out, args.items, args.rollouts, offset, TRAIN, 1.0, 20261200 + k, work / "llm_cache.jsonl")
            finally:
                for p in procs:
                    stop(p)
        data = work / f"it{k}_grpo.jsonl"
        sh([PY, "tools/bpg_rl_build_dataset.py", "--mode", "grpo", "--run", out, "--variant", "bpgF_policy",
            "--out", data], log=work / f"it{k}_build.log")
        stats = json.loads(open(work / f"it{k}_build.log").read().strip().splitlines()[-1])
        sh([PY, "tools/train_lora_pg.py", "--model", BASE, "--init-adapter", adapters / f"it{k}",
            "--train-file", data, "--output-dir", adapters / f"it{k + 1}", "--lr", args.lr, "--epochs", 1,
            "--batch-size", 8, "--grad-accum", 2, "--gradient-checkpointing"],
           env={"CUDA_VISIBLE_DEVICES": GPUS}, log=work / f"it{k}_train.log")
        sh([PY, "tools/merge_attn_lora_safetensors.py", "--base-model", BASE, "--adapter", adapters / f"it{k + 1}",
            "--output-dir", models / f"it{k + 1}"], log=work / f"it{k}_merge.log")
        if k >= 1 and (models / f"it{k - 1}").exists() and k - 1 != 0:
            shutil.rmtree(models / f"it{k - 1}")           # keep the distilled start and the latest two
        rec = {"iter": k, "offset": offset, **stats, "minutes": round((time.time() - t0) / 60, 1)}
        with metrics.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
