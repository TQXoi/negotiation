#!/usr/bin/env python
"""AgenticPay seller shift: the seller becomes Qwen3-30B-A3B-Instruct-2507 (buyers and the BPG generator stay
on Qwen3-14B, thinking off; temperature 0, seed 0; paper version 1a347cf; 111 tasks).

  native          upstream Qwen3-14B buyer (also provides traces of the new seller for the refit)
  bpg_v1_full     BPG with the seller model fitted on the Qwen3-14B seller (no adaptation)
  bpg_v1_frozen   same, belief frozen at the prior
  bpg_refit_full  BPG with a seller model refitted on the native traces against the new seller
                  (leave-one-scenario-out, as for v0)
Both models co-hosted on GPUs 0-1: Qwen3-14B (port 8006, 0.35) and Qwen3-30B-A3B (port 8004, cumulative 0.92).
"""
import os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

root = L.ROOT / "runs/agenticpay_paper/seller30b"
root.mkdir(parents=True, exist_ok=True)
b14 = L.serve("/work5/qixint/models/Qwen3-14B", "Qwen3-14B", 8006, 40960, 0.35, root / "vllm_14b.log")
try:
    s30 = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507", 8004, 32768, 0.92, root / "vllm_30b.log", eager=True)
except BaseException:
    L.stop(b14); raise
REFIT = "checkpoints/bpg/agenticpay_seller30b"


def run(name, impl, mode=None, artifacts=None):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    env = {"OMP_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy"}
    if impl == "bpg":
        env.update({"BPG_AP_MODE": mode, "BPG_AP_ARTIFACTS": artifacts, "BPG_AP_DECISIONS": str(out / "decisions.jsonl")})
    L.sh([L.PY, "tools/agenticpay_paper_repro.py", "--served-model", "Qwen3-14B", "--label", f"seller30b-{name}",
          "--endpoint", "http://127.0.0.1:8006/v1/chat/completions", "--thinking", "off", "--buyer-impl", impl,
          "--seller-endpoint", "http://127.0.0.1:8004/v1/chat/completions",
          "--seller-served-model", "Qwen3-30B-A3B-Instruct-2507", "--workers", 16, "--out", out],
         env=env, log=f"{out}.log")


try:
    run("native", "native")
    run("bpg_v1_full", "bpg", "full", "checkpoints/bpg/agenticpay_paper_v1")
    run("bpg_v1_frozen", "bpg", "frozen", "checkpoints/bpg/agenticpay_paper_v1")
    L.sh([L.PY, "tools/fit_agenticpay_seller_model.py", "--traces", root / "native/traces", "--out", REFIT],
         log=root / "refit.log")
    run("bpg_refit_full", "bpg", "full", REFIT)
finally:
    L.stop(s30)
    L.stop(b14)
