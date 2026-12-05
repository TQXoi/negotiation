#!/usr/bin/env python
"""AgenticPay (paper version 1a347cf, Qwen3-14B, thinking off): how much does the belief itself contribute?

Arms (BPG v1 seller model, all 111 tasks, same protocol as bpg_v1_full / bpg_v1_frozen):
  uniform_frozen  no prior knowledge of the seller's minimum, never updated
  uniform_full    flat prior, updated from the dialogue
  oracle          the true seller minimum (diagnostic upper bound; single-minimum tasks, others fall back to full)
Existing: full 74.7, frozen 75.1, meet_ask 47.4, native 38.7.  Qwen3-14B served on GPUs 0-1.
"""
import os, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

MODES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["oracle", "uniform_frozen", "uniform_full"]
out_root = L.ROOT / "runs/agenticpay_paper"
srv = L.serve("/work5/qixint/models/Qwen3-14B", "Qwen3-14B", 8006, 40960, 0.90, out_root / "vllm_14b_ablation.log")
try:
    for mode in MODES:
        out = out_root / f"bpg_v1_{mode}"
        env = {"OMP_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy", "BPG_AP_MODE": mode,
               "BPG_AP_ARTIFACTS": "checkpoints/bpg/agenticpay_paper_v1",
               "BPG_AP_DECISIONS": str(out / "decisions.jsonl")}
        out.mkdir(parents=True, exist_ok=True)
        L.sh([L.PY, "tools/agenticpay_paper_repro.py", "--served-model", "Qwen3-14B", "--label", f"BPG-v1-{mode}",
              "--endpoint", "http://127.0.0.1:8006/v1/chat/completions", "--thinking", "off", "--buyer-impl", "bpg",
              "--workers", 16, "--out", out], env=env, log=f"{out}.log")
finally:
    L.stop(srv)
