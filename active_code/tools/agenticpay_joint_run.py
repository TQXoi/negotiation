#!/usr/bin/env python
"""AgenticPay (paper version 1a347cf, Qwen3-14B, thinking off): buyer-level joint belief + planner over all sellers.

Design and pre-registered criteria: docs/shared/2026-10-03_AgenticPay联合belief-planner_设计_CN.md.
Arms (BPG v1 artifacts, the 56 tasks with several sellers per buyer):
  full           per-thread BPG as before (fresh baseline in the same run)
  joint          joint belief over the buyer's sellers + joint planner + truthful competitive pressure in the message
  joint_nolever  the same without citing other sellers' prices (separates the planner from the language lever)
  joint_indep    joint planner and message, but per-thread beliefs (separates the shared-level belief from the planner)
Qwen3-14B served on GPU 1 (BPG_RL_GPUS), stopped at the end.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

MULTI_SELLER = "only_multi_seller/,multi_products_multi_seller/,multi_buyer_multi_seller/"
V1, V2 = "checkpoints/bpg/agenticpay_paper_v1", "checkpoints/bpg/agenticpay_paper_v2"
#: arm -> (BPG_AP_MODE, seller-model artifacts).  2026-10-03 follow-up (docs/shared/2026-10-03_AgenticPay联合_安全下限与重拟合_设计_CN.md):
#: joint_safe adds the safety floor; *_refit use the v2 seller model (response dynamics refitted on the joint runs).
ARMS = {"full": ("full", V1), "joint": ("joint", V1), "joint_nolever": ("joint_nolever", V1),
        "joint_indep": ("joint_indep", V1), "joint_safe": ("joint_safe", V1), "joint_refit": ("joint", V2),
        "joint_safe_refit": ("joint_safe", V2),
        # E4 (docs/shared/2026-10-07_E1E4_设计_CN.md): pressure-dependent ask-below-minimum hazard in the belief
        "joint_refit_hazard": ("joint_hazard", V2), "joint_refit_hazard_safe": ("joint_safe_hazard", V2)}

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="full,joint,joint_nolever,joint_indep")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--tasks", default=MULTI_SELLER)
ap.add_argument("--workers", type=int, default=16)
ap.add_argument("--out-root", default="runs/agenticpay_paper/joint")
a = ap.parse_args()

root = L.ROOT / a.out_root
root.mkdir(parents=True, exist_ok=True)
srv = L.serve("/work5/qixint/models/Qwen3-14B", "Qwen3-14B", 8006, 40960, 0.90, root / "vllm_14b.log",
              max_seqs=128, tp=len(L.GPUS.split(",")))
try:
    for rep in range(1, a.reps + 1):
        for arm in a.arms.split(","):
            mode, art = ARMS[arm]
            out = root / f"{arm}_rep{rep}"
            out.mkdir(parents=True, exist_ok=True)
            env = {"OMP_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy", "BPG_AP_MODE": mode,
                   "BPG_AP_ARTIFACTS": art, "BPG_AP_DECISIONS": str(out / "decisions.jsonl")}
            L.sh([L.PY, "tools/agenticpay_paper_repro.py", "--served-model", "Qwen3-14B", "--label",
                  f"BPG-{arm}-rep{rep}", "--endpoint", "http://127.0.0.1:8006/v1/chat/completions",
                  "--thinking", "off", "--buyer-impl", "bpg", "--tasks", a.tasks, "--workers", a.workers,
                  "--out", out], env=env, log=f"{out}.log")
finally:
    L.stop(srv)
