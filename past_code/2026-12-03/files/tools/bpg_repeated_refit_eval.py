#!/usr/bin/env python
"""Repeated play, step 2: refit the seller model on repeated-game games so that it learns the walk-away risk
of opening close to the seller's cost (which the planner does once the belief has sharpened across episodes).

  1. collect: tempered BPG (alpha=0.25) plays 64 TRAINING items x 20 episodes, buyer-only memory (Rb: the
     seller starts every episode fresh, matching the seller model's assumption of a fixed seller);
  2. refit: tools/bpg_refit_for_seller.py on the original fit data + these games (x2)
     -> checkpoints/bpg/simple_first128_v2b_rep (variant bpgF_dt_rep);
  3. test: R on first-128 items 32-127 (96 items), tempered BPG with the current vs the refitted seller model,
     in the same run (paired).  GPUs 0-1, one server.
"""
import os, shutil, sys
from pathlib import Path
os.environ.setdefault("BPG_RL_GPUS", "0,1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

out = L.ROOT / "runs/os_repeated_refit"
(out / "collect").mkdir(parents=True, exist_ok=True)
srv = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", 8004, 32768, 0.90, out / "vllm_base.log", max_seqs=128)
env = {"OMP_NUM_THREADS": "1"}
common = ["--decay", 1.0, "--alpha", 0.25, "--workers", 96]
try:
    L.sh([L.PY, "tools/os_repeated_simple.py", "--arms", "bpg_decay", "--settings", "Rb", "--scenarios", L.TRAIN,
          "--item-offset", 0, "--items", 64, "--out", "runs/os_repeated_refit/collect", *common], env=env, log=out / "collect.log")
    ep_dir = out / "collect" / "episodes"
    ep_dir.mkdir(exist_ok=True)
    shutil.copy(out / "collect" / "bpg_decay_Rb.jsonl", ep_dir / "bpg_decay_Rb_episodes.jsonl")
    L.sh([L.PY, "tools/bpg_refit_for_seller.py", "--new-seller-runs", ep_dir, "--weight", 2,
          "--out", "checkpoints/bpg/simple_first128_v2b_rep"], env=env, log=out / "refit.log")
    L.sh([L.PY, "tools/os_repeated_simple.py", "--arms", "bpg_decay,bpg_decay_rep", "--settings", "R",
          "--item-offset", 32, "--items", 96, "--out", "runs/os_repeated_refit/test", *common], env=env, log=out / "test.log")
finally:
    L.stop(srv)
