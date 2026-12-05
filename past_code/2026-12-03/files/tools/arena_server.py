#!/usr/bin/env python
"""Keep Qwen3-30B-A3B served on BPG_RL_GPUS (default GPU 1) at --port until this process gets SIGTERM, then stop it.
Prints "ready" once the server answers.  Used by runs/arena_repeated/orchestrate.sh."""
import argparse
import os
import signal
import sys
from pathlib import Path

os.environ.setdefault("BPG_RL_GPUS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpg_rl_loop as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8005)
ap.add_argument("--log", default="runs/arena_repeated/vllm_arena.log")
a = ap.parse_args()
srv = L.serve(L.BASE, "Qwen3-30B-A3B-Instruct-2507-base", a.port, 32768, 0.90, L.ROOT / a.log, max_seqs=128,
              tp=len(L.GPUS.split(",")))
print("ready", flush=True)


def stop(*_):
    L.stop(srv)
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
srv.wait()
