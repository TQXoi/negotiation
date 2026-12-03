#!/usr/bin/env python
"""Online trial of the expected-price BPG (T / T2) on Simple_Env first-128 (2026-11-23).

The user approved trying it in a real run ("跑完后尝试直接应用到真实实验里", 2026-11-23).
Same protocol as the main table (tools/classical_baselines_run.py): Qwen3-30B-A3B buyer-side LLM and
seller, first-128 x rollouts, 6 turns, buyer temperature 1.0, seller 0.7, redacted seller thought,
seed 20260929.  Arms run round-robin in one batch so they share server conditions.

Safety: one GPU, refuses GPUs 4 and 5 (GPU 5 is reserved by another session), checks the GPU is free,
claims runs/gpu_lock_<gpu>, serves on --port (default 8061, never 8051/8052), stops its own server and
releases the lock at the end, even on failure.
Update (user, 2026-11-23): "用 GPU5 跑吧，AgenticPay 那边在等 30B，你先跑着 14B" -> --model 14b --allow-gpu5 serves
Qwen3-14B (no-thinking chat template) on the 40GB GPU 5 for buyer-side LLM and seller alike.

Update (user, 2026-11-25): "目前 GPU0 上已经运行了 30B 模型，你能据此先跑上测试吗" -> --shared-server PORT:NAME sends all
calls to an already running server of the same weights (the selfplay-ceiling 30B on port 8052).  No GPU is claimed,
no server is started or stopped, no lock is taken.

Usage
  python tools/launch_threshold_online_20261123.py --gpu 0 --smoke          # 4 items x 1 rollout
  python tools/launch_threshold_online_20261123.py --gpu 0 --out runs/simple/threshold_online_20261123/r0
"""

from __future__ import annotations

import argparse
import time
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
DEFAULT_ARMS = "og_narrator_v2,bpgF_dt_reader,bpgT2_dt,bpgT_dt_costfloor,bpgLLM_led"   # T2, T_floor from replay r2; LLM-led (user 11/23)


def gpu_idle(gpu: int) -> bool:
    """Same rule as the AgenticPay session's launcher: no compute process, < 1000 MiB used, < 5% utilisation."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits",
                        "-i", str(gpu)], capture_output=True, text=True, check=True).stdout.strip()
    uuid, used, util = [x.strip() for x in q.split(",")]
    busy = {l.split(",")[0].strip() for l in subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.splitlines() if l.strip()}
    return uuid not in busy and int(used) < 1000 and int(util) < 5


def gpu_used_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def serve_14b(gpu: int, port: int, log: Path):
    """Qwen3-14B on one 40GB card; the chat template turns thinking off unless a request asks for it."""
    import time
    import urllib.request
    tmpl = ROOT / "runs/simple/threshold_online_20261123/qwen3_14b_nothink.jinja"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    proc = subprocess.Popen(["/work5/qixint/venvs/vllm-cu124/bin/python", "-m", "vllm.entrypoints.openai.api_server",
                             "--model", "/work5/qixint/models/Qwen3-14B", "--served-model-name", "Qwen3-14B",
                             "--chat-template", str(tmpl), "--host", "127.0.0.1", "--port", str(port),
                             "--tensor-parallel-size", "1", "--dtype", "bfloat16", "--max-model-len", "10240",
                             "--gpu-memory-utilization", "0.90", "--max-num-seqs", "64", "--disable-log-requests"],
                            env=env, stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return proc
        except Exception:
            if proc.poll() is not None:
                raise SystemExit(f"Qwen3-14B server died; see {log}")
            time.sleep(10)
    os.killpg(os.getpgid(proc.pid), 15)
    raise SystemExit("Qwen3-14B server did not come up")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None, help="use this GPU now (must be free)")
    ap.add_argument("--wait", default=None, help="comma list of 80GB GPUs to wait for, e.g. 0,1,2,3; first free wins")
    ap.add_argument("--min-idle", type=int, default=2,
                    help="with --wait: claim only when this many candidates are idle (2 = AgenticPay first; user set 1 later)")
    ap.add_argument("--model", choices=("30b", "14b"), default="30b")
    ap.add_argument("--allow-gpu5", action="store_true", help="user allowed GPU 5 for the 14B run (2026-11-23)")
    ap.add_argument("--port", type=int, default=8061)
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--items", type=int, default=128)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--out", default="runs/simple/threshold_online_20261123/r0")
    ap.add_argument("--smoke", action="store_true", help="4 items x 1 rollout into <out>_smoke")
    ap.add_argument("--smoke-then-full", action="store_true",
                    help="on one server: smoke (4 x 1) into <out>_smoke, check it, then the full run")
    ap.add_argument("--personas", default=None,
                    help="comma list of seller personas (neutral,begging,insulting,unyielding); each full run goes to "
                         "<out>/<persona>/online.  Default: the neutral seller into <out>/online as before (2026-11-24)")
    ap.add_argument("--shared-server", default=None,
                    help="PORT:SERVED_NAME of a running server of the same model to share (user, 2026-11-25); "
                         "no GPU, lock or server of our own")
    a = ap.parse_args()
    personas = [p for p in (a.personas or "").split(",") if p]
    for p_ in personas:
        if p_ not in ("neutral", "begging", "insulting", "unyielding"):
            raise SystemExit(f"unknown persona {p_}")
    shared = None
    if a.shared_server:
        port_s, shared = a.shared_server.split(":", 1)
        a.port, a.wait, a.gpu = int(port_s), None, -1
    if a.wait:
        cands = [int(g) for g in a.wait.split(",")]
        if any(g in (4, 5) for g in cands):
            raise SystemExit("GPU 4 is never used; GPU 5 is reserved by another session")
        print(f"waiting until at least {a.min_idle} of {cands} are idle", flush=True)
        while True:
            # AgenticPay has priority (user, 2026-11-23): claim only when >= 2 of the candidates are idle, and take the
            # highest-numbered one, leaving the lower one (the one the AgenticPay launcher picks first) for it.
            free = [g for g in cands if gpu_idle(g) and not (ROOT / f"runs/gpu_lock_{g}").exists()]
            if len(free) >= max(1, a.min_idle):
                time.sleep(60)                       # make sure they stay free (not a restart gap of someone else)
                free = [g for g in free if gpu_idle(g)]
                if len(free) >= max(1, a.min_idle):
                    a.gpu = max(free)
                    break
            time.sleep(120)
        print(f"claiming GPU {a.gpu} at {time.ctime()}", flush=True)
    if a.gpu is None:
        raise SystemExit("give --gpu or --wait")
    if shared is None and (a.gpu == 4 or (a.gpu == 5 and not a.allow_gpu5)):
        raise SystemExit("GPU 4 is never used; GPU 5 is reserved by another session")
    if shared is None and a.port in (8051, 8052):
        raise SystemExit("ports 8051/8052 belong to another session")
    if shared is None and not gpu_idle(a.gpu):
        raise SystemExit(f"GPU {a.gpu} is not idle ({gpu_used_mib(a.gpu)} MiB used or a process is on it)")
    if a.smoke:
        a.items, a.rollouts, a.out = 4, 1, a.out.rstrip("/") + "_smoke"
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    lock = ROOT / f"runs/gpu_lock_{a.gpu}" if shared is None else None
    if lock is not None:
        try:
            lock.mkdir()
        except FileExistsError:
            raise SystemExit(f"{lock} exists: another run holds GPU {a.gpu}")

    os.environ["BPG_RL_GPUS"] = str(max(a.gpu, 0))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"          # mixed A100/A800 box: make CUDA ids match nvidia-smi
    sys.path.insert(0, str(ROOT / "tools"))
    import bpg_rl_loop as L  # noqa: E402  (reads BPG_RL_GPUS at import)

    name = shared or ("Qwen3-30B-A3B-Instruct-2507-base" if a.model == "30b" else "Qwen3-14B")
    spec = f"openai@http://127.0.0.1:{a.port}/v1:{name}"
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENAI_API_KEY": "dummy",
           "NEGOTIATION_BPG_MODEL": spec, "NEGOTIATION_BPG_CACHE": str(out / "online_llm_cache.jsonl")}
    server = None
    try:
        if shared is not None:
            print(f"sharing the running server on port {a.port} ({name}) {time.ctime()}", flush=True)
        elif a.model == "30b":
            server = L.serve(L.BASE, name, a.port, 10240, 0.90, out / "vllm.log", max_seqs=128, tp=1)
        else:
            server = serve_14b(a.gpu, a.port, out / "vllm.log")
        def run(items, rollouts, odir, persona="neutral"):
            odir.mkdir(parents=True, exist_ok=True)
            L.sh([L.PY, "tools/simple_threshold_eval_20261123.py", "--buyer-model", spec, "--seller-model", spec,
                  "--buyer-variants", a.arms, "--variant-schedule", "round_robin",
                  "--num-test-instances", items, "--rollouts-per-instance", rollouts,
                  "--max-turns", 6, "--buyer-temperature", 1.0, "--seller-temperature", 0.7, "--max-tokens", 4000,
                  "--scenarios-jsonl", TEST, "--require-scenarios-jsonl", "--redact-private-thought",
                  "--concurrency", a.concurrency, "--seed", 20260929, "--output-dir", odir / "online",
                  "--seller-persona", persona],
                 env={**env, "NEGOTIATION_BPG_CACHE": str(odir / "online_llm_cache.jsonl")}, log=odir / "eval.log")

        if a.smoke_then_full:
            sdir = ROOT / (a.out.rstrip("/") + "_smoke")
            run(4, 1, sdir)
            import json
            for arm in a.arms.split(","):
                f = sdir / "online" / f"{arm}_episodes.jsonl"
                rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
                bad = [r for r in rows if r.get("status") in ("error", "failed")]
                if len(rows) < 4 or bad:
                    raise SystemExit(f"smoke failed for {arm}: {len(rows)} episodes, {len(bad)} errors")
                print(f"smoke ok {arm}: rewards {[r['reward'] for r in rows]}", flush=True)
        if a.smoke_then_full and "bpgLLM_led" in a.arms.split(","):
            # offline check of the LLM-led belief on the same server (label-free; ~1,400 short calls)
            L.sh([L.PY, "tools/offline_llmled_check_20261123.py", "--model-spec", spec,
                  "--out", "runs/simple/ladder_20261123/llmled_offline_r0" + ("" if a.model == "30b" else "_14b"),
                  "--n-episodes", 400],
                 env=env, log=out.parent / "llmled_offline.log")
        if personas:
            for p_ in personas:
                print(f"full run, seller persona {p_}, start {time.ctime()}", flush=True)
                run(a.items, a.rollouts, out / p_, persona=p_)
                print(f"full run, seller persona {p_}, done {time.ctime()}", flush=True)
        else:
            run(a.items, a.rollouts, out)
    finally:
        if server is not None:
            L.stop(server)
        if lock is not None:
            lock.rmdir()
    print("done:", out)


if __name__ == "__main__":
    main()
