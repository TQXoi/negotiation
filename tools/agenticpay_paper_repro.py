#!/usr/bin/env python
"""Reproduce the AgenticPay paper's open-weight rows (arXiv 2602.06008, Table 1) locally.

Runs the upstream example scripts from the paper-era commit (1a347cf, Feb 2026:
price-only protocol, score weights D=30/W=55/E=15, max_rounds=20) with a local
vLLM model in *both* roles, exactly as the paper's "drop-in policy for both
buyer and seller".  Only two things are patched, neither touching negotiation
logic or scoring:

* ``CustomLLM.model_api`` -- the paper routes requests to a third-party
  OpenAI-format proxy with ``temperature``, ``max_tokens`` and ``seed=0``; here
  the same payload goes to the local server (thinking disabled, see --thinking).
* the example's ``datetime`` -- its result directory is timestamped to the
  second, so parallel tasks of one family would overwrite each other; the task
  name is appended.

Besides these, every seller's minimum price is recorded (read only) so that the
oracle diagnostic arm of the BPG buyer (BPG_AP_MODE=oracle) can be evaluated, and
--seller-endpoint / --seller-served-model can route the seller's calls to a different
model (seller-shift test); by default both roles use the same model, as in the paper.

Usage:
  python tools/agenticpay_paper_repro.py --served-model qwen3-14b --label Qwen3-14B \
      --endpoint http://127.0.0.1:8006/v1/chat/completions --out runs/agenticpay_paper/qwen3_14b
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAPER_ROOT = os.environ.get("BPG_AGENTICPAY_ROOT", str(Path(__file__).resolve().parents[1] / "external_upstreams/AgenticPay") if (Path(__file__).resolve().parents[1] / "external_upstreams/AgenticPay").exists() else "/work5/qixint/benchmarks/AgenticPay_paper_1a347cf")
REPO_ROOT = str(Path(__file__).resolve().parents[1])

CHILD = r'''
import importlib.util, json, os, sys, datetime as _dt
paper_root, task_path, endpoint, served, thinking, trace_path, buyer_impl, repo_root, seller_endpoint, seller_served = sys.argv[1:11]
import threading as _threading
_role = _threading.local()      # set while a seller agent is responding: its calls go to the seller model
sys.path.insert(0, paper_root)
os.environ.setdefault("OPENAI_API_KEY", "dummy")
import requests
import openai
if not hasattr(openai, "OpenAI"):
    # CustomLLM builds an openai.OpenAI client it never uses (generate() goes through
    # model_api); the research env has openai<1.0, so give it an inert stand-in.
    openai.OpenAI = lambda **kwargs: None
import agenticpay.models.custom_llm as cl

_session = requests.Session()
def model_api(self, input_str, key, temperature=0.0, max_tokens=4096, model_name=None):
    is_seller = getattr(_role, "seller", False)
    payload = {"model": seller_served if is_seller else served, "messages": [{"role": "user", "content": input_str}],
               "temperature": temperature, "max_tokens": max_tokens, "seed": 0}
    if thinking != "default":
        payload["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    r = _session.post(seller_endpoint if is_seller else endpoint, json=payload, timeout=600)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
cl.CustomLLM.model_api = model_api

# ---- structured trace of every buyer / seller call (both roles, all threads) ----
import re as _re, agenticpay.agents.buyer_agent as _ba, agenticpay.agents.seller_agent as _sa
_PRICE = _re.compile(r"###\s*(?:BUYER_PRICE|SELLER_PRICE)\s*\(\$([\d,]+\.?\d*)\)\s*###")
_trace = open(trace_path, "a") if trace_path != "-" else None
def _thread(history, state):
    keys = [k for k, v in (state or {}).items() if v is history]
    return keys[0] if keys else "conversation_history"
def _log(role, agent, history, state, out):
    if _trace is None:
        return
    m = _PRICE.findall(out or "")
    _trace.write(json.dumps({
        "task": os.path.splitext(os.path.basename(task_path))[0], "family": os.path.basename(os.path.dirname(task_path)),
        "role": role, "agent": agent.name, "agent_id": id(agent), "thread": _thread(history, state),
        "round": (state or {}).get("current_round"), "n_history": len(history or []),
        "limit": getattr(agent, "buyer_max_price", None) if role == "buyer" else getattr(agent, "seller_min_price", None),
        "initial_price": agent.context.get("initial_price"), "product_info": str(agent.context.get("product_info"))[:400],
        "list_price": _list_price(agent.context.get("product_info")),
        "state_prices": {k: v for k, v in (state or {}).items() if "price" in k and not isinstance(v, (list, dict))},
        "price": float(m[-1].replace(",", "")) if m else None, "make_deal": "MAKE_DEAL" in (out or "").upper(),
        "hist": [[h.get("role"), h.get("round"), (lambda mm: float(mm[-1].replace(",", "")) if mm else None)(_PRICE.findall(str(h.get("content", ""))))]
                 for h in (history or [])],
        "output": out}, default=str) + "\n"); _trace.flush()
sys.path.append(repo_root)
from framework.bpg.agenticpay_paper import list_price as _list_price
import framework.bpg.agenticpay_paper as _ap
_orig_seller_init = _sa.SellerAgent.initialize
def _seller_initialize(self, context, *a, **k):
    out = _orig_seller_init(self, context, *a, **k)
    mn = getattr(self, "seller_min_price", None) or (getattr(self, "context", None) or {}).get("min_price")
    if mn is not None:
        _ap.TRUE_SELLER_MINS.append(float(mn))       # read only: used by the oracle diagnostic arm
    return out
_sa.SellerAgent.initialize = _seller_initialize
_orig_buyer = _ba.BuyerAgent.respond
if buyer_impl == "bpg":
    from framework.bpg.agenticpay_paper import make_buyer_respond
    _orig_buyer = make_buyer_respond(endpoint=endpoint, served_model=served, repo_root=repo_root,
                                     task=os.path.splitext(os.path.basename(task_path))[0],
                                     family=os.path.basename(os.path.dirname(task_path)))
def _buyer_respond(self, conversation_history, current_state):
    out = _orig_buyer(self, conversation_history, current_state)
    _log("buyer", self, conversation_history, current_state, out)
    return out
_orig_seller = _sa.SellerAgent.respond
def _seller_respond(self, conversation_history, current_state):
    _role.seller = True
    try:
        out = _orig_seller(self, conversation_history, current_state)
    finally:
        _role.seller = False
    _log("seller", self, conversation_history, current_state, out)
    return out
_ba.BuyerAgent.respond = _buyer_respond
_sa.SellerAgent.respond = _seller_respond

# Some examples do `from config import ...`, i.e. expect to be run from their own
# directory (as the upstream run_all_tasks.sh does).
task_dir = os.path.dirname(os.path.abspath(task_path))
sys.path.insert(0, task_dir)
sys.path.insert(1, os.path.dirname(task_dir))
os.chdir(task_dir)
spec = importlib.util.spec_from_file_location("task_module", task_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
stem = os.path.splitext(os.path.basename(task_path))[0]

class _Now:
    def __init__(self, t): self.t = t
    def strftime(self, fmt): return self.t.strftime(fmt) + "_" + stem
    def isoformat(self, *a, **k): return self.t.isoformat(*a, **k)
    def __getattr__(self, name): return getattr(self.t, name)
class _DT:
    @staticmethod
    def now(*a, **k): return _Now(_dt.datetime.now(*a, **k))
    def __getattr__(self, name): return getattr(_dt.datetime, name)
if hasattr(mod, "datetime"):
    mod.datetime = _DT()
mod.main(model_name=served)
'''


def run_task(task_path: str, args) -> dict:
    t0 = time.time()
    trace = str(Path(args.out) / "traces" / f"{Path(task_path).parent.name}__{Path(task_path).stem}.jsonl")
    Path(trace).parent.mkdir(parents=True, exist_ok=True)
    if Path(trace).exists():
        Path(trace).unlink()           # a rerun of a task replaces its trace
    proc = subprocess.run([sys.executable, "-c", CHILD, args.paper_root, task_path, args.endpoint,
                           args.served_model, args.thinking, trace, args.buyer_impl, REPO_ROOT,
                           args.seller_endpoint or args.endpoint, args.seller_served_model or args.served_model],
                          capture_output=True, text=True, timeout=args.task_timeout)
    stem = Path(task_path).stem
    family = Path(task_path).parent.name
    log = Path(args.out) / "logs" / f"{family}__{stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    saved = re.findall(r"Results saved to: (\S+)", proc.stdout)
    summary = {}
    if saved and Path(saved[-1], "summary.json").exists():
        summary = json.loads(Path(saved[-1], "summary.json").read_text())
    return {"family": family, "task": stem, "returncode": proc.returncode, "elapsed": time.time() - t0,
            "summary_dir": saved[-1] if saved else None, "summary": summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-root", default=PAPER_ROOT)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8006/v1/chat/completions")
    ap.add_argument("--served-model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--thinking", choices=["off", "on", "default"], default="off")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--task-timeout", type=int, default=3600)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--buyer-impl", choices=["native", "bpg"], default="native",
                    help="native: upstream BuyerAgent; bpg: framework/bpg/agenticpay_paper.py replaces every buyer")
    ap.add_argument("--tasks", default="", help="comma-separated substrings to select tasks")
    ap.add_argument("--seller-endpoint", default=None, help="serve the seller from a different model (default: same)")
    ap.add_argument("--seller-served-model", default=None)
    args = ap.parse_args()

    tasks = sorted(glob.glob(f"{args.paper_root}/agenticpay/examples/*/Task*.py"))
    if args.tasks:
        keys = [k for k in args.tasks.split(",") if k]
        tasks = [t for t in tasks if any(k in t for k in keys)]
    if args.limit:
        tasks = tasks[: args.limit]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    done = {}
    rows_path = out / "tasks.jsonl"
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            if r["returncode"] == 0 and r["summary"]:
                done[(r["family"], r["task"])] = r
    todo = [t for t in tasks if (Path(t).parent.name, Path(t).stem) not in done]
    print(f"{len(tasks)} tasks, {len(todo)} to run ({args.label}, thinking={args.thinking})", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, rows_path.open("a") as sink:
        for row in pool.map(lambda t: run_task(t, args), todo):
            row["label"] = args.label
            sink.write(json.dumps(row, ensure_ascii=False) + "\n"); sink.flush()
            s = row["summary"]
            print(f"{row['family']:42s} {row['task']:55s} rc={row['returncode']} status={s.get('status')} "
                  f"G={s.get('global_score')} B={s.get('buyer_score')} S={s.get('seller_score')} "
                  f"rounds={s.get('total_rounds')}", flush=True)


if __name__ == "__main__":
    main()
