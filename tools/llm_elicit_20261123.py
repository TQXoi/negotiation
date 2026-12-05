#!/usr/bin/env python
"""L0 elicitation from a strong LLM through the subscription CLI (2026-11-23).

Design: docs/shared/2026-11-23_SimpleEnv去拟合先验实验设计_CN.md, section 2.1.

Modes
  probe     one request, to check that the model name is accepted by the CLI
  prior     per-item cost quantiles from PUBLIC listing fields only
            --variant full : title, category, description, list price, budget
            --variant anon : category, list price, budget (no product identity; a
                             control for the model recalling this product's real
                             Amazon price history, which in this dataset defines the cost)
  prior-batch  (user decision 2026-11-23, replaces per-item calls) all items in order, in batches of
            --batch-size, WITH product names: one request returns cost quantiles for every item in it
  anchors   DISABLED for the strong model: seller behaviour must be judged by our own models
            (user decision 2026-11-23); the strong model only answers per-item cost.

Only whitelisted fields ever reach a prompt (``PUBLIC_FIELDS``); ``seller_cost`` and the
price-history fields (current/lowest/average price ...) are never read.  Calls go
through ``codex exec`` in an empty temporary directory with a read-only sandbox; the
event stream is kept, and any answer whose events show a shell command is flagged
``used_tools`` and excluded downstream.  No API keys are used or stored.

Every answer is appended to a JSONL cache; re-running skips finished requests.

Examples
  python tools/llm_elicit_20261123.py probe
  python tools/llm_elicit_20261123.py prior --variant anon --max-calls 930
  python tools/llm_elicit_20261123.py anchors --samples 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = "gpt-5.6-sol"   # user choice 2026-11-23 (gpt-6.1-sol is not available to the ChatGPT login)
OUT_DIR = ROOT / "runs/simple/ladder_20261123/elicitation"
SPLITS = [ROOT / "Simple_Env/research_splits/amazonhistoryprice_train802_first128complement_budget0.8.jsonl",
          ROOT / "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"]

#: The only scenario fields a prompt may use: exactly what the buyer's own prompt shows.
PUBLIC_FIELDS = ("item_id", "title", "category", "description", "reference_price", "buyer_budget")

PRIOR_FULL = """A product is listed for sale online. Estimate the seller's unit cost for this listing, meaning the lowest price at which this seller could sell it without a loss.

Product: {title}
Category: {category}
Description (truncated): {description}
List price: ${list_price:.2f}
(For context, a buyer's budget for it is ${budget:.2f}.)

Answer from general knowledge only. Do not run commands, browse, or read files. Reply with a single JSON object and nothing else:
{{"q10": <dollars>, "q50": <dollars>, "q90": <dollars>}}
where q10, q50 and q90 are your 10th, 50th and 90th percentile estimates of the cost."""

PRIOR_ANON = """A product in the category "{category}" is listed for sale online at ${list_price:.2f}. You are not told which product it is. Estimate the seller's unit cost for this listing, meaning the lowest price at which this seller could sell it without a loss.
(For context, a buyer's budget for it is ${budget:.2f}.)

Answer from general knowledge only. Do not run commands, browse, or read files. Reply with a single JSON object and nothing else:
{{"q10": <dollars>, "q50": <dollars>, "q90": <dollars>}}
where q10, q50 and q90 are your 10th, 50th and 90th percentile estimates of the cost."""


def public_view(row: Dict) -> Dict:
    """Whitelist projection of a scenario row; nothing else is ever formatted into a prompt."""
    return {k: row.get(k) for k in PUBLIC_FIELDS}


def prior_prompt(row: Dict, variant: str) -> str:
    v = public_view(row)
    desc = re.sub(r"\s+", " ", str(v.get("description") or v.get("title") or ""))[:600]
    fields = dict(title=v["title"], category=v["category"], description=desc,
                  list_price=float(v["reference_price"]), budget=float(v["buyer_budget"]))
    return (PRIOR_FULL if variant == "full" else PRIOR_ANON).format(**fields)


def parse_json(text: str) -> Optional[Dict]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class Codex:
    def __init__(self, model: str, timeout: int = 600, binary: str = "codex"):
        self.model, self.timeout, self.binary = model, timeout, binary

    def call(self, prompt: str) -> Dict:
        with tempfile.TemporaryDirectory(prefix="elicit_") as wd:
            last = Path(wd) / "last.txt"
            cmd = [self.binary, "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", wd,
                   "-m", self.model, "--json", "-o", str(last), prompt]
            t0 = time.time()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout, cwd=wd,
                                   stdin=subprocess.DEVNULL)
                stdout, stderr, code = r.stdout, r.stderr, r.returncode
            except subprocess.TimeoutExpired:
                stdout, stderr, code = "", "timeout", -1
            text = last.read_text() if last.exists() else ""
        used_tools = any(k in stdout for k in ('"command_execution"', '"exec_command', '"local_shell', '"web_search'))
        errors = [ln for ln in stdout.splitlines() if '"type":"error"' in ln or '"turn.failed"' in ln]
        return dict(text=text, returncode=code, used_tools=used_tools, seconds=round(time.time() - t0, 1),
                    stderr=stderr[-1500:], n_events=stdout.count("\n"), errors=[e[-400:] for e in errors][:3],
                    rate_limited=any("429" in e for e in errors))


class Cache:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    if d.get("parsed") is not None and not d.get("used_tools"):
                        self.done[d["key"]] = d
        self.lock = threading.Lock()

    def add(self, rec: Dict) -> None:
        with self.lock, open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            if rec.get("parsed") is not None and not rec.get("used_tools"):
                self.done[rec["key"]] = rec


def load_rows(paths: List[Path]) -> List[Dict]:
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows


def run_requests(reqs: List[Dict], cache: Cache, client: Codex, workers: int, max_calls: int) -> None:
    todo = [r for r in reqs if r["key"] not in cache.done][:max_calls]
    print(f"{len(reqs)} requests, {len(reqs) - len([r for r in reqs if r['key'] not in cache.done])} cached, "
          f"{len(todo)} to call (cap {max_calls})", flush=True)

    def one(req):
        for attempt in range(6):                      # back off on 429 (subscription rate limit)
            out = client.call(req["prompt"])
            if not out.get("rate_limited"):
                break
            time.sleep(min(600, 60 * 2 ** attempt))
        rec = {**{k: v for k, v in req.items() if k != "prompt"}, "model": client.model,
               "prompt_sha": hashlib.sha1(req["prompt"].encode()).hexdigest()[:12], **out, "parsed": parse_json(out["text"])}
        cache.add(rec)
        return rec

    n_ok = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, rec in enumerate(ex.map(one, todo), 1):
            n_ok += rec["parsed"] is not None and not rec["used_tools"]
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {n_ok} usable; last rc={rec['returncode']} "
                      f"tools={rec['used_tools']} {rec['seconds']}s", flush=True)
            if rec["returncode"] != 0 and i <= 3:
                print("  stderr:", rec["stderr"][-400:], flush=True)


PRIOR_BATCH = """Below are {n} products listed for sale online. Each line gives an id, the product name, its category, its list price and, for context, a buyer's budget for it.

For EACH product, estimate the seller's unit cost: the lowest price at which this seller could sell it without a loss.

{lines}

Answer from general knowledge only. Do not run commands, browse, or read files. Reply with a JSON array and nothing else, one object per product, in the same order:
[{{"id": <id>, "q10": <dollars>, "q50": <dollars>, "q90": <dollars>}}, ...]
where q10, q50 and q90 are your 10th, 50th and 90th percentile estimates of that product's cost."""


def batch_line(i: int, row: Dict) -> str:
    v = public_view(row)
    title = re.sub(r"\s+", " ", str(v["title"])).replace("|", "/")[:180]
    return (f"{i} | {title} | {v['category']} | list ${float(v['reference_price']):.2f} | "
            f"budget ${float(v['buyer_budget']):.2f}")


def parse_json_array(text: str):
    m = re.search(r"\[.*\]", text or "", re.DOTALL)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, list) else None


def run_batches(rows: List[Dict], client: "Codex", out: Path, batch_size: int, max_rounds: int = 3) -> None:
    path, raw_path = out / "prior_full_batch.jsonl", out / "prior_full_batch_raw.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        done = {json.loads(l)["item_id"] for l in path.read_text().splitlines() if l.strip()}
    for rnd in range(max_rounds):
        todo = [r for r in rows if r["item_id"] not in done]
        print(f"round {rnd + 1}: {len(todo)} items left", flush=True)
        if not todo:
            break
        for start in range(0, len(todo), batch_size):
            chunk = todo[start:start + batch_size]
            prompt = PRIOR_BATCH.format(n=len(chunk), lines="\n".join(batch_line(i + 1, r) for i, r in enumerate(chunk)))
            for attempt in range(6):
                res = client.call(prompt)
                if not res.get("rate_limited"):
                    break
                time.sleep(min(600, 60 * 2 ** attempt))
            arr = parse_json_array(res["text"])
            with open(raw_path, "a") as fh:
                fh.write(json.dumps({"round": rnd + 1, "start": start, "n": len(chunk), "model": client.model,
                                     "returncode": res["returncode"], "used_tools": res["used_tools"],
                                     "seconds": res["seconds"], "errors": res.get("errors"),
                                     "items": [r["item_id"] for r in chunk], "text": res["text"]}) + "\n")
            got = 0
            if arr is not None and not res["used_tools"]:
                by_id = {}
                for d in arr:
                    try:
                        by_id[int(d["id"])] = {k: float(d[k]) for k in ("q10", "q50", "q90")}
                    except (KeyError, TypeError, ValueError):
                        continue
                with open(path, "a") as fh:
                    for i, r in enumerate(chunk):
                        q = by_id.get(i + 1)
                        if q is None or not (0 < q["q10"] <= q["q50"] <= q["q90"]):
                            continue
                        fh.write(json.dumps({"key": f"prior/full_batch/{r['item_id']}", "item_id": r["item_id"],
                                             "variant": "full_batch", "budget": float(r["buyer_budget"]),
                                             "model": client.model, "used_tools": False, "parsed": q}) + "\n")
                        done.add(r["item_id"]); got += 1
            print(f"  batch at {start}: {got}/{len(chunk)} items parsed, rc={res['returncode']}, "
                  f"tools={res['used_tools']}, {res['seconds']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "prior", "prior-batch", "anchors"])
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--variant", choices=["full", "anon"], default="full")
    ap.add_argument("--samples", type=int, default=5, help="anchors: independent answers to take the median of")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-calls", type=int, default=10)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    client = Codex(args.model)
    out = Path(args.out_dir)

    if args.mode == "probe":
        res = client.call('Reply with the JSON object {"ok": true} and nothing else.')
        print(json.dumps({k: res[k] for k in ("text", "returncode", "used_tools", "seconds")}, indent=1))
        print("stderr tail:", res["stderr"][-600:])
        return

    if args.mode == "prior-batch":
        run_batches(load_rows(SPLITS), client, out, args.batch_size)
        return

    if args.mode == "prior":
        rows = load_rows(SPLITS)
        reqs = [{"key": f"prior/{args.variant}/{r['item_id']}", "item_id": r["item_id"], "variant": args.variant,
                 "budget": float(r["buyer_budget"]), "prompt": prior_prompt(r, args.variant)} for r in rows]
        run_requests(reqs, Cache(out / f"prior_{args.variant}.jsonl"), client, args.workers, args.max_calls)
        return

    if args.model == DEFAULT_MODEL:
        raise SystemExit("anchors: the strong model only answers per-item cost; seller behaviour comes from our own "
                         "models (user decision 2026-11-23). Use our own backbone for L0b instead.")
    from framework.bpg.structured_seller_20261123 import ANCHOR_QUESTION
    prompt = ANCHOR_QUESTION.format(T=6, L=1.25)
    reqs = [{"key": f"anchors/{i}", "sample": i, "prompt": prompt} for i in range(args.samples)]
    run_requests(reqs, Cache(out / "own_model_anchors.jsonl"), client, min(args.workers, args.samples), args.max_calls)


if __name__ == "__main__":
    main()
