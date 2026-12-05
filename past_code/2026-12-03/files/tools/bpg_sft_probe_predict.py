#!/usr/bin/env python
"""Score seller replies with the SFT probe served by vLLM: q = P(offer >= seller cost | reply).

Writes ``{"id": "<episode key>/<response index>", "q": float, "split": ...}`` rows for
(a) the SFT validation items (held out from training; used to choose the belief
temperature) and (b) the C1 test pool.  The prompt is rendered with the same
chat template (``enable_thinking=False``) the trainer used, so the next token
after the prompt is exactly the trained label position.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.dialogue import iter_simple_env  # noqa: E402
from framework.bpg.evidence import probe_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8005/v1/completions")
    ap.add_argument("--model", default="probe")
    ap.add_argument("--tokenizer", default="/work5/qixint/models/Qwen3-4B")
    ap.add_argument("--split", default="Simple_Env/research_splits/amazonhistoryprice_test128_random_budget0.8.jsonl")
    ap.add_argument("--out", default="runs/bpg/sft_probe/predictions.jsonl")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    test = {json.loads(l)["item_id"] for l in open(args.split) if l.strip()}
    jobs = []
    for ep in iter_simple_env():
        is_val = int(hashlib.md5(ep.item_id.encode()).hexdigest(), 16) % 10 == 0 and ep.item_id not in test
        split = "test" if ep.item_id in test else ("val" if is_val else None)
        if split is None:
            continue
        for resp in ep.responses:
            if resp.buyer_offer is None or resp.action == "accept":
                continue
            text = tok.apply_chat_template([{"role": "user", "content": probe_prompt(resp, ep)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            jobs.append((f"{ep.key}/{resp.index}", split, text,
                         int(resp.buyer_offer >= ep.seller_reservation)))
    done = set()
    out = Path(args.out)
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out)}
    jobs = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} replies to score", flush=True)
    session = requests.Session()
    session.mount("http://", requests.adapters.HTTPAdapter(pool_connections=args.workers, pool_maxsize=args.workers))

    def score(job):
        key, split, text, label = job
        r = session.post(args.endpoint, timeout=120, json={
            "model": args.model, "prompt": text, "max_tokens": 1, "temperature": 0.0, "logprobs": 20})
        r.raise_for_status()
        top = r.json()["choices"][0]["logprobs"]["top_logprobs"][0]
        la, lb = top.get("above", -30.0), top.get("below", -30.0)
        q = 1.0 / (1.0 + math.exp(lb - la))
        return {"id": key, "split": split, "q": q, "label": label}

    with out.open("a") as sink, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(score, jobs):
            sink.write(json.dumps(row) + "\n")
    rows = [json.loads(l) for l in open(out)]
    from sklearn.metrics import roc_auc_score, brier_score_loss
    for split in ("val", "test"):
        rs = [r for r in rows if r["split"] == split]
        if rs:
            y = [r["label"] for r in rs]; q = [r["q"] for r in rs]
            print(f"{split}: n={len(rs)} AUC {roc_auc_score(y, q):.4f} Brier {brier_score_loss(y, q):.4f}")


if __name__ == "__main__":
    main()
