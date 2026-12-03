#!/usr/bin/env python
"""NegotiationArena games (tools/arena_repeated_compare.py rows) -> Simple_Env episode rows for refitting BPG.

Uses the same mapping as arena_integration/bpg_arena.py: the seller's opening ask is a round-0 counter, the buyer's
k-th message and the seller's reply to it are round k, max_turns = 4, budget = the buyer's value 63.  The seller's
cost is written as ``seller_cost`` (ground truth for fitting only; these are training sellers, never test runs).
Output: <out>/arena_collect_episodes.jsonl, readable by framework.bpg.dialogue.iter_simple_env.
"""

import argparse
import json
from pathlib import Path


def transcript(moves):
    hist, n_buyer, last_offer, last_ask = [], 0, None, None
    for m in moves:
        role, kind, price, msg = m["role"], m["kind"], m["price"], m.get("message") or ""
        if role == "buyer":
            n_buyer += 1
            if kind == "accept":
                price = last_ask
            elif kind == "offer":
                last_offer = price
            tag = {"offer": "BUY", "accept": "DEAL"}.get(kind)
        else:
            if kind == "accept":
                price = last_offer
            elif kind == "offer":
                last_ask = price
            tag = {"offer": "SELL", "accept": "DEAL"}.get(kind)
        act = f"[{tag}] ${price:.2f} (1x X)" if tag and price is not None else ("[QUIT]" if kind == "walk_away" else "[REJECT]")
        hist.append({"round": n_buyer, "role": role, "message": f"Talk: {msg}\nAction: {act}",
                     "action": {"action": kind, "price": price}})
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="runs/arena_repeated_collect/episodes.jsonl")
    ap.add_argument("--out", default="runs/arena_repeated_collect/simple")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "arena_collect_episodes.jsonl", "w") as f:
        for line in open(a.rows):
            r = json.loads(line)
            if r.get("error") or not r.get("moves"):
                continue
            last = r["moves"][-1]
            reason = {"accept": f"{last['role']}_accept", "walk_away": f"{last['role']}_quit"}.get(last["kind"], "max_turns")
            sc = {"item_id": f"arena_train|{r['arm']}|{r['setting']}|run{r['run']}|ep{r['episode']}",
                  "title": "object X (prices are in ZUP)", "buyer_budget": 63.0, "seller_cost": float(r["seller_cost"]),
                  "reference_price": 63 / 0.8, "category": "general", "max_turns": 4}
            f.write(json.dumps({"variant": f"arena_{r['arm']}", "scenario": sc, "transcript": transcript(r["moves"]),
                                "terminal_reason": reason, "final_price": r.get("price"),
                                "status": "deal" if r.get("agreement") else "no_deal"}) + "\n")
            n += 1
    print(json.dumps({"episodes": n, "out": str(out / "arena_collect_episodes.jsonl")}))


if __name__ == "__main__":
    main()
