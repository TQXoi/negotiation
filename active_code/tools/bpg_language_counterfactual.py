#!/usr/bin/env python
"""C3(a): does the language change how the seller answers the *same* offer?

For sampled negotiation states (history up to a buyer offer), the buyer's price
and action are held fixed and only the Talk is varied.  The seller is sampled
``--samples`` times per (state, variant).  Differences in P(accept), P(walk)
and the seller's counter level are attributable to language alone.

The same measurement is the reward a generator can be trained on (RL with the
price locked), so this tool doubles as that reward function.

State sources:
  --source fitpool      logged Simple_Env episodes on items outside the random-128 split
                        (use this to develop generator prompts)
  --source <run dir>    episodes from an online run (use for the final measurement only)
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NEGOTIATION_REDACT_PRIVATE_THOUGHT", "1")
os.environ.setdefault("OPENAI_API_KEY", "dummy")

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (  # noqa: E402
    RLVRScenario, format_action_message)
from experiments.model_clients import make_model_client  # noqa: E402
from framework.bpg.dialogue import episode_from_simple_history  # noqa: E402
from framework.bpg.generator import GENERATOR_PROMPT, LLMGenerator, TemplateGenerator, check_talk  # noqa: E402
from framework.bpg.llm import LLMRunner  # noqa: E402
from framework.bpg.planner import NegotiationState, Plan, derive_tactic  # noqa: E402
from Simple_Env.seller.factory import make_seller  # noqa: E402

MODEL = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"
_SC_FIELDS = {f.name for f in fields(RLVRScenario)}


def load_states(source: str, n: int, split_path: str, seed: int):
    test = {json.loads(l)["item_id"] for l in open(split_path) if l.strip()}
    paths = (glob.glob("runs/simple/**/*_episodes.jsonl", recursive=True) if source == "fitpool"
             else glob.glob(f"{source}/*_episodes.jsonl"))
    by_item = defaultdict(list)
    for p in sorted(paths):
        if "_invalid" in p:
            continue
        for line in open(p, errors="ignore"):
            try:
                ep = json.loads(line)
            except json.JSONDecodeError:
                continue
            sc, tr = ep.get("scenario"), ep.get("transcript")
            if not isinstance(sc, dict) or not isinstance(tr, list) or str(sc.get("item_id", "")).startswith("synth"):
                continue
            if (source == "fitpool") == (sc["item_id"] in test):
                continue
            for i, turn in enumerate(tr):
                a = turn.get("action") or {}
                if turn.get("role") == "buyer" and a.get("action") == "offer" and a.get("price") and \
                        1 <= int(turn.get("round") or 0) <= 5 and a["price"] <= sc["buyer_budget"]:
                    by_item[sc["item_id"]].append((sc, tr[:i], int(turn["round"]), float(a["price"])))
    rng = random.Random(seed)
    items = sorted(by_item)
    rng.shuffle(items)
    states = []
    while len(states) < n and items:
        for it in list(items):
            if len(states) >= n:
                break
            states.append(rng.choice(by_item[it]))
        if len(states) < n:
            rng.shuffle(items)
    return states[:n]


def state_view(sc, hist, round_id, price):
    sc = dict(sc)
    sc["max_turns"] = 6
    ep = episode_from_simple_history(sc, hist)
    offers = [u.price for u in ep.dialogue if u.role == "buyer" and u.action == "offer" and u.price is not None]
    counters = [r.price for r in ep.responses if r.action == "counter" and r.price is not None]
    st = NegotiationState(round_id=round_id, max_turns=6, budget=sc["buyer_budget"], list_price=sc["reference_price"],
                          title=sc["title"], my_offers=offers, seller_counter=counters[-1] if counters else None,
                          seller_counters=counters, transcript=ep.transcript())
    plan = Plan("OFFER", round(price, 2))
    plan.tactic = derive_tactic(plan, st)
    return st, plan, [r.price for r in ep.responses if r.price is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="fitpool")
    ap.add_argument("--split", default="Simple_Env/research_splits/amazonhistoryprice_test128_random_budget0.8.jsonl")
    ap.add_argument("--n-states", type=int, default=300)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--variants", default="minimal,template,gen_v0")
    ap.add_argument("--prompt-dir", default="framework/bpg/generator_prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--policy-spec", default=None,
                    help="RL-trained generator (gen_firm prompt) served here; adds the variant 'genrl'")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runner = LLMRunner(MODEL, out / "gen_cache.jsonl", workers=8)
    gens = {"template": TemplateGenerator(), "gen_v0": LLMGenerator(runner)}
    for v in args.variants.split(","):
        pf = Path(args.prompt_dir) / f"{v}.txt"
        if pf.exists():
            gens[v] = LLMGenerator(runner, template=pf.read_text())
    if args.policy_spec:
        gens["genrl"] = LLMGenerator(LLMRunner(args.policy_spec, out / "genrl_cache.jsonl", workers=8),
                                     template=(Path(args.prompt_dir) / "gen_firm.txt").read_text())
    seller_client = make_model_client(MODEL)
    seller = make_seller("default", seller_client, max_tokens=4000, temperature=0.7, top_p=1.0, persona="neutral")

    states = load_states(args.source, args.n_states, args.split, args.seed)
    print(f"{len(states)} states from {args.source}", flush=True)
    variants = args.variants.split(",")
    lock = threading.Lock()
    sink = (out / "rows.jsonl").open("a")
    done = set()
    if (out / "rows.jsonl").exists():
        for line in open(out / "rows.jsonl"):
            row = json.loads(line)
            done.add((row["state"], row["variant"], row["sample"]))

    def talk_for(v, sc, st, plan, seller_prices, sid):
        if v == "minimal":
            return f"I can offer ${plan.price:.2f}."
        return gens[v].generate(plan, st, seller_prices, seed=sid).talk

    def job(sid):
        sc, hist, rnd, price = states[sid]
        st, plan, seller_prices = state_view(sc, hist, rnd, price)
        scenario = RLVRScenario(**{k: v for k, v in sc.items() if k in _SC_FIELDS})
        rows = []
        for v in variants:
            talk = " ".join(talk_for(v, sc, st, plan, seller_prices, sid).split())
            problems = check_talk(talk, plan, st, seller_prices) if v != "minimal" else []
            msg = format_action_message("buyer", "BUY", plan.price, scenario, talk)
            buyer_turn = {"round": rnd, "role": "buyer", "message": msg,
                          "action": {"role": "buyer", "action": "offer", "price": plan.price, "raw": msg, "valid": True}}
            for k in range(args.samples):
                if (sid, v, k) in done:
                    continue
                act, raw = seller.act(scenario=scenario, history=list(hist) + [buyer_turn], round_id=rnd, max_turns=6)
                rows.append({"state": sid, "item": sc["item_id"], "round": rnd, "variant": v, "sample": k,
                             "tactic": plan.tactic, "x": plan.price / sc["buyer_budget"],
                             "r": sc["seller_cost"] / sc["buyer_budget"], "talk": talk, "problems": problems,
                             "seller_action": act.action, "seller_price": act.price,
                             "budget": sc["buyer_budget"]})
        with lock:
            for row in rows:
                sink.write(json.dumps(row) + "\n")
            sink.flush()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, range(len(states))))
    sink.close()
    summarize(out / "rows.jsonl", variants)


def summarize(path, variants):
    rows = [json.loads(l) for l in open(path)]
    per = defaultdict(lambda: defaultdict(list))   # variant -> state -> outcomes
    for r in rows:
        per[r["variant"]][r["state"]].append(r)
    print(f"{'variant':12s} {'states':>6s} {'P(acc)':>7s} {'P(walk)':>7s} {'P(cnt)':>7s} {'cnt/B':>6s} {'len':>5s}")
    for v in variants:
        rs = [x for s in per[v].values() for x in s]
        if not rs:
            continue
        acc = np.mean([x["seller_action"] == "accept" for x in rs])
        walk = np.mean([x["seller_action"] == "walk_away" for x in rs])
        cnt = [x for x in rs if x["seller_action"] == "offer" and x["seller_price"]]
        lvl = np.mean([x["seller_price"] / x["budget"] for x in cnt]) if cnt else float("nan")
        ln = np.mean([len(x["talk"]) for x in rs])
        print(f"{v:12s} {len(per[v]):6d} {acc:7.3f} {walk:7.3f} {len(cnt)/len(rs):7.3f} {lvl:6.3f} {ln:5.0f}")
    base = variants[0]
    rng = np.random.default_rng(0)
    for v in variants[1:]:
        for metric, fn in (("accept", lambda s: np.mean([x["seller_action"] == "accept" for x in s])),
                           ("walk", lambda s: np.mean([x["seller_action"] == "walk_away" for x in s]))):
            common = sorted(set(per[v]) & set(per[base]))
            d = np.array([fn(per[v][s]) - fn(per[base][s]) for s in common])
            if len(d) < 10:
                continue
            boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(3000)]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            print(f"  {v} - {base} {metric}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (n={len(d)} states)")


if __name__ == "__main__":
    main()
