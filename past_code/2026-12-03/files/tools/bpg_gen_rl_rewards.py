#!/usr/bin/env python
"""Generator RL, one iteration's data: price-locked language rewards -> GRPO rows.

For every OFFER state in the rollouts (history up to the buyer's turn, the planner's price
fixed), K talks are sampled from the current generator and each is sent to the seller M
times.  Only the words differ inside a group, so the group-relative advantage measures
what the language did.  Reward of one seller reply:

    accept          -> (B - x) / (B - C)            the environment's reward for that deal
    walk_away       -> 0
    reject / offer  -> V(state after the reply)      a critic, 0 after the last round

The critic is a gradient-boosted regression of the final episode reward on the state after
a non-terminal seller reply (round, our offer, the standing counter, the true cost -- all
known on training items), fitted on the on-policy episodes of the same system.  It turns
a one-step outcome into its value for the rest of the episode, so a talk that gets a lower
counter is credited, and one that only delays the deal is not.

Talks that fail ``check_talk`` (wrong price, budget leak, labels) get reward 0 and no seller call.
"""

from __future__ import annotations

import argparse
import glob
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("NEGOTIATION_REDACT_PRIVATE_THOUGHT", "1")
os.environ.setdefault("OPENAI_API_KEY", "dummy")

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (  # noqa: E402
    RLVRScenario, format_action_message)
from experiments.model_clients import make_model_client  # noqa: E402
from framework.bpg.generator import check_talk  # noqa: E402
from Simple_Env.seller.factory import make_seller  # noqa: E402
from bpg_language_counterfactual import state_view  # noqa: E402

SELLER_SPEC = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"
MAX_TURNS = 6
_SC = {f.name for f in fields(RLVRScenario)}


# ---------------------------------------------------------------- critic
def critic_features(t, x, c, is_counter, r, list_ratio):
    """State right after a non-terminal seller reply; prices divided by the budget."""
    has_c = c is not None
    c = c if has_c else 0.0
    return [t, x, c, float(has_c), float(is_counter), r, list_ratio, x - r, (c - r) if has_c else 0.0,
            (c - x) if has_c else 0.0]


def critic_rows(paths):
    X, y, groups = [], [], []
    for p in paths:
        for line in open(p):
            if not line.strip():
                continue
            e = json.loads(line)
            sc, B = e["scenario"], float(e["scenario"]["buyer_budget"])
            r, lr = sc["seller_cost"] / B, sc["reference_price"] / B
            x, c = None, None
            for turn in e["transcript"]:
                a = turn.get("action") or {}
                if turn["role"] == "buyer":
                    if a.get("action") == "offer" and a.get("price"):
                        x = a["price"] / B
                    continue
                if a.get("action") == "offer" and a.get("price"):
                    c = a["price"] / B
                if a.get("action") in ("reject", "offer") and int(turn["round"]) < MAX_TURNS and x is not None:
                    X.append(critic_features(int(turn["round"]), x, c, a.get("action") == "offer", r, lr))
                    y.append(float(e["reward"]))
                    groups.append(sc["item_id"])
    return np.array(X), np.array(y), np.array(groups)


def fit_critic(paths, seed=0):
    from sklearn.ensemble import GradientBoostingRegressor
    X, y, g = critic_rows(paths)
    make = lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                             random_state=seed)
    items = np.unique(g)
    rng = np.random.default_rng(seed)
    fold = dict(zip(items, rng.integers(0, 2, len(items))))
    f = np.array([fold[i] for i in g])
    pred = np.zeros_like(y)
    for k in (0, 1):
        m = make().fit(X[f != k], y[f != k])
        pred[f == k] = m.predict(X[f == k])
    cv = {"n": int(len(y)), "items": int(len(items)), "r2": float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
          "mae": float(np.abs(y - pred).mean()), "mae_const": float(np.abs(y - y.mean()).mean())}
    return make().fit(X, y), cv


# ---------------------------------------------------------------- states
def load_states(run_dirs, variant, max_states, seed):
    states = []
    for d in run_dirs:
        for line in open(Path(d) / f"{variant}_episodes.jsonl"):
            if not line.strip():
                continue
            e = json.loads(line)
            tr, traces = e["transcript"], e.get("framework_trace") or []
            buyer_idx = [i for i, t in enumerate(tr) if t["role"] == "buyer"]
            for i, fw in zip(buyer_idx, traces):
                b = fw.get("bpg") or {}
                plan = b.get("plan") or {}
                if plan.get("action") != "OFFER" or "gen_prompt" not in b or plan.get("price") is None:
                    continue
                states.append({"scenario": e["scenario"], "hist": tr[:i], "round": int(tr[i]["round"]),
                               "price": float(plan["price"]), "prompt": b["gen_prompt"],
                               "deployed_talk": b.get("talk"), "item": e["scenario"]["item_id"]})
    random.Random(seed).shuffle(states)
    return states[:max_states]


# ---------------------------------------------------------------- sampling
def sample_talks(session, endpoint, model, prompt, k, temperature, seed):
    r = session.post(endpoint, timeout=300, json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                                  "n": k, "temperature": temperature, "top_p": 1.0,
                                                  "max_tokens": 160, "seed": seed})
    r.raise_for_status()
    return [" ".join(c["message"]["content"].strip().strip('"').strip().split()) for c in r.json()["choices"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="rollout dirs whose OFFER states are used")
    ap.add_argument("--variant", default="bpgF_dt_genrl")
    ap.add_argument("--critic-runs", nargs="+", required=True, help="episode files the critic is fitted on")
    ap.add_argument("--gen-spec", required=True, help="openai@http://host:port/v1:model of the current generator")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-states", type=int, default=256)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="GRPO rows (jsonl); details and stats are written next to it")
    args = ap.parse_args()

    import requests
    out = Path(args.out)
    critic, cv = fit_critic([p for pat in args.critic_runs for p in sorted(glob.glob(pat))], args.seed)
    states = load_states(args.runs, args.variant, args.max_states, args.seed)
    base_url, model = args.gen_spec.split("@", 1)[1].rsplit(":", 1)
    endpoint = base_url.rstrip("/") + "/chat/completions"
    session = requests.Session()
    session.mount("http://", requests.adapters.HTTPAdapter(pool_connections=args.workers, pool_maxsize=args.workers))
    seller = make_seller("default", make_model_client(SELLER_SPEC), max_tokens=4000, temperature=0.7, top_p=1.0,
                         persona="neutral")
    rng = random.SystemRandom()

    # 1) K talks per state from the current generator
    def talks_for(s):
        try:
            return sample_talks(session, endpoint, model, s["prompt"], args.k, args.temperature, rng.getrandbits(24))
        except Exception as exc:  # the state is dropped
            print(f"generator call failed: {type(exc).__name__}: {exc}", flush=True)
            return []
    with ThreadPoolExecutor(args.workers) as pool:
        all_talks = list(pool.map(talks_for, states))

    # 2) validity, then M seller replies for every valid talk
    jobs, cells = [], []
    for si, (s, talks) in enumerate(zip(states, all_talks)):
        st, plan, seller_prices = state_view(s["scenario"], s["hist"], s["round"], s["price"])
        for ti, talk in enumerate(talks):
            problems = check_talk(talk, plan, st, seller_prices)
            cells.append({"state": si, "talk_i": ti, "talk": talk, "problems": problems, "replies": []})
            if not problems:
                jobs += [(len(cells) - 1, j) for j in range(args.m)]
    lock = threading.Lock()

    def reply(job):
        ci, _ = job
        cell = cells[ci]
        s = states[cell["state"]]
        sc = RLVRScenario(**{k: v for k, v in s["scenario"].items() if k in _SC})
        msg = format_action_message("buyer", "BUY", s["price"], sc, cell["talk"])
        turn = {"round": s["round"], "role": "buyer", "message": msg,
                "action": {"role": "buyer", "action": "offer", "price": s["price"], "raw": msg, "valid": True}}
        try:
            act, _raw = seller.act(scenario=sc, history=list(s["hist"]) + [turn], round_id=s["round"], max_turns=MAX_TURNS)
            res = (act.action, act.price)
        except Exception as exc:
            res = ("error", str(exc)[:80])
        with lock:
            cell["replies"].append(res)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(reply, jobs))

    # 3) rewards
    def value(s, action, price):
        sc, B = s["scenario"], float(s["scenario"]["buyer_budget"])
        C, x = float(sc["seller_cost"]), s["price"]
        if action == "accept":
            return float(np.clip((B - x) / (B - C), -1, 1)) if B != C else 0.0
        if action == "walk_away" or s["round"] >= MAX_TURNS:
            return 0.0
        prev_c = None
        for t in s["hist"]:
            a = t.get("action") or {}
            if t["role"] == "seller" and a.get("action") == "offer" and a.get("price"):
                prev_c = a["price"]
        c = price if (action == "offer" and price) else prev_c
        f = critic_features(s["round"], x / B, c / B if c else None, action == "offer",
                            C / B, sc["reference_price"] / B)
        # after a non-terminal reply the worst outcome is no deal (0): the DT planner never overshoots
        return float(np.clip(critic.predict(np.array([f]))[0], 0.0, 1.0))

    for cell in cells:
        s = states[cell["state"]]
        ok = [(a, p) for a, p in cell["replies"] if a != "error"]
        cell["reward"] = 0.0 if cell["problems"] else (float(np.mean([value(s, a, p) for a, p in ok])) if ok else None)

    by_state = defaultdict(list)
    for cell in cells:
        if cell["reward"] is not None:
            by_state[cell["state"]].append(cell)
    rows, stats = [], defaultdict(float)
    for si, group in by_state.items():
        R = np.array([c["reward"] for c in group])
        stats["states"] += 1
        if len(R) < 2 or R.std() < 0.01:
            stats["flat_groups"] += 1
            continue
        A = (R - R.mean()) / (R.std() + 1e-6)
        for c, a in zip(group, A):
            rows.append({"messages": [{"role": "user", "content": states[si]["prompt"]},
                                      {"role": "assistant", "content": c["talk"]}],
                         "weight": float(a), "item": states[si]["item"]})
    replies = [a for c in cells for a, _ in c["replies"]]
    stats.update({"rows": len(rows), "talks": len(cells),
                  "invalid_rate": float(np.mean([bool(c["problems"]) for c in cells])) if cells else 0.0,
                  "mean_reward": float(np.mean([c["reward"] for c in cells if c["reward"] is not None])),
                  "p_accept": float(np.mean([a == "accept" for a in replies])) if replies else 0.0,
                  "p_walk": float(np.mean([a == "walk_away" for a in replies])) if replies else 0.0,
                  "p_counter": float(np.mean([a == "offer" for a in replies])) if replies else 0.0,
                  "seller_errors": int(sum(a == "error" for a in replies)),
                  "mean_talk_chars": float(np.mean([len(c["talk"]) for c in cells])) if cells else 0.0,
                  "critic_cv": cv})
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out.with_suffix(".details.jsonl"), "w") as f:
        for c in cells:
            s = states[c["state"]]
            f.write(json.dumps({**{k: c[k] for k in ("state", "talk_i", "talk", "problems", "replies", "reward")},
                                "item": s["item"], "round": s["round"], "x": s["price"] / s["scenario"]["buyer_budget"],
                                "deployed_talk": s["deployed_talk"]}, ensure_ascii=False) + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}), flush=True)


if __name__ == "__main__":
    main()
