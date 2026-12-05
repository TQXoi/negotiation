#!/usr/bin/env python
"""Analyse the online trial runs/simple/threshold_online_20261123/r0 (2026-11-23).

Per arm: mean reward, deal rate, mean price/budget on deals, rounds, share of episodes with a rewritten
seller turn.  Differences against OG and against L3, item-clustered bootstrap 95% CIs:
  primary   all episodes
  secondary paired exclusion: drop an (item, rollout) pair if either arm saw a rewritten seller turn
LLM-led diagnostics: how often the LLM's choice differed from the best-scored candidate.

Usage: python tools/analyze_threshold_online_20261123.py runs/simple/threshold_online_20261123/r0/online
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PH = ("I need to keep the price above my cost", "I cannot accept that offer, but I can counter",
      "I can make a counteroffer that stays above my cost")
NAMES = {"og_narrator_v2": "OG", "bpgF_dt_reader": "L3", "bpgT2_dt": "T2", "bpgT_dt_costfloor": "T_floor",
         "bpgLLM_led": "LLM-led", "bpgT2W_dt": "T2W", "bpgTW_dt_costfloor": "T_floorW", "bpgCZ": "Z", "bpgCF": "F",
         "bpgCZ2": "Z2", "bpgCF2": "F2", "bpgCZ3": "Z3", "bpgCF3": "F3"}


def load(d: Path, arm: str):
    eps = {}
    f = d / f"{arm}_episodes.jsonl"
    if not f.exists():
        return eps
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        sc = e["scenario"]["item_id"] if isinstance(e["scenario"], dict) else e["scenario"]
        rw = any(any(p in (t.get("message") or "") for p in PH) for t in e["transcript"] if t["role"] == "seller")
        eps[(sc, e["rollout"])] = dict(r=e["reward"], deal=e["status"] == "deal", price=e.get("final_price"),
                                       budget=e["scenario"]["buyer_budget"] if isinstance(e["scenario"], dict) else None,
                                       rounds=e.get("rounds"), rw=rw, trace=e.get("framework_trace"))
    return eps


def boot(rows, n=4000, seed=0):
    items = [k for k, v in rows.items() if v]
    if not items:
        return None
    v = np.array([np.mean(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4),
            len(items)]


def llm_choice_stats(eps):
    n = same = 0
    for e in eps.values():
        for step in e["trace"] or []:
            bpg = step.get("bpg") if isinstance(step, dict) else None
            diag = ((bpg or {}).get("plan") or {}).get("diagnostics") or {}
            cands = diag.get("candidates")
            if not cands:
                continue
            n += 1
            best = int(np.argmax([c.get("exp_saving", 0) for c in cands])) + 1
            same += int(diag.get("choice") == best)
    return {"turns": n, "chose_best_scored": round(same / n, 3) if n else None}


def main():
    d = Path(sys.argv[1])
    arms = [a for a in NAMES if (d / f"{a}_episodes.jsonl").exists()]
    data = {a: load(d, a) for a in arms}
    keys = sorted(set.intersection(*[set(v) for v in data.values()])) if data else []
    res = {"dir": str(d), "paired_episodes": len(keys), "arms": {}}
    for a in arms:
        e = data[a]
        rs = [e[k] for k in keys]
        deals = [x for x in rs if x["deal"] and x["price"] is not None and x["budget"]]
        res["arms"][NAMES[a]] = {
            "n": len(rs), "reward": round(float(np.mean([x["r"] for x in rs])), 4) if rs else None,
            "deal_rate": round(float(np.mean([x["deal"] for x in rs])), 3) if rs else None,
            "price_over_budget": round(float(np.mean([x["price"] / x["budget"] for x in deals])), 3) if deals else None,
            "rounds": round(float(np.mean([x["rounds"] or 0 for x in rs])), 2) if rs else None,
            "eps_with_rewrite": round(float(np.mean([x["rw"] for x in rs])), 3) if rs else None}
    for base in ("og_narrator_v2", "bpgF_dt_reader"):
        if base not in data:
            continue
        for a in arms:
            if a == base or (a == "og_narrator_v2" and base == "bpgF_dt_reader"):
                continue
            allr, pair = defaultdict(list), defaultdict(list)
            for k in keys:
                diff = data[a][k]["r"] - data[base][k]["r"]
                allr[k[0]].append(diff)
                if not (data[a][k]["rw"] or data[base][k]["rw"]):
                    pair[k[0]].append(diff)
            res.setdefault("diff", {})[f"{NAMES[a]} - {NAMES[base]}"] = {"all": boot(allr), "paired_exclusion": boot(pair)}
    if "bpgLLM_led" in data:
        res["llm_led_choice"] = llm_choice_stats(data["bpgLLM_led"])
    out = d.parent / "analysis.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
