#!/usr/bin/env python
"""Exact offline replay of the early-accept rule (M2b, 2026-11-25) on logged online runs.

For every logged episode of an arm, walk through its buyer turns.  At the first turn where the rule says
"accept the seller's standing ask now" (round >= accept_early_from, before the last round, ask <= budget), the
counterfactual outcome is known exactly: a deal at that ask (Simple_Env lets the buyer [DEAL] the seller's latest
[SELL] price).  Otherwise the logged outcome stands.  So "arm + rule" is evaluated without a simulator.

The rule's inputs are public: the dialogue so far, the strong model's cost estimate, and a belief (Z3: flat prior
+ hand-set v3 walk model; F3: F's public-data prior + v3 walk model fitted on training items).  The hidden cost is
read only to score the counterfactual deal, (B - p) / (B - C), the environment's reward.
The arm's own offer at that turn is used as "this round's offer"; later offers follow the skeleton.

Pre-specified (before looking at results): accept_early_from 3, accept_horizon 1, accept_q 0.5.  Other values are
reported as sensitivity only.

Usage: python tools/replay_early_accept_20261125.py runs/simple/concession_20261124/persona_r0 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from framework.bpg.concession_controller_20261124 import ControllerParams, early_accept, opening, weighted_quantile  # noqa: E402
from framework.bpg.dialogue import _episode_from_simple  # noqa: E402
from framework.bpg.ladder_20261123 import LLMQuantilePrior  # noqa: E402
from framework.bpg.public_fit_20261124 import PublicFit  # noqa: E402
from framework.bpg.threshold_seller_20261123 import ThresholdParams  # noqa: E402
from framework.bpg.walk_hazard_20261124 import PatienceParams  # noqa: E402
from framework.bpg.walk_hazard_v3_20261125 import HANDSET_V3, WalkAwareBeliefV3, WalkHazardV3  # noqa: E402

PRIOR = ROOT / "runs/simple/ladder_20261123/elicitation/prior_full_batch.jsonl"
F_CKPT = ROOT / "checkpoints/bpg/concession_F_20261124"
V3 = ROOT / "checkpoints/bpg/walk_v3_20261125/walk_hazard_v3.json"
ARMS = {"og_narrator_v2": "OG", "bpgCZ": "Z", "bpgCF": "F", "bpgF_dt_reader": "L3"}
PERSONAS = ("neutral", "begging", "insulting", "unyielding")
CONFIGS = {"pre": dict(accept_early_from=3, accept_horizon=1, accept_q=0.5),
           "h2": dict(accept_early_from=3, accept_horizon=2, accept_q=0.5),
           "from2": dict(accept_early_from=2, accept_horizon=1, accept_q=0.5),
           "q0.3": dict(accept_early_from=3, accept_horizon=1, accept_q=0.3)}

_G = {}


def _init():
    cq = LLMQuantilePrior(PRIOR).q
    f = PublicFit.load(F_CKPT)
    _G.update(cq=cq, beliefs={"Z3": (HANDSET_V3, ThresholdParams(), None), "F3": (WalkHazardV3.load(V3), f.params, f.logpi)})


def replay_file(args):
    path, persona, arm = args
    cq, out = _G["cq"], []
    for line in open(path):
        e = json.loads(line)
        sc = e["scenario"]; B, C = sc["buyer_budget"], sc["seller_cost"]
        ep_full = _episode_from_simple({"scenario": {**sc, "seller_cost": None, "max_turns": 6}, "transcript": e["transcript"],
                                        "variant": arm}, path, 0, allow_empty=True)
        q = cq.get(sc["item_id"]); c50 = q[1] if q else None
        x1 = opening(c50, ControllerParams())
        rec = {"item": sc["item_id"], "rollout": e["rollout"], "r": e["reward"], "status": e["status"], "cf": {}}
        for bname, (haz, params, logpi) in _G["beliefs"].items():
            b = WalkAwareBeliefV3(haz, params, c50=c50, list_level=ep_full.list_price / B, patience=PatienceParams(),
                                  logprior=logpi)
            fired = {k: None for k in CONFIGS}
            n_resp = 0
            rnd = 0
            counters = []
            last_b = None
            for i, t in enumerate(e["transcript"]):
                a = t.get("action") or {}
                if t["role"] == "seller":
                    # feed the belief the seller's reply (responses are in order)
                    if n_resp < len(ep_full.responses):
                        b.observe(ep_full.responses[n_resp], ep_full); n_resp += 1
                    if a.get("action") == "offer" and a.get("price"):
                        counters.append(a["price"])
                    continue
                rnd += 1
                if a.get("action") != "offer" or a.get("price") is None:
                    break                                    # buyer accepted / quit: game over
                if counters and rnd < 6:
                    c_b = counters[-1] / B
                    x = a["price"] / B
                    post, aT = b.posterior, b.g.aT
                    for k, cfg in CONFIGS.items():
                        if fired[k] is not None:
                            continue
                        p = replace(ControllerParams(), **cfg)
                        q_fut = weighted_quantile(aT, post, p.accept_q)
                        risk_at = lambda xs, kk, prev: b.walk_prob(xs, kk, 6, prev_x=np.nan if prev is None else prev)  # noqa: E731
                        ok, _ = early_accept(c_b, rnd, 6, x, last_b, x1, q_fut, risk_at, p)
                        if ok:
                            fired[k] = (rnd, (B - counters[-1]) / (B - C))
                last_b = a["price"] / B
            rec["cf"][bname] = {k: (None if v is None else [v[0], round(v[1], 6)]) for k, v in fired.items()}
        out.append(rec)
    return persona, arm, out


def boot(rows, n=4000, seed=0):
    items = [k for k, v in rows.items() if v]
    v = np.array([np.mean(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default="runs/simple/concession_20261125/early_accept_replay_r0")
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    run, out = Path(a.run), ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(run / p / "online" / f"{arm}_episodes.jsonl"), p, arm) for p in PERSONAS for arm in ARMS
            if (run / p / "online" / f"{arm}_episodes.jsonl").exists()]
    with Pool(min(a.procs, len(jobs)), initializer=_init) as pool:
        res = pool.map(replay_file, jobs)
    raw, summ = {}, {}
    for persona, arm, recs in res:
        raw[f"{persona}/{arm}"] = recs
        for bname in ("Z3", "F3"):
            for k in CONFIGS:
                rows_new, rows_d = defaultdict(list), defaultdict(list)
                fired = walk_avoided = 0; rew_new = []; st_new = defaultdict(int)
                for r in recs:
                    f = r["cf"][bname][k]
                    new = f[1] if f else r["r"]
                    rows_new[r["item"]].append(new); rows_d[r["item"]].append(new - r["r"])
                    if f:
                        fired += 1; walk_avoided += r["status"] == "walk_away"; st_new["deal"] += 1
                    else:
                        st_new[r["status"]] += 1
                n = len(recs)
                summ.setdefault(persona, {}).setdefault(ARMS[arm], {}).setdefault(bname, {})[k] = {
                    "reward_logged": round(float(np.mean([r["r"] for r in recs])), 4),
                    "reward_with_rule": boot(rows_new), "diff": boot(rows_d),
                    "fired": round(fired / n, 3), "fired_on_later_walk": round(walk_avoided / n, 3),
                    "walk_rate_logged": round(sum(r["status"] == "walk_away" for r in recs) / n, 3),
                    "walk_rate_with_rule": round(st_new["walk_away"] / n, 3),
                    "deal_rate_with_rule": round(st_new["deal"] / n, 3)}
    (out / "replay_raw.json").write_text(json.dumps(raw))
    (out / "replay_summary.json").write_text(json.dumps(summ, indent=1))
    for persona, by in summ.items():
        for arm, bb in by.items():
            for bname, cc in bb.items():
                s = cc["pre"]
                print(persona, arm, bname, "logged", s["reward_logged"], "-> rule", s["reward_with_rule"][0], "diff", s["diff"],
                      "fired", s["fired"], "walk", s["walk_rate_logged"], "->", s["walk_rate_with_rule"],
                      "| sens:", {k: cc[k]["diff"][0] for k in CONFIGS if k != "pre"})


if __name__ == "__main__":
    main()
