#!/usr/bin/env python
"""Offline check of the LLM-led belief (2026-11-23): does letting our own LLM read the seller help predict
the seller's next move?  Needs a running model server (--model-spec); label-free metric.

Same metric as tools/offline_threshold_check_20261123.py (accept-vs-not log loss of the next seller reply,
from the public dialogue before it), on a fixed sample of logged episodes from the 802 training items.
Arms: T2 (curve, actions only) vs LLM-led (curve, actions + the LLM's reading of every seller message).
The supervised L3 reference for the same episodes comes from that script's run (r2).

Usage: python tools/offline_llmled_check_20261123.py --model-spec openai@http://127.0.0.1:8061/v1:<name> \
           --out runs/simple/ladder_20261123/llmled_offline_r0 --n-episodes 400
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framework.bpg.ladder_20261123 import is_rewritten, load_pool  # noqa: E402
from framework.bpg.llm import LLMRunner  # noqa: E402
from framework.bpg.llm_led_20261123 import LLMLedAgent, LLMLedBelief, LLMLedParams  # noqa: E402
from framework.bpg.generator import TemplateGenerator  # noqa: E402
from framework.bpg.threshold_seller_20261123 import ROUND_AWARE, ThresholdBelief  # noqa: E402


def ci(rows, n_boot=2000, seed=0):
    items = [k for k, v in rows.items() if v]
    sums = np.array([sum(rows[i]) for i in items]); cnt = np.array([len(rows[i]) for i in items])
    rng = np.random.default_rng(seed)
    bs = [sums[p].sum() / cnt[p].sum() for p in (rng.integers(0, len(items), len(items)) for _ in range(n_boot))]
    return [round(float(sums.sum() / cnt.sum()), 4), *[round(float(v), 4) for v in np.quantile(bs, [0.025, 0.975])]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-spec", required=True)
    ap.add_argument("--out", default="runs/simple/ladder_20261123/llmled_offline_r0")
    ap.add_argument("--n-episodes", type=int, default=400)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pool = [ep for ep in load_pool() if ep.seller_reservation is not None]
    rng = np.random.default_rng(20261123)
    sample = [pool[i] for i in sorted(rng.choice(len(pool), size=min(a.n_episodes, len(pool)), replace=False))]
    runner = LLMRunner(a.model_spec, str(out / "llm_cache.jsonl"), workers=a.workers)
    agent = LLMLedAgent(runner, TemplateGenerator())
    t0 = time.time()
    # all readings in parallel (cached), then replay sequentially
    jobs = [(ep, r) for ep in sample for r in ep.responses]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex:
        readings = list(ex.map(lambda j: agent.read(*j), jobs))
    rd = {(id(ep), r.index): x for (ep, r), x in zip(jobs, readings)}
    print(f"{len(jobs)} readings in {time.time() - t0:.0f}s", flush=True)

    loss = defaultdict(lambda: defaultdict(list))
    byk = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    stance_counts = defaultdict(int)
    for ep in sample:
        T, L = ep.max_turns, ep.list_price / ep.budget
        arms = {"T2": ThresholdBelief(ROUND_AWARE, list_level=L), "LLM_led": LLMLedBelief(LLMLedParams(), list_level=L)}
        for k, resp in enumerate(ep.responses):
            x = resp.buyer_offer / ep.budget if resp.buyer_offer is not None else None
            if x is not None and not is_rewritten(resp):
                y = resp.action == "accept"
                for name, b in arms.items():
                    pa = float(np.clip(b.predict(x, resp.round, T)["accept"], 1e-6, 1 - 1e-6))
                    l = -np.log(pa if y else 1 - pa)
                    loss[name][ep.item_id].append(l)
                    byk[name][f"k{min(k, 3)}"][ep.item_id].append(l)
            for name, b in arms.items():
                b.observe(resp, ep)
            r = rd[(id(ep), resp.index)]
            stance_counts[r.stance] += 1
            arms["LLM_led"].apply_reading(r, resp.round, T, ep.budget)
    res = {"n_episodes": len(sample), "model_spec": a.model_spec, "params": {k: v for k, v in LLMLedParams().__dict__.items()
                                                                               if k != "curve_params"},
           "logloss_accept": {n: ci(v) for n, v in loss.items()},
           "by_k": {n: {k: ci(v) for k, v in sorted(d.items())} for n, d in byk.items()},
           "stances": dict(stance_counts)}
    rows = {i: [p - q for p, q in zip(loss["LLM_led"][i], loss["T2"][i])] for i in loss["T2"]}
    res["LLM_led_minus_T2"] = ci(rows)
    (out / "llmled_offline.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("logloss_accept", "LLM_led_minus_T2", "stances")}), flush=True)


if __name__ == "__main__":
    main()
