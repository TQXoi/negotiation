#!/usr/bin/env python
"""Adapt the BPG artifacts to a new seller with a few games against it (Simple_Env, first-128 split).

Refits the seller-response model and the language-evidence calibration on the original fit data
(logs on the 802 training items + the on-policy runs used for checkpoints/bpg/simple_first128_v2b)
plus the new-seller games, which are up-weighted by replication (--weight) because they are few.
Everything else (prior, belief temperatures, offer support) is copied unchanged, so the only
difference from the original artifacts is the new-seller data.  Needs the base model at --model-spec
to extract language evidence from the new seller's messages.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.dialogue import iter_simple_env  # noqa: E402
from framework.bpg.evidence import LanguageEvidence, LanguageEvidenceModel, extraction_prompt  # noqa: E402
from framework.bpg.llm import LLMRunner  # noqa: E402
from framework.bpg.seller_model import SellerResponseModel  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-seller-runs", nargs="+", required=True, help="games against the new seller (training items)")
    ap.add_argument("--weight", type=int, default=20, help="replication of the new-seller games in the fit")
    ap.add_argument("--base-artifacts", default="checkpoints/bpg/simple_first128_v2b")
    ap.add_argument("--base-extra-runs", nargs="*", default=["runs/bpg/onpolicy_fitpool256_v2a"])
    ap.add_argument("--base-evidence", default="runs/bpg/c1_replay_first128_v2b/evidence.jsonl")
    ap.add_argument("--cal-episodes", type=int, default=2500)
    ap.add_argument("--model-spec", default="openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    test_items = {json.loads(l)["item_id"] for l in open(TEST) if l.strip()}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base_artifacts)
    for f in ("belief_config.json", "offer_support.json", "scenario_cost_prior.json"):
        shutil.copy(base / f, out / f)

    fit_eps = [e for e in iter_simple_env() if e.item_id not in test_items]
    extra = [e for e in iter_simple_env(args.base_extra_runs) if e.item_id not in test_items]
    new = [e for e in iter_simple_env(args.new_seller_runs) if e.item_id not in test_items]
    assert new, "no new-seller games found"
    print(json.dumps({"base_log_episodes": len(fit_eps), "base_extra_episodes": len(extra),
                      "new_seller_episodes": len(new), "new_seller_items": len({e.item_id for e in new}),
                      "weight": args.weight}), flush=True)

    old = SellerResponseModel.load(base / "seller_model.pkl")
    sm = SellerResponseModel(interactions=old.uses_interactions).fit(fit_eps + extra + new * args.weight)
    sm.save(out / "seller_model.pkl")
    print("seller model:", json.dumps(sm.meta), flush=True)

    # language calibration: the original calibration sample, plus the new seller's messages
    evidence = {}
    for line in open(args.base_evidence):
        row = json.loads(line)
        evidence[row["id"]] = LanguageEvidence(**{k: row[k] for k in ("offer_assessment", "firmness", "stated_floor", "quote")},
                                               parsed=row.get("parsed", True))
    rng = random.Random(20260929)
    cal = list(fit_eps)
    rng.shuffle(cal)
    cal = cal[: args.cal_episodes]
    base_rows = [(r, e, evidence[f"{e.key}/{r.index}"]) for e in cal for r in e.responses if f"{e.key}/{r.index}" in evidence]
    runner = LLMRunner(args.model_spec, out / "llm_cache.jsonl", workers=48)
    resps = [(r, e) for e in new for r in e.responses]
    texts = runner.many([extraction_prompt(r, e) for r, e in resps], max_tokens=160)
    new_rows = [(r, e, LanguageEvidence.from_text(t)) for (r, e), t in zip(resps, texts)]
    lm = LanguageEvidenceModel().fit(base_rows + new_rows * args.weight)
    lm.save(out / "language_evidence.json")
    print("language model:", json.dumps({"base_rows": len(base_rows), "new_rows": len(new_rows), **lm.meta}), flush=True)


if __name__ == "__main__":
    main()
