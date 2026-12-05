"""Five distinct public states from historical trajectories; BPG vs direct; <=24 calls.
No seller endpoint or GPU service is accessed. No counterfactual reward is computed.
"""
from __future__ import annotations
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario
from framework.bpg.frontier_smoke_20261128 import FrontierBuyer, SubscriptionClient, MODEL, public_state

OUT = ROOT / "runs/frontier_smoke_20261128"
SOURCE = ROOT / "runs/simple/concession_20261125/persona_v3_r0"


def selected_states():
    states = []
    for persona in ("neutral", "unyielding"):
        path = SOURCE / persona / "online/bpgCZ3_episodes.jsonl"
        rows = [json.loads(line) for line in path.open() if line.strip()]
        # Eligibility depends only on availability of round-5 public prefixes, not reward or truth.
        eligible = [r for r in rows if any(t["role"] == "buyer" and t["round"] == 5 for t in r["transcript"])]
        row = min(eligible, key=lambda r: (r["scenario"]["item_id"], r["rollout"]))
        raw = row["scenario"]
        scenario = RLVRScenario(**{f.name: raw[f.name] for f in fields(RLVRScenario) if f.name in raw})
        for turn in ((1, 3, 5) if persona == "neutral" else (3, 5)):
            history = [t for t in row["transcript"] if t["round"] < turn]
            states.append(dict(id=f"{persona}_r{turn}", scenario=scenario, history=history, round=turn,
                               source=str(path.relative_to(ROOT)), item_id=scenario.item_id,
                               rollout=row["rollout"], source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Use authorized subscription quota")
    args = parser.parse_args()
    states = selected_states()
    manifest = dict(model=MODEL, modes=["bpg", "direct"], max_calls=24, states=len(states),
                    selection="first item/rollout with round 5, per persona; neutral rounds 1,3,5; unyielding 3,5",
                    context_max_rounds=6, seller_calls=0, prompt_max_bytes=12000,
                    timeout_seconds=120, retry=0, prior="no external elicited prior", controller="none",
                    limitation="fixed-state feasibility smoke; no new game reward; length-conditioned sample",
                    sources=[{k:v for k,v in s.items() if k not in ("scenario","history")} for s in states])
    if not args.execute:
        print(json.dumps(manifest, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "STOPPED.json").exists():
        raise RuntimeError("Smoke previously stopped; no automatic retry")
    manifest_path = OUT / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Existing manifest differs")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    client = SubscriptionClient(OUT)
    for state in states:
        for mode in ("bpg", "direct"):
            destination = OUT / f"{state['id']}_{mode}.json"
            if destination.exists():
                continue
            # A result-free invocation crash cannot be replayed as a new decision.
            marker = OUT / f"{state['id']}_{mode}.started"
            if marker.exists():
                raise RuntimeError("Incomplete decision: no automatic resume")
            marker.write_text("started")
            try:
                buyer = FrontierBuyer(client, mode)
                action, trace = buyer.act(scenario=state["scenario"], history=state["history"],
                                          round_id=state["round"], max_turns=6)
                record=dict(state_id=state["id"], mode=mode, action=action.to_dict(), trace=trace)
                destination.write_text(json.dumps(record, ensure_ascii=False, indent=2))
                print(json.dumps(dict(state_id=state["id"], mode=mode, action=action.action, price=action.price)), flush=True)
            except BaseException as exc:
                (OUT / "STOPPED.json").write_text(json.dumps(dict(state_id=state["id"], mode=mode, error=str(exc)), indent=2))
                raise


if __name__ == "__main__":
    main()
