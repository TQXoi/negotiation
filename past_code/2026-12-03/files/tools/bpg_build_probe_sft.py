#!/usr/bin/env python
"""SFT data for the supervised belief probe: fit-pool seller replies -> above/below the true cost."""
import argparse, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.dialogue import iter_simple_env
from framework.bpg.evidence import probe_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="Simple_Env/research_splits/amazonhistoryprice_test128_random_budget0.8.jsonl")
ap.add_argument("--out", default="runs/bpg/sft_probe")
args = ap.parse_args()
test = {json.loads(l)["item_id"] for l in open(args.split)}
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
rows = {"train": [], "val": []}
seen = set()
for ep in iter_simple_env():
    if ep.item_id in test:
        continue
    split = "val" if int(hashlib.md5(ep.item_id.encode()).hexdigest(), 16) % 10 == 0 else "train"
    for resp in ep.responses:
        if resp.buyer_offer is None or resp.action == "accept":
            continue
        prompt = probe_prompt(resp, ep)
        if prompt in seen:          # identical logged states (re-run policies) add no information
            continue
        seen.add(prompt)
        label = "above" if resp.buyer_offer >= ep.seller_reservation else "below"
        rows[split].append({"messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": label}],
                            "item_id": ep.item_id, "label": label})
for split, rs in rows.items():
    random.Random(0).shuffle(rs)
    with (out / f"{split}.jsonl").open("w") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_above = sum(r["label"] == "above" for r in rs)
    print(split, len(rs), "rows", len({r["item_id"] for r in rs}), "items", f"above rate {n_above/len(rs):.3f}")
