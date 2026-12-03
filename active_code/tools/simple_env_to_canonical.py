#!/usr/bin/env python
"""Convert Simple_Env episode logs into the canonical schema of
``tools/measure_negotiation_surface.py``.

Kept separate from the measurement tool on purpose: each environment writes one
small extractor like this, and the measurement code stays environment-free.  This
one also serves as the reference implementation for the NegotiationArena and
AgenticPay extractors.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
from pathlib import Path

NON_VARIANT = {"failed", "error", "skipped"}


def parse_action(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = ast.literal_eval(raw)
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run directories to read")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-synthetic", action="store_true", default=True)
    args = ap.parse_args()

    written = 0
    with open(args.out, "w") as sink:
        for run in args.runs:
            for path in sorted(glob.glob(f"{run}/**/*_episodes.jsonl", recursive=True)):
                variant = Path(path).name.replace("_episodes.jsonl", "")
                if variant in NON_VARIANT or "_invalid" in path:
                    continue
                for line in open(path, errors="ignore"):
                    if not line.strip():
                        continue
                    try:
                        ep = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    sc = ep.get("scenario")
                    if not isinstance(sc, dict) or "buyer_budget" not in sc:
                        continue
                    item = str(sc.get("item_id", ""))
                    if args.exclude_synthetic and item.startswith("synthetic"):
                        continue
                    reference = float(sc.get("reference_price") or 0.0)
                    turns = []
                    for turn in ep.get("transcript") or []:
                        action = parse_action(turn.get("action"))
                        verb = str(action.get("action") or "").lower()
                        turns.append({
                            "role": "self" if turn.get("role") == "buyer" else "opponent",
                            "round": int(turn.get("round") or 0),
                            "price": (float(action["price"]) if action.get("price") is not None else None),
                            "action": verb or "message",
                            "message": turn.get("message") or "",
                        })
                    sink.write(json.dumps({
                        "episode_id": f"{item}|{variant}|{ep.get('rollout')}",
                        "scenario_id": item,
                        "own_cap": float(sc["buyer_budget"]),
                        "opponent_reservation": float(sc["seller_cost"]),
                        "features": {"log_price": math.log(max(1e-6, reference))} if reference > 0 else {},
                        "turns": turns,
                    }, ensure_ascii=False) + "\n")
                    written += 1
    print(f"已写 {written} 个 episode -> {args.out}")


if __name__ == "__main__":
    main()
