#!/usr/bin/env python
"""Convert AgenticPay multi-seller logs into the canonical schema of
``tools/measure_negotiation_surface.py``.

One canonical episode per ``(log, seller)`` thread
--------------------------------------------------
AgenticPay runs two sellers per task.  A response surface is a property of *one*
counterparty, so each seller's thread becomes its own canonical episode.  That is
the right unit for measurement but not for decision-making: choosing which seller
to close with is part of the policy and is handled separately.

Two topologies, both parsed
---------------------------
* **Parallel** (``Round N - Parallel Negotiation Output``): both threads advance
  every round, offers carry ``### BUYER_PRICE($X) ###`` / ``### SELLER_PRICE($Y) ###``.
* **Sequential** (``Round N - Sequential Negotiation Output``): the buyer *picks* one
  seller per round, and offers are multi-issue ``<contract>`` JSON objects with a
  ``price`` plus delivery/return/packaging terms.

Only the price dimension is extracted, and that is a deliberate scope choice rather
than an oversight.  The project's headline metric is the official BuyerScore, which
the logs state as::

    BuyerScore = 0.99^rounds * (Db + Wb * u_b + Eb) = 0.99^rounds * (10 + 80*u_b + 10)
    u_b        = (buyer_max_price - final_price) / (buyer_max_price - selected_seller_min_price)

so the objective depends on price and round count only.  The non-price terms still
matter because they change whether a seller accepts, which is exactly what the
measured response surface captures.

Ground truth, and why it is read from the transcript
----------------------------------------------------
``task_results.jsonl`` carries ``buyer_max_price`` and ``seller{1,2}_min_price`` for
only some runs.  Over 5,034 distinct logs: 815 have both the JSON fields and the
figures printed in the reward-accounting lines, 225 have only the printed figures,
18 only the JSON fields, and 3,976 neither.  So the transcript is the more complete
source and is used as a fallback.  These values are labels only -- nothing in the
framework reads them at decision time.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

_ROUND_RE = re.compile(r"^Round (\d+) - (?:Parallel|Sequential) Negotiation Output", re.MULTILINE)
_THREAD_RE = re.compile(r"^\[SELLER (\d+) Conversation\]:", re.MULTILINE)
_BUYER_PRICE_RE = re.compile(r"###\s*BUYER_PRICE\(\$?([0-9]+(?:\.[0-9]+)?)\)\s*###")
_SELLER_PRICE_RE = re.compile(r"###\s*SELLER_PRICE\(\$?([0-9]+(?:\.[0-9]+)?)\)\s*###")
_CONTRACT_RE = re.compile(r"<contract>\s*(\{.*?\})\s*</contract>", re.DOTALL)
_DEAL_RE = re.compile(r"DEAL MADE with Seller (\d+)")
_BUYER_MAX_RE = re.compile(r"buyer_max(?:_price)?[=(]\$?([0-9]+(?:\.[0-9]+)?)")
_MIN_RE = {1: re.compile(r"seller1_min(?:_price)?[=(]\$?([0-9]+(?:\.[0-9]+)?)"),
           2: re.compile(r"seller2_min(?:_price)?[=(]\$?([0-9]+(?:\.[0-9]+)?)")}


def read_results(patterns: List[str]) -> Iterator[Dict[str, Any]]:
    seen = set()
    for pattern in patterns:
        for path in sorted(glob.glob(pattern, recursive=True)):
            if "task_results" not in os.path.basename(path):
                continue
            for line in open(path, errors="ignore"):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = row.get("log_path")
                if not key or key in seen:
                    continue
                seen.add(key)
                yield row


def contract_price(blob: str) -> Optional[float]:
    try:
        value = json.loads(blob).get("price")
        return float(value) if isinstance(value, (int, float)) else None
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
        return None


def first_price(text: str) -> Optional[float]:
    """Price of the first offer in ``text``, from either offer encoding."""
    tagged = _BUYER_PRICE_RE.search(text) or _SELLER_PRICE_RE.search(text)
    if tagged:
        return float(tagged.group(1))
    contract = _CONTRACT_RE.search(text)
    return contract_price(contract.group(1)) if contract else None


def strip_protocol(text: str) -> str:
    """What was said, with the price tags and contract JSON removed.

    The classifier must see language, not the number it is trying to predict --
    the same reason digits are masked when the probe is fitted.
    """
    out = _CONTRACT_RE.sub(" ", text)
    out = _SELLER_PRICE_RE.sub(" ", out)
    out = _BUYER_PRICE_RE.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip()


def ground_truth(row: Dict[str, Any], text: str) -> Tuple[Optional[float], Dict[int, Optional[float]]]:
    cap = row.get("buyer_max_price")
    if not isinstance(cap, (int, float)):
        found = _BUYER_MAX_RE.search(text)
        cap = float(found.group(1)) if found else None
    mins: Dict[int, Optional[float]] = {}
    for seller in (1, 2):
        value = row.get(f"seller{seller}_min_price")
        if not isinstance(value, (int, float)):
            found = _MIN_RE[seller].search(text)
            value = float(found.group(1)) if found else None
        mins[seller] = float(value) if isinstance(value, (int, float)) else None
    return (float(cap) if isinstance(cap, (int, float)) else None), mins


def split_rounds(text: str) -> List[Tuple[int, str]]:
    marks = [(int(m.group(1)), m.start()) for m in _ROUND_RE.finditer(text)]
    out = []
    for index, (number, start) in enumerate(marks):
        end = marks[index + 1][1] if index + 1 < len(marks) else len(text)
        out.append((number, text[start:end]))
    return out


def split_threads(block: str) -> Dict[int, str]:
    marks = [(int(m.group(1)), m.start()) for m in _THREAD_RE.finditer(block)]
    out: Dict[int, str] = {}
    for index, (seller, start) in enumerate(marks):
        end = marks[index + 1][1] if index + 1 < len(marks) else len(block)
        out[seller] = block[start:end]
    return out


def convert(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    path = row.get("log_path")
    if not path or not os.path.exists(path):
        return []
    try:
        raw = open(path, errors="ignore").read()
    except OSError:
        return []
    #: FRAMEWORK_TRACE lines are our own planner's internals, not dialogue.
    text = "\n".join(l for l in raw.splitlines() if not l.startswith("FRAMEWORK_TRACE"))
    cap, mins = ground_truth(row, text)
    if cap is None or cap <= 0:
        return []
    rounds = split_rounds(text)
    if not rounds:
        return []
    deal = _DEAL_RE.search(text)
    deal_with = int(deal.group(1)) if deal else None
    last_round = max(number for number, _ in rounds)

    threads: Dict[int, List[Dict[str, Any]]] = {1: [], 2: []}
    for number, block in rounds:
        for seller, thread in split_threads(block).items():
            if seller not in threads:
                continue
            parts = thread.split("[SELLER]:", 1)
            buyer_side = parts[0]
            seller_side = parts[1] if len(parts) > 1 else ""
            our_price = first_price(buyer_side)
            if our_price is not None:
                threads[seller].append({
                    "role": "self", "round": number, "price": our_price,
                    "action": "offer",
                    "message": strip_protocol(buyer_side.split("[BUYER]:", 1)[-1]),
                })
            if not seller_side:
                continue
            their_price = first_price(seller_side)
            # A deal is announced once, in the round it happens; every other reply is a
            # counter.  Attributing accept to every round of the winning thread was a
            # bug in the first version of this extractor.
            accepted = (deal_with == seller and number == last_round)
            threads[seller].append({
                "role": "opponent", "round": number, "price": their_price,
                "action": "accept" if accepted else ("offer" if their_price is not None else "message"),
                "message": strip_protocol(seller_side),
            })

    out = []
    for seller, turns in threads.items():
        reservation = mins.get(seller)
        if reservation is None or not turns:
            continue
        if not any(t["role"] == "self" for t in turns):
            continue
        out.append({
            "episode_id": f"{path}|s{seller}",
            #: Group by the economic configuration: the same (cap, min1, min2) triple
            #: recurs across variants and seeds, so a text model must not be able to
            #: recognise a configuration it has already been trained on.
            "scenario_id": f"cap{cap:g}|m1{mins.get(1)}|m2{mins.get(2)}",
            "own_cap": cap,
            "opponent_reservation": reservation,
            "features": {"log_cap": math.log(max(1e-6, cap))},
            "opponent_type": f"seller{seller}",
            "buyer_variant": row.get("buyer_variant"),
            "task_family": row.get("task_family"),
            "topology": "sequential" if "Sequential Negotiation" in text else "parallel",
            "selected_seller": deal_with,
            "run": f"{row.get('buyer_variant')}|{row.get('task')}",
            "turns": turns,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--topology", choices=["all", "parallel", "sequential"], default="all")
    args = ap.parse_args()

    keep = {v.strip() for v in args.variants.split(",") if v.strip()}
    written = tasks = skipped = 0
    kinds: Dict[str, int] = {}
    with open(args.out, "w") as sink:
        for row in read_results(args.results):
            if keep and row.get("buyer_variant") not in keep:
                continue
            tasks += 1
            produced = convert(row)
            if not produced:
                skipped += 1
                continue
            for item in produced:
                if args.topology != "all" and item["topology"] != args.topology:
                    continue
                kinds[item["topology"]] = kinds.get(item["topology"], 0) + 1
                sink.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1
    print(f"task 日志 {tasks} -> 规范 episode {written}（跳过 {skipped} 个无日志/无真值/无轮次）")
    print(f"  按拓扑: {kinds}  ->  {args.out}")


if __name__ == "__main__":
    main()
