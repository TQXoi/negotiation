#!/usr/bin/env python
"""Convert NegotiationArena buy/sell logs into the canonical schema of
``tools/measure_negotiation_surface.py``.

Arena stores everything needed in each episode's ``game_state.json``:

* ``player_goals`` -> ``[{seller_goal: valuation}, {buyer_goal: valuation}]``, i.e.
  the seller's production cost and the buyer's maximum willingness to pay.  These
  are the reservation values; they are used only as labels.
* each ``game_state`` entry carries ``turn`` (0 = Player RED, 1 = Player BLUE),
  ``player_public_info_dict['message']`` (what was actually said),
  ``['player answer']`` (PROPOSAL / ACCEPT / REJECT / WITHDRAW) and the
  ``<other player proposed trade>`` line, from which the ZUP amount is the price.

Two differences from Simple_Env that a port has to keep in mind, and which are the
reason the surface must be re-measured rather than reused:

1. **The zone of agreement is much narrower.**  In the sampled episodes the seller's
   cost is 43 and the buyer's cap 63, so feasible prices span 0.68-1.00 of the cap,
   against 0.11-1.00 in Simple_Env.  Concession steps therefore live on a different
   scale, and a step-indexed surface fitted on one does not describe the other.
2. **Prices are integers**, so the smallest possible step is 1/cap rather than
   arbitrarily small.  The "no visible movement" bucket means something different.

A finding worth carrying over: the Arena seller discloses its own production cost in
the **public** message in 40.0% of seller messages and in 52.9% of episodes (306
logged episodes).  That is not a harness artifact as it was in Simple_Env -- nothing
is being forwarded that should not be -- it is what LLM negotiators do.  So the
probe has real signal here too, and any benchmark on this protocol is partly
measuring cost disclosure.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

_TRADE_RE = re.compile(r"Gives\s+ZUP\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_ANSWER_MAP = {
    "PROPOSAL": "offer",
    "ACCEPT": "accept",
    "REJECT": "reject",
    "WITHDRAW": "walk_away",
    "NONE": "message",
}


def reservation_values(state: Dict[str, Any]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {"seller": None, "buyer": None}
    for goal in state.get("player_goals") or []:
        wrapper = (goal or {}).get("_value") or {}
        kind = str(wrapper.get("_type") or "")
        valuation = ((wrapper.get("_value") or {}).get("_value") or {})
        if not isinstance(valuation, dict) or not valuation:
            continue
        value = float(list(valuation.values())[0])
        if kind == "seller_goal":
            out["seller"] = value
        elif kind == "buyer_goal":
            out["buyer"] = value
    return out


def parse_turn(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    public = entry.get("player_public_info_dict") or {}
    raw = str(entry.get("player_public_answer_string") or "")
    answer = str(public.get("player answer") or "").strip().upper()
    if not answer:
        found = re.search(r"<other player answer>\s*([A-Z]+)", raw)
        answer = found.group(1) if found else ""
    action = _ANSWER_MAP.get(answer, "message")
    price: Optional[float] = None
    trade = re.search(r"<other player proposed trade>(.*?)</other player proposed trade>", raw, re.S)
    if trade:
        amount = _TRADE_RE.search(trade.group(1))
        if amount:
            price = float(amount.group(1))
    message = str(public.get("message") or "")
    if not message:
        found = re.search(r"<other player message>(.*?)</other player message>", raw, re.S)
        message = found.group(1).strip() if found else ""
    return {"turn_index": entry.get("turn"), "round": entry.get("current_iteration"),
            "action": action, "price": price, "message": message}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True,
                    help="directories to scan for */arena_logs/*/episode_*/game_state.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--focal", choices=["buyer", "seller"], default="buyer",
                    help="which side the framework will play; sets own_cap and the label")
    args = ap.parse_args()

    #: turn index 0 is Player RED, the seller, in every logged buy/sell game.
    focal_index = 1 if args.focal == "buyer" else 0
    written = skipped = 0
    with open(args.out, "w") as sink:
        for root in args.logs:
            paths = sorted(glob.glob(f"{root}/**/arena_logs/*/episode_*/game_state.json", recursive=True))
            for path in paths:
                try:
                    state = json.load(open(path))
                except Exception:
                    skipped += 1
                    continue
                values = reservation_values(state)
                own_cap = values["buyer"] if args.focal == "buyer" else values["seller"]
                opponent = values["seller"] if args.focal == "buyer" else values["buyer"]
                if own_cap is None or opponent is None:
                    skipped += 1
                    continue
                turns: List[Dict[str, Any]] = []
                for entry in state.get("game_state") or []:
                    if not isinstance(entry, dict) or entry.get("turn") in (None, "None"):
                        continue
                    parsed = parse_turn(entry)
                    if parsed is None:
                        continue
                    turns.append({
                        "role": "self" if parsed["turn_index"] == focal_index else "opponent",
                        "round": int(parsed["round"]) if str(parsed["round"]).isdigit() else len(turns) + 1,
                        "price": parsed["price"],
                        "action": parsed["action"],
                        "message": parsed["message"],
                    })
                if not turns:
                    skipped += 1
                    continue
                relative = Path(path)
                arm = relative.parts[-5] if len(relative.parts) >= 5 else "unknown"
                #: ``arm`` is the directory that holds ``arena_logs``.  For the persona
                #: bootstrap that directory *is* the opponent's type, which is the label
                #: the persona classifier and the type-conditional surface both need.
                opponent_type = arm
                sink.write(json.dumps({
                    "episode_id": f"{arm}|{relative.parts[-3]}|{relative.parts[-2]}",
                    #: Arena resamples the valuations per episode, so the scenario is
                    #: the (cost, cap) pair rather than a product id.
                    "scenario_id": f"{args.focal}|cap{own_cap:g}|res{opponent:g}",
                    "own_cap": float(own_cap),
                    "opponent_reservation": float(opponent),
                    "features": {"log_cap": float(__import__("math").log(max(1e-6, own_cap)))},
                    "opponent_type": opponent_type,
                    "run": relative.parts[-3],
                    "turns": turns,
                }, ensure_ascii=False) + "\n")
                written += 1
    print(f"已写 {written} 个 episode（跳过 {skipped}） -> {args.out}")


if __name__ == "__main__":
    main()
