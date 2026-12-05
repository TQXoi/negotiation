"""Simple_Env with several sellers: one buyer, N sealed seller channels, a global message budget.

Mirror of the seller-side environment of Liu et al. 2026 (arXiv 2607.05863) on the buyer side.  Design and
pre-registered criteria: docs/shared/2026-10-12_SimpleEnv多卖家版_设计_CN.md.

* Every seller opens its channel with an ask (round 1 of that channel).
* Each buyer message targets one seller (global budget T, at most K per seller); that seller replies.  Seller replies
  are not counted.
* Buyer actions: [BUY] $x, [DEAL] $a (the target's standing ask), [QUIT] (ends the negotiation).
* The episode ends at the first deal, a buyer [QUIT], when no channel is active (seller quit or cap reached), or when
  the budget is spent.
* Reward: min{1, (B - P) / (B - cheapest seller's cost)} for a deal at P; 0 without a deal; -1 for a buyer violation
  (bid above budget, [DEAL] not matching the target's ask, inactive or missing target, unparseable reply).
* Seller costs: list price x one of three tiers per seller, slots permuted per episode; seeded by (item, rollout) so
  every arm meets the same sellers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (  # noqa: E402
    RLVRScenario, RegulatedLLMSeller, format_action_message, parse_action,
)
from experiments.model_clients import make_model_client  # noqa: E402

N_SELLERS, T_BUDGET, K_CAP = 3, 7, 3
COST_TIERS = ((0.20, 0.35), (0.50, 0.65), (0.80, 0.95))     # x list price; see the design doc
SELLER_TURNS = K_CAP + 1                                     # opening + up to K buyer messages, as the seller sees it


@dataclass
class Channel:
    scenario: RLVRScenario            # this seller's view: its own cost
    history: List[Dict[str, Any]] = field(default_factory=list)
    n_msgs: int = 0                   # buyer messages sent to this seller
    closed: bool = False              # seller quit

    @property
    def active(self) -> bool:
        return not self.closed and self.n_msgs < K_CAP

    @property
    def standing_ask(self) -> Optional[float]:
        for turn in reversed(self.history):
            if turn["role"] == "seller":
                price = (turn.get("action") or {}).get("price")
                if isinstance(price, (int, float)):
                    return float(price)
        return None


@dataclass
class View:
    """What the buyer sees at its turn (seller costs are hidden by the buyer code, never read)."""
    base: RLVRScenario
    channels: List[Channel]
    step: int                         # 0-based index of this buyer message
    rollout: int

    @property
    def budget(self) -> float:
        return float(self.base.buyer_budget)

    @property
    def messages_left(self) -> int:
        return T_BUDGET - self.step

    def active(self) -> List[int]:
        return [j for j, ch in enumerate(self.channels) if ch.active]


@dataclass
class Move:
    target: Optional[int]
    tag: str                          # BUY / DEAL / QUIT, or INVALID
    price: Optional[float]
    talk: str
    trace: Dict[str, Any] = field(default_factory=dict)


def seller_costs(item_id: str, rollout: int, list_price: float):
    rng = np.random.default_rng(int(hashlib.md5(f"ms|{item_id}|{rollout}".encode()).hexdigest()[:8], 16))
    order = rng.permutation(N_SELLERS)
    costs = [round(float(rng.uniform(*COST_TIERS[t])) * list_price, 2) for t in order]
    return costs, [int(t) for t in order]


def run_episode(buyer, seller: RegulatedLLMSeller, base: RLVRScenario, rollout: int) -> Dict[str, Any]:
    costs, tiers = seller_costs(base.item_id, rollout, float(base.reference_price))
    channels = [Channel(replace(base, seller_cost=c)) for c in costs]
    mem: Dict[str, Any] = {}
    for ch in channels:                                      # every seller opens
        parsed, raw = seller.act(scenario=ch.scenario, history=[], round_id=1, max_turns=SELLER_TURNS)
        ch.history.append({"round": 1, "role": "seller", "message": raw, "action": parsed.to_dict()})
        ch.closed = parsed.action == "walk_away"
    B, c_min = float(base.buyer_budget), min(costs)
    status, reason, price, deal_seller, steps = "no_deal", "budget_spent", None, None, []
    for step in range(T_BUDGET):
        view = View(base, channels, step, rollout)
        if not view.active():
            reason = "no_active_channel"
            break
        move = buyer.act(view, mem)
        steps.append({"step": step, "target": move.target, "tag": move.tag, "price": move.price, "trace": move.trace})
        if move.tag == "QUIT":
            reason = "buyer_quit"
            break
        j = move.target
        bad = None
        if move.tag not in ("BUY", "DEAL"):
            bad = "unparseable"
        elif j is None or not (0 <= j < N_SELLERS) or not channels[j].active:
            bad = "inactive_or_missing_target"
        elif move.price is None or move.price > B + 1e-9:
            bad = "bid_above_budget"
        elif move.tag == "DEAL" and (channels[j].standing_ask is None or abs(move.price - channels[j].standing_ask) > 1e-6):
            bad = "deal_without_matching_ask"
        if bad:
            status, reason = "violation", bad
            break
        ch = channels[j]
        ch.n_msgs += 1
        rnd = ch.n_msgs + 1
        raw = format_action_message("buyer", move.tag, move.price, ch.scenario, move.talk)
        ch.history.append({"round": rnd, "role": "buyer", "message": raw, "action": parse_action("buyer", raw).to_dict()})
        if move.tag == "DEAL":
            status, reason, price, deal_seller = "deal", "buyer_accept", move.price, j
            break
        parsed, sraw = seller.act(scenario=ch.scenario, history=ch.history, round_id=rnd, max_turns=SELLER_TURNS)
        ch.history.append({"round": rnd, "role": "seller", "message": sraw, "action": parsed.to_dict()})
        if parsed.action == "accept":
            status, reason, price, deal_seller = "deal", "seller_accept", float(parsed.price), j
            break
        if parsed.action == "walk_away":
            ch.closed = True
    if status == "deal":
        reward = min(1.0, (B - price) / (B - c_min))
    else:
        reward = -1.0 if status == "violation" else 0.0
    return {
        "scenario": {**asdict(base), "seller_cost": None}, "rollout": rollout, "seller_costs": costs, "cost_tiers": tiers,
        "status": status, "terminal_reason": reason, "final_price": price, "deal_seller": deal_seller,
        "deal_tier": tiers[deal_seller] if deal_seller is not None else None,
        "deal_with_cheapest": deal_seller is not None and costs[deal_seller] == c_min,
        "reward": reward, "msgs_used": sum(ch.n_msgs for ch in channels),
        "sellers_engaged": sum(ch.n_msgs > 0 for ch in channels),
        "channels": [{"cost": ch.scenario.seller_cost, "closed": ch.closed, "n_msgs": ch.n_msgs, "history": ch.history}
                     for ch in channels],
        "steps": steps,
    }


def load_scenarios(path: str) -> List[RLVRScenario]:
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out.append(RLVRScenario(item_id=str(row["item_id"]), title=str(row.get("title", "")),
                                buyer_budget=float(row["buyer_budget"]), seller_cost=float(row["seller_cost"]),
                                reference_price=float(row["reference_price"]), category=str(row.get("category", "general")),
                                codename=str(row.get("codename", "")), description=str(row.get("description", "")),
                                features=str(row.get("features", "")) if not isinstance(row.get("features"), list)
                                else "; ".join(map(str, row["features"]))))
    return out


def main():
    from Simple_Env.multi_seller.buyers import make_buyer
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ms_mono,ms_og,ms_bpg_indep,ms_bpg_joint,ms_cano")
    ap.add_argument("--seller-model", required=True)
    ap.add_argument("--scenarios", default="Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first n items only (smoke tests)")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["NEGOTIATION_REDACT_PRIVATE_THOUGHT"] = "1"     # a seller never sees the buyer's Thought
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = load_scenarios(a.scenarios)[: a.limit or None]
    seller = RegulatedLLMSeller(make_model_client(a.seller_model), max_tokens=4000, temperature=0.7, top_p=1.0,
                                persona="neutral")
    arms = a.arms.split(",")
    buyers = {arm: make_buyer(arm) for arm in arms}
    locks = {arm: threading.Lock() for arm in arms}
    jobs = [(arm, sc, k) for k in range(a.rollouts) for sc in scenarios for arm in arms]   # interleaved arms

    def one(job):
        arm, sc, k = job
        t0 = time.time()
        for attempt in range(3):
            try:
                ep = run_episode(buyers[arm], seller, sc, k)
                break
            except Exception as exc:                               # transient server errors: retry, then record
                err = f"{type(exc).__name__}: {exc}"
                time.sleep(10)
        else:
            with locks[arm]:
                with open(out / "failed_episodes.jsonl", "a") as f:
                    f.write(json.dumps({"arm": arm, "item_id": sc.item_id, "rollout": k, "error": err}) + "\n")
            return
        ep.update(arm=arm, elapsed=round(time.time() - t0, 1))
        with locks[arm]:
            with open(out / f"{arm}_episodes.jsonl", "a") as f:
                f.write(json.dumps(ep) + "\n")

    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        list(pool.map(one, jobs))
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))


if __name__ == "__main__":
    main()
