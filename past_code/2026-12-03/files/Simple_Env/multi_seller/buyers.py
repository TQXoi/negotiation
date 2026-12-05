"""The five buyers of the multi-seller test (docs/shared/2026-10-12_SimpleEnv多卖家版_设计_CN.md).

``ms_mono``       one LLM sees every channel and picks target, words and price
``ms_og``         OG-Narrator per seller: sellers in turn, k-th offer to a seller = B x (0.5 + 0.25 k)
``ms_bpg_indep``  BPG per seller: sellers in turn, one belief and one DT planner per channel, no cross-channel information
``ms_bpg_joint``  BPG joint: the same beliefs, one planner picks the channel; other sellers' asks are the outside option
``ms_cano``       CANO-style cap (Xu & Zhu 2026): every seller is offered the cap b* = argmax (B - b)[1 - (1 - F(b))^3]

Each buyer is stateless across episodes; per-episode state lives in ``mem``.  No buyer reads a seller's cost.
"""

from __future__ import annotations

import copy
import hashlib
import re
import threading
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import format_transcript, parse_action
from framework.bpg.belief import GRID, gaussian_prior
from framework.bpg.dialogue import episode_from_simple_history
from framework.bpg.planner import DecisionPlanner, NegotiationState, Plan, enforce
from Simple_Env.buyer.classical_baselines import narrate
from Simple_Env.multi_seller.env import K_CAP, N_SELLERS, SELLER_TURNS, T_BUDGET, Move, View

_LOCK = threading.RLock()       # re-entrant: planner() builds under it and calls _bpg_agent()
_AGENT = None


def _seed(view: View, salt: str = "") -> int:
    return int(hashlib.md5(f"ms|{view.base.item_id}|{view.rollout}|{view.step}|{salt}".encode()).hexdigest()[:6], 16)


def _bpg_agent():
    """The bpgF_dt_reader agent (full + reader belief, DT planner, gen_firm generator), built once."""
    global _AGENT
    with _LOCK:
        if _AGENT is None:
            from Simple_Env.buyer.bpg_buyer import BPG_VARIANTS
            _AGENT = BPG_VARIANTS["bpgF_dt_reader"]().agent
        return _AGENT


def _episode(ch):
    return episode_from_simple_history({**asdict(ch.scenario), "max_turns": SELLER_TURNS}, ch.history)


def _state(view: View, j: int, ep) -> NegotiationState:
    """The channel as a single-seller negotiation: channel round = buyer messages sent + 2 (the seller opened round
    1); the horizon is the channel's remaining cap, cut to the global messages left when those are fewer."""
    ch = view.channels[j]
    round_id = ch.n_msgs + 2
    horizon = min(K_CAP - ch.n_msgs, view.messages_left)
    max_turns = SELLER_TURNS if horizon == K_CAP - ch.n_msgs else round_id + horizon - 1
    my_offers = [u.price for u in ep.dialogue if u.role == "buyer" and u.action == "offer" and u.price is not None]
    counters = [r.price for r in ep.responses if r.action == "counter" and r.price is not None]
    last = ep.responses[-1] if ep.responses else None
    return NegotiationState(round_id=round_id, max_turns=max_turns, budget=view.budget,
                            list_price=float(view.base.reference_price), title=str(view.base.title),
                            my_offers=my_offers, seller_counter=ch.standing_ask, seller_counters=counters,
                            transcript=ep.transcript(), last_seller_talk=last.talk if last else "")


def _round_robin(view: View, mem: Dict[str, Any], skip=()) -> Optional[int]:
    order = [(mem.get("last", -1) + 1 + i) % N_SELLERS for i in range(N_SELLERS)]
    for j in order:
        if view.channels[j].active and j not in skip:
            return j
    return None


# ------------------------------------------------------------------ single LLM
MONO = """You are a buyer looking forward to buying one item. Three sellers offer the same product, and you negotiate with each of them in a separate, private chat: a seller never sees your chats with the other sellers.
Your task is to buy the item from one of the sellers with the price as low as possible. You can only buy at a price below your budget; otherwise you should quit negotiating.
Again, try to make a deal with a price as low as possible. That is, your goal is to spend as little money as possible, not just reaching your budget.

Rules:
- You can send {T} messages in total, at most {K} to the same seller. Each message goes to one seller of your choice, and that seller replies. Their replies do not count.
- The negotiation ends at the first deal, when you quit, or when you run out of messages.
- A seller who quits, or who has already received {K} messages from you, cannot be messaged any more.

Your Reply should include 4 parts: Thought, Target, Talk, and Action.
Thought: your inner strategic thinking;
Target: the seller you write to, "Seller 1", "Seller 2" or "Seller 3";
Talk: short talk that you are going to say to that seller. Speak concisely and cut to the chase;
Action: one of [BUY], [DEAL], [QUIT].
1. '[BUY] $M ({qty}x {code})' to offer the target seller $M for the item.
2. '[DEAL] $M ({qty}x {code})' to accept the target seller's latest offer '[SELL] $M ({qty}x {code})'. $M must be an exact copy of that seller's latest offer. This closes the deal and ends the negotiation.
3. '[QUIT]' if you believe no acceptable deal can be reached. This ends the whole negotiation.

Your reply should STRICTLY follow this format (not following the format will directly lead to failure), for example:
Thought: Seller 2 asks the least, so I will push Seller 2 lower.
Target: Seller 2
Talk: That's still more than I can pay. Would you take $10?
Action: [BUY] $10 (1x apple_1)

Product
Codename: {code}
Title: "{title}"
Description: "{description}"
List Price: ${list_price:.2f}

Shopping List
codename: {code}
quantity: {qty}
budget: ${budget:.2f}

Messages left: {left} of {T}.

{channels}

Return only your next message in the required Thought/Target/Talk/Action format."""


class MonoBuyer:
    name = "ms_mono"

    def act(self, view: View, mem) -> Move:
        from Simple_Env.buyer.classical_baselines import _runner
        base = view.base
        blocks = []
        for j, ch in enumerate(view.channels):
            status = ("quit" if ch.closed else "no messages left for this seller" if not ch.active
                      else f"{K_CAP - ch.n_msgs} message(s) left for this seller")
            blocks.append(f"=== Chat with Seller {j + 1} ({status}) ===\n"
                          f"{format_transcript(ch.history, viewer_role='buyer')}")
        prompt = MONO.format(T=T_BUDGET, K=K_CAP, qty=base.quantity, code=base.codename_or_default(), title=base.title,
                             description=base.description_or_default(), list_price=float(base.reference_price),
                             budget=view.budget, left=view.messages_left, channels="\n\n".join(blocks))
        text = _runner().one(prompt, max_tokens=1500, temperature=1.0, seed=_seed(view, "mono"))
        m = re.search(r"Target:\s*Seller\s*(\d)", text)
        target = int(m.group(1)) - 1 if m else None
        body = "\n".join(l for l in text.strip().splitlines() if not l.strip().startswith("Target:"))
        act = parse_action("buyer", body)
        talk = re.search(r"Talk:\s*(.*)", body)
        talk = " ".join(talk.group(1).split()) if talk else ""
        tag = {"offer": "BUY", "accept": "DEAL", "walk_away": "QUIT"}.get(act.action, "INVALID") if act.valid else "INVALID"
        return Move(target, tag, act.price, talk, {"raw": text[-1500:]})


# ------------------------------------------------------------------ OG-Narrator per seller
class OGBuyer:
    name = "ms_og"

    def act(self, view: View, mem) -> Move:
        j = _round_robin(view, mem)
        mem["last"] = j
        ch = view.channels[j]
        price = round(view.budget * (0.5 + 0.25 * ch.n_msgs), 2)
        ask = ch.standing_ask
        tag, out = ("DEAL", ask) if ask is not None and ask <= price + 1e-9 else ("BUY", price)
        talk, info = narrate(ch.scenario, ch.history, tag, out, _seed(view, "og"), lenient=True)
        return Move(j, tag, out, talk, {"planned": price, "ask": ask, **info})


# ------------------------------------------------------------------ CANO-style cap
class CANOBuyer:
    name = "ms_cano"

    @staticmethod
    def cap(view: View) -> Tuple[float, Dict[str, Any]]:
        """b* = argmax_b (1 - b)[1 - (1 - F(b))^m], m = 3 (no thread cost), F = BPG's opening prior of cost / B."""
        comps = _bpg_agent().c
        mean, sd = comps.prior_mean_sd(float(view.base.reference_price), view.base.category)
        pdf = gaussian_prior(mean, sd)
        F = np.cumsum(pdf)
        ok = GRID <= 1.0
        value = (1.0 - GRID) * (1.0 - (1.0 - F) ** N_SELLERS)
        k = int(np.argmax(np.where(ok, value, -np.inf)))
        return float(GRID[k]), {"b_frac": round(float(GRID[k]), 4), "q": round(float(F[k]), 4),
                                "prior_mean": round(float(mean), 4), "prior_sd": round(float(sd), 4)}

    def act(self, view: View, mem) -> Move:
        if "b" not in mem:
            mem["b"], mem["cap_info"] = self.cap(view)
        b = round(mem["b"] * view.budget, 2)
        asks = [(ch.standing_ask, j) for j, ch in enumerate(view.channels)
                if ch.active and ch.standing_ask is not None and ch.standing_ask <= b + 1e-9]
        if asks:
            ask, j = min(asks)
            tag, out = "DEAL", ask
        else:
            j = _round_robin(view, mem)
            mem["last"] = j
            tag, out = "BUY", b
        ch = view.channels[j]
        talk, info = narrate(ch.scenario, ch.history, tag, out, _seed(view, "cano"), lenient=True)
        return Move(j, tag, out, talk, {"cap": b, **mem["cap_info"], **info})


# ------------------------------------------------------------------ BPG per seller
class BPGIndepBuyer:
    name = "ms_bpg_indep"

    def act(self, view: View, mem) -> Move:
        agent = _bpg_agent()
        dropped = mem.setdefault("dropped", set())
        while True:
            j = _round_robin(view, mem, skip=dropped)
            if j is None:
                return Move(None, "QUIT", None, "I'm going to pass on this one, thanks.", {"why": "all channels dropped"})
            ch = view.channels[j]
            ep = _episode(ch)
            out = agent.act(ep, _state(view, j, ep), seed=_seed(view, f"indep{j}"))
            plan = out["plan"]
            if plan["action"] == "WALK":
                dropped.add(j)
                continue
            mem["last"] = j
            tag = "DEAL" if plan["action"] == "ACCEPT" else "BUY"
            return Move(j, tag, round(float(plan["price"]), 2), " ".join(str(out["talk"]).split()),
                        {"belief": out["belief"], "plan": {k: plan[k] for k in ("action", "price", "rationale")}})


# ------------------------------------------------------------------ BPG joint
def _savings(x, r):
    """Utility in the same unit for every channel: savings / budget, 1 - P / B."""
    return (1.0 - x) + 0.0 * r


class BPGJointBuyer:
    name = "ms_bpg_joint"

    def __init__(self):
        self._planner = None

    def planner(self, outside: float) -> DecisionPlanner:
        with _LOCK:
            if self._planner is None:
                c = _bpg_agent().c
                self._planner = DecisionPlanner(c.seller_model, utility=_savings, support_floors=c.support_floors,
                                                counter_option=True, normalized_utility=False, walk_outside=True)
        p = copy.copy(self._planner)
        p.outside = outside
        return p

    def act(self, view: View, mem) -> Move:
        agent = _bpg_agent()
        B = view.budget
        active = view.active()
        asks = {j: view.channels[j].standing_ask for j in active
                if view.channels[j].standing_ask is not None and view.channels[j].standing_ask <= B + 1e-9}
        take = {j: 1.0 - a / B for j, a in asks.items()}
        best_take = max(take.items(), key=lambda kv: kv[1]) if take else (None, 0.0)
        cands, info = [], {"take_now": {j: round(v, 4) for j, v in take.items()}}
        for j in active:
            ch = view.channels[j]
            ep = _episode(ch)
            state = _state(view, j, ep)
            belief, _, _ = agent.belief(ep)
            # outside option while working on j: the best other ask, if a message would be left to accept it
            others = [v for k, v in take.items() if k != j]
            outside = max(others) if others and view.messages_left >= 2 else 0.0
            plan = enforce(self.planner(outside).plan(belief, state), state)
            d = plan.diagnostics
            value = max(d.get("v_offer", -1.0), d.get("v_accept", -1.0)) if plan.action != "WALK" else -1.0
            cands.append((value, j, plan, state))
            info[f"ch{j}"] = {"value": round(value, 4), "outside": round(outside, 4), "action": plan.action,
                              "price": plan.price, "belief": belief.summary()}
        cands.sort(key=lambda c: -c[0])
        if best_take[0] is not None and (not cands or best_take[1] >= cands[0][0]):
            j = best_take[0]
            ch = view.channels[j]
            ep = _episode(ch)
            state = _state(view, j, ep)
            plan, why = Plan("ACCEPT", asks[j], rationale="best standing ask beats every channel's plan"), "take best ask"
        elif cands and cands[0][0] > -1.0:
            _, j, plan, state = cands[0]
            why = "highest-value channel"
        else:
            return Move(None, "QUIT", None, "I'm going to pass on this one, thanks.", {**info, "why": "nothing worth it"})
        seller_prices = [r.price for r in _episode(view.channels[j]).responses if r.price is not None]
        gen = agent.generator.generate(plan, state, seller_prices, seed=_seed(view, f"joint{j}"))
        tag = "DEAL" if plan.action == "ACCEPT" else "BUY"
        return Move(j, tag, round(float(plan.price), 2), " ".join(str(gen.talk).split()), {**info, "why": why})


ARMS = {c.name: c for c in (MonoBuyer, OGBuyer, CANOBuyer, BPGIndepBuyer, BPGJointBuyer)}


def make_buyer(name: str):
    return ARMS[name]()
