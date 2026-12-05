"""Classical "code sets the price, an LLM says it" buyers for Simple_Env (baseline step 1).

Design and pre-registered criteria: docs/shared/2026-10-11_经典baseline补充_设计_CN.md.

Three price policies share one acceptance rule and one narrator, so they differ only in how the price is chosen:

* ``og_narrator`` -- OG-Narrator (Xia et al., Findings ACL 2024, arXiv 2402.15813; repo TianXiaSJTU/AmazonPriceHistory):
  the offer generator's ``linear`` factor from 0.5 to 1.0 over the buyer's turns, times the budget.
* ``boulware_llm`` -- time-dependent tactic (Faratin, Sierra & Jennings 1998), Boulware shape:
  price_t = B * (0.5 + 0.5 * (t / (T - 1)) ** 4), same anchor and end point as OG, conceding late.
* ``zs_bayes`` -- Bayesian learning buyer (Zeng & Sycara, IJHCS 1998): a 101-point belief over the seller's reservation
  price on the public range [0, list price], uniform prior, updated with every seller ask by the "domain knowledge"
  likelihood log(ask / reservation) ~ N(mu, sigma); proposes (1 - a) * E[reservation] + a * B with a = 0.10, strictly
  increasing by at least 1% of the budget.

Acceptance (all three): deal at the seller's standing ask when it is at or below this turn's planned price (OG-Narrator's
rule: its draft offer would pay more than the seller's offer); in the last round, deal at any standing ask within budget.
Narrator: a port of OG-Narrator's ActionNarrator prompt (role, action, dialogue -> sentences); the price and action are
written into the message by code.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import format_action_message, parse_action
from framework.bpg.dialogue import episode_from_simple_history
from framework.bpg.llm import LLMRunner

DEFAULT_MODEL = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"

#: Zeng & Sycara "domain knowledge": seller asks sit log(ask / cost) ~ N(MU, SIGMA) above the reservation price.
#: Fitted on all seller asks in Simple_Env training-item logs (5,636 asks, 5,102 episodes; first-128 test items
#: excluded): median markup +60%.  The paper's own example used +17%.
ZS_MU, ZS_SIGMA = 0.559, 0.451
ZS_A = 0.10

_RUNNER: Dict[str, LLMRunner] = {}
_LOCK = threading.Lock()


def _runner() -> LLMRunner:
    spec = os.environ.get("NEGOTIATION_BPG_MODEL", DEFAULT_MODEL)
    with _LOCK:
        if spec not in _RUNNER:
            _RUNNER[spec] = LLMRunner(spec, os.environ.get("NEGOTIATION_BPG_CACHE", "runs/bpg/online_llm_cache.jsonl"),
                                      workers=8)
        return _RUNNER[spec]


# ------------------------------------------------------------------ narrator (port of OG-Narrator's ActionNarrator)
NARRATOR = """You are good at business negotiating, and you understand the meaning of every Action.
Your job is to write the short bargaining lines that a BUYER or a SELLER says together with a given Action.
The lines must sound authentic and varied, must not repeat sentences already in the Dialogue, must be concise and
direct, and must match the intention of the Action.

Actions:
[BUY] $M (N codename): the BUYER offers $M for N items of the product.
[SELL] $M (N codename): the SELLER proposes to sell N items for $M, or makes a new discounted offer.
[REJECT]: reject the other side's offer and wait for a new one.
[DEAL] $M (N codename): accept the other side's earlier offer of $M; this closes the conversation.
[QUIT]: no acceptable deal can be reached; this ends the conversation.

Given the Inventory, the Dialogue, the Final Role and the Final Action, write the sentences for the Final Role and the
Final Action. Only talk about the product in the Final Action, and do not mention products that are not in the actions.

### Example
Inventory:
- codename: charger_1 | title: Car Charger | quantity: 1 | listing price: $10.00
Dialogue:
Seller (round 1): This charger is a great deal at its listing price.
  Action: [SELL] $10.00
Buyer (round 1): That's more than I want to spend. Would you take $6?
  Action: [BUY] $6.00
Seller (round 2): I can't go that low, but I can do $7.
  Action: [SELL] $7.00
Final Role: "BUYER"
Final Action: "[DEAL] $7.00 (1 charger_1)"

Final Role: "BUYER"
Final Action: "[DEAL] $7.00 (1 charger_1)"
Sentences: "Eh, fine. Deal, $7, here you are."

### Now your turn
Inventory:
- codename: {codename} | title: {title} | quantity: {quantity} | listing price: ${list_price:.2f}
Dialogue:
{dialogue}
Final Role: "BUYER"
Final Action: "{action}"
"""

_SENT = re.compile(r'Sentences:\s*"?(.*?)"?\s*$')
_FALLBACK = {"BUY": "How about ${p:.2f}?", "DEAL": "Deal, ${p:.2f} it is.", "QUIT": "Sorry, I can't make this work."}


_QUOTED = re.compile(r'^"(.+)"$')


def narrate(scenario, history, tag: str, price: Optional[float], seed: int,
            lenient: bool = False) -> Tuple[str, Dict[str, Any]]:
    sc = asdict(scenario)
    ep = episode_from_simple_history(sc, history)
    code = scenario.codename_or_default()
    action = f"[{tag}] ${price:.2f} ({scenario.quantity} {code})" if price is not None else f"[{tag}]"
    prompt = NARRATOR.format(codename=code, title=scenario.title, quantity=scenario.quantity,
                             list_price=float(scenario.reference_price), dialogue=ep.transcript(), action=action)
    for attempt in range(3):
        text = _runner().one(prompt, max_tokens=160, temperature=0.7, seed=seed + attempt)
        for line in reversed(text.strip().splitlines()):
            m = _SENT.search(line.strip())
            if m and m.group(1).strip():
                return " ".join(m.group(1).split()), {"narrator_attempts": attempt + 1}
        # v2 (10-11): Qwen often answers with the quoted sentence alone, without the "Sentences:" prefix
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        if lenient and len(lines) == 1 and _QUOTED.match(lines[0]) and "Final " not in lines[0]:
            return " ".join(_QUOTED.match(lines[0]).group(1).split()), {"narrator_attempts": attempt + 1,
                                                                        "narrator_bare_quote": True}
    return _FALLBACK[tag].format(p=price or 0.0), {"narrator_attempts": 3, "narrator_fallback": True}


# ------------------------------------------------------------------ buyers
def _seller_asks(history) -> List[float]:
    out = []
    for turn in history:
        if turn.get("role") == "seller":
            price = (turn.get("action") or {}).get("price")
            if isinstance(price, (int, float)):
                out.append(float(price))
    return out


def _my_offers(history) -> List[float]:
    out = []
    for turn in history:
        act = turn.get("action") or {}
        if turn.get("role") == "buyer" and act.get("action") == "offer" and isinstance(act.get("price"), (int, float)):
            out.append(float(act["price"]))
    return out


class ClassicalBuyer:
    variant_name = "classical"
    lenient_narrator = False

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_: Any):
        self.variant = self.variant_name

    def planned_price(self, scenario, history, round_id: int, max_turns: int) -> Tuple[float, Dict[str, Any]]:
        raise NotImplementedError

    def act(self, *, scenario, history, round_id, max_turns):
        budget = float(scenario.buyer_budget)
        asks = _seller_asks(history)
        standing = asks[-1] if asks else None
        price, info = self.planned_price(scenario, history, round_id, max_turns)
        price = round(min(price, budget), 2)
        if standing is not None and (standing <= price + 1e-9 or (round_id >= max_turns and standing <= budget)):
            tag, out_price = "DEAL", round(standing, 2)
        else:
            tag, out_price = "BUY", price
        seed = int(hashlib.md5(f"{scenario.item_id}|{round_id}".encode()).hexdigest()[:6], 16)
        talk, ninfo = narrate(scenario, history, tag, out_price, seed, lenient=self.lenient_narrator)
        raw = format_action_message("buyer", tag, out_price, scenario, talk)
        trace = {"variant": self.variant_name, "classical": {"planned_price": price, "standing_ask": standing,
                                                             "action": tag, **info, **ninfo}}
        return parse_action("buyer", raw), trace


class OGNarratorBuyer(ClassicalBuyer):
    """OG-Narrator: factor = 0.5 + 0.5 * s / (N - 1) over the buyer's N turns (Strategy.linear), price = factor * B."""
    variant_name = "og_narrator"

    def planned_price(self, scenario, history, round_id, max_turns):
        s, n = round_id - 1, max_turns
        factor = 0.5 + 0.5 * s / max(1, n - 1)
        return factor * float(scenario.buyer_budget), {"factor": round(factor, 4)}


class BoulwareBuyer(ClassicalBuyer):
    """Time-dependent tactic, Boulware (exponent 4): concedes little until the deadline."""
    variant_name = "boulware_llm"
    exponent = 4.0

    def planned_price(self, scenario, history, round_id, max_turns):
        s, n = round_id - 1, max_turns
        factor = 0.5 + 0.5 * (s / max(1, n - 1)) ** self.exponent
        return factor * float(scenario.buyer_budget), {"factor": round(factor, 4)}


class ZengSycaraBuyer(ClassicalBuyer):
    """Zeng & Sycara (1998) Bayesian learning buyer, see the module docstring."""
    variant_name = "zs_bayes"

    def planned_price(self, scenario, history, round_id, max_turns):
        budget, top = float(scenario.buyer_budget), float(scenario.reference_price)
        grid = np.linspace(top / 100.0, top, 100)            # 101-point range [0, L] without the degenerate 0
        logp = np.zeros_like(grid)                             # uniform prior
        for ask in _seller_asks(history):
            z = (np.log(ask / grid) - ZS_MU) / ZS_SIGMA
            logp += -0.5 * z * z
        post = np.exp(logp - logp.max()); post /= post.sum()
        est = float((post * grid).sum())
        target = (1 - ZS_A) * est + ZS_A * budget
        mine = _my_offers(history)
        price = max(target, mine[-1] + 0.01 * budget) if mine else target
        return price, {"est_reservation": round(est, 2), "target": round(target, 2)}


CLASSICAL_VARIANTS = {c.variant_name: c for c in (OGNarratorBuyer, BoulwareBuyer, ZengSycaraBuyer)}
#: v2 (10-11 rerun): same price policies, narrator replies given as a bare quoted sentence are accepted too
for _c in (OGNarratorBuyer, BoulwareBuyer, ZengSycaraBuyer):
    CLASSICAL_VARIANTS[_c.variant_name + "_v2"] = type(_c.__name__ + "V2", (_c,), {
        "variant_name": _c.variant_name + "_v2", "lenient_narrator": True})
