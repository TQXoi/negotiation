"""LLM planner trained by RL: compact, scale-free state -> structured action.

The state carries only what the planner needs and nothing environment-specific:
prices as percent of the buyer's budget, our past offers, the seller's counters,
the belief over the seller's reservation (quantiles), and the belief-integrated
predicted acceptance for a few candidate offers.  The dialogue text is not in
the prompt -- the belief has already read it -- which keeps prompts short
(~250 tokens) so policy-gradient training on the 30B backbone is affordable.

Output: {"action": "OFFER" | "ACCEPT", "price": <percent of budget>}.
The same prompt is produced for decision-theoretic decisions, so those decisions
are directly usable as distillation targets.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .belief import BeliefBase
from .llm import parse_json_object
from .planner import DecisionPlanner, NegotiationState, Plan
from .seller_model import GRID

SYSTEM_RULES = ("Rules: an OFFER must be at least your previous offer and at most 100 (your budget). "
                "ACCEPT means paying the seller's standing ask and is only possible if there is one. "
                "A deal gives reward (100 - price) / (100 - seller minimum); no deal gives 0.")


def compact_prompt(dt: DecisionPlanner, belief: BeliefBase, state: NegotiationState) -> Tuple[str, List[float]]:
    b = state.budget
    pct = lambda v: 100.0 * v / b
    s = belief.summary()
    last = state.last_offer / b if state.last_offer is not None else None
    ask = state.seller_counter / b if state.seller_counter is not None else None
    lo = last if last is not None else 0.3
    hi = min(1.0, ask) if ask is not None else 1.0
    cands = np.unique(np.round(np.linspace(lo, max(lo, hi), 6), 3))
    post = belief.posterior
    rows = []
    for x in cands:
        step = (x - last) if last is not None else 0.0
        acc, walk, _ = dt._probs(np.array([[x]])[..., None], GRID[None, None, :], state.round_id / state.max_turns,
                                 float(state.round_id >= state.max_turns), np.array(step),
                                 1.0 if ask is not None else 0.0,
                                 np.array(np.clip(ask - x, -0.5, 1.5) if ask is not None else 0.0))
        rows.append(f"{100 * x:.1f}: accept {float(acc[0, 0] @ post):.0%}, walk {float(walk[0, 0] @ post):.0%}")
    lines = [
        "You are the pricing module of a buyer in a price negotiation. Choose the buyer's next move.",
        f"Round {state.round_id} of {state.max_turns}. All prices are percent of the buyer's budget (budget = 100).",
        f"List price: {pct(state.list_price):.1f}",
        "Your previous offers: " + (", ".join(f"{pct(v):.1f}" for v in state.my_offers) or "none"),
        "Seller's counter-offers: " + (", ".join(f"{pct(v):.1f}" for v in state.seller_counters) or "none"),
        "Seller's standing ask you could accept: " + (f"{100 * ask:.1f}" if ask is not None else "none"),
        f"Belief about the seller's minimum acceptable price: median {100 * s['q50']:.1f}, "
        f"80% interval {100 * s['q10']:.1f} to {100 * s['q90']:.1f}",
        "Predicted seller reaction to an offer this round (offer: chance of acceptance, chance seller walks away):",
        *rows,
        SYSTEM_RULES,
        'Answer with JSON only: {"action": "OFFER" or "ACCEPT", "price": number}',
    ]
    return "\n".join(lines), [float(c) for c in cands]


def action_text(plan: Plan, budget: float) -> str:
    """Canonical output string for a plan (used as the SFT target)."""
    return json.dumps({"action": plan.action if plan.action in ("OFFER", "ACCEPT") else "OFFER",
                       "price": round(100.0 * (plan.price or 0.0) / budget, 1)})


def parse_action(text: str, state: NegotiationState) -> Plan:
    blob = parse_json_object(text) or {}
    action = str(blob.get("action", "OFFER")).upper()
    try:
        price = float(blob.get("price")) * state.budget / 100.0
    except (TypeError, ValueError):
        price = None
    plan = Plan("ACCEPT" if action == "ACCEPT" else "OFFER", price)
    if not blob:
        plan.violations.append("unparseable policy output")
    return plan


class PolicyPlanner:
    """Calls the policy model; returns the plan plus what training needs (prompt, output, logprob)."""

    name = "policy"

    def __init__(self, endpoint: str, model: str, temperature: float = 1.0, tokenizer_path: Optional[str] = None):
        import requests
        self.endpoint, self.model, self.temperature = endpoint, model, temperature
        self.session = requests.Session()

    def plan(self, dt: DecisionPlanner, belief: BeliefBase, state: NegotiationState, seed: int = 0) -> Tuple[Plan, Dict[str, Any]]:
        prompt, _ = compact_prompt(dt, belief, state)
        out, lp = "", None
        try:
            r = self.session.post(self.endpoint, timeout=300, json={
                "model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature, "top_p": 1.0, "max_tokens": 40, "seed": seed, "logprobs": True})
            r.raise_for_status()
            choice = r.json()["choices"][0]
            out = choice["message"]["content"].strip()
            content = (choice.get("logprobs") or {}).get("content") or []
            lp = float(sum(t["logprob"] for t in content)) if content else None
        except Exception as exc:  # the episode continues with a parse-failure plan
            out = f"__ERROR__ {type(exc).__name__}"
        plan = parse_action(out, state)
        info = {"policy_prompt": prompt, "policy_output": out, "policy_logprob": lp}
        # Exploration for RL rollouts (off by default): the distilled policy's opening offer is
        # nearly deterministic, so group rollouts would not differ where it matters most.  A
        # log-normal perturbation of OFFER prices is executed, and the executed action becomes
        # the training target (advantage-weighted regression on the executed output).
        sigma = float(os.environ.get("BPG_POLICY_EXPLORE_SIGMA", "0") or 0)
        if sigma > 0 and plan.action == "OFFER" and plan.price is not None:
            import random
            z = random.SystemRandom().gauss(0.0, sigma)
            plan.price = plan.price * math.exp(z)
            info["policy_output_raw"] = out
            info["policy_output"] = json.dumps({"action": "OFFER", "price": round(100.0 * plan.price / state.budget, 1)})
            info["explore_z"] = z
        return plan, info
