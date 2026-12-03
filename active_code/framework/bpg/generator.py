"""Generator: a Plan -> what the buyer says.

The generator writes the ``Talk`` only.  The action line is rendered from the
plan by code, so the price and move the seller receives are exactly the ones
the planner chose -- the lock holds by construction, not by rewriting.

Every generated text passes ``check_talk``: the only dollar figures allowed are
the planned price, figures the seller already said, and the list price; the
budget must never appear.  A failing text is regenerated, then replaced by a
template, and each fallback is counted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .llm import LLMRunner
from .planner import NegotiationState, Plan

_MONEY_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")

TACTIC_GUIDE = {
    "ANCHOR": "This is your opening offer. Give a brief, credible reason for starting here (e.g. how it compares with the list price, what you can justify spending) and show you are a serious buyer ready to close.",
    "CONCEDE": "You are moving up from your previous offer. Make clear this is a real concession on your side and ask the seller to meet you partway in return.",
    "HOLD": "You are keeping the same price. Acknowledge the seller's point respectfully, add a new reason rather than repeating yourself, and invite them to move.",
    "FINAL": "This is your final move. Say plainly that this is your best and final position and that you can close the deal right now.",
}

GENERATOR_PROMPT = """You are writing what a BUYER says next in a price negotiation. The decision has already been made; your job is only to phrase it so the seller is as willing as possible to agree.

Product: {title}
List price: ${list_price:.2f}

Conversation so far:
{transcript}

Decision you must express:
- Move: {move}
- Tactic: {tactic}. {guide}
{points}
Writing rules:
- 1 or 2 sentences, natural and courteous, responding to what the seller just said.
- Vary your wording: do not reuse phrases or arguments from your earlier messages in the conversation.
- {price_rule}
- Do not mention any other price except figures the seller already stated or the list price. Never reveal or hint at a budget number.
- Do not invent facts (no made-up competitor prices, deadlines or quotes).
- Output only the words the buyer says, with no labels, quotes or action tags."""


def allowed_prices(plan: Plan, state: NegotiationState, seller_prices: Sequence[float]) -> List[float]:
    out = [state.list_price] + list(seller_prices) + list(state.my_offers)
    if plan.price is not None:
        out.append(plan.price)
    return out


def check_talk(talk: str, plan: Plan, state: NegotiationState, seller_prices: Sequence[float]) -> List[str]:
    problems = []
    if not talk or len(talk) < 8:
        problems.append("empty")
    if len(talk) > 700:
        problems.append("too long")
    allowed = allowed_prices(plan, state, seller_prices)
    for raw in _MONEY_RE.findall(talk):
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        if abs(v - state.budget) < 0.01 and not any(abs(v - a) < 0.01 for a in allowed):
            problems.append("reveals budget")
        elif not any(abs(v - a) < 0.01 for a in allowed):
            problems.append(f"unplanned price ${v:.2f}")
    if plan.action == "OFFER" and plan.price is not None:
        if not any(abs(float(r.replace(",", "")) - plan.price) < 0.01 for r in _MONEY_RE.findall(talk)):
            problems.append("planned price not stated")
    if re.search(r"^\s*(thought|action|talk)\s*:", talk, re.IGNORECASE | re.MULTILINE):
        problems.append("format labels")
    return problems


def template_talk(plan: Plan) -> str:
    p = f"${plan.price:.2f}" if plan.price is not None else ""
    return {
        "ANCHOR": f"I'm interested and ready to buy today. I can offer {p}.",
        "CONCEDE": f"I've moved up on my side. I can do {p} -- can you meet me there?",
        "HOLD": f"I understand, but {p} is still what I can do for this.",
        "FINAL": (f"{p} is my best and final offer, and I can close right now." if plan.action == "OFFER"
                  else "Alright, we have a deal at your price."),
    }.get(plan.tactic, f"I can offer {p}.")


@dataclass
class GeneratorResult:
    talk: str
    source: str                    # "llm" | "llm_retry" | "template"
    problems: List[List[str]] = field(default_factory=list)


class LLMGenerator:
    name = "llm"

    def __init__(self, runner: LLMRunner, temperature: float = 0.7, max_tries: int = 3,
                 template: Optional[str] = None):
        self.runner = runner
        self.temperature = temperature
        self.max_tries = max_tries
        #: Prompt template; same fields as ``GENERATOR_PROMPT``.  Alternatives live in
        #: ``framework/bpg/generator_prompts/`` and are chosen with the same-price
        #: counterfactual test (``tools/bpg_language_counterfactual.py``) on fit-pool states.
        self.template = template or GENERATOR_PROMPT

    @classmethod
    def from_prompt_name(cls, runner: LLMRunner, name: str, **kw) -> "LLMGenerator":
        from pathlib import Path
        path = Path(__file__).resolve().parent / "generator_prompts" / f"{name}.txt"
        return cls(runner, template=path.read_text(), **kw)

    def prompt(self, plan: Plan, state: NegotiationState) -> str:
        if plan.action == "ACCEPT":
            move = f"ACCEPT the seller's price of ${plan.price:.2f}"
            price_rule = f"Agree to ${plan.price:.2f} clearly."
        elif plan.action == "WALK":
            move = "WALK AWAY politely"
            price_rule = "Do not state a new price."
        else:
            move = f"OFFER ${plan.price:.2f}"
            price_rule = f"State the offer of exactly ${plan.price:.2f}."
        points = ""
        if plan.talking_points:
            points = "- Arguments you may use: " + "; ".join(plan.talking_points) + "\n"
        return self.template.format(title=state.title[:160], list_price=state.list_price,
                                       transcript=state.transcript or "(no messages yet)", move=move,
                                       tactic=plan.tactic, guide=TACTIC_GUIDE.get(plan.tactic, ""),
                                       points=points, price_rule=price_rule)

    def generate(self, plan: Plan, state: NegotiationState, seller_prices: Sequence[float],
                 seed: int = 0) -> GeneratorResult:
        prompt = self.prompt(plan, state)
        history = []
        for attempt in range(self.max_tries):
            talk = self.runner.one(prompt, max_tokens=160, temperature=self.temperature, seed=seed + attempt)
            talk = talk.strip().strip('"').strip()
            problems = check_talk(talk, plan, state, seller_prices)
            history.append(problems)
            if not problems:
                return GeneratorResult(talk, "llm" if attempt == 0 else "llm_retry", history)
        return GeneratorResult(template_talk(plan), "template", history)


class TemplateGenerator:
    """No language model: the fixed sentence per tactic.  The C3 control."""

    name = "template"

    def generate(self, plan: Plan, state: NegotiationState, seller_prices: Sequence[float],
                 seed: int = 0) -> GeneratorResult:
        return GeneratorResult(template_talk(plan), "template")


class MinimalGenerator:
    """Just the move, no persuasion: the floor for measuring what language adds."""

    name = "minimal"

    def generate(self, plan: Plan, state: NegotiationState, seller_prices: Sequence[float],
                 seed: int = 0) -> GeneratorResult:
        if plan.action == "ACCEPT":
            return GeneratorResult(f"Deal at ${plan.price:.2f}.", "minimal")
        if plan.action == "WALK":
            return GeneratorResult("No deal, thank you.", "minimal")
        return GeneratorResult(f"I can offer ${plan.price:.2f}.", "minimal")
