"""Canonical, environment-free view of a bilateral price negotiation.

The belief, planner and generator only ever see this representation.  Each
environment contributes a loader that fills it from its own logs; the loader is
also the single place where the counterparty's private reasoning is removed, so
nothing downstream can read it by accident.
"""

from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from framework.private_reasoning import strip_private_reasoning

#: The seller's four response types.  ``walk`` ends the negotiation without a
#: deal; ``accept`` closes it at the buyer's standing offer.
SELLER_ACTIONS = ("accept", "counter", "reject", "walk")

_TALK_RE = re.compile(r"Talk\s*:(.*?)(?=^\s*Action\s*:|\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE)
_ACTION_LINE_RE = re.compile(r"^\s*Action\s*:.*$", re.IGNORECASE | re.MULTILINE)


def public_talk(message: str) -> str:
    """The spoken part of a message: ``Talk:`` if present, never ``Thought:``."""
    text = strip_private_reasoning(message)
    found = _TALK_RE.search(text)
    if found:
        return found.group(1).strip()
    return _ACTION_LINE_RE.sub("", text).strip()


@dataclass
class Utterance:
    """One public message: who said it, what was said, what was done."""

    role: str                      # "buyer" | "seller"
    round: int
    talk: str
    action: str                    # buyer: offer/accept/reject/walk; seller: SELLER_ACTIONS
    price: Optional[float] = None

    def render(self) -> str:
        if self.action in ("offer", "counter") and self.price is not None:
            verb = "BUY" if self.role == "buyer" else "SELL"
            act = f"[{verb}] ${self.price:.2f}"
        elif self.action == "accept":
            act = "[DEAL]" + (f" ${self.price:.2f}" if self.price is not None else "")
        elif self.action == "walk":
            act = "[QUIT]"
        else:
            act = "[REJECT]"
        return f"{self.role.capitalize()} (round {self.round}): {self.talk}\n  Action: {act}"


@dataclass
class SellerResponse:
    """A seller message together with the situation it responded to.

    This is the unit both the belief (as evidence) and the seller model (as a
    training row) consume.  Prices are in dollars; the models normalise by the
    buyer's budget themselves.
    """

    index: int                     # 1-based count of seller messages so far
    round: int
    action: str                    # one of SELLER_ACTIONS
    price: Optional[float]         # counter price, or the accepted price
    talk: str
    buyer_offer: Optional[float]   # the buyer's standing offer when the seller spoke
    buyer_prev_offer: Optional[float]
    prev_counter: Optional[float]  # seller's own previous counter, if any
    history_len: int               # number of utterances before this one
    n_prev_counters: int = 0       # how many counters the seller made before this message


@dataclass
class Episode:
    key: str
    item_id: str
    category: str
    title: str
    budget: float
    list_price: float
    max_turns: int
    variant: str
    source: str
    dialogue: List[Utterance] = field(default_factory=list)
    responses: List[SellerResponse] = field(default_factory=list)
    #: Ground truth, used only for fitting and scoring -- never by an agent.
    seller_reservation: Optional[float] = None
    outcome: Optional[str] = None
    final_price: Optional[float] = None

    def transcript(self, upto: Optional[int] = None) -> str:
        items = self.dialogue if upto is None else self.dialogue[:upto]
        return "\n".join(u.render() for u in items) if items else "(no messages yet)"


# ---------------------------------------------------------------------------
# Simple_Env loader
# ---------------------------------------------------------------------------

_SIMPLE_SELLER = {"offer": "counter", "accept": "accept", "reject": "reject", "walk_away": "walk"}
_SIMPLE_BUYER = {"offer": "offer", "accept": "accept", "reject": "reject", "walk_away": "walk"}
_NON_VARIANT = {"failed", "error", "skipped"}


def _episode_from_simple(ep: Dict, source: str, ordinal: int, allow_empty: bool = False) -> Optional[Episode]:
    sc = ep.get("scenario")
    tr = ep.get("transcript")
    if not isinstance(sc, dict) or not isinstance(tr, list) or "buyer_budget" not in sc:
        return None
    item = str(sc.get("item_id", ""))
    if item.startswith("synthetic"):
        return None
    out = Episode(
        key=f"{source}#{ordinal}",
        item_id=item,
        category=str(sc.get("category", "")),
        title=str(sc.get("title", "")),
        budget=float(sc["buyer_budget"]),
        list_price=float(sc.get("reference_price") or sc["buyer_budget"]),
        max_turns=int(sc.get("max_turns") or 6),
        variant=str(ep.get("variant", "")),
        source=source,
        seller_reservation=float(sc["seller_cost"]) if sc.get("seller_cost") is not None else None,
        outcome=str(ep.get("terminal_reason", "")),
        final_price=ep.get("final_price"),
    )
    buyer_offer = buyer_prev = counter = None
    n_seller = n_counters = 0
    for turn in tr:
        role = turn.get("role")
        action = turn.get("action") or {}
        kind = action.get("action")
        price = action.get("price")
        price = float(price) if isinstance(price, (int, float)) else None
        talk = public_talk(turn.get("message", ""))
        rnd = int(turn.get("round") or 0)
        if role == "buyer":
            mapped = _SIMPLE_BUYER.get(kind, "reject")
            out.dialogue.append(Utterance("buyer", rnd, talk, mapped, price))
            if mapped == "offer" and price is not None:
                buyer_prev, buyer_offer = buyer_offer, price
        elif role == "seller":
            mapped = _SIMPLE_SELLER.get(kind)
            if mapped is None:
                continue
            n_seller += 1
            out.responses.append(SellerResponse(
                index=n_seller, round=rnd, action=mapped, price=price, talk=talk,
                buyer_offer=buyer_offer, buyer_prev_offer=buyer_prev,
                prev_counter=counter, history_len=len(out.dialogue), n_prev_counters=n_counters,
            ))
            out.dialogue.append(Utterance("seller", rnd, talk, mapped, price))
            if mapped == "counter" and price is not None:
                counter = price
                n_counters += 1
    return out if (out.responses or allow_empty) else None


def episode_from_simple_history(scenario: Dict, history: List[Dict], hide_truth: bool = True) -> Episode:
    """Live view of an ongoing Simple_Env negotiation, for an agent to act on.

    ``hide_truth`` drops ``seller_cost`` so nothing downstream can read it.
    """
    sc = dict(scenario)
    if hide_truth:
        sc["seller_cost"] = None
    ep = _episode_from_simple({"scenario": sc, "transcript": list(history), "variant": "live"},
                              "live", 0, allow_empty=True)
    assert ep is not None
    return ep


def iter_simple_env(roots: Iterable[str] = ("runs/simple",)) -> Iterator[Episode]:
    """All usable Simple_Env episodes, skipping quarantined ``_invalid`` runs."""
    for root in roots:
        for path in sorted(glob.glob(f"{root}/**/*_episodes.jsonl", recursive=True)):
            if "_invalid" in path:
                continue
            variant = Path(path).name.replace("_episodes.jsonl", "")
            if variant in _NON_VARIANT:
                continue
            with open(path, errors="ignore") as handle:
                for ordinal, line in enumerate(handle):
                    if not line.strip():
                        continue
                    try:
                        raw = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ep = _episode_from_simple(raw, path, ordinal)
                    if ep is not None:
                        yield ep
