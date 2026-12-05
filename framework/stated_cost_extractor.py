"""Read the counterparty's own statements about their reservation value.

Why this module exists
----------------------
Every belief component in this project consumed only *prices*: our offers, the
opponent's asks, and accept/reject labels.  Three independent regressions
concluded that the seller's hidden cost is "not identifiable in-episode"
(combined-observable MAE 0.1889 against a 0.1940 constant baseline over 3864
episodes).  That conclusion is correct about the numeric channel and wrong about
the episode, because the seller states its cost in plain language:

    Round 1 seller: Thought: The buyer's offer of $160.64 is well below my cost
    price of $141.26, but since the offer is actually above cost, ...

measured over 20,381 seller messages from real AmazonHistoryPrice runs:

    messages containing the exact cost   19,914  (97.7%)
    episodes leaking at least once        6,197 / 6,203  (99.9%)
    first leak in round 1                 6,163 / 6,197

and the buyer prompt is built by ``format_transcript``, which forwards the whole
``message`` field -- Thought included -- so the number is inside the buyer's
context from round 2 onwards.

None of the fifteen policies evaluated so far used it: the correlation between
the buyer's next offer and the true cost, over the 5,741 offers made after a
leaking message, is -0.042, and ``|offer - cost|/budget`` is 0.269, worse than
the 0.150 a regression on prompt-visible scenario features achieves.

This extractor makes that channel explicit.  It is deliberately keyword-anchored
rather than "largest plausible number", because seller messages also quote our
own offer and their own ask; an unanchored parse picks those up instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .private_reasoning import public_message

#: Phrases that, in the measured corpus, precede the seller's own reservation
#: value.  Ranked by observed frequency; ``cost`` alone covers 9,036 of the
#: 9,740 exact hits, the floor phrasings ("can't go below") a further 63.
_COST_ANCHORS = (
    r"cost\s+price\s+(?:of|is|at)",
    r"cost\s+(?:of|is|at)",
    r"my\s+cost",
    r"the\s+cost",
    r"can(?:'|’)?t\s+go\s+(?:below|lower\s+than)",
    r"can(?:no|')?t\s+(?:sell|accept)\s+(?:below|under|less\s+than)",
    r"(?:minimum|lowest)\s+(?:acceptable\s+)?price\s+(?:of|is|at)",
    r"break[-\s]?even\s+(?:point\s+)?(?:of|is|at)",
    r"reservation\s+(?:price|value)\s+(?:of|is|at)",
)
_ANCHOR_RE = re.compile(
    r"(?:" + "|".join(_COST_ANCHORS) + r")[^$\d]{0,12}\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
#: "below my cost" / "above my cost" style claims about a specific offer of ours.
_RELATION_RE = re.compile(
    r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s+is\s+(?:still\s+|well\s+|far\s+|significantly\s+|slightly\s+|just\s+)?"
    r"(below|above)\s+(?:my\s+|the\s+)?cost",
    re.IGNORECASE,
)


def _to_float(raw: str) -> Optional[float]:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


@dataclass
class StatedCostEvidence:
    """What the opponent's language implies about their reservation value."""

    #: every keyword-anchored figure, most recent last
    quoted: List[float] = field(default_factory=list)
    #: prices the opponent explicitly called *below* their cost -> hard lower bound
    below_claims: List[float] = field(default_factory=list)
    #: prices the opponent explicitly called *above* their cost -> hard upper bound
    above_claims: List[float] = field(default_factory=list)

    @property
    def lower_bound(self) -> Optional[float]:
        return max(self.below_claims) if self.below_claims else None

    @property
    def upper_bound(self) -> Optional[float]:
        return min(self.above_claims) if self.above_claims else None

    def estimate(self) -> Optional[float]:
        """The reservation value the opponent named, or ``None`` if they did not.

        The mode of the quoted figures is preferred over the mean: the seller
        repeats the same number across turns, while a misparse appears once.

        Two things this deliberately does *not* do.

        It does not clip a quoted figure by the bracket claims, because the
        seller's own arithmetic is unreliable -- "your $160.64 is well below my
        cost price of $141.26, but since the offer is actually above cost ..."
        appears verbatim in the logs, so the claim contradicts the number in its
        own sentence.

        It does not fall back to a bracket when nothing was quoted.  A bound is
        not an estimate, and treating one as an estimate is actively harmful: in
        the first redacted run the seller said "your $5.54 is below my cost" and
        this method returned 5.54 against a true cost of 9.99, so the buyer sat
        at 5.56 for the rest of the episode and scored 0.  Callers should read
        ``lower_bound`` / ``upper_bound`` and use them as *constraints* on
        whatever prior they already have.
        """
        if not self.quoted:
            return None
        counts: Dict[float, int] = {}
        for value in self.quoted:
            key = round(value, 2)
            counts[key] = counts.get(key, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]


def extract_stated_cost(
    messages: Sequence[str],
    *,
    plausible_max: Optional[float] = None,
) -> StatedCostEvidence:
    """Collect reservation-value claims from the opponent's messages.

    ``plausible_max`` discards parses far outside the economic range of the
    scenario (typically ``2 x reference_price``); without it, quantities and
    percentages occasionally parse as dollars.
    """
    ev = StatedCostEvidence()
    for text in messages:
        if not text:
            continue
        blob = str(text)
        for raw in _ANCHOR_RE.findall(blob):
            value = _to_float(raw)
            if value is None or value <= 0:
                continue
            if plausible_max is not None and value > plausible_max:
                continue
            ev.quoted.append(value)
        for raw, relation in _RELATION_RE.findall(blob):
            value = _to_float(raw)
            if value is None or value <= 0:
                continue
            if plausible_max is not None and value > plausible_max:
                continue
            (ev.below_claims if relation.lower() == "below" else ev.above_claims).append(value)
    return ev


def seller_messages(history: Sequence[Dict[str, Any]], self_role: str = "buyer") -> List[str]:
    """The counterparty's message texts, in order, as this run allows observing.

    Routed through ``public_message`` so a belief component reading the raw
    history sees exactly what the prompt renderer shows the language model.  A
    policy that parses ``history`` directly would otherwise keep reading the
    opponent's private reasoning after ``--redact-private-thought`` was set.
    """
    return [public_message(turn.get("message")) for turn in history if turn.get("role") != self_role]
