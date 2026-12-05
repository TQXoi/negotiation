"""One definition of "what the counterparty actually said".

The negotiation protocol asks each agent for three fields::

    Thought: your reasoning
    Talk:    short talk that you are going to say to the seller
    Action:  [BUY] $M / [REJECT] / [DEAL] $M / [QUIT]

so ``Talk`` and ``Action`` are public and ``Thought`` is private.  The harness
nevertheless stored the whole response in ``history[i]["message"]`` and rendered
that into the opponent's prompt, which leaks the speaker's private reasoning --
and the seller's reasoning names its own hidden cost in 97.7% of messages and
99.9% of episodes (20,381 messages / 6,203 real AmazonHistoryPrice episodes).

Redaction has to be enforced in *one* place for every consumer, because a policy
can reach the raw ``history`` without going through prompt rendering at all.
``Simple_Env/buyer/cost_reading_buyer.py`` does exactly that: it parses the
seller's messages directly, so redacting only the prompt text would have left the
belief component reading the private field while the language model could not --
which is what the first redacted run actually did, recovering the cost in round 2
with redaction nominally on.  Both the prompt builders and the belief components
therefore call in here.

Off by default, so every result produced before 2026-09-27 stays reproducible.
"""

from __future__ import annotations

import os
import re
from typing import Any

ENV_FLAG = "NEGOTIATION_REDACT_PRIVATE_THOUGHT"

_THOUGHT_BLOCK_RE = re.compile(
    r"^[ \t]*Thought[ \t]*:.*?(?=^[ \t]*(?:Talk|Action)[ \t]*:|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def redaction_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def strip_private_reasoning(message: Any) -> str:
    """Remove the ``Thought:`` block, keeping ``Talk:`` and ``Action:`` intact.

    A message that is *only* a ``Thought`` is returned unchanged rather than
    emptied, so a malformed turn still appears in the transcript.
    """
    text = str(message or "")
    if not text:
        return text
    stripped = _THOUGHT_BLOCK_RE.sub("", text).strip()
    return stripped if stripped else text


def public_message(message: Any) -> str:
    """The counterparty's message as this run allows it to be observed."""
    return strip_private_reasoning(message) if redaction_enabled() else str(message or "")
