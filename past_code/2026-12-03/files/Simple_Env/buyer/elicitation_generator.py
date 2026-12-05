"""A generator that asks the counterparty for the one thing the belief needs.

Where this comes from
---------------------
The belief in ``framework/reservation_belief.py`` gets its information from the
seller's ``Talk``: a classifier predicting whether our offer cleared the seller's
hidden cost reaches grouped-CV AUC 0.9595 on that text, against 0.8317 for the
numeric features and 0.7426 for the best hand-written keyword.  Substituting it
into the same planner is worth +0.187 offline.  So the seller's words are the
scarce resource, and what the seller says depends on what we said.

Two measurements motivate intervening on our own text.

*The buyer's Talk predicts how informative the reply will be.*  Regressing the
log-likelihood the reply contributes toward the *true* cost on the buyer's Talk
(episode-grouped split) gives test R^2 **0.2582**, against **0.0400** for turn and
offer level together, and adding the numeric features to the text does not improve
it (0.2557).  So the text's predictive power is not a proxy for where we offered.

*The existing generator prompt contains no negotiation content at all.*  It asks
for "one concise buyer negotiation sentence for a {action_type} action" with no
history, no seller message, and no stated goal beyond asking for "one concrete
sign of flexibility".

Caveat this variant is designed to settle.  The regression above is observational:
our variants differ in Talk *and* in offer level, and the cross-variant ranking of
reply informativeness is confounded by offer-level composition -- the maximum
achievable log-likelihood gain is ``log(1/0.625) = 0.47`` when we are truly above
cost and ``log(1/0.375) = 0.98`` when truly below, so policies that offer low look
better for free.  Only an intervention that holds the planner, the prices and the
protocol fixed and changes the wording can attribute anything to the wording.
That is what this class is for.

The action lock is untouched: the renderer appends the structured action, and the
existing guard rejects any generated text containing digits or brackets, so the
generator cannot move the price or name a number.
"""

from __future__ import annotations

import re
from typing import Any

#: What the belief actually needs from the reply: an explicit statement of whether
#: the price clears the seller's floor.  Numbers are forbidden by the guard in
#: ``_persuasive_text``, so the request has to be qualitative.
_ELICIT_PROMPT = """Write one concise buyer negotiation sentence for a {action_type} action.
Do not include numbers, prices, brackets, tags, private values, beliefs, or analysis.
The structured action will be appended by a trusted renderer. Turn {turn}/{max_turns}.

If this is an offer, do two things in the one sentence: make clear it is a
counteroffer rather than an agreement, and ask the seller to say plainly whether
this figure clears their own floor, or how far under it they are. Invite them to
describe their limit in words. Do not claim terms are already agreed.
"""


class ElicitationGeneratorMixin:
    """Replace the generator prompt with one that requests a disclosure.

    Mix in ahead of an adapter: ``class X(ElicitationGeneratorMixin, SomeAdapter)``.
    """

    @staticmethod
    def _persuasive_text(action_type: str, client: Any, state: Any, belief: Any) -> str:
        fallback = {
            "offer": "This is a counteroffer, not an agreement -- tell me plainly whether it clears your floor or how far under it you are.",
            "accept": "I can close on your stated offer now.",
            "quit": "I cannot make the remaining terms work.",
        }.get(action_type, "Please improve the proposal.")
        if client is None:
            return fallback
        prompt = _ELICIT_PROMPT.format(action_type=action_type, turn=state.turn, max_turns=state.max_turns)
        try:
            text = client.generate(prompt, temperature=0.0, top_p=1.0, max_tokens=90).strip()
        except Exception:
            return fallback
        if not text or re.search(r"\d|\[|\]", text):
            return fallback
        return text[:400]
