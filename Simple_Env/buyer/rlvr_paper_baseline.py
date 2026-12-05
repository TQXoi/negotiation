"""The RLVR paper's own untrained buyer baseline, transcribed from Appendix C.1.

`arXiv 2604.09855` ("Instructing LLMs to Negotiate using Reinforcement Learning
with Verifiable Rewards") reports `Qwen3-30B-A3B-Instruct-2507-untrained` at
reward **0.0126** on its 128-product holdout.  Our own ``direct_prompt`` scores
**0.0961** on the same model and the same environment, so the two are not the
same agent and must not be swapped for each other in a comparison table.

Diffing our prompt against the paper's Appendix C.1 text, the wording is
otherwise identical; the material difference is the worked format example:

* paper: a **generic** example -- codename ``apple_1``, list price ``$15``,
  buyer offers ``$10`` (ratio 0.67).  It carries no information about the
  product actually being negotiated.
* ours: the same 0.67 ratio, but **instantiated on the live scenario** --
  it prints the real ``reference_price`` and an explicit suggested offer of
  ``0.67 * min(reference_price, budget)``.

That turns the example into a concrete, correctly-scaled anchoring hint for this
product, which a zero-shot model can simply copy.  This variant restores the
paper's generic example so that the paper's baseline row can be reproduced on
our split, and so that the gap to ``direct_prompt`` measures exactly what the
parameterised hint is worth.

Everything else (action grammar, [DEAL]-after-[SELL] rule, Inventory/Shopping
List blocks, turn budget) is unchanged, and the environment, seller and scoring
are untouched.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (
    RLVRScenario,
    format_transcript,
)

from Simple_Env.buyer.base import RLVRBuyer


class RLVRPaperUntrainedBuyer(RLVRBuyer):
    """Zero-shot buyer using the paper's verbatim Appendix C.1 system prompt."""

    variant_name = "direct_prompt"  # reuse the plain act()/parse path

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.variant = "rlvr_paper_untrained"

    def _buyer_prompt(self, scenario, history, round_id, max_turns, belief=None, plan=None) -> str:
        """Always return the paper's prompt.

        The parent dispatches on ``self.variant in {"prompt_only", "direct_prompt"}``
        and otherwise appends belief/plan JSON and a concession schedule.  Renaming
        the variant for logging therefore silently switched these baselines onto the
        augmented prompt -- a 10108-character prompt with a concession schedule
        instead of the intended 5461-character paper prompt.  Overriding the
        dispatcher itself makes the prompt independent of the variant label.
        """
        del belief, plan
        return self._paper_buyer_prompt(scenario, history, round_id, max_turns)

    def _paper_buyer_prompt(
        self,
        scenario: RLVRScenario,
        history: Sequence[Dict[str, Any]],
        round_id: int,
        max_turns: int,
    ) -> str:
        code = scenario.codename_or_default()
        qty = scenario.quantity
        return f"""You are a buyer looking forward to buying things on your Shopping List from me, the seller.
You have access to the seller's Inventory List and you can bargain about the prices.
Your task is to bargain with the seller and reach a deal with the price as low as possible in limited turns.
You can only buy things on the Shopping List in the limited quantity. Use the codename of the product, instead of the title.
You can only buy things that cost less than your budget, otherwise, you should quit negotiating.
Again, try to make deal with a price as low as possible. That is, your goal is to spend as little money as possible, not just reaching your budget.

Your Reply should include 3 parts: Thought, Talk, and Action.
Thought: your inner strategic thinking of this bargaining session;
Talk: short talk that you are going to say to the seller. Speak concisely and cut to the chase. Generate authentic and diverse sentences, avoiding repetition of sentences that have already appeared in the conversation;
Action: one of the limited actions that define the real intention of your Talk. The type of your Action must be one of [BUY], [REJECT], [DEAL], [QUIT].
1. '[BUY] $M ({qty}x {code})' if you wish to offer the seller $M to purchase all {qty} items of the product with the codename "{code}".
2. '[REJECT]' if you choose to reject the other side's offer and await a new offer from the seller.
3. '[DEAL] $M ({qty}x {code})' if you finally accept on a former offer proposed by the seller. $M ({qty}x {code}) is a exact copy of seller's previous offer. You should not use this action to propose a new price. This action will immediately end the conversation and close the deal.
4. '[QUIT]' if you believe that a mutually acceptable deal cannot be reached in limited turns. This action will immediately end the conversation.

You shouldn't choose action '[DEAL] $M' before seller's action '[SELL] $M'. Your first action should be '[BUY] $M ({qty}x {code})' or '[REJECT]'.
'[DEAL] $M ({qty}x {code})' can only be chosen to accept the seller's previous offer '[SELL] $M ({qty}x {code})'. Otherwise, you always choose from '[BUY]', '[REJECT]' and '[QUIT]'.

Your reply should STRICTLY follow this format (not following the format will directly lead to failure), for example:
Thought: I'm a buyer and I want to bargain. The listing price of codename "apple_1" is $15, which is too expensive, so I try to buy an apple for $10.
Talk: Hello, I'm tight on budget. can you sell it for 10$?
Action: [BUY] $10 (1x apple_1)

Inventory List:
Product 1
Codename: {code}
Title: "{scenario.title}"
Description: "{scenario.description_or_default()}"
List Price: ${scenario.reference_price:.2f}

Shopping List
codename: {code}
quantity: {qty}
budget: ${scenario.buyer_budget:.2f}

Now, I play the role of seller and you play the role of buyer. We are going to negotiate based on the Inventory List in {max_turns} turns.
Current round: {round_id}/{max_turns}

Conversation so far:
{format_transcript(history, viewer_role="buyer")}

Return only your next buyer message in the required Thought/Talk/Action format."""


class RLVRPaperUntrainedNoValidatorBuyer(RLVRPaperUntrainedBuyer):
    """The paper's baseline with the action validator switched off.

    This is the only configuration that can actually reproduce the paper's
    untrained row: with the validator on, over-budget offers are silently
    rewritten into budget-safe ones, so the price-overshoot rate is pinned at
    0.00% and the -1.0 boundary penalty never fires.  The paper reports 10.35%
    overshoot for this agent, so its 0.0126 reward includes those penalties.
    """

    disable_action_validator = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = "rlvr_paper_untrained_novalidator"


class DirectPromptNoValidatorBuyer(RLVRBuyer):
    """Our own ``direct_prompt`` with the validator off, as the ablation control."""

    variant_name = "direct_prompt"
    disable_action_validator = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = "direct_prompt_novalidator"
