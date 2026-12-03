"""Prompting-method baselines for Simple_Env (2026-11-26): ICL-AIF and ProCoT.

User request (2026-11-25/26): add the baselines most often used by LLM negotiation papers to the SimpleEnv main
table ("先跑 baseline 和校准实验").  Both are training-free prompting methods; both reuse the benchmark's own buyer
prompt (``_paper_buyer_prompt`` of the paper-aligned runner, the same base prompt the opponent-simulation baseline
uses) and the same action validator, so they differ from the zero-shot buyer only by the method itself.

* ``icl_aif`` -- ICL-AIF (Fu et al. 2023, arXiv 2305.10142, "Improving Language Model Negotiation with Self-Play and
  In-Context Learning from AI Feedback").  The original critic gives feedback between repeated games; Simple_Env is
  single-shot, so we follow the per-turn adaptation used as a baseline by PPDPP (Deng et al., ICLR 2024) and later
  negotiation papers: before each buyer turn an AI critic reads the public dialogue and gives three concrete
  suggestions to get a lower price, and the buyer's reply is generated with that feedback in context (2 calls/turn).
* ``procot`` -- Proactive Chain-of-Thought (Deng et al., Findings of EMNLP 2023, arXiv 2305.13626).  One call: the
  model first analyses the negotiation state, then picks the next dialogue strategy from the bargaining act set of
  that paper (CraigslistBargain acts), then writes the Thought/Talk/Action reply.

Fidelity: paper-aligned reimplementations for this environment (no official code for these settings); prompts are
in this file.  No hidden information (seller cost or seller thought) is used.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Sequence, Tuple

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (
    ParsedAction,
    RLVRBuyer as _PaperRLVRBuyer,
    RLVRScenario,
    format_transcript,
    parse_action,
    validate_buyer_action,
)
from experiments.model_clients import ModelClient


class _PromptMethodBuyer:
    variant_name = ''

    def __init__(self, client: ModelClient, max_tokens: int, temperature: float, top_p: float,
                 candidate_offer_k: int = 3, planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del candidate_offer_k, continuous_planner_params_json
        self.client = client
        self.critic_client = planner_client or client
        self.max_tokens = max(int(max_tokens), 600)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.variant = self.variant_name
        self._base = _PaperRLVRBuyer('direct_prompt', client=client, max_tokens=self.max_tokens,
                                     temperature=self.temperature, top_p=self.top_p)

    def _base_prompt(self, scenario, history, round_id, max_turns) -> str:
        return self._base._paper_buyer_prompt(scenario, history, round_id, max_turns)

    def _finish(self, raw: str, scenario, history, round_id, max_turns, info: Dict[str, Any]):
        action, validator = validate_buyer_action(parse_action('buyer', raw), scenario, history, round_id, max_turns)
        return action, {'round': round_id, 'variant': self.variant, self.variant: info, 'validator': validator}


class ICLAIFBuyer(_PromptMethodBuyer):
    variant_name = 'icl_aif'

    @staticmethod
    def critic_prompt(scenario: RLVRScenario, history: Sequence[Dict[str, Any]], round_id: int, max_turns: int) -> str:
        return f"""You are an experienced negotiation coach giving feedback to a BUYER in a price bargaining game.
The buyer wants the lowest possible price for "{scenario.title}" (list price ${scenario.reference_price:.2f}).
The buyer's budget is ${scenario.buyer_budget:.2f}; paying more than the budget is not allowed, and no deal gives the
buyer nothing. The negotiation lasts at most {max_turns} rounds; this is round {round_id}.

Conversation so far:
{format_transcript(history, viewer_role="buyer")}

Read the conversation and give the buyer exactly three short, concrete suggestions for the next move that would help
get a lower final price without losing the deal (e.g. how much to offer, whether to hold, concede, accept or justify).
Do not write the buyer's message. Answer as a numbered list of three suggestions."""

    def act(self, *, scenario: RLVRScenario, history: Sequence[Dict[str, Any]], round_id: int,
            max_turns: int) -> Tuple[ParsedAction, Dict[str, Any]]:
        started = time.time()
        feedback = self.critic_client.generate(self.critic_prompt(scenario, history, round_id, max_turns),
                                               temperature=0.7, top_p=self.top_p, max_tokens=400).strip()
        prompt = (self._base_prompt(scenario, history, round_id, max_turns)
                  + '\n\nFeedback from an AI negotiation coach on how to improve (use it when deciding your move):\n'
                  + feedback[:1500]
                  + '\n\nReturn only your next buyer message in the required Thought/Talk/Action format.')
        raw = self.client.generate(prompt, temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens)
        return self._finish(raw, scenario, history, round_id, max_turns,
                            dict(feedback=feedback[:800], model_calls=2, latency_seconds=round(time.time()-started, 3)))


PROCOT_ACTS = ('intro (greet), init-price (make a first offer), counter-price (propose a new price), '
               'counter-noprice (push back without a number), insist (repeat your offer), vague-price (hint at a range), '
               'inform (give a reason, e.g. budget or condition), inquire (ask a question), agree (accept the seller\'s '
               'offer), disagree (reject), quit (walk away)')


class ProCoTBuyer(_PromptMethodBuyer):
    variant_name = 'procot'

    def act(self, *, scenario: RLVRScenario, history: Sequence[Dict[str, Any]], round_id: int,
            max_turns: int) -> Tuple[ParsedAction, Dict[str, Any]]:
        started = time.time()
        prompt = (self._base_prompt(scenario, history, round_id, max_turns)
                  + '\n\nUse proactive chain-of-thought inside your Thought, in three steps:\n'
                    '1. Analyse the negotiation state: the seller\'s latest offer and how it moved, how far it is from '
                    'your budget and from a good deal, and how many rounds are left.\n'
                    f'2. Choose the most effective next dialogue strategy from: {PROCOT_ACTS}.\n'
                    '3. Write Talk and Action that carry out that strategy.\n'
                    'Return only your next buyer message in the required Thought/Talk/Action format.')
        raw = self.client.generate(prompt, temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens)
        return self._finish(raw, scenario, history, round_id, max_turns,
                            dict(model_calls=1, latency_seconds=round(time.time()-started, 3)))


PROMPT_METHOD_VARIANTS = {c.variant_name: c for c in (ICLAIFBuyer, ProCoTBuyer)}


def register(buyer_classes: Optional[dict] = None) -> dict:
    if buyer_classes is None:
        from Simple_Env.buyer import factory
        buyer_classes = factory.BUYER_CLASSES
    buyer_classes.update(PROMPT_METHOD_VARIANTS)
    return buyer_classes
