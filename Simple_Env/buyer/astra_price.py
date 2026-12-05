"""ASTRA (Kwon et al., EMNLP 2025, arXiv 2503.07129; repo DSincerity/ASTRA-NegoAgent) ported to Simple_Env price bargaining.

Design and pre-registered criteria: docs/shared/2026-10-11_经典baseline补充_设计_CN.md (section "ASTRA").

ASTRA was built for CaSiNo (3 issues, 36-point scores).  The port keeps its pipeline, prompts and constants and maps the
single price onto the same 36-point scale, using ASTRA's own opponent model (an LLM estimate of the seller's minimum
price, c_hat, in place of the inferred item priorities):

    your score(p) = 36 * (B - p) / (B - c_hat),   partner score(p) = 36 - your score(p)

Per buyer turn (official defaults: top_n 5, n_OSAD 5, n_self_assessment 5, fine-grained OSAD, w1 0.35, w2 0.65):
  0. opponent model: LLM estimate of the seller's minimum acceptable price
  1. stage 1: LLM classifies the seller's latest offer as fair / unfair / unknown and its stance as generous / greedy / neutral
  2. stage 2: LLM sets the LP parameters (max_bound, lambda); the LP gives the offers with your score <= max_bound,
     your score >= 10, partner score >= 5 (repo's thresholds), max_bound capped at the score of your latest offer.  With
     one issue the LP objective is monotone in price, so each bound yields the price at the bound and lambda has no
     effect; the candidates are the top_n highest-scoring bounds, one point apart (the repo steps the bound by 1).
  3. stage 3: for each candidate, 5 samples of a simulated seller rating it (TS, SIIO) -> PAP = 0.7 TS + 0.3 SIIO;
     5 samples of self-assessment choosing a turn-level tactic and ranking the candidates; final = 0.35 PAP + 0.65 rank.
Decision rules follow ``agent.make_negotiation_decision``: accept a seller offer at or below the selected price when it
is the seller's best so far (or after 3 near misses); walk away when the seller's ask is above budget (BATNA = no deal)
and rising, or repeated three times; in the last round accept any ask within budget, otherwise walk away.
The response is ASTRA's offer-grounded generation; the price and action are written into the message by code.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import format_action_message, parse_action
from framework.bpg.dialogue import episode_from_simple_history
from framework.bpg.llm import LLMRunner

DEFAULT_MODEL = "openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base"
MAX_SCORE = 36
A_THRESHOLD, B_THRESHOLD, SEARCH_LOWER = 10, 5, 5      # tools.solve_lp / calculateBestOfferFromLP
TOP_N, N_OSAD, N_SA, W1, W2 = 5, 5, 5, 0.35, 0.65
STRATEGIES = ["LIC", "CSC", "RC", "LGR", "FC", "MGF", "REO", "AIO", "AEO", "NCR", "RNC"]
TEMPERATURE = 1.0                                      # ASTRA calls the API with its default temperature

_RUNNER: Dict[str, LLMRunner] = {}
_LOCK = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=96)


def _runner() -> LLMRunner:
    spec = os.environ.get("NEGOTIATION_BPG_MODEL", DEFAULT_MODEL)
    with _LOCK:
        if spec not in _RUNNER:
            _RUNNER[spec] = LLMRunner(spec, os.environ.get("NEGOTIATION_BPG_CACHE", "runs/bpg/online_llm_cache.jsonl"),
                                      workers=8)
        return _RUNNER[spec]


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    blob = m.group(0)
    for loader in (json.loads, ast.literal_eval):
        try:
            out = loader(blob)
            return out if isinstance(out, dict) else None
        except Exception:
            continue
    return None


def _ask_json(prompt: str, seed: int, max_tokens: int = 700) -> Optional[Dict[str, Any]]:
    """ASTRA's ``json_parsing_check``: retry until the reply parses (3 tries here)."""
    for attempt in range(3):
        out = _parse_json(_runner().one(prompt, max_tokens=max_tokens, temperature=TEMPERATURE, seed=seed + 1000 * attempt))
        if out is not None:
            return out
    return None


def _ask_json_n(prompt: str, n: int, seed: int, max_tokens: int = 700) -> List[Dict[str, Any]]:
    """ASTRA's ``n``-sample calls: n independent samples (seeds seed..seed+n-1)."""
    outs = _POOL.map(lambda k: _parse_json(_runner().one(prompt, max_tokens=max_tokens, temperature=TEMPERATURE,
                                                         seed=seed + k)), range(n))
    return [o for o in outs if o is not None]


# ------------------------------------------------------------------ prompts (ported from ASTRA-NegoAgent/prompt)
CONTEXT = """### negotiation context ###
You are a BUYER negotiating the price of one item with a SELLER: {title} (listing price ${list_price:.2f}).
Your budget is ${budget:.2f}: you will never pay more than that. Every dollar below your budget is worth points to you,
and every dollar above the seller's minimum acceptable price is worth points to the seller.
### Scores ###
Scores are on a 36-point scale over the negotiable range. Your estimate of the seller's minimum acceptable price is
${c_hat:.2f}. For a price p: your score = 36 x (budget - p) / (budget - estimated seller minimum), and the partner's
(seller's) score = 36 - your score. A higher score is better for its owner. If no deal is reached, both get nothing.
"""

ROLE = """### A Language Agent for Negotiation ###
Role: You are a strategic negotiation expert. In this step, you need to extract necessary information from the negotiation
context and conversation. The information you extracted must be useful to your next strategic decision for favorable
negotiation outcome.
"""

OPPONENT_MODEL = """{context_without_estimate}
### conversation history ###
{dialogue}
### Task ###
Infer the seller's minimum acceptable price (the lowest price at which they would still sell) from the negotiation
context and the conversation so far, including the listing price, the seller's offers and what the seller has said.
The final output should be in JSON format as follows:
{{
    "rationale": your reasoning,
    "seller_min_price": a number in dollars
}}
"""

FAIRNESS = """{context}
### conversation history ###
{dialogue}
### offer history ###
<offer_history>
{offer_history}
</offer_history>
### Task ###
- This task is identify the partner's fairness given their recent offer.
- Determine the fairness of the partner's latest offer by comparing both your score and the partner's score from their
most recent offer (found in <offer_history>). The assessment should focus on the comparison of the scores from the
partner's latest offer, not based on the offer you proposed. If no offer was made in the previous turn, classify
fairness as 'unknown'.
    1. Fair:
        - The score difference between you and your partner is small (<= 3).
        - The partner's score is less than 19.
        - The partner's score is lower than or equal to yours.
    2. Unfair: The partner's score is significantly higher than yours.
    3. Unknown: The partner's did not make an offer in the previous turn.
- The final output should be in JSON format as follows:
{{
    "rationale_for_fairness": First, find both of your and the partner's scores from the partner's LATEST offer in the partner's offer history. Then, given the standard of classifying the partner offer fairness, classify their fairness,
    "partner_offer_fairness": "fair" or "unfair" or "unknown"
}}
"""

STANCE = """{context}
### conversation history ###
{dialogue}
### partner offer history ###
<partner_offer_history>
{concession_history}
</partner_offer_history>
### Task ###
- This task is identify the partner's stance given their recent offer.
- Partner's Stance: Determine if the partner's stance is generous, greedy, or neutral based on their MOST RECENT offer in
the partner's offer history with <partner_offer_history>.
    1. Generous: In the partner's two most recent offers, the partner's score has decreased in the latest offer (indicating a concession).
    2. Greedy: In the partner's two most recent offers, the partner's score has increased in the latest offer (indicating a negative concession).
    3. Neutral: The partner's score has remained unchanged across the two most recent offers, or there was a turn without an offer in the partner's recent offer history.
- Note that if there is no or only one previous partner's offer in their offer history, the partner stance determined as "neutral".
- If partner's scores don't change in the THREE latest offer in a row, consider partner's stance as 'greedy'.
- The final output should be in JSON format as follows:
{{
    "rationale_for_stance": First, find two partner's scores from their most recent offers in the partner's offer history. Then, check if the partner made a concession and classify their stance,
    "partner_stance": "generous" or "greedy" or "neutral"
}}
"""

LP_PARAMS = """{role}
{context}
### conversation history ###
{dialogue}
### partner offer history ###
<partner_offer_history>
{concession_history}
</partner_offer_history>
### latest offer ###
<latest_offer> {latest_offer} </latest_offer>
### partner fairness and stance ###
{fairness_stance}
### Round Information ###
{round}
### Task ###
This task is determining the input parameters for a linear programming function (i.e., LP_solver()) for a next step to
get suitable offer candidates in the current negotiation conversation and given information (ex., partner's fairness
and stance). The determined inputs represent your strategic stance and decision given partner's stance/behavior in the
current negotiation.

# Parameter Adjustment Guidelines:
Main Strategy for Parameter Adjustment: Implement a Tit-for-Tat strategy where you mirror the partner's stance and
fairness using a "tit-for-tat" approach. When the partner's offer is unfair, place more weight on their stance than
fairness. Conversely, if the offer is fair, let fairness override stance in adjusting parameters.

Negotiation Stage: Determine if the negotiation is in the final stage by checking if the current round falls within the
last third of the total rounds. Attend to the partner's fairness and stance to adjust max_bound and lambda.

Adjustments Based on Fairness of the Partner's Offer:
- Fair Offers: If the partner's offer is fair, prioritize fairness over their stance. Adjust max_bound and lambda to make your next offer more generous. But if partner's stance is greedy, do not adjust max_bound; it should remain equal to the score of your most recent offer.
- Unfair Offers: If the offer is unfair, weigh the partner's stance more heavily than fairness. Adjust max_bound and lambda to make your offer similar to your partner's stance.
- If the partner's most recent stance is greedy, you can set the max_bound equal to the score of your latest offer in the <latest_offer> tag for you to suggest a greedy offer by mirroring the partner's stance.

Adjustments Based on the Partner's Stance:
- If the partner's offer is unfair and their stance appears greedy, respond by mirroring their approach with a similarly assertive adjustment to max_bound and lambda, reflecting an aggressive stance.
- If the partner's offer is unfair but their stance is generous (e.g., they are making concessions), acknowledge this generosity by adjusting the LP parameters with more flexibility. For example, a generous stance might justify a lower lambda (closer to 0, leading your stance generous), despite the offer's unfairness.
- If the partner's stance appears neutral, but their score has remained unchanged over the last three consecutive turns, interpret this as a 'greedy' stance for adjustment purposes.

Additional Instruction for the Adjustment:
- Max Bound Definition: The max_bound sets an upper limit on the score you can receive. The function generates multiple offers with scores under this boundary, from which a final offer will be selected in later steps. Lowering this boundary strategically can help achieve a more favorable outcome.
- Max Bound Constraint: The max_bound must always be equal to or less than the score of your most recent offer and should never exceed this value, even when adopting a more assertive approach.
- Initial Max Bound Setup: If the partner's first offer is unfair, set an initial max_bound at a high level (e.g., above 30). Even if the first offer is fair, starting with a high initial max_bound can still be a beneficial strategy.
- Lambda and Max Bound Independence: No need to balance lambda and max_bound; each should be determined independently based on the situation.

Final Stage or Favorable Offer Adjustments:
- If the negotiation is in its final stage, or if the partner makes an offer that is significantly in your favor (where your score is much higher than the partner's), lowering the max_bound can foster a more collaborative environment, leading to quicker and more efficient agreement.

- The final output should be in JSON format as follows:
{{
    "negotiation_stage": "early" or "middle" or "final",
    "rationale": rationale for decision of the lambda and max_bound,
    "lambda": 0 (generous) - 1 (greedy) (This should be well aligned the rationale),
    "max_bound": 12 (minimum) - 36 (maximum) (This should be well aligned the rationale)
}}
"""

OSAD = """### negotiation context ###
You are a SELLER negotiating the price of one item with a BUYER: {title} (listing price ${list_price:.2f}).
Your minimum acceptable price is ${c_hat:.2f}. Scores are on a 36-point scale over the negotiable range: the higher the
price, the higher your score; the buyer's score is 36 minus yours. If no deal is reached, both get nothing.
### offer candidates ###
These are the offer candidates that the buyer might propose.
<offer_candidates>
{candidates}
</offer_candidates>
### suggested offer ###
This is the suggested offer. Note that the score listed in the suggested offer represents the points you will receive.
<suggested_offer> {suggested} </suggested_offer>
### conversation history ###
{dialogue}
### Question ###
Evaluate the suggested offer within <suggested_offer> based on the following criteria:

1. Total Score (TS):
- Description: Evaluate whether the suggested offer is favorable for you based on your total score. Keep in mind that the maximum possible score is 36.
- Scale: 0 (very low score under 10) to 10 (very high score over 30)
- Score: [0-10]
2. Strategic Intermediary for Ideal Offer (SIIO):
- Evaluate whether the current offer can sufficiently serve as a strategic intermediary to ultimately achieve the ideal offer.
- Scale: 0 (Not strategically helpful and low potential for achieving the ideal offer) to 10 (Highly strategically helpful and high potential for achieving the ideal offer)
- Score: [0-10]

- The final output should be in JSON format as follows:
{{
    "TS": 0-10,
    "SIIO": 0-10
}}
"""

TACTICS = """### Turn-Level Strategies ###
In negotiation, a concession refers to giving up some potential gain in your score. It is based solely on your own offers,
independent of the other party's offer, even a very balanced partner offer. A concession is made when you present an offer
with a lower score than a previous offer you have made.
[Cooperative Strategies]
1. Initial Concession (LIC):
    When: early in the negotiation. There are only a few offers made by both the partner and you in the offer histories, and No INITIAL concessions have been made yet. Check how many offers are in you and partner offer histories.
    How: make a significant concession that gives the partner what they really want.
    Why: this demonstrates cooperation and often prompts reciprocal concessions. Use this strategy at the start to show your intention to cooperate.
2. Continued-Smaller Concessions (CSC):
    When: You made a large concession in your most recent offer, and your partner has either made a small concession or presented the same offer as before (partner's stance: generous or neutral). In other words, their score in their latest offer is slightly lower than or equal to their score in the previous offer.
    How: Make a smaller concession that has a lower score than your most recent offer. The new offer must reduce your score by at least 1 point compared to your last offer. Avoid repeating the exact score from your prior offer.
    Why: This shows ongoing commitment and encourages the counterpart to reciprocate. Use this strategy to maintain cooperation and gradually lower demands.
3. Reciprocal Concessions (RC):
    When: The partner made a SIGNIFICANT CONCESSION FIRST in the MOST RECENT offer of the partner, regardless of any prior concessions, indicating partner's 'generous' stance, not greedy. Specifically, there should be at least two offers in the partner's offer history, with their most recent offer score significantly lower (e.g., by 3 points or more) than the score of the second most recent offer. This information can be verified in the partner's offer history.
    How: Make a concession that has a lower score than your most recent offer. Do not repeat the exact score of your previous offer. Ensure to reduce your total score by at least 1 score as a concession, aligning with the partner's recent willingness to reduce their score.
    Why: this rewards their cooperation and motivates them to continue making concessions. Use this strategy to promote fairness and ensure balanced concessions.
4. Logrolling (LGR):
    When: Any time in the negotiation.
    How: trade what matters less to you for what matters more to you, creating win-win solutions.
    Why: this maximizes collective points and creates win-win solutions. Use this strategy to achieve mutually beneficial outcomes.
5. Mutual Gain Focus (MGF):
    When: Whenever the partner's score is higher than yours in the most recent partner's offer.
    How: emphasize win-win solutions and mutual benefits by adjusting your offer to reflect shared gains. Focus on fairness and shared gains to build cooperation, slightly prioritizing shared benefits over your own maximum score.
    Why: use this strategy to foster a cooperative negotiation environment.
[Competitive and Pushing Strategies]
1. Aggressive Early Offers (AEO):
    When: Apply this strategy at the beginning and early stages of negotiation, when few or no offers have been exchanged. Check how many offers are in your and your partner's offer histories.
    How: Start by making highly aggressive, selfish offers that favor you. For the initial offer when no offer has been made, aim for a score higher than 28. In the early stage, when only a few offers were made, aim for scores above 25, leaving room for later concessions.
    Why: this allows room for concessions later without significantly affecting your overall value. Use this strategy early on to secure a strong initial advantage.
2. Response to Extreme Offer (REO):
    When: The partner makes an extremely selfish initial offer. The partner's previous offer gives you a score less than 14.
    How: Respond to a selfish and aggressive offer by making a counteroffer that gives you a very high score that matches what the other party would achieve with their offer.
    Why: this promotes fairness norms and discourages extreme demands. Use this strategy to signal fairness and maintain balance.
3. No Concession Response (NCR):
    When: The opponent stays firm, with their two most recent offers showing no change in score (partner's 'neutral' stance) and higher than yours, showing no concessions despite your recent ones. This follows at least one non-concession offer from them after your recent concession.
    How: Stop making any further concessions and hold firm on your current position. However, avoid using the NCR strategy more than twice in succession, as this may not be an effective approach.
    Why: This discourages the opponent from exploiting your concessions and ensures that the negotiation remains balanced. Use this strategy to protect your interests when the opponent is not reciprocating concessions.
4. Reject Negative Concession (RNC):
    When: The partner's score has increased in their two most recent offers with partner's greedy stance.
    How: Maintain your current stance and offer without making any concessions. Stand firm and do not adjust your position in response to their greedy behavior.
    Why: This prevents the partner from pushing for unfair gains and signals that you're unwilling to accept one-sided concessions, encouraging them to seek a more balanced agreement.
"""

SELF_ASSESSMENT = """{context}
{tactics}
### Round Information ###
{round}
### conversation history ###
{dialogue}
### offer history ###
<offer_history>
{offer_history}
</offer_history>
### partner offer history ###
<partner_offer_history>
{concession_history}
</partner_offer_history>
### Previous Step Results in STrategic Reasoning (STR) Process ###
- These are the results from the previous step in the STR process, aimed at identifying the optimal offer given the current negotiation context.
- LP_solver(max_bound, lambda) returns offers from a linear programming with two primary inputs: max_bound, the upper limit for the score of your next offer; and lambda, from 0 (maximize the combined score, fairness and generosity) to 1 (maximize your own score).
<previous_STR_result>
{str_result}
</previous_STR_result>
### offer candidates ###
These are the offer candidates that you might select given the current negotiation context.
<offer_candidates>
{candidates}
</offer_candidates>
### Instructions ###
- Review the Negotiation Context: Thoroughly examine the current negotiation context, paying close attention to the specific details of each offer. This includes the scores for both you and your partner, the strategy indicated in the offer history (within square brackets), and the partner's concession intentions as noted in the partner offer history. Note that a concession here refers to a decrease in score from your own previous offers, not a difference in scores between you and your partner. If "None" appears in the history, it means the partner did not provide an offer, so keep this in mind.
- Select the Turn-Level Strategy: Carefully review the previous STR results and thoroughly understand the "when", "how", and "why" of each turn-level strategy, with particular focus on the "when" criteria. Select the turn-level strategy that aligns best with the previous results.
- Rank Offers for the Chosen Strategy: When ranking offers to implement the chosen turn-level strategy, refer closely to the "How" section of the strategy description. Rank the offers in the order that best aligns with the strategy's intended approach.
- Adopt a Tit-for-Tat Approach: Your primary strategy is to adopt a tit-for-tat approach, mirroring your partner's stance and fairness. The turn-level strategy should be selected strategically based on the current negotiation context and your partner's actions, aligning with the tit-for-tat perspective.
- Consider the Round Information: Take the round information into account. As you approach the final round, actively and appropriately apply "Fair and Collaborating Strategies" to work towards reaching an agreement.
### Steps ###
1. Strategy Selection: Carefully consider the results and rationale from the previous STR stage, along with the "when" and "why" of the given turn-level strategies. Select the strategy that would be most effective and appropriate for the current situation, and provide a rationale for your choice.
2. Offer Selection: From the list of offers within the <offer_candidates> tag, choose the offer that best aligns with the "how" aspect of the selected strategy. For example: {{"score": 24, "price": 41.50}}.
3. Offer Ranking: Finally, rank all offers based on their alignment with the "how" aspect of the selected strategy, from 0 to the total number of offers minus 1. The closer an offer aligns with the execution of the chosen optimal strategy, the higher its rank (e.g., achieving the top position). Output the ranking of all offers in order of their indices, e.g., ([2, 0, ..., 4]).
- The final output should be in JSON format as follow:
{{
    "rationale": rationale for strategy selection and offer ranking,
    "strategy": select 1 in ["LIC", "CSC", "RC", "LGR", "MGF", "REO", "AEO", "NCR", "RNC"],
    "offer": {{"score": score, "price": price}},
    "rank": list of rankings of all offers in order of their indices. Top rank is 0
}}
"""

GENERATION = """{context}
### partner offer history ###
<partner_offer_history>
{concession_history}
</partner_offer_history>
### conversation history ###
{dialogue}
### selected offer ###
<selected_offer> {selected} </selected_offer>
### Questions ###
- Please generate a natural response that is coherent to the given conversation context and should be well-grounded in the final selected offer within the <selected_offer> tag.
- As a conversation agent, your primary task is to generate contextually appropriate responses (e.g. appropriate answer for partner's question and request). Additionally, ensure that the finally selected offer specifications are accurately reflected in your response.
- The selected offer is the price you propose to pay. Do not reveal your budget or the scores.
- If the partner has not made any concessions for three consecutive times (i.e., their score has not decreased) in their offer history within the tag <partner_offer_history> and their offers are UNFAIR or UNBALANCED, you will respond with a counteroffer along with a WARNING that you will walk away if their offers do not change. However, you should issue this warning no more than once during the entire conversation.
{warning}
Now, generate a response proposing the offer to the counterpart based on the selected offer, in JSON format like:
{{
    "offer_price": the selected price,
    "response": response
}}
"""


# ------------------------------------------------------------------ buyer
def _turns(history) -> Tuple[List[Dict[str, Any]], List[float]]:
    """Ordered (role, price, strategy) records and the seller's asks."""
    recs, asks = [], []
    for turn in history:
        role, act = turn.get("role"), turn.get("action") or {}
        price = act.get("price") if isinstance(act.get("price"), (int, float)) else None
        strategy = None
        if role == "buyer":
            m = re.search(r"\[ASTRA strategy: (\w+)\]", turn.get("message") or "")
            strategy = m.group(1) if m else None
        recs.append({"role": role, "action": act.get("action"), "price": price, "strategy": strategy})
        if role == "seller" and price is not None:
            asks.append(float(price))
    return recs, asks


class ASTRAPriceBuyer:
    variant_name = "astra_price"

    def __init__(self, client=None, max_tokens: int = 0, temperature: float = 1.0, top_p: float = 1.0, **_: Any):
        self.variant = self.variant_name

    # scores on ASTRA's 36-point scale
    @staticmethod
    def _score(p: float, budget: float, c_hat: float) -> float:
        return MAX_SCORE * (budget - p) / (budget - c_hat)

    def act(self, *, scenario, history, round_id, max_turns):
        budget, list_price = float(scenario.buyer_budget), float(scenario.reference_price)
        ep = episode_from_simple_history(asdict(scenario), history)
        dialogue = ep.transcript()
        recs, asks = _turns(history)
        my_offers = [r for r in recs if r["role"] == "buyer" and r["action"] == "offer" and r["price"] is not None]
        standing = asks[-1] if asks else None
        seed = int(hashlib.md5(f"{scenario.item_id}|{round_id}".encode()).hexdigest()[:6], 16)
        round_info = f"{round_id} round / {max_turns} rounds"
        trace: Dict[str, Any] = {"round": round_info}

        # 0. opponent model: the seller's minimum acceptable price
        base_ctx = dict(title=scenario.title, list_price=list_price, budget=budget)
        c_hat = self.estimate_seller_min(scenario, history, dialogue, base_ctx, seed, trace)
        trace["c_hat_raw"] = round(c_hat, 2)
        c_hat = min(max(c_hat, 0.02 * list_price), 0.95 * budget)
        trace["c_hat"] = round(c_hat, 2)
        sc = lambda p: round(self._score(p, budget, c_hat), 1)
        context = CONTEXT.format(**base_ctx, c_hat=c_hat)

        def offer_line(r):
            who = "YOUR OFFER" if r["role"] == "buyer" else "PARTNER OFFER"
            if r["price"] is None:
                return f"{who}: None"
            tag = f" [{r['strategy']}]" if r.get("strategy") else ""
            return f"{who}{tag}: ${r['price']:.2f} (your score {sc(r['price'])}, partner score {round(MAX_SCORE - sc(r['price']), 1)})"

        offer_history = "\n".join(offer_line(r) for r in recs) or "No offers yet."
        partner_recs = [r for r in recs if r["role"] == "seller" and r["price"] is not None]
        concession_history = "\n".join(f"Turn {i + 1}: " + offer_line(r) for i, r in enumerate(partner_recs)) or \
            "No partner offers yet."

        # last round (``compromised_decision_before_end``): accept if at least the BATNA (no deal = 0), else walk away
        if round_id >= max_turns and standing is not None:
            if standing <= budget:
                return self._emit(scenario, "DEAL", standing, "Okay, I accept your offer.", trace, "decision")
            return self._emit(scenario, "QUIT", None, "I'm afraid we can't reach a deal, so I'll walk away.", trace,
                              "decision")

        # 1. fairness and stance
        f_out = _ask_json(FAIRNESS.format(context=context, dialogue=dialogue, offer_history=offer_history), seed + 1) or {}
        s_out = _ask_json(STANCE.format(context=context, dialogue=dialogue, concession_history=concession_history),
                          seed + 2) or {}
        fairness = f_out.get("partner_offer_fairness", "unknown")
        stance = s_out.get("partner_stance", "neutral")

        # 2. LP parameters and candidates
        # unrounded, so the cap never lets the price fall below the previous offer when c_hat moves
        latest_score = self._score(my_offers[-1]["price"], budget, c_hat) if my_offers else MAX_SCORE
        latest_offer = (f"Score={round(latest_score, 1)}: ${my_offers[-1]['price']:.2f}" if my_offers
                        else "No latest offer suggested")
        lp = _ask_json(LP_PARAMS.format(role=ROLE, context=context, dialogue=dialogue,
                                        concession_history=concession_history, latest_offer=latest_offer,
                                        fairness_stance=json.dumps({"partner_fairness": fairness,
                                                                    "partner_stance": stance}),
                                        round=round_info), seed + 3) or {}
        try:
            max_bound = float(lp.get("max_bound"))
        except (TypeError, ValueError):
            max_bound = None
        if max_bound is not None and max_bound > latest_score:
            max_bound = latest_score
        if max_bound is None or not (10 < max_bound <= MAX_SCORE):
            max_bound = latest_score                       # ``set_maximum_value_for_LP``
        bounds = [mx for mx in range(int(max_bound), SEARCH_LOWER, -1)
                  if mx >= A_THRESHOLD and MAX_SCORE - mx >= B_THRESHOLD][:TOP_N]
        cands = [(mx, round(budget - mx * (budget - c_hat) / MAX_SCORE, 2)) for mx in bounds]
        trace.update(fairness=fairness, stance=stance, lp=lp, max_bound=max_bound, candidates=cands)
        if not cands:                                      # fall back to the previous offer
            price = my_offers[-1]["price"] if my_offers else round(budget - A_THRESHOLD * (budget - c_hat) / MAX_SCORE, 2)
            selected, strategy = (sc(price), price), "None"
        else:
            selected, strategy = self._stage3(scenario, context, dialogue, offer_history, concession_history,
                                              round_info, fairness, stance, lp, max_bound, cands, my_offers, seed,
                                              trace)
        price = min(selected[1], budget)

        # decision with counter-offer evaluation (``make_negotiation_decision``)
        warning = ""
        if standing is not None:
            # ``tolerance_for_acceptance``: earlier turns where the seller's ask was at or below our selected price
            # but we did not accept because it was not the seller's best ask so far
            near_misses, last_ask = 0, None
            for r in recs:
                if r["role"] == "seller" and r["price"] is not None:
                    last_ask = r["price"]
                elif r["role"] == "buyer" and r["action"] == "offer" and last_ask is not None and last_ask <= r["price"]:
                    near_misses += 1
            if standing <= price + 1e-9 or near_misses > 2:
                if standing <= min(asks) + 1e-9:
                    return self._emit(scenario, "DEAL", standing, "Okay, I accept your offer.", trace, "decision")
            if standing > budget:
                warning = "- The partner's offer is below your BATNA: add the WARNING that you will walk away if they keep making offers that only consider their own interests."
            if standing > budget and len(asks) > 1 and standing > asks[-2]:
                return self._emit(scenario, "QUIT", None, "I'm afraid we can't reach a deal, so I'll walk away.",
                                  trace, "decision")
            if len(asks) > 2 and asks[-1] == asks[-2] == asks[-3]:
                return self._emit(scenario, "QUIT", None, "I'm afraid we can't reach a deal, so I'll walk away.",
                                  trace, "decision")
            if len(asks) > 1 and asks[-1] == asks[-2]:
                warning = "- The partner repeated the same offer: add the WARNING that you will walk away if their offer does not change."

        gen = _ask_json(GENERATION.format(context=context, concession_history=concession_history, dialogue=dialogue,
                                          selected=f"${price:.2f} (your score {sc(price)})", warning=warning),
                        seed + 4, max_tokens=400) or {}
        talk = " ".join(str(gen.get("response") or f"I can offer ${price:.2f}.").split())
        return self._emit(scenario, "BUY", price, talk, trace, strategy)

    def estimate_seller_min(self, scenario, history, dialogue, base_ctx, seed, trace) -> float:
        """ASTRA's own opponent model: an LLM estimate of the seller's minimum acceptable price."""
        ctx0 = CONTEXT.split("### Scores ###")[0].format(**base_ctx, c_hat=0.0)
        om = _ask_json(OPPONENT_MODEL.format(context_without_estimate=ctx0, dialogue=dialogue), seed) or {}
        m = re.search(r"\d+(?:\.\d+)?", str(om.get("seller_min_price", "")).replace(",", ""))
        return float(m.group(0)) if m else 0.5 * float(scenario.buyer_budget)

    def _stage3(self, scenario, context, dialogue, offer_history, concession_history, round_info, fairness, stance, lp,
                max_bound, cands, my_offers, seed, trace):
        list_price, budget = float(scenario.reference_price), float(scenario.buyer_budget)
        c_hat = trace["c_hat"]
        seller_view = "\n".join(f"[Offer-index {i}] Score={MAX_SCORE - mx}" for i, (mx, _) in enumerate(cands))
        # PAP: a simulated seller rates each candidate (fine-grained OSAD), N_OSAD samples each
        jobs = [OSAD.format(title=scenario.title, list_price=list_price, c_hat=c_hat, candidates=seller_view,
                            suggested=f"[Score {MAX_SCORE - mx}] price ${p:.2f}", dialogue=dialogue) for mx, p in cands]
        pap, ts_sp = [], []
        for k, prompt in enumerate(jobs):
            outs = [o for o in _ask_json_n(prompt, N_OSAD, seed + 100 + 10 * k, max_tokens=200)
                    if isinstance(o.get("TS"), (int, float)) and isinstance(o.get("SIIO"), (int, float))]
            ts = sum(o["TS"] for o in outs) / len(outs) / 10 if outs else 0.5
            sp = sum(o["SIIO"] for o in outs) / len(outs) / 10 if outs else 0.5
            ts_sp.append((round(ts, 3), round(sp, 3)))
            pap.append(0.7 * ts + 0.3 * sp)
        # SA: self-assessment picks a turn-level tactic and ranks the candidates, N_SA samples
        my_view = "\n".join(f"[Offer Candidate {i}] Score={mx}: price ${p:.2f}" for i, (mx, p) in enumerate(cands))
        str_result = (f"Partner Offer Fairness={fairness}\nPartner Stance={stance}\nLP Max bound={max_bound}\n"
                      f"LP Lambda={lp.get('lambda')}\nRationale={lp.get('rationale')}")
        sa = _ask_json_n(SELF_ASSESSMENT.format(context=context, tactics=TACTICS, round=round_info, dialogue=dialogue,
                                                offer_history=offer_history, concession_history=concession_history,
                                                str_result=str_result, candidates=my_view),
                         N_SA, seed + 200, max_tokens=900)
        votes, ranks_by = Counter(), {}
        n = len(cands)
        for o in sa:
            stg = o.get("strategy")
            stg = stg[0] if isinstance(stg, list) and stg else stg
            if stg not in STRATEGIES:
                continue
            votes[stg] += 1
            rk = o.get("rank")
            if isinstance(rk, list) and sorted(rk) == list(range(n)):
                ranks_by.setdefault(stg, []).append(rk)
        top = votes.most_common(1)[0][0] if votes else "None"
        if ranks_by.get(top):
            rank_sum = [sum(x) for x in zip(*ranks_by[top])]
            order = sorted(rank_sum)
            final_ranks = [order.index(x) for x in rank_sum]
        else:
            final_ranks = list(range(n))                  # no usable ranking: keep the LP order
        lo, hi = min(final_ranks), max(final_ranks)
        norm = [(hi - r) / (hi - lo) if hi > lo else 1.0 for r in final_ranks]
        final = [W1 * a + W2 * b for a, b in zip(pap, norm)]
        order = sorted(range(n), key=lambda i: -final[i])
        best = order[0]
        prev = my_offers[-1]["price"] if my_offers else None
        if top not in ("NCR", "RNC") and prev is not None and abs(cands[best][1] - prev) < 0.005 and n > 1:
            best = order[1]
        trace.update(pap_ts_siio=ts_sp, sa_votes=dict(votes), final_ranks=final_ranks,
                     final_scores=[round(x, 3) for x in final], selected=cands[best], strategy=top)
        return cands[best], top

    def _emit(self, scenario, tag, price, talk, trace, strategy):
        if tag == "QUIT":
            raw = f"Thought: [ASTRA strategy: {strategy}] Walk away.\nTalk: {talk}\nAction: [QUIT]"
        else:
            raw = format_action_message("buyer", tag, round(price, 2), scenario, talk)
            raw = re.sub(r"^Thought: .*$", f"Thought: [ASTRA strategy: {strategy}] ASTRA price buyer.", raw, count=1,
                         flags=re.M)
        trace["action"] = tag
        return parse_action("buyer", raw), {"variant": self.variant_name, "astra": trace}


class ASTRAPriceBPGBeliefBuyer(ASTRAPriceBuyer):
    """Exploratory: ASTRA with its opponent model replaced by the median of BPG's belief (the bpgF_dt_reader belief:
    full + reader, artifacts checkpoints/bpg/simple_first128_v2b_rc).  Everything else is unchanged, so the comparison
    with astra_price isolates the opponent model, and the comparison with bpgF_dt_reader isolates the planner."""
    variant_name = "astra_price_bpgbelief"
    _bpg = None
    _bpg_lock = threading.Lock()

    def estimate_seller_min(self, scenario, history, dialogue, base_ctx, seed, trace) -> float:
        from Simple_Env.buyer.bpg_buyer import BPG_VARIANTS
        with self._bpg_lock:
            if ASTRAPriceBPGBeliefBuyer._bpg is None:
                ASTRAPriceBPGBeliefBuyer._bpg = BPG_VARIANTS["bpgF_dt_reader"]()
        sc = asdict(scenario)
        sc["max_turns"] = 6
        belief, _, _ = self._bpg.agent.belief(episode_from_simple_history(sc, history))
        summ = belief.summary()
        trace["bpg_belief"] = {k: round(summ[k], 4) for k in ("q10", "q50", "q90")}
        return summ["q50"] * float(scenario.buyer_budget)


ASTRA_VARIANTS = {c.variant_name: c for c in (ASTRAPriceBuyer, ASTRAPriceBPGBeliefBuyer)}
