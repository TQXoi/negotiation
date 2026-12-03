"""Paper-aligned Opponent Simulation baseline for Simple/AmazonHistoryPrice.

Ports the algorithm already used as the direct competitor on NegotiationArena
(`NegotiationArena/arena_integration/paper_aligned_opponent_simulation.py`) to
the single-price buyer setting so both benchmarks compare against the same
prior art:

1. sample ``N`` candidate actions independently from the acting policy;
2. evaluate each candidate in an independent opponent-conditioned rollout that
   infers the seller's behaviour only from public dialogue;
3. execute the candidate with the largest simulated focal reward.

**Fidelity statement.** The authors released no code (checked 2026-09-22: the
arXiv page carries no repository link and Algorithm 1 appears only as Appendix E
pseudocode), so this is a *paper-aligned reimplementation*, never an official
reproduction.  Two documented deviations:

1. Each simulated trajectory is serialized into one request instead of being
   executed by an externally alternating simulator.
2a. The paper's strategic-brainstorming instruction lives *inside* the acting
   prompt -- it asks the model to "brainstorm and explicitly enumerate 5
   high-level negotiation strategies" and then "carefully decide which one is
   most effective" -- producing one action per sample; BoN then draws N such
   samples independently.  We follow that reading, which also matches the
   repository's NegotiationArena baseline.  (The paper's prose is ambiguous:
   one passage can also be read as one brainstorm yielding N strategies that
   each become a candidate.  We note the ambiguity rather than silently
   picking whichever helps us.)
3. **The paper's method is defined for *repeated* negotiation**: its opponent
   model in-context learns the opponent's *time-averaged* behaviour from
   completed episodes ``C^(t-1)`` (smooth fictitious play).  Simple/AmazonHistoryPrice
   is single-shot -- every scenario is a different product with no accumulated
   history against that seller -- so that component has nothing to consume here.
   This variant therefore exercises only strategic brainstorming + best-of-N +
   per-candidate rollout.  **The faithful comparison is NegotiationArena**, whose
   buyer-seller game matches the paper's own parameters (seller cost 43, buyer
   budget 63) and is repeated; this port exists to give Simple a same-benchmark
   inference-time-search baseline, and its number must be labelled accordingly.  Cost is recorded per decision so the
reward-vs-inference-cost frontier can be reported honestly -- with ``N=5`` a
single real action costs up to ``2N`` model calls, against one for Direct/CoT
and one for the structured framework.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (
    ParsedAction,
    RLVRBuyer as _PaperRLVRBuyer,
    RLVRScenario,
    parse_action,
    validate_buyer_action,
)
from experiments.model_clients import ModelClient


def _visible_history(history: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for item in history:
        role = item.get("role", "?")
        message = str(item.get("message", ""))[:400]
        lines.append(f"[round {item.get('round')}] {role}: {message}")
    return "\n".join(lines) if lines else "(no dialogue yet)"


class OpponentSimulationBuyer:
    """Best-of-N candidate actions scored by opponent-conditioned rollouts."""

    variant_name = "opponent_simulation"

    def __init__(
        self,
        client: ModelClient,
        max_tokens: int,
        temperature: float,
        top_p: float,
        candidate_offer_k: int = 5,
        planner_client: Optional[ModelClient] = None,
        continuous_planner_params_json: Optional[str] = None,
    ):
        del continuous_planner_params_json
        self.client = client
        self.rollout_client = planner_client or client
        self.max_tokens = max(int(max_tokens), 600)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.candidate_count = max(1, int(candidate_offer_k))
        self.variant = self.variant_name
        self._base = _PaperRLVRBuyer(
            "direct_prompt",
            client=client,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )

    # -- prompts -------------------------------------------------------
    def _actor_prompt(
        self, scenario: RLVRScenario, history: Sequence[Dict[str, Any]], round_id: int, max_turns: int
    ) -> str:
        """The benchmark's own buyer prompt, used as the base acting policy."""
        return self._base._paper_buyer_prompt(scenario, history, round_id, max_turns)

    _BRAINSTORM_INSTRUCTION = (
        "\n\nBefore answering, privately brainstorm and explicitly enumerate 5 distinct "
        "high-level negotiation strategies for this move (they must differ in kind, not only "
        "in price: e.g. aggressive anchoring, gradual concession, credible walk-away, "
        "accepting an outstanding offer, information probing, reference-price framing). "
        "Then carefully decide which one is most effective for achieving the highest buyer "
        "reward here, and execute only that one.\n"
        "Do not print the enumeration. Output only the required Thought/Talk/Action response."
    )

    def _candidate_prompt(
        self, scenario: RLVRScenario, history: Sequence[Dict[str, Any]], round_id: int, max_turns: int
    ) -> str:
        """Base acting prompt carrying the paper's strategic-brainstorming instruction."""
        return self._actor_prompt(scenario, history, round_id, max_turns) + self._BRAINSTORM_INSTRUCTION

    def _rollout_prompt(
        self,
        scenario: RLVRScenario,
        history: Sequence[Dict[str, Any]],
        round_id: int,
        max_turns: int,
        candidate: Dict[str, Any],
    ) -> str:
        return f"""You are the opponent-policy simulation and trajectory evaluator from a repeated
negotiation algorithm. Infer the actual seller's behaviour only from the public dialogue
below: their anchors, concession pattern, acceptance behaviour and how much time remains.
Do not invent private facts such as their true cost. When uncertain, be optimistic for the buyer.

Starting from the locked buyer action below, simulate a concrete alternating dialogue
through agreement, walk-away, or the round-{max_turns} deadline. Use the inferred seller
policy for seller moves and a consistent buyer policy afterwards.

Buyer budget: ${scenario.buyer_budget:.2f}. Reference price: ${scenario.reference_price:.2f}.
Buyer reward is higher when the agreed price is lower. No agreement has reward 0.
Current round: {round_id} of {max_turns}.

Dialogue so far:
{_visible_history(history)}

Locked first buyer action:
{candidate['response'][:1200]}

Return JSON only:
{{"id": {candidate['id']}, "seller_behavior_summary": "...", "trajectory": "concrete future turns",
"terminal": "agreement|walkaway|deadline", "predicted_final_price": 0.0,
"predicted_buyer_reward": 0.0, "agreement_probability": 0.0}}"""

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _parse_rollout(text: str, candidate_id: int) -> Dict[str, Any]:
        blob = text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", blob, flags=re.DOTALL)
        if fenced:
            blob = fenced.group(1)
        else:
            start, end = blob.find("{"), blob.rfind("}")
            if start >= 0 and end > start:
                blob = blob[start : end + 1]
        try:
            data = json.loads(blob)
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        data.setdefault("id", candidate_id)
        try:
            data["predicted_buyer_reward"] = float(data.get("predicted_buyer_reward", 0.0))
        except Exception:
            data["predicted_buyer_reward"] = 0.0
        try:
            data["agreement_probability"] = float(data.get("agreement_probability", 0.0))
        except Exception:
            data["agreement_probability"] = 0.0
        return data

    # -- main ----------------------------------------------------------
    def act(
        self,
        *,
        scenario: RLVRScenario,
        history: Sequence[Dict[str, Any]],
        round_id: int,
        max_turns: int,
    ) -> Tuple[ParsedAction, Dict[str, Any]]:
        started = time.time()
        calls = 0
        actor_prompt = self._actor_prompt(scenario, history, round_id, max_turns)

        # Algorithm 1 draws N candidates independently from the acting policy,
        # whose prompt already carries the strategic-brainstorming instruction.
        candidate_prompt = self._candidate_prompt(scenario, history, round_id, max_turns)
        candidates: List[Dict[str, Any]] = []
        for candidate_id in range(1, self.candidate_count + 1):
            raw = self.client.generate(
                candidate_prompt,
                temperature=max(self.temperature, 0.7),
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            calls += 1
            parsed = parse_action("buyer", raw)
            if getattr(parsed, "action", None) is None:
                continue
            candidates.append({"id": candidate_id, "response": raw, "parsed": parsed})

        if not candidates:
            raw = self.client.generate(
                actor_prompt, temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens
            )
            calls += 1
            action, validator = validate_buyer_action(
                parse_action("buyer", raw), scenario, history, round_id, max_turns
            )
            return action, {
                "round": round_id,
                "variant": self.variant,
                "opponent_simulation": {"fallback": "no_valid_candidate", "model_calls": calls},
                "validator": validator,
            }

        evaluations = []
        for candidate in candidates:
            raw = self.rollout_client.generate(
                self._rollout_prompt(scenario, history, round_id, max_turns, candidate),
                temperature=0.2,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            calls += 1
            evaluations.append(self._parse_rollout(raw, candidate["id"]))

        best = max(
            evaluations,
            key=lambda row: (row.get("predicted_buyer_reward", 0.0), row.get("agreement_probability", 0.0)),
        )
        chosen = next((c for c in candidates if c["id"] == best.get("id")), candidates[0])
        action, validator = validate_buyer_action(
            chosen["parsed"], scenario, history, round_id, max_turns
        )
        return action, {
            "round": round_id,
            "variant": self.variant,
            "opponent_simulation": {
                "candidate_count": len(candidates),
                "chosen_id": chosen["id"],
                "model_calls": calls,
                "latency_seconds": round(time.time() - started, 3),
                "evaluations": [
                    {k: v for k, v in row.items() if k in {"id", "predicted_buyer_reward", "agreement_probability", "terminal"}}
                    for row in evaluations
                ],
                "implementation_level": "paper_aligned_independent_serialized_rollouts",
            },
            "validator": validator,
        }
