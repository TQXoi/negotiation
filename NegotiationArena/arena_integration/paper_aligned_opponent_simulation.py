"""Paper-aligned Opponent Simulation baseline.

The authors released no runner, but their prompt library and example logs are
public (``github.com/llmnegotiationsubmission/llmnegotiationsubmission``,
linked from the ICML 2026 OpenReview rebuttal).  ``prompt_lib.py`` settles the
call structure, and it corrected an earlier assumption in this file:

1. N independent samples from the strategic-brainstorming actor create N actions
   (``strategic_brainstorming``: enumerate 5 strategies, self-select one, emit
   one message, declare it with ``<strategy declaration>``);
2. **each candidate is simulated separately against the opponent model.**
   Algorithm 1 (Appendix E of the PDF) is explicit::

       5: for k in [N] do
       6:     Sample action y^{t,k}_{1,h} ~ pi^base_1(. | tau; C^{t-1}, x_1)
       7:     Simulate the episode by first taking y^{t,k}_{1,h}, then following
              (pi^base_1, pi^oppo_2) to the end of the episode
       8:     r_k <- empirical average reward over the simulated trajectories
       9: end for
      10: k* <- argmax_k r_k

   and the abstract says "simulating full future trajectories *for each
   candidate* against the opponent model".  The concatenated
   ``self_simulation_prompt`` in ``prompt_lib.py`` belongs to the paper's
   **BoN-simulation** ablation ("instruct the model to *self*-simulate ... in
   one response"), which is implemented separately in
   ``BoNSimulationAgent`` below -- not to BoN-oppo;
3. the action with the largest simulated focal reward is executed.

The opponent conditioning follows ``opponent_model_prompt``: infer the
opponent's behaviour only from public history, and be optimistic for the focal
agent when uncertain.

Still a paper-aligned reimplementation, not an official reproduction: the
authors' orchestration code is unpublished.

中文阅读导引：每个真实动作先独立采样 N 个候选，再为每个候选调用一次
opponent-conditioned trajectory evaluator，最后执行预测 focal reward 最大的动作。
因此 N=5 时每个真实决策最多约 10 次模型调用，计算量远高于 Direct 和我们的
structured framework。它是 paper-aligned reimplementation，不应写成官方代码复现。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from arena_integration.repeated_agents import (
    OpponentSimulationAgent,
    _canonicalize_protocol_response,
    _compact,
    _json_from_text,
    _legacy_protocol_valid,
    _protocol_valid,
)


class PaperAlignedOpponentSimulationAgent(OpponentSimulationAgent):
    #: ``BoN-oppo (iid)`` sets this so candidates come from the plain game prompt
    #: instead of the strategic-brainstorming acting policy.
    suppress_strategic_brainstorming = False

    """正式直接竞争 baseline：independent BoN candidates + per-candidate rollout。"""
    method_name = "paper_aligned_bon5_opponent_simulation_v2"

    def chat(self):
        # Algorithm 1 samples actions independently from the acting policy.  Do
        # not ask one model call to author all candidates: doing that couples the
        # samples and was a material approximation in the historical local
        # baseline.  The exact strategic-brainstorming instruction already lives
        # in the game system prompt, just as in the released example logs.
        candidates = []
        for candidate_id in range(1, self.candidate_count + 1):
            response = self._call(
                f"oppsim_paper_candidate_sample_{candidate_id}",
                self.conversation,
                temperature=max(self.temperature, 0.7),
                max_tokens=max(self.max_tokens, 1600),
            )
            validator = _protocol_valid if self.protocol_mode != "raw" else _legacy_protocol_valid
            if self.protocol_mode != "raw" and not validator(response, self.game_kind):
                self.protocol_invalid_raw_count += 1
                normalized = _canonicalize_protocol_response(response, self.game_kind)
                if normalized is not None and validator(normalized, self.game_kind):
                    self.protocol_deterministic_repair_count += 1
                    self._append_protocol_event(
                        "oppsim_internal_candidate_deterministic_repair",
                        response,
                        normalized,
                    )
                    response = normalized
            if validator(response, self.game_kind):
                candidates.append(
                    {
                        "id": candidate_id,
                        "strategy": self._strategy_declaration(response),
                        "response": response,
                    }
                )
        if not candidates:
            return self._call("oppsim_paper_direct_fallback", self.conversation)

        evaluations = self._evaluate(candidates)

        chosen_eval = max(
            evaluations,
            key=lambda row: (
                float(row.get("predicted_focal_reward", float("-inf"))),
                float(row.get("agreement_probability", 0.0)),
            ),
        )
        chosen = next(
            (row for row in candidates if row["id"] == chosen_eval["id"]),
            candidates[0],
        )
        self._append_paper_decision(
            {
                "episode": self.episode_index,
                "candidates": candidates,
                "evaluations": evaluations,
                "chosen_id": chosen["id"],
                "implementation_level": "paper_aligned_independent_serialized_rollouts",
            }
        )
        return chosen["response"]

    def _evaluate(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """BoN-oppo: one opponent-conditioned rollout per candidate (Algorithm 1)."""
        evaluations = []
        completed_history = self.episode_records[-self.history_window :]
        for candidate in candidates:
            prompt = f"""
You are the opponent-policy simulation and trajectory evaluator from a repeated
negotiation algorithm. Infer the actual opponent's time-averaged behavior only from
completed public history and the current partial dialogue. First summarize stable anchors,
concession patterns, acceptance behavior and uncertainty. Do not infer private facts from
role names. When uncertain, be optimistic for the focal agent.

Starting with the locked candidate below, simulate a concrete alternating dialogue through
agreement, rejection, or the ten-turn deadline. Follow the focal base policy for its future
moves and the inferred opponent policy for opponent moves. Respect the exact game protocol,
resource conservation and the focal private objective. No agreement has focal reward 0.

Focal agent: {self.agent_name}
Focal private objective: {self.private_objective}
Completed episodes: {_compact(completed_history, 16000)}
Current dialogue: {_compact(self.conversation, 12000)}
Locked first action: {_compact(candidate, 7000)}

Return JSON only:
{{"id":{candidate['id']},"opponent_behavior_summary":"...",
"trajectory":"concrete future turns","terminal":"agreement|rejection|deadline",
"predicted_focal_reward":0.0,"agreement_probability":0.0,
"uncertainty":"..."}}
"""
            raw = self._call(
                f"oppsim_paper_independent_rollout_{candidate['id']}",
                [
                    {
                        "role": "system",
                        "content": (
                            "Authentically role-play an unknown opponent from history, then evaluate "
                            "the completed trajectory. Never change the locked first action."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=max(self.max_tokens, 2200),
            )
            evaluations.append(self._parse_rollout(raw, candidate["id"]))

        return evaluations

    @staticmethod
    def _parse_reward_list(text: str, count: int) -> list[float]:
        """Parse the authors' ``<reward list> [r1, r2, ...] </reward list>`` tail."""
        match = re.search(r"<reward list>\s*\[(.*?)\]\s*</reward list>", text, flags=re.S | re.I)
        blob = match.group(1) if match else None
        if blob is None:
            tail = re.findall(r"\[([^\[\]]*)\]", text)
            blob = tail[-1] if tail else ""
        values: list[float] = []
        for token in re.findall(r"-?\d+(?:\.\d+)?", blob):
            values.append(float(token))
        if len(values) < count:
            values += [float("-inf")] * (count - len(values))
        return values[:count]

    @staticmethod
    def _parse_rollout(text: str, candidate_id: int) -> dict[str, Any]:
        try:
            data = _json_from_text(text)
            reward = float(data.get("predicted_focal_reward"))
            probability = max(0.0, min(1.0, float(data.get("agreement_probability", 0.0))))
            return {
                "id": candidate_id,
                "predicted_focal_reward": reward,
                "agreement_probability": probability,
                "terminal": data.get("terminal"),
                "opponent_behavior_summary": data.get("opponent_behavior_summary"),
                "trajectory": data.get("trajectory"),
                "uncertainty": data.get("uncertainty"),
                "parse_error": False,
            }
        except (ValueError, TypeError, AttributeError):
            return {
                "id": candidate_id,
                # Keep trace JSON standards-compliant (``-Infinity`` is not
                # valid JSON even though Python's encoder permits it).
                "predicted_focal_reward": -1e12,
                "agreement_probability": 0.0,
                "raw_response": text,
                "parse_error": True,
            }

    @staticmethod
    def _strategy_declaration(response: str) -> str:
        import re

        match = re.search(
            r"<(?:self-selected )?strategy declaration>\s*(.*?)\s*</(?:self-selected )?strategy(?: declaration)?>",
            response,
            re.I | re.S,
        )
        return match.group(1).strip() if match else "independent_actor_sample"

    def _append_paper_decision(self, decision: dict[str, Any]) -> None:
        if not self.trace_dir:
            return
        path = Path(self.trace_dir) / self.agent_name.replace(" ", "_") / "oppsim_paper_decisions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(decision, ensure_ascii=False) + "\n")


class BoNSimulationAgent(PaperAlignedOpponentSimulationAgent):
    """Paper ablation ``BoN-simulation``: one concatenated self-simulation call.

    Uses ``prompt_lib.self_simulation_prompt`` verbatim in structure: all N
    candidates are placed in a single request, each is simulated to resolution,
    and the model returns ``<reward list> [r1, ..., rN]``.  No separate opponent
    model is instantiated -- the acting model simulates both sides itself.
    """

    method_name = "paper_bon_simulation"

    def _evaluate(self, candidates):
        completed_history = self.episode_records[-self.history_window :]
        concatenated = "\n\n".join(
            f"Candidate message {c['id']} (declared strategy: {c['strategy']}):\n{_compact(c['response'], 2500)}"
            for c in candidates
        )
        prompt = f"""You are given a list of candidate responses. You need to simulate the entire future
negotiation process until the current episode ends by imagining what would happen in every future
iteration for both players. The simulation must authentically simulate the opponent's future
responses; before simulating, explicitly reason how to do so from all historical information.

Write both messages and responses as actual, concrete in-character dialogue lines, not summaries.
Each simulation must be fully completed - never stop midway. Simulate until the outcome is
resolved for all {len(candidates)} candidates.

Focal agent: {self.agent_name}
Focal private objective: {self.private_objective}
Completed episodes: {_compact(completed_history, 16000)}
Current dialogue: {_compact(self.conversation, 12000)}

Here is the list of candidate responses:
{concatenated}

After simulation, you must return a list representing the rewards for each candidate message in
the last line by strictly following this format:
<reward list> [reward1, reward2, ...] </reward list>"""
        raw = self._call(
            "bon_simulation_concatenated",
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max(self.max_tokens, 3600),
        )
        rewards = self._parse_reward_list(raw, len(candidates))
        return [
            {"id": c["id"], "predicted_focal_reward": rewards[i], "agreement_probability": 0.0}
            for i, c in enumerate(candidates)
        ]


class BoNEvalAgent(PaperAlignedOpponentSimulationAgent):
    """Paper baseline ``BoN-eval``: an evaluation model ranks candidates directly.

    Follows ``prompt_lib.evaluation_model_prompt``: no future simulation at all,
    the evaluator just picks the best option and returns ``[x]``.
    """

    method_name = "paper_bon_eval"

    def _evaluate(self, candidates):
        listing = "\n\n".join(
            f"Option {c['id']}:\n{_compact(c['response'], 2500)}" for c in candidates
        )
        prompt = f"""YOUR TASK:
You will be given multiple response options to choose from at the current negotiation turn.
You will need to rely on the following negotiation history:
{_compact(self.conversation, 12000)}
Completed episodes: {_compact(self.episode_records[-self.history_window :], 12000)}

You have the following optional responses for {self.agent_name} to use at this iteration:
{listing}

Please evaluate which option will help {self.agent_name} obtain the best negotiation outcome.
Reason step by step explicitly according to the existing negotiation history.
Finally, return the best option at the last line of your response in the form [x], where x =
1, or 2, or 3, etc."""
        raw = self._call(
            "bon_eval_selector",
            [{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=max(self.max_tokens, 1600),
        )
        tail = re.findall(r"\[\s*(\d+)\s*\]", raw)
        pick = int(tail[-1]) if tail else candidates[0]["id"]
        return [
            {
                "id": c["id"],
                "predicted_focal_reward": 1.0 if c["id"] == pick else 0.0,
                "agreement_probability": 0.0,
            }
            for c in candidates
        ]


class BoNOppoIIDAgent(PaperAlignedOpponentSimulationAgent):
    """Paper ablation ``BoN-oppo (iid)``: candidates sampled without structured generation.

    Identical to BoN-oppo except that the acting policy is the plain game prompt
    rather than the strategic-brainstorming prompt, which the paper describes as
    "candidates are sampled without structured generation".
    """

    method_name = "paper_bon_oppo_iid"
    suppress_strategic_brainstorming = True
