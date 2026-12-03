"""SimpleEnv adapter for current-episode-only BPG predictions."""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import format_action_message, parse_action
from framework.bpg.dialogue import episode_from_simple_history
from framework.bpg.generator import LLMGenerator
from framework.bpg.planner import NegotiationState, enforce
from framework.bpg_online import OnlineDecisionPlanner, OnlinePrediction, TracedClientRunner, prediction_prompt


def public_state(scenario, history, round_id, max_turns):
    # Explicit allowlist: never access seller_cost, source prices or private
    # metadata. Remove Thought-only malformed messages as well as normal ones.
    sc = {"item_id": str(scenario.item_id), "title": str(scenario.title),
          "buyer_budget": float(scenario.buyer_budget),
          "reference_price": float(scenario.reference_price), "max_turns": max_turns}
    clean = []
    for turn in history:
        message = re.sub(r"^[ \t]*Thought\s*:.*?(?=^[ \t]*(?:Talk|Action)\s*:|\Z)",
                         "", str(turn.get("message", "")), flags=re.I | re.M | re.S)
        message = re.sub(r"<think>.*?(?:</think>|\Z)", "", message, flags=re.I | re.S)
        act = turn.get("action") or {}
        clean.append({"role": turn.get("role"), "round": turn.get("round"), "message": message,
                      "action": {"action": act.get("action"), "price": act.get("price")}})
    ep = episode_from_simple_history(sc, clean)
    offers = [u.price for u in ep.dialogue if u.role == "buyer" and u.action == "offer" and u.price is not None]
    counters = [r.price for r in ep.responses if r.action == "counter" and r.price is not None]
    return NegotiationState(round_id, max_turns, sc["buyer_budget"], sc["reference_price"], sc["title"],
                            offers, counters[-1] if counters else None, counters,
                            ep.transcript(), ep.responses[-1].talk if ep.responses else "")


class BPGOnlineBuyer:
    variant_name = "bpg_online_episode"
    planner_class = OnlineDecisionPlanner

    def __init__(self, client, max_tokens=4000, temperature=0.7, top_p=1.0, **kwargs):
        self.variant = self.variant_name
        self.client, self.max_tokens = client, max_tokens or 4000
        self.temperature, self.top_p = temperature, top_p

    def act(self, *, scenario, history, round_id, max_turns):
        state = public_state(scenario, history, round_id, max_turns)
        if state.budget <= 0 or not 1 <= round_id <= max_turns:
            raise ValueError("Invalid budget or negotiation horizon")
        seed = int(hashlib.sha256(f"{scenario.item_id}|{round_id}".encode()).hexdigest()[:7], 16)
        runner = TracedClientRunner(self.client, self.top_p)
        prompt = prediction_prompt(state)
        prediction_errors = []
        for attempt in range(2):
            raw = runner.one(prompt, max_tokens=self.max_tokens, temperature=0.0, seed=seed + attempt)
            try:
                prediction = OnlinePrediction.parse(raw)
                break
            except (ValueError, TypeError, KeyError) as exc:
                prediction_errors.append(str(exc))
                if attempt == 1:
                    # No fitted/default-parameter fallback. Repair receives
                    # only schema feedback, never ground truth or reward.
                    raise ValueError(f"Online prediction invalid: {exc}; calls={runner.calls!r}") from exc
                prompt = (prediction_prompt(state) + "\nYour previous response:\n" + raw
                          + "\nSchema validation failed: " + str(exc)
                          + "\nCorrect this and return the complete JSON. Unknown probabilities must"
                          + " express uncertainty with positive total mass, not all zeros.")
        planner = self.planner_class(prediction, state)
        plan = enforce(planner.plan(prediction, state), state)
        generated = LLMGenerator(runner, temperature=self.temperature).generate(plan, state, state.seller_counters, seed)
        talk = " ".join(generated.talk.split())
        if plan.action == "WALK":
            message = f"Thought: No deal.\nTalk: {talk}\nAction: [QUIT]"
        else:
            message = format_action_message("buyer", "BUY" if plan.action == "OFFER" else "DEAL", plan.price, scenario, talk)
        return parse_action("buyer", message), {"variant": self.variant_name, "bpg": {
            "prediction_source": "llm_current_episode_only_v1", "offline_artifacts": [],
            "prediction_validation_errors": prediction_errors,
            "public_state": asdict(state), "prediction": prediction.to_dict(),
            "posterior": prediction.posterior.tolist(), "plan": plan.to_dict(),
            "talk": talk, "generator": asdict(generated), "calls": runner.calls,
        }}
