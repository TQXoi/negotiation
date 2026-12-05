"""The null hypothesis for the Arena result: a single hard-coded price.

Why this control is necessary
-----------------------------
On Arena's buy/sell setting the persona-belief framework scored 15.72 against 7.66
for the published Opponent Simulation method, and the belief ablation showed the
belief contributed **+0.007 [-1.429, +1.571]** -- nothing.  The gain therefore came
entirely from the planner's *patience*: with ``P(walk)`` measured at 0.000 for every
opponent type, waiting costs nothing but the deadline, so the DP holds at the
opponent's reservation value and concedes only at the very end.

If that is the whole story, then a policy with no belief, no planner and no model
call at all -- "offer 43 every turn" -- should score the same.  Running it decides
whether the result is about the framework or about the benchmark.  Reporting the
framework's +8.06 without this control would be claiming credit for a constant.

``--constant-price`` sets the price; ``--constant-accept-at`` sets the highest price
this agent will accept from the opponent (default: only at or below its own offer).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from negotiationarena.agents.agents import Agent

from arena_integration.belief import PRICE_RE


class ConstantPriceAgent(Agent):
    """Offer one fixed price forever; accept only at or below a fixed threshold."""

    def __init__(self, *, agent_name: str, focal_role: str = "buyer",
                 constant_price: int = 43, accept_at: int | None = None,
                 money_cap: int = 63, game_turn_limit: int = 10,
                 trace_dir: str | None = None, **ignored):
        super().__init__(agent_name)
        self.focal_role = focal_role
        self.constant_price = int(constant_price)
        self.accept_at = int(accept_at) if accept_at is not None else int(constant_price)
        self.money_cap = int(money_cap)
        self.game_turn_limit = int(game_turn_limit)
        self.trace_dir = trace_dir
        self.run_epoch_time_ms = str(round(time.time() * 1000))
        self.prompt_entity_initializer = "system"
        self.conversation = []
        self.proposal_count = 0
        self.trace = []
        self.episode_summaries: list[dict] = []
        self.call_index = 0
        self.protocol_invalid_raw_count = 0
        self.protocol_deterministic_repair_count = 0
        self.protocol_retry_count = 0
        self.protocol_repair_failure_count = 0

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        return clone

    def get_state(self):
        return {"class": type(self).__name__, "agent_name": self.agent_name,
                "constant_price": self.constant_price, "accept_at": self.accept_at}

    def init_agent(self, system_prompt, role):
        self.update_conversation_tracking("system", system_prompt)

    def update_conversation_tracking(self, role, message):
        self.conversation.append({"role": role, "content": message})

    def chat(self):
        raise NotImplementedError

    def prepare_episode(self, *, episode_index: int, total_episodes: int, game_kind: str,
                        private_objective: str, starts_episode: bool | None = None) -> None:
        self.episode_index = episode_index
        self.proposal_count = 0
        self.trace = []

    def record_episode(self, *, transcript, own_reward, agreement, deal) -> None:
        self.episode_summaries.append({"episode_index": getattr(self, "episode_index", None),
                                       "own_reward": own_reward, "agreement": bool(agreement),
                                       "turns": len(transcript)})
        self._flush_trace()

    def step(self, message):
        if message:
            self.update_conversation_tracking("user", message)
        found = PRICE_RE.search(message or "")
        opponent_price = int(found.group(1)) if found else None
        if opponent_price is not None and opponent_price <= self.accept_at:
            action, price = "ACCEPT", opponent_price
        else:
            action, price = "PROPOSAL", self.constant_price
            self.proposal_count += 1
        response = self._render(action, price)
        self.trace.append({"turn": len(self.trace) + 1, "action": action, "price": price,
                           "received": opponent_price})
        self._flush_trace()
        self.update_conversation_tracking("assistant", response)
        return response

    def _render(self, action: str, price: int) -> str:
        trade = "NONE" if action == "ACCEPT" else f"Player RED Gives X: 1 | Player BLUE Gives ZUP: {price}"
        resources = "X: 1" if self.focal_role == "seller" else f"ZUP: {self.money_cap}"
        said = (f"I accept your offer of {price} ZUP." if action == "ACCEPT"
                else f"My offer is {price} ZUP.")
        return (
            f"<proposal count> {self.proposal_count} </proposal count>\n"
            f"<my resources> {resources} </my resources>\n"
            f"<my goals> maximize my own surplus </my goals>\n"
            f"<reason> fixed-price control, no model call </reason>\n"
            f"<player answer> {action} </player answer>\n"
            f"<newly proposed trade> {trade} </newly proposed trade>\n"
            f"<message> {said} </message>"
        )

    def _flush_trace(self):
        if not self.trace_dir:
            return
        path = Path(self.trace_dir) / f"{self.agent_name.replace(' ', '_')}_constant.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"episodes": self.episode_summaries, "current": self.trace},
                                   indent=2), encoding="utf-8")
