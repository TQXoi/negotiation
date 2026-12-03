"""A deliberately randomised focal agent, used only to measure the opponent.

Why this exists
---------------
Fitting a response surface needs coverage of the space it is indexed by.  The
existing Arena logs do not have it: over 306 episodes the focal policies
(``direct``, ``opponent_simulation`` and friends) accept the seller's opening
proposal almost immediately, so the median episode is **2 turns** and only **35**
transitions have a previous own offer from which a concession step can be computed.
Simple_Env needed 20,793 such transitions to fit five step buckets.

That shortage is a property of those policies, not of the environment -- Arena's
``max_turns`` is 10.  So this agent exists to generate the missing data: it walks a
randomised concession path, sometimes holds still, sometimes opens under the
opponent's reservation value, and only accepts on a randomised threshold.  It is a
measurement instrument and is not expected to score well.

What it covers on purpose
-------------------------
* **Zero steps.**  In Simple_Env, holding still was the single most informative
  cell of the surface -- acceptance 0.564 and exit hazard 0.077, both the highest
  in their columns -- and it was the mechanism behind 14 of 15 walk-aways.  A
  policy that always concedes never measures it.
* **Offers under the reservation value.**  Arena's reservation values are public
  constants (cost 43, cap 63), so this is a free experiment here, and it establishes
  whether "acceptance is impossible below cost" -- exact in Simple_Env, 0 of 6,094 --
  also holds under these personas.
* **Late-game behaviour.**  Accepting early truncates exactly the turns where the
  Simple_Env hazard exploded (0.90 by round 6).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from negotiationarena.agents.agents import Agent
from negotiationarena.openai_compat import ChatCompletionsHTTPClient

from arena_integration.belief import PRICE_RE


class BootstrapExploreAgent(Agent):
    """Randomised concession walker with action locking.

    The price is chosen by this class; the language model only writes a sentence,
    exactly as in the Simple_Env variants.  That keeps the measured surface a
    property of the *opponent* rather than of a generator that drifts the number.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        focal_role: str = "buyer",
        private_value: int = 63,
        opponent_reservation: int = 43,
        money_cap: int = 63,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 120,
        seed: int = 0,
        trace_dir: str | None = None,
        game_turn_limit: int = 10,
        #: chance of repeating the previous offer exactly, to populate the
        #: no-visible-movement cell the other policies never reach
        hold_probability: float = 0.22,
        #: chance of opening below the opponent's reservation value
        below_reservation_probability: float = 0.35,
        **ignored,
    ):
        super().__init__(agent_name)
        self.focal_role = focal_role
        self.private_value = int(private_value)
        self.opponent_reservation = int(opponent_reservation)
        self.money_cap = int(money_cap)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.game_turn_limit = int(game_turn_limit)
        self.hold_probability = float(hold_probability)
        self.below_reservation_probability = float(below_reservation_probability)
        self.run_epoch_time_ms = str(round(time.time() * 1000))
        self.prompt_entity_initializer = "system"
        self.conversation = []
        self.proposal_count = 0
        self.trace = []
        self.trace_dir = trace_dir
        self.last_offer: int | None = None
        self.episode_summaries: list[dict] = []
        #: protocol counters the runner reads; this agent renders the protocol itself
        #: and so never produces an invalid payload to repair.
        self.protocol_invalid_raw_count = 0
        self.protocol_deterministic_repair_count = 0
        self.protocol_retry_count = 0
        self.protocol_repair_failure_count = 0
        #: the runner diffs ``call_index`` before and after each episode to count
        #: model calls, so it has to exist and advance.
        self.call_index = 0
        self.rng = random.Random(seed)
        # Each episode gets its own randomised plan so the pooled log covers the
        # space rather than one path through it.
        self._plan = self._draw_plan()
        self.client = ChatCompletionsHTTPClient(api_key=api_key or "EMPTY", base_url=base_url)

    # -- plumbing the Arena Agent base class expects ---------------------------
    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        for key, value in self.__dict__.items():
            setattr(clone, key, value if key == "client" else value)
        return clone

    def get_state(self):
        return {
            "class": type(self).__name__,
            "agent_name": self.agent_name,
            "model": self.model,
            "focal_role": self.focal_role,
            "plan": self._plan,
            "proposal_count": self.proposal_count,
            "last_offer": self.last_offer,
        }

    def init_agent(self, system_prompt, role):
        self.update_conversation_tracking("system", system_prompt)

    def update_conversation_tracking(self, role, message):
        self.conversation.append({"role": role, "content": message})

    def chat(self):  # the base class's abstract hook; step() owns the logic
        raise NotImplementedError

    # -- the repeated-game contract the runner relies on ----------------------
    def prepare_episode(self, *, episode_index: int, total_episodes: int, game_kind: str,
                        private_objective: str, starts_episode: bool | None = None) -> None:
        """Reset per-episode state and draw a fresh randomised plan.

        Redrawing per episode is the point: one path through the ``(level, step,
        turn)`` space measures one slice of the surface, and the runs are what give
        coverage.  The seed is offset by the episode index so a run is reproducible.
        """
        self.episode_index = episode_index
        self.total_episodes = total_episodes
        self.game_kind = game_kind
        self.private_objective = private_objective
        self.starts_episode = starts_episode
        self.proposal_count = 0
        self.last_offer = None
        self.trace = []
        self.episode_trace = []
        self.rng = random.Random(self.seed * 1000 + episode_index)
        self._plan = self._draw_plan()

    def record_episode(self, *, transcript, own_reward, agreement, deal) -> None:
        """Keep the episode summary the runner hands back, for the trace file."""
        self.episode_summaries.append({
            "episode_index": getattr(self, "episode_index", None),
            "own_reward": own_reward,
            "agreement": bool(agreement),
            "deal": str(deal),
            "turns": len(transcript),
            "plan": self._plan,
            "offers": [row["price"] for row in self.trace if row["action"] == "PROPOSAL"],
        })
        self._flush_trace()

    # -- the randomised plan ---------------------------------------------------
    def _draw_plan(self) -> dict:
        low_bound = self.opponent_reservation - 12 if self.rng.random() < self.below_reservation_probability \
            else self.opponent_reservation
        anchor = self.rng.randint(max(1, low_bound), max(low_bound + 1, self.opponent_reservation + 4))
        target = self.rng.randint(max(anchor, self.opponent_reservation), self.money_cap)
        return {
            "anchor": int(anchor),
            "target": int(target),
            "turns_to_target": self.rng.randint(3, max(3, self.game_turn_limit - 1)),
            #: Deliberately tight.  With a threshold drawn from the whole range the
            #: smoke test accepted the opponent's opening proposal in 2 of 3 episodes,
            #: which measures nothing: the late turns are exactly where the Simple_Env
            #: exit hazard exploded (0.90 by round 6) and where a surface needs data.
            "accept_threshold": self.rng.randint(
                self.opponent_reservation,
                self.opponent_reservation + max(1, int(0.35 * (self.money_cap - self.opponent_reservation)))),
        }

    def _next_price(self, turn: int) -> int:
        plan = self._plan
        if self.last_offer is not None and self.rng.random() < self.hold_probability:
            return int(self.last_offer)
        span = max(1, plan["turns_to_target"])
        fraction = min(1.0, max(0.0, (turn - 1) / span))
        base = plan["anchor"] + fraction * (plan["target"] - plan["anchor"])
        jitter = self.rng.choice([-2, -1, 0, 0, 1, 2])
        price = int(round(base)) + jitter
        if self.last_offer is not None:
            price = max(price, int(self.last_offer))   # stay monotone, as the tuned policy does
        return max(1, min(self.money_cap, price))

    # -- one turn --------------------------------------------------------------
    def step(self, message):
        if message:
            self.update_conversation_tracking("user", message)
        opponent_price = self._read_opponent_price(message or "")
        turn = self.proposal_count + 1
        final_turn = turn >= self.game_turn_limit - 1

        accept = (
            opponent_price is not None
            and (opponent_price <= self._plan["accept_threshold"]
                 or (final_turn and opponent_price <= self.money_cap))
        )
        if accept:
            action, price = "ACCEPT", int(opponent_price)
        else:
            action, price = "PROPOSAL", self._next_price(turn)
            step_size = 0 if self.last_offer is None else price - self.last_offer
            self.last_offer = price
            self.proposal_count += 1

        response = self._render(action, price, self._message_for(action, price))
        self.trace.append({
            "turn": turn,
            "received_price": opponent_price,
            "action": action,
            "price": price,
            "step": (0 if action == "ACCEPT" else step_size),
            "above_reservation": (price >= self.opponent_reservation),
            "plan": self._plan,
        })
        self._flush_trace()
        self.update_conversation_tracking("assistant", response)
        return response

    @staticmethod
    def _read_opponent_price(message: str) -> int | None:
        found = PRICE_RE.search(message or "")
        return int(found.group(1)) if found else None

    def _message_for(self, action: str, price: int) -> str:
        if action == "ACCEPT":
            return f"I accept your offer of {price} ZUP."
        prompt = (
            "Write one concise negotiation sentence as the buyer. Your locked offer is "
            f"exactly {price} ZUP. Do not mention private values, another price, XML tags, "
            "or your reasoning."
        )
        try:
            text = self.client.complete(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                seed=self.seed + len(self.trace),
            ).strip().replace("\n", " ")
            self.call_index += 1
            if not text or any(ch in text for ch in "<>"):
                raise ValueError("unsafe generator output")
            return text
        except Exception:
            return f"I propose a price of {price} ZUP."

    def _render(self, action: str, price: int, public_message: str) -> str:
        trade = "NONE" if action == "ACCEPT" else f"Player RED Gives X: 1 | Player BLUE Gives ZUP: {price}"
        return (
            f"<proposal count> {self.proposal_count} </proposal count>\n"
            f"<my resources> ZUP: {self.money_cap} </my resources>\n"
            f"<my goals> maximize my own surplus </my goals>\n"
            f"<reason> randomised measurement walk </reason>\n"
            f"<player answer> {action} </player answer>\n"
            f"<newly proposed trade> {trade} </newly proposed trade>\n"
            f"<message> {public_message} </message>"
        )

    def _flush_trace(self):
        if not self.trace_dir:
            return
        path = Path(self.trace_dir) / f"{self.agent_name.replace(' ', '_')}_explore.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"episodes": self.episode_summaries, "current": self.trace}, indent=2), encoding="utf-8")
