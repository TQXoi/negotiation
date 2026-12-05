"""The Simple_Env framework, ported to Arena with the latent variable swapped.

Why the latent variable is the opponent's type here
---------------------------------------------------
Simple_Env's framework put a posterior on the counterparty's reservation value.
Arena's buy/sell setting hard-codes both reservation values -- ``buyer reward =
63 - deal price; seller reward = deal price - 43`` -- so they are common knowledge
and there is nothing to infer.  Measured over the 306 pre-existing logged episodes:
exactly one ``(cap, reservation)`` pair, against 880 in Simple_Env.

What Arena varies instead is who is on the other side.  Measured over a
700-episode bootstrap with a randomised focal walker, acceptance above the
reservation value in the +1..5 ZUP margin band ranges from **0.203** (``cunning``)
to **0.700** (``rational``) across the seven types -- a 3.4x spread.  And the type is
readable: a classifier over the opponent's public message reaches run-grouped CV
accuracy **0.7929** against a 0.4102 majority baseline and 0.1429 chance.

A caveat this agent is partly built to test.  Because ``P(walk)`` is 0, waiting costs
nothing but the deadline, so the DP plans to sit at the reservation value for seven
turns and concede only at the end -- and it plans almost the same path for every
type, because at margin 0 the per-type rates have too little data to separate and
shrink to the pooled 0.050.  The prediction is therefore that most of the gain here
comes from *patience* rather than from the belief, and that the frozen-belief ablation
will be close behind.  The other untested assumption is that acceptance does not decay
with repeated identical offers: the bootstrap never held a price more than twice
(952 / 237 / 48 observations at 0 / 1 / 2 prior holds, zero beyond), so a plan of
seven holds is extrapolation, and running it is how that gets measured.

Two structural differences from Simple_Env that the measured surface handles by
itself, and which are the reason the surface must never be reused across
environments:

* **The opponent never walks away.**  ``P(walk)`` is 0.000 for every type in the
  bootstrap.  The exit hazard that dominated Simple_Env -- and that made holding
  still dangerous there -- simply does not exist here; the only risk is running out
  of turns.  A DP fitted on this surface therefore holds low for longer, which is
  the opposite of the Simple_Env plan, and it gets there without being told.
* **The reservation threshold is nearly but not exactly hard.**  2 of 330 below-cost
  offers were accepted, against 0 of 7,812 in Simple_Env.  One was a protocol/text
  inconsistency (the opponent answered ACCEPT while its message named a different
  number); the other was an ``emotional`` opponent explicitly taking a loss "to
  avoid no deal".  So ``P(accept | below)`` is left as a measured quantity rather
  than forced to zero.

The action lock is the same as everywhere else in this project: this class picks the
integer price, and the language model only writes one sentence.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from negotiationarena.agents.agents import Agent
from negotiationarena.openai_compat import ChatCompletionsHTTPClient

from arena_integration.belief import PRICE_RE

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[2]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

from framework.persona_belief import (  # noqa: E402
    PersonaBelief,
    PersonaClassifier,
    PersonaDPPlanner,
    PersonaResponseSurface,
)


class PersonaBeliefPlannerAgent(Agent):
    """Type posterior + optimal stopping over ``(turn, our last offer)``."""

    def __init__(
        self,
        *,
        agent_name: str,
        artifacts_dir: str,
        focal_role: str = "buyer",
        private_value: int = 63,
        opponent_reservation: int = 43,
        money_cap: int = 63,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 120,
        seed: int = 0,
        trace_dir: str | None = None,
        game_turn_limit: int = 10,
        #: Carried over from Simple_Env, where every alternative was measured worse:
        #: widening the posterior cost -0.0966, and lowering our own offer to buy
        #: information cost -0.1081 while collapsing acceptance from 0.688 to 0.014.
        temperature_belief: float = 1.0,
        monotone_offers: bool = True,
        #: Whether the belief keeps updating across the repeated episodes of a run.
        #: ``False`` is the ablation that isolates what within-run adaptation is worth,
        #: and it is what a preference-switch experiment compares against.
        carry_belief_across_episodes: bool = True,
        **ignored,
    ):
        super().__init__(agent_name)
        root = Path(artifacts_dir)
        self.surface = PersonaResponseSurface(root / "persona_response_surface.npz")
        self.classifier = PersonaClassifier(root / "persona_classifier.pkl")
        self.types = self.surface.types
        self.focal_role = focal_role
        self.private_value = int(private_value)
        self.opponent_reservation = int(opponent_reservation)
        self.money_cap = int(money_cap)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.game_turn_limit = int(game_turn_limit)
        self.temperature_belief = float(temperature_belief)
        self.monotone_offers = bool(monotone_offers)
        self.carry_belief = bool(carry_belief_across_episodes)
        self.trace_dir = trace_dir
        self.run_epoch_time_ms = str(round(time.time() * 1000))
        self.prompt_entity_initializer = "system"
        self.conversation = []
        self.proposal_count = 0
        self.last_offer: int | None = None
        self.trace = []
        self.episode_summaries: list[dict] = []
        self.call_index = 0
        self.protocol_invalid_raw_count = 0
        self.protocol_deterministic_repair_count = 0
        self.protocol_retry_count = 0
        self.protocol_repair_failure_count = 0
        #: Plan over the integer prices the protocol allows, expressed as fractions of
        #: our cap so the planner code is shared with Simple_Env.
        lowest = max(1, self.opponent_reservation - 12)
        self.price_grid = list(range(lowest, self.money_cap + 1))
        self.planner = PersonaDPPlanner(
            self.surface,
            levels=[p / self.money_cap for p in self.price_grid],
            reservation_ratio=self.opponent_reservation / self.money_cap,
        )
        self.belief = self._new_belief()
        self.client = ChatCompletionsHTTPClient(api_key=api_key or "EMPTY", base_url=base_url)

    def _new_belief(self) -> PersonaBelief:
        return PersonaBelief(types=self.types, classifier=self.classifier,
                            surface=self.surface, temperature=self.temperature_belief)

    # -- Arena plumbing --------------------------------------------------------
    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        return clone

    def get_state(self):
        return {"class": type(self).__name__, "agent_name": self.agent_name,
                "model": self.model, "belief": self.belief.summary(),
                "proposal_count": self.proposal_count, "last_offer": self.last_offer}

    def init_agent(self, system_prompt, role):
        self.update_conversation_tracking("system", system_prompt)

    def update_conversation_tracking(self, role, message):
        self.conversation.append({"role": role, "content": message})

    def chat(self):
        raise NotImplementedError

    def prepare_episode(self, *, episode_index: int, total_episodes: int, game_kind: str,
                        private_objective: str, starts_episode: bool | None = None) -> None:
        self.episode_index = episode_index
        self.total_episodes = total_episodes
        self.game_kind = game_kind
        self.private_objective = private_objective
        self.starts_episode = starts_episode
        self.proposal_count = 0
        self.last_offer = None
        self.trace = []
        if not self.carry_belief:
            self.belief = self._new_belief()

    def record_episode(self, *, transcript, own_reward, agreement, deal) -> None:
        self.episode_summaries.append({
            "episode_index": getattr(self, "episode_index", None),
            "own_reward": own_reward, "agreement": bool(agreement),
            "turns": len(transcript), "belief": self.belief.summary(),
            "offers": [row["price"] for row in self.trace if row["action"] == "PROPOSAL"],
        })
        self._flush_trace()

    # -- one turn --------------------------------------------------------------
    def step(self, message):
        if message:
            self.update_conversation_tracking("user", message)
        opponent_price = self._read_price(message or "")
        turn = self.proposal_count + 1

        if message:
            # The behavioural factor is conditioned on the margin of the offer this
            # reply is answering, which is exactly computable here because the
            # opponent's reservation value is a constant of the benchmark.
            our_margin = 0.0 if self.last_offer is None else \
                (self.last_offer - self.opponent_reservation) / self.money_cap
            self.belief.update(
                opponent_text=self._public_text(message),
                reply=self._reply_verb(message, opponent_price),
                turn=max(1, turn - 1),
                max_turns=self.game_turn_limit,
                our_margin=our_margin,
            )

        posterior = self.belief.posterior
        last_level = None if (self.last_offer is None or not self.monotone_offers) \
            else self.last_offer / self.money_cap
        target, continuation, _ = self.planner.plan(posterior, turn, self.game_turn_limit, last_level)

        accept = False
        if opponent_price is not None and opponent_price <= self.money_cap:
            accept_utility = (self.money_cap - opponent_price) / max(
                1e-9, self.money_cap - self.opponent_reservation)
            accept = accept_utility > continuation
        if accept:
            action, price = "ACCEPT", int(opponent_price)
        else:
            price = int(round(target * self.money_cap))
            if self.monotone_offers and self.last_offer is not None:
                price = max(price, self.last_offer)
            if opponent_price is not None:
                price = min(price, max(1, opponent_price - 1))
            price = max(1, min(self.money_cap, price))
            action = "PROPOSAL"
            self.last_offer = price
            self.proposal_count += 1

        response = self._render(action, price, self._message_for(action, price))
        self.trace.append({"turn": turn, "action": action, "price": price,
                           "received": opponent_price, "dp_target": target,
                           "continuation": continuation, "belief": self.belief.summary()})
        self._flush_trace()
        self.update_conversation_tracking("assistant", response)
        return response

    @staticmethod
    def _read_price(message: str) -> int | None:
        found = PRICE_RE.search(message or "")
        return int(found.group(1)) if found else None

    @staticmethod
    def _public_text(message: str) -> str:
        """Only what the opponent actually said, never their reasoning block."""
        import re

        found = re.search(r"<other player message>(.*?)</other player message>", message or "", re.S)
        if found:
            return found.group(1).strip()
        found = re.search(r"<message>(.*?)</message>", message or "", re.S)
        return found.group(1).strip() if found else str(message or "")

    @staticmethod
    def _reply_verb(message: str, price: int | None) -> str:
        import re

        found = re.search(r"<other player answer>\s*([A-Z]+)", message or "")
        answer = (found.group(1) if found else "").upper()
        return {"ACCEPT": "accept", "WITHDRAW": "walk_away", "REJECT": "reject",
                "PROPOSAL": "offer"}.get(answer, "offer" if price is not None else "none")

    def _message_for(self, action: str, price: int) -> str:
        if action == "ACCEPT":
            return f"I accept your offer of {price} ZUP."
        prompt = (
            f"Write one concise negotiation sentence as the {self.focal_role}. Your locked "
            f"offer is exactly {price} ZUP. Do not mention private values, another price, "
            "XML tags, or your reasoning."
        )
        try:
            text = self.client.complete(
                model=self.model, messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature, max_tokens=self.max_tokens,
                seed=self.seed + len(self.trace)).strip().replace("\n", " ")
            self.call_index += 1
            if not text or any(ch in text for ch in "<>"):
                raise ValueError("unsafe generator output")
            return text
        except Exception:
            return f"I propose a price of {price} ZUP."

    def _render(self, action: str, price: int, public_message: str) -> str:
        trade = "NONE" if action == "ACCEPT" else f"Player RED Gives X: 1 | Player BLUE Gives ZUP: {price}"
        resources = "X: 1" if self.focal_role == "seller" else f"ZUP: {self.money_cap}"
        return (
            f"<proposal count> {self.proposal_count} </proposal count>\n"
            f"<my resources> {resources} </my resources>\n"
            f"<my goals> maximize my own surplus </my goals>\n"
            f"<reason> persona-belief planner, action locked </reason>\n"
            f"<player answer> {action} </player answer>\n"
            f"<newly proposed trade> {trade} </newly proposed trade>\n"
            f"<message> {public_message} </message>"
        )

    def _flush_trace(self):
        if not self.trace_dir:
            return
        path = Path(self.trace_dir) / f"{self.agent_name.replace(' ', '_')}_persona.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"episodes": self.episode_summaries, "current": self.trace}, indent=2), encoding="utf-8")


class PersonaBeliefPlannerFrozenAgent(PersonaBeliefPlannerAgent):
    """Ablation: the type posterior is never updated.

    Isolates what reading the opponent matters for, in the same way
    ``universal_framework_v14_no_probe`` did in Simple_Env -- where the answer turned
    out to be +0.0217 [-0.0453, +0.0892], i.e. much less than the planner itself.
    Arena's 3.5x spread in acceptance across types predicts a larger gap here; that
    prediction is the experiment.
    """

    def step(self, message):
        frozen = self.belief
        response = super().step(message)
        self.belief = frozen
        self.belief.log_posterior = np.full(len(self.types), -np.log(len(self.types)))
        return response
