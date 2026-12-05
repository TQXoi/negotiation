"""V10: low anchor with large uniform concession steps.

Why this shape, from the iteration 1-2 measurements
---------------------------------------------------
The logged cross-tab of ``P(seller quits)`` against our own concession step
(16,626 real-data events, rounds >= 3) is::

    step < 0.005   quit 0.118
    0.005 - 0.03   quit 0.111
    0.03  - 0.07   quit 0.088
    0.07  - 0.15   quit 0.059

and the settlement price needed for the paper's bargained ratio of 0.8385 is
0.709 of budget.  The realised step sequences were::

    V5.9  [0.183, 0.075, 0.109, 0.027, 0.029]   price 0.803  barg 0.557  quit 17.2%
    V8    [0.118, 0.075, 0.025, 0.025, 0.092]   price 0.750  barg 0.635  quit 27.3%
    V9    [0.039, 0.039, 0.038, 0.027, 0.035]   price 0.787  barg 0.555  quit 35.9%

V8 lowered the price and lifted the bargained ratio exactly as intended, but its
held rounds sit at the ``min_step`` floor of 0.025 -- the 0.111 quit bucket -- so
the deal-rate loss cancelled the gain (paired +0.0090 [-0.0526, +0.0693]).

The two constraints the data imposes are therefore *low level* and *large step*,
and they are only jointly satisfiable by starting lower: a uniform ramp from a
low anchor to the target spends the whole negotiation in the low-quit bucket
while ending at a price that supports the target bargained ratio.

    anchor 0.35 -> target 0.75 over 6 turns = 0.35 0.43 0.51 0.59 0.67 0.75
    every step = 0.08, inside the 0.07-0.15 bucket (quit 0.059)

The schedule sets the *centre* of a narrow candidate band; the response-model
planner still chooses within the band and owns the accept/continue boundary, so
the change under test is the concession shape alone.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from experiments.model_clients import ModelClient
from framework import (
    BroadPriorBeliefStore,
    StrategicReadinessMixtureBeliefUpdater,
    UniversalNegotiationEngine,
    VerifiedSemanticBeliefUpdater,
)
from framework.response_planner import ResponseModelPlanner
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, OpponentBelief

from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, UniversalFrameworkV59Buyer, _clamp


@dataclass(frozen=True)
class ScheduleConfig:
    """Uniform concession ramp, as fractions of the buyer's budget."""

    anchor: float = 0.35
    target: float = 0.75
    band: float = 0.04          # half-width of the candidate band around the schedule
    band_points: int = 5
    #: Ramp curvature.  1.0 is the uniform ramp used by V10.  Iteration 3 showed
    #: V10's fixed target of 0.75 dooms every scenario whose cost exceeds it --
    #: quit 46% at cost/budget 0.70-0.85 and 92% above 0.85, where the whole ramp
    #: sits below the seller's cost and the seller is instructed to walk away.
    #: Cost is neither predictable nor detectable in-episode (|corr| < 0.25 over
    #: 3864 episodes; round-2 classification of cost>=0.80 reaches only corr
    #: +0.130), so the ramp cannot adapt to it.  A convex ramp instead keeps the
    #: level low while acceptance probability is negligible and still reaches a
    #: high target by the deadline, which is the only way to rescue high-cost
    #: scenarios without giving up the low-cost ones.
    exponent: float = 1.0
    #: allow the tail to exceed ``target`` when the seller's ask is already low
    follow_ask: bool = True

    @classmethod
    def load(cls) -> "ScheduleConfig":
        raw = os.environ.get("NEGOTIATION_SCHEDULE_JSON")
        if not raw:
            return cls()
        blob = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).exists() else json.loads(raw)
        return cls(**{k: v for k, v in blob.items() if k in cls.__dataclass_fields__})

    def level(self, turn: int, max_turns: int) -> float:
        if max_turns <= 1:
            return self.target
        t = min(1.0, max(0.0, (turn - 1) / (max_turns - 1)))
        return self.anchor + (t ** max(1e-6, self.exponent)) * (self.target - self.anchor)


class ScheduledAdapter(SimpleEnvAdapter):
    """Candidates drawn from a narrow band around the scheduled level."""

    def __init__(self, *args: Any, schedule: Optional[ScheduleConfig] = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.schedule = schedule or ScheduleConfig()

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        sc = self.schedule

        centre = sc.level(int(state.turn), int(state.max_turns))
        if sc.follow_ask and seller_offer is not None:
            # If the seller is already asking below our scheduled tail there is no
            # reason to bid above them; track just under their ask instead.
            centre = min(centre, (seller_offer / max(1e-9, budget)) * 0.99)
        lo_r, hi_r = centre - sc.band, centre + sc.band

        low = max(0.01, budget * lo_r)
        high = budget * hi_r
        if seller_offer is not None:
            high = min(high, seller_offer * 0.995)
        if last_buyer is not None:
            low = max(low, last_buyer)
            high = max(high, low * 1.0005)
        if high <= low:
            high = low * 1.0005

        n = max(2, int(sc.band_points))
        prices = sorted({round(low + (high - low) * i / (n - 1), 2) for i in range(n)})

        out: List[CandidateAction] = []
        for index, price in enumerate(prices):
            if price <= 0 or price > budget:
                continue
            if seller_offer is not None and price >= seller_offer:
                continue
            if last_buyer is not None and price + 1e-9 < last_buyer:
                continue
            ratio = _clamp(price / max(1e-9, budget))
            own = budget - price
            out.append(CandidateAction(
                candidate_id=f"offer_{index}_{price:g}",
                action_type="offer",
                counterparty_id=state.counterparty_id,
                offer=CanonicalOffer(price=price),
                own_utility=own,
                own_utility_normalized=own / max(1e-9, budget),
                opponent_value_proxy=ratio,
                base_acceptance=self._base_acceptance(price, seller_offer, budget),
                information_gain=0.0,
                feasibility_margin=own / max(1e-9, budget),
                rationale="scheduled concession ramp",
                metadata={"price_ratio": ratio, "scheduled_centre": centre},
            ))
        if seller_offer is not None and seller_offer <= budget:
            own = budget - seller_offer
            out.append(CandidateAction(
                candidate_id=f"accept_{seller_offer:g}",
                action_type="accept",
                counterparty_id=state.counterparty_id,
                offer=CanonicalOffer(price=seller_offer),
                own_utility=own,
                own_utility_normalized=own / max(1e-9, budget),
                opponent_value_proxy=1.0,
                base_acceptance=1.0,
                feasibility_margin=own / max(1e-9, budget),
                rationale="accept the exact outstanding seller offer",
                metadata={"price_ratio": seller_offer / max(1e-9, budget)},
            ))
        out.append(CandidateAction(
            candidate_id="quit",
            action_type="quit",
            counterparty_id=state.counterparty_id,
            offer=None,
            own_utility=0.0,
            own_utility_normalized=0.0,
            opponent_value_proxy=0.0,
            base_acceptance=0.0,
            rationale="exercise outside option",
            metadata={"price_ratio": 0.0},
        ))
        return out


class ScheduledRampBuyer(UniversalFrameworkV59Buyer):
    """V10: scheduled low-anchor ramp + response-model accept/continue boundary."""

    framework_version = "v5_9"

    def __init__(self, client: ModelClient, max_tokens: int = 0, temperature: float = 0.0,
                 top_p: float = 1.0, candidate_offer_k: int = 5,
                 planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del max_tokens, temperature, top_p, candidate_offer_k, continuous_planner_params_json
        self.schedule = ScheduleConfig.load()
        self.variant = "universal_framework_v10_scheduled_ramp"
        semantic_client = planner_client or client
        self.engine = UniversalNegotiationEngine(
            planner=ResponseModelPlanner(),
            belief_store=BroadPriorBeliefStore(),
            structured_updater=StrategicReadinessMixtureBeliefUpdater(),
            semantic_updater=VerifiedSemanticBeliefUpdater(semantic_client),
            language_client=client,
            belief_mode="learned",
        )
        self.client = client

    def act(self, *, scenario, history, round_id, max_turns) -> Tuple[Any, Dict[str, Any]]:
        adapter = ScheduledAdapter(scenario, history, self.framework_version, schedule=self.schedule)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        trace["schedule"] = {
            "anchor": self.schedule.anchor,
            "target": self.schedule.target,
            "band": self.schedule.band,
            "centre_this_turn": self.schedule.level(round_id, max_turns),
        }
        return decision.rendered_action, trace


class _PresetRamp(ScheduledRampBuyer):
    """Named ramp presets so several configurations can run in one eval."""

    PRESET: ScheduleConfig = ScheduleConfig()
    NAME: str = "universal_framework_v10_scheduled_ramp"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not os.environ.get("NEGOTIATION_SCHEDULE_JSON"):
            self.schedule = self.PRESET
        self.variant = self.NAME


class ScheduledRampV11Buyer(_PresetRamp):
    """V11: low anchor, convex ramp, high rescue target."""

    PRESET = ScheduleConfig(anchor=0.35, target=0.97, exponent=2.0)
    NAME = "universal_framework_v11_convex_rescue"


class ScheduledRampV11bBuyer(_PresetRamp):
    """V11b: milder curvature, higher anchor."""

    PRESET = ScheduleConfig(anchor=0.45, target=0.97, exponent=1.5)
    NAME = "universal_framework_v11b_convex_mild"


class ScheduledRampV11cBuyer(_PresetRamp):
    """V11c: strong curvature, intermediate target."""

    PRESET = ScheduleConfig(anchor=0.35, target=0.90, exponent=2.5)
    NAME = "universal_framework_v11c_convex_strong"
