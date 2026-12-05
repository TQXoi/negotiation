"""V7 'hold-then-settle': replace the linear concession envelope with a held floor.

Measured on V5.9's 384 logged episodes (128x3, real AmazonHistoryPrice):

    round        r1     r2     r3     r4     r5     r6
    our offer   0.449  0.634  0.707  0.817  0.843  0.872   (price / budget)
    seller ask  0.964  0.891  0.904  1.004  1.032    -

    mean cost/budget = 0.652
    price/budget needed for bargained ratio 0.8385 = 0.709
    V5.9 actual settlement price/budget = 0.801

So V5.9 *already offers the target price at round 3* (0.707) and then concedes
past it to 0.87.  The deficit is not an inability to open low -- it is an
inability to hold.

The acceptance data says those early concessions buy nothing:
``P(accept | offer >= seller cost)`` by round is 0.033 / 0.074 / 0.121 / 0.491 /
0.726 / 0.615.  Rounds 1-3 are near-free probes; the seller's willingness only
spikes at round 4-5.  Conceding before that spike gives away surplus for almost
no acceptance gain.

The counterweight is the measured exit hazard ``P(quit)`` by round:
0.001 / 0.001 / 0.031 / 0.098 / 0.287 / 0.355 -- so holding cannot continue to
the deadline either.  V5.9 already loses 70/384 episodes (18%) to seller_quit.

This variant therefore keeps V5.9's belief and planner untouched and changes
only the candidate envelope: hold a flat ceiling while acceptance probability is
negligible, then ramp once it spikes.  Isolating the envelope makes the effect
attributable, and the three parameters are the natural target for later tuning
or training.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.model_clients import ModelClient
from framework import (
    BroadPriorBeliefStore,
    StrategicReadinessMixtureBeliefUpdater,
    UniversalNegotiationEngine,
    VerifiedSemanticBeliefUpdater,
)
from framework.planner import BehavioralFrontierPlanner
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, OpponentBelief

from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, UniversalFrameworkV59Buyer, _clamp


@dataclass(frozen=True)
class EnvelopeConfig:
    """Candidate-ceiling schedule, as a fraction of the buyer's budget.

    hold_ratio  ceiling while acceptance probability is still negligible
    hold_until  progress (turn / max_turns) at which the ramp starts
    final_cap   ceiling at the deadline
    grid_points number of prices sampled across [low, high]
    """

    hold_ratio: float = 0.72
    hold_until: float = 0.67
    final_cap: float = 0.95
    grid_points: int = 15
    #: Minimum visible concession per round, as a fraction of budget.
    #: Iteration 1 measured that holding the level flat (r3 0.692 -> r4 0.694)
    #: raised seller_quit from 18.9% to 29.7% and cost 11pp of deal rate: the
    #: seller appears to exit on *absence of movement*, not on price level.  The
    #: quit hazard is therefore endogenous to our own firmness and cannot be
    #: treated as the exogenous table measured from logged policies.
    min_step: float = 0.0
    #: Floor for the ceiling, so a low anchor cannot be dragged up by `low`.
    anchor_ratio: float = 0.34

    @classmethod
    def load(cls) -> "EnvelopeConfig":
        raw = os.environ.get("NEGOTIATION_ENVELOPE_JSON")
        if not raw:
            return cls()
        blob = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).exists() else json.loads(raw)
        return cls(**{k: v for k, v in blob.items() if k in cls.__dataclass_fields__})

    def ceiling(self, progress: float) -> float:
        if progress <= self.hold_until:
            return self.hold_ratio
        span = max(1e-6, 1.0 - self.hold_until)
        t = min(1.0, (progress - self.hold_until) / span)
        return self.hold_ratio + t * (self.final_cap - self.hold_ratio)

    def floor_for_round(self, last_buyer_ratio: Optional[float]) -> Optional[float]:
        """Lowest ratio allowed this round so the seller still sees movement."""
        if last_buyer_ratio is None or self.min_step <= 0.0:
            return None
        return last_buyer_ratio + self.min_step


class HoldThenSettleAdapter(SimpleEnvAdapter):
    """V5.9 protocol and utilities with a held candidate ceiling."""

    def __init__(self, *args: Any, envelope: Optional[EnvelopeConfig] = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.envelope = envelope or EnvelopeConfig()

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        reference = float(self.scenario.reference_price)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")

        low = max(0.01, min(reference * self.envelope.anchor_ratio, budget * self.envelope.anchor_ratio))
        high = budget * self.envelope.ceiling(state.progress)
        if seller_offer is not None:
            high = min(high, seller_offer * 0.995)
        if last_buyer is not None:
            low = max(low, last_buyer)
            # Guarantee a visible concession: forbid re-offering (approximately)
            # the same number, which iteration 1 showed triggers seller exit.
            step_floor = self.envelope.floor_for_round(last_buyer / max(1e-9, budget))
            if step_floor is not None:
                low = max(low, budget * step_floor)
                high = max(high, low * 1.0005)
        if high <= low:
            # Protocol monotonicity already forces us above the last offer; keep a
            # single feasible point rather than inverting the interval.
            high = low * 1.0005

        n = max(2, int(self.envelope.grid_points))
        prices = {round(low + (high - low) * i / (n - 1), 2) for i in range(n)}
        if belief.direct_response_count:
            pref = belief.preference
            for ratio in (
                pref.reservation_ratio_low,
                pref.reservation_ratio_mean,
                0.5 * (pref.reservation_ratio_mean + pref.reservation_ratio_high),
            ):
                p = round(budget * ratio, 2)
                if low <= p <= high:
                    prices.add(p)

        out: List[CandidateAction] = []
        for index, price in enumerate(sorted(prices)):
            if price <= 0 or price > budget:
                continue
            if seller_offer is not None and price >= seller_offer:
                continue
            if last_buyer is not None and price + 1e-9 < last_buyer:
                continue
            ratio = _clamp(price / max(1e-9, budget))
            own = budget - price
            novelty = 1.0
            if last_buyer is not None:
                novelty = _clamp(abs(price - last_buyer) / max(0.01, 0.08 * budget))
            out.append(
                CandidateAction(
                    candidate_id=f"offer_{index}_{price:g}",
                    action_type="offer",
                    counterparty_id=state.counterparty_id,
                    offer=CanonicalOffer(price=price),
                    own_utility=own,
                    own_utility_normalized=own / max(1e-9, budget),
                    opponent_value_proxy=ratio,
                    base_acceptance=self._base_acceptance(price, seller_offer, budget),
                    information_gain=_clamp(
                        1.0 - abs(ratio - belief.preference.reservation_ratio_mean) * 4.0
                    ),
                    feasibility_margin=own / max(1e-9, budget),
                    rationale="price candidate on a held concession envelope",
                    metadata={"action_novelty": novelty, "price_ratio": ratio},
                )
            )
        if seller_offer is not None and seller_offer <= budget:
            own = budget - seller_offer
            out.append(
                CandidateAction(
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
                )
            )
        out.append(
            CandidateAction(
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
            )
        )
        return out


class HoldThenSettleBuyer(UniversalFrameworkV59Buyer):
    """V7: V5.9 belief + planner, held candidate envelope."""

    framework_version = "v7_hold_then_settle"

    def __init__(self, client: ModelClient, max_tokens: int = 0, temperature: float = 0.0,
                 top_p: float = 1.0, candidate_offer_k: int = 5,
                 planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del max_tokens, temperature, top_p, candidate_offer_k, continuous_planner_params_json
        self.envelope = EnvelopeConfig.load()
        self.variant = f"universal_framework_v7_hold_then_settle"
        semantic_client = planner_client or client
        self.engine = UniversalNegotiationEngine(
            planner=BehavioralFrontierPlanner(),
            belief_store=BroadPriorBeliefStore(),
            structured_updater=StrategicReadinessMixtureBeliefUpdater(),
            semantic_updater=VerifiedSemanticBeliefUpdater(semantic_client),
            language_client=client,
            belief_mode="learned",
        )
        self.client = client

    def act(self, *, scenario, history, round_id, max_turns):
        adapter = HoldThenSettleAdapter(
            scenario, history, "v5_9", envelope=self.envelope
        )
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        trace["envelope"] = {
            "hold_ratio": self.envelope.hold_ratio,
            "hold_until": self.envelope.hold_until,
            "final_cap": self.envelope.final_cap,
            "grid_points": self.envelope.grid_points,
            "ceiling_at_this_turn": self.envelope.ceiling(state.progress),
        }
        return decision.rendered_action, trace


class HoldThenSettleV8Buyer(HoldThenSettleBuyer):
    """V8: iteration-1 fixes on top of V7.

    Three changes, each traceable to an iteration-1 measurement:

    1. ``grid_points`` back to 5 -- iteration 1 changed the envelope *and* the
       grid density at once, and the first-turn offer rose 0.449 -> 0.530, so the
       two effects were confounded.  V8 isolates the envelope.
    2. ``min_step`` > 0 -- holding the level flat raised seller_quit to 29.7%.
       A guaranteed visible concession keeps the seller engaged while the level
       stays low.
    3. ``anchor_ratio`` lowered so the opening offer can go below V5.9's 0.449;
       the settlement price needed for the paper's bargained ratio is 0.709 and
       V5.9 already passes through 0.710 at round 3, so the lever is the whole
       schedule level, not just its tail.
    """

    framework_version = "v8_hold_step"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        base = self.envelope
        self.envelope = EnvelopeConfig(
            hold_ratio=base.hold_ratio if os.environ.get("NEGOTIATION_ENVELOPE_JSON") else 0.70,
            hold_until=base.hold_until if os.environ.get("NEGOTIATION_ENVELOPE_JSON") else 0.67,
            final_cap=base.final_cap if os.environ.get("NEGOTIATION_ENVELOPE_JSON") else 0.90,
            grid_points=base.grid_points if os.environ.get("NEGOTIATION_ENVELOPE_JSON") else 5,
            min_step=base.min_step if os.environ.get("NEGOTIATION_ENVELOPE_JSON") else 0.025,
            anchor_ratio=base.anchor_ratio if os.environ.get("NEGOTIATION_ENVELOPE_JSON") else 0.28,
        )
        self.variant = "universal_framework_v8_hold_step"
