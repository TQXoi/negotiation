"""V12b: read the seller's stated cost, then plan the whole concession path.

What iteration 5 measured, and why this variant exists
-----------------------------------------------------
V12 read the cost the seller states in plain text and offered a hair above it.
On 64 dev scenarios in the leaky setting that produced a bargained ratio of
**0.9186** -- higher than the 0.8385 the paper's trained model reports -- and a
reward of only **0.5885**, because the mutual-interest deal rate fell to 0.683 and
34.4% of episodes ended with the seller walking away.  The scenario-paired
difference against the same policy in the redacted setting was
``+0.0269 [-0.1098, +0.1635]``: knowing the cost exactly bought a large, real
improvement in price and no improvement in reward.

The cause is specific and was visible in the trajectories.  14 of the 15
mutual-interest walk-aways had our last offer **above** the seller's cost, and
32.9% of consecutive offers were bit-identical.  Six of them sat at V12's round-1
fallback anchor of 0.346 for the whole episode against costs of 0.22-0.31: the
anchor was already above the cost, monotonicity pinned the offer there, and the
seller walked on a price that was profitable for it.  The seller exits on absence
of movement.

So the fix is not a better cost estimate -- the estimate is already exact to
0.0005 of budget -- it is a *path*.  V12b hands the stated cost to
``CostDPPlanner``, which solves optimal stopping over ``(turn, our last offer)``
against the step-indexed response surface.  Solving that with the cost known
scores **0.8883** offline, against 0.5337 for the best possible single ramp.

The plans it produces start far below any plausible cost, which is free -- the
walk-away hazard for below-cost offers in rounds 1-2 is exactly 0 over 3,819
measured events -- and arrive at the cost around round 4, where acceptance at that
price is 0.43-0.80 per turn::

    cost 0.250 -> 0.05  0.05  0.10  0.250  0.250  0.250
    cost 0.625 -> 0.05  0.05  0.10  0.625  0.625  0.625
    cost 0.890 -> 0.05  0.05  0.10  0.900  0.900  0.900
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from experiments.model_clients import ModelClient
from framework import (
    BroadPriorBeliefStore,
    StrategicReadinessMixtureBeliefUpdater,
    UniversalNegotiationEngine,
    VerifiedSemanticBeliefUpdater,
)
from framework.cost_dp_planner import CostDPPlanner
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, OpponentBelief
from framework.stated_cost_extractor import extract_stated_cost, seller_messages

from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, UniversalFrameworkV59Buyer, _clamp

#: Where to sit before the cost is known.  The seller has said nothing in round 1,
#: and a below-cost offer then cannot be accepted and cannot trigger an exit, so
#: the only cost of probing low is the turn itself.  V12's 0.346 was above the true
#: cost in roughly a quarter of scenarios and monotonicity then trapped it there.
OPENING_LEVEL = 0.05
#: Margin over the DP's chosen level, as a fraction of budget, to absorb rounding
#: and the seller's strict ``price > cost`` comparison.
DEFAULT_MARGIN = 0.004


class CostDPAdapter(SimpleEnvAdapter):
    """Candidates at the level the DP selects for the stated cost."""

    def __init__(self, *args: Any, planner: CostDPPlanner, margin: float = DEFAULT_MARGIN, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.planner = planner
        self.margin = float(margin)
        self.stated_cost: Optional[float] = None
        self.dp_target: Optional[float] = None

    def _read_cost(self) -> Optional[float]:
        budget = float(self.scenario.buyer_budget)
        reference = float(getattr(self.scenario, "reference_price", 0.0) or (budget / 0.8))
        evidence = extract_stated_cost(seller_messages(self.history), plausible_max=2.0 * reference)
        estimate = evidence.estimate()
        return float(estimate) if estimate is not None else None

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        last_level = (float(last_buyer) / budget) if last_buyer is not None else None
        self.stated_cost = self._read_cost()
        cost_ratio = (self.stated_cost / budget) if self.stated_cost is not None else None

        if cost_ratio is None:
            target_ratio = OPENING_LEVEL if last_level is None else max(OPENING_LEVEL, last_level)
        else:
            self.dp_target = self.planner._best_next(cost_ratio, int(state.turn),
                                                     int(state.max_turns), last_level)
            target_ratio = self.dp_target + self.margin
        target = min(budget, max(0.01, target_ratio * budget))
        if last_buyer is not None:
            target = max(target, float(last_buyer))
        if seller_offer is not None:
            target = min(target, float(seller_offer) * 0.995)

        out: List[CandidateAction] = []
        for index, price in enumerate(sorted({round(target * m, 2) for m in (0.99, 1.0, 1.01)})):
            if price <= 0 or price > budget:
                continue
            if seller_offer is not None and price >= seller_offer:
                continue
            if last_buyer is not None and price + 1e-9 < last_buyer:
                continue
            own = budget - price
            out.append(CandidateAction(
                candidate_id=f"offer_{index}_{price:g}",
                action_type="offer",
                counterparty_id=state.counterparty_id,
                offer=CanonicalOffer(price=price),
                own_utility=own,
                own_utility_normalized=own / max(1e-9, budget),
                opponent_value_proxy=_clamp(price / max(1e-9, budget)),
                base_acceptance=self._base_acceptance(price, seller_offer, budget),
                information_gain=0.0,
                feasibility_margin=own / max(1e-9, budget),
                rationale="level chosen by optimal stopping over (turn, last offer)",
                metadata={
                    "price_ratio": _clamp(price / max(1e-9, budget)),
                    "stated_cost_ratio": cost_ratio,
                    "last_own_level": last_level,
                    "dp_target": self.dp_target,
                },
            ))
        if not out:
            high = min(budget, (seller_offer * 0.995) if seller_offer else budget)
            price = round(max(max(last_buyer or 0.0, 0.01), min(high, target)), 2)
            if 0 < price <= budget and (seller_offer is None or price < seller_offer):
                own = budget - price
                out.append(CandidateAction(
                    candidate_id=f"offer_fallback_{price:g}",
                    action_type="offer",
                    counterparty_id=state.counterparty_id,
                    offer=CanonicalOffer(price=price),
                    own_utility=own,
                    own_utility_normalized=own / max(1e-9, budget),
                    opponent_value_proxy=_clamp(price / max(1e-9, budget)),
                    base_acceptance=self._base_acceptance(price, seller_offer, budget),
                    feasibility_margin=own / max(1e-9, budget),
                    rationale="tightest legal offer under the seller's ask",
                    metadata={"price_ratio": _clamp(price / max(1e-9, budget)),
                              "stated_cost_ratio": cost_ratio, "last_own_level": last_level},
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
                rationale="accept the outstanding seller offer",
                metadata={"price_ratio": seller_offer / max(1e-9, budget),
                          "stated_cost_ratio": cost_ratio, "last_own_level": last_level},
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
            metadata={"price_ratio": 0.0, "stated_cost_ratio": cost_ratio, "last_own_level": last_level},
        ))
        return out


class CostDPBuyer(UniversalFrameworkV59Buyer):
    """V12b: stated-cost belief + concession path from optimal stopping."""

    framework_version = "v5_9"
    variant_name = "universal_framework_v12b_cost_dp"

    def __init__(self, client: ModelClient, max_tokens: int = 0, temperature: float = 0.0,
                 top_p: float = 1.0, candidate_offer_k: int = 5,
                 planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del max_tokens, temperature, top_p, candidate_offer_k, continuous_planner_params_json
        self.variant = self.variant_name
        self.planner = CostDPPlanner()
        semantic_client = planner_client or client
        self.engine = UniversalNegotiationEngine(
            planner=self.planner,
            belief_store=BroadPriorBeliefStore(),
            structured_updater=StrategicReadinessMixtureBeliefUpdater(),
            semantic_updater=VerifiedSemanticBeliefUpdater(semantic_client),
            language_client=client,
            belief_mode="learned",
        )
        self.client = client

    def act(self, *, scenario, history, round_id, max_turns) -> Tuple[Any, Dict[str, Any]]:
        adapter = CostDPAdapter(scenario, history, self.framework_version, planner=self.planner)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        budget = float(scenario.buyer_budget)
        trace["cost_dp"] = {
            "stated_cost": adapter.stated_cost,
            "stated_cost_ratio": (adapter.stated_cost / budget) if adapter.stated_cost else None,
            "dp_target_level": adapter.dp_target,
        }
        return decision.rendered_action, trace
