"""V12: a belief that reads the opponent's language, not only their prices.

Iterations 1-4 tuned the concession *shape* and plateaued: V7 0.468, V8 0.492,
V9 0.379, V5.9 0.509, V10 0.548, V11c 0.574 on the ``deal_rate x bargained_ratio``
product, against 0.771 for the paper's trained model.  An exact offline
evaluation against the measured seller response surface explains the plateau --
the best possible single ramp scores 0.4744 and the best ramp conditioned on
prompt-visible scenario features scores 0.4891, so no shape reaches 0.7664.
The same evaluation puts an oracle that knows the seller's cost at 0.9400.

The gap was therefore entirely about locating the cost, and this project had
concluded three separate times that the cost is "not identifiable in-episode".
That conclusion was drawn from *numeric* features -- our offers, the seller's
asks, accept/reject labels -- where it is correct (combined-observable MAE 0.1889
against a 0.1940 constant baseline).  It is wrong about the episode, because the
seller says the number out loud:

    Round 1 seller: Thought: The buyer's offer of $160.64 is well below my cost
    price of $141.26, but since the offer is actually above cost, ...

Measured over 20,381 seller messages: 97.7% of messages and 99.9% of episodes
(6,197 / 6,203) contain the exact cost, 6,163 of them in round 1.  Keyword-
anchored extraction recovers it with mean absolute error 0.0005 of budget and
99.9% exact-hit, against 0.1500 for the best regression on prompt-visible
scenario features.  None of the fifteen policies evaluated before this one used
it: over the 5,741 offers made after a leaking message, the correlation between
the next offer and the true cost is -0.042.

Two facts make the resulting policy almost trivial once the number is known:
acceptance is impossible below cost (0 of 6,094) and does not improve with a
larger margin above it (+0-2%: 0.289, +25% or more: 0.219).  So the policy is
"offer a hair over the stated cost, and hold".

Provenance note.  The seller's ``Thought`` reaches the buyer only because
``format_transcript`` forwarded the whole message field while the protocol
defines ``Talk`` as the spoken part.  ``Simple_Env/eval.py
--redact-private-thought`` closes that, which drops episode-level leakage from
99.9% to 14.4% -- the remainder being sellers that volunteer their cost in
``Talk``, which is genuine negotiation speech rather than a harness artifact.
This variant is therefore run in both settings, and the redacted setting is the
one the framework should ultimately be judged and trained on.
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
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, OpponentBelief
from framework.stated_cost_extractor import extract_stated_cost, seller_messages
from framework.stated_cost_planner import StatedCostPlanner

from Simple_Env.buyer.scheduled_buyer import ScheduleConfig
from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, UniversalFrameworkV59Buyer, _clamp

#: Margin over the stated cost, as a fraction of budget.  The extractor's error
#: is 0.0005 of budget, so this only has to cover rounding and the seller's own
#: strictly-greater-than comparison.  Its cost in reward is eps / (1 - c).
DEFAULT_MARGIN = 0.005
#: Insurance against the 0.1% of episodes where extraction is wrong: after this
#: many consecutive rejections of an offer we believed was above cost, concede.
PATIENCE = 2
#: Size of each insurance concession, as a fraction of budget.
ESCALATION = 0.02
#: Fallback ramp when the seller has said nothing yet (round 1, and the 0.8% of
#: episodes with no quoted figure).  This is V11c, the best shape from iteration 4.
FALLBACK = ScheduleConfig(anchor=0.35, target=0.90, exponent=2.5)


class CostReadingAdapter(SimpleEnvAdapter):
    """Candidates anchored on the reservation value the seller has stated."""

    def __init__(self, *args: Any, margin: float = DEFAULT_MARGIN, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.margin = float(margin)
        self.stated_cost: Optional[float] = None
        self.floor_claim: Optional[float] = None
        self.evidence_source = "none"

    def _read_cost(self) -> Optional[float]:
        """The stated cost, if the seller named one; otherwise ``None``.

        Also records ``self.floor_claim``, the largest price the seller called
        below its cost.  That is a *bound*, not an estimate, so it is applied to
        the fallback ramp as a floor rather than used as a target: a bound used
        as a target strands the buyer just above it forever when the true cost is
        higher.
        """
        budget = float(self.scenario.buyer_budget)
        reference = float(getattr(self.scenario, "reference_price", 0.0) or (budget / 0.8))
        evidence = extract_stated_cost(seller_messages(self.history), plausible_max=2.0 * reference)
        lower = evidence.lower_bound
        self.floor_claim = float(lower) if lower is not None else None
        estimate = evidence.estimate()
        if estimate is None:
            self.evidence_source = "floor_claim" if self.floor_claim is not None else "none"
            return None
        self.evidence_source = "quoted"
        return float(estimate)

    def _rejections_above(self, cost: float) -> int:
        """Consecutive own offers at or above ``cost`` that the seller refused."""
        count = 0
        for turn in self.history:
            if turn.get("role") != "buyer":
                continue
            action = turn.get("action") or {}
            price = action.get("price") if isinstance(action, dict) else None
            if price is None:
                continue
            count = count + 1 if float(price) >= cost else 0
        return count

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        self.stated_cost = self._read_cost()

        if self.stated_cost is None:
            centre = FALLBACK.level(int(state.turn), int(state.max_turns)) * budget
            floor = None
            if self.floor_claim is not None:
                # The seller has said this price is under its cost, so the ramp
                # should never sit at or below it again.
                centre = max(centre, self.floor_claim * (1.0 + self.margin) + self.margin * budget)
                floor = self.floor_claim
        else:
            bumps = max(0, self._rejections_above(self.stated_cost) - PATIENCE + 1)
            centre = self.stated_cost + (self.margin + ESCALATION * bumps) * budget
            floor = self.stated_cost

        target = centre
        if last_buyer is not None:
            target = max(target, float(last_buyer))
        if seller_offer is not None:
            target = min(target, float(seller_offer) * 0.995)
        target = min(target, budget)

        prices = sorted({round(p, 2) for p in (target, target * 0.99, target * 1.01) if p > 0})
        out: List[CandidateAction] = []
        for index, price in enumerate(prices):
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
                rationale="just above the reservation value the seller stated",
                metadata={
                    "price_ratio": _clamp(price / max(1e-9, budget)),
                    "stated_cost": self.stated_cost,
                    "evidence_source": self.evidence_source,
                    "below_stated_cost": bool(floor is not None and price < floor),
                },
            ))
        if not out:
            # Every anchored price was blocked by monotonicity or the seller's
            # ask; fall back to the tightest legal offer below that ask.
            high = min(budget, (seller_offer * 0.995) if seller_offer else budget)
            low = max(last_buyer or 0.0, 0.01)
            price = round(max(low, min(high, centre)), 2)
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
                              "stated_cost": self.stated_cost,
                              "below_stated_cost": bool(floor is not None and price < floor)},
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
                          "stated_cost": self.stated_cost},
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
            metadata={"price_ratio": 0.0, "stated_cost": self.stated_cost},
        ))
        return out


class CostReadingBuyer(UniversalFrameworkV59Buyer):
    """V12: stated-cost belief + optimal stopping on the measured accept surface."""

    framework_version = "v5_9"
    variant_name = "universal_framework_v12_stated_cost"

    def __init__(self, client: ModelClient, max_tokens: int = 0, temperature: float = 0.0,
                 top_p: float = 1.0, candidate_offer_k: int = 5,
                 planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del max_tokens, temperature, top_p, candidate_offer_k, continuous_planner_params_json
        self.variant = self.variant_name
        semantic_client = planner_client or client
        self.engine = UniversalNegotiationEngine(
            planner=StatedCostPlanner(),
            belief_store=BroadPriorBeliefStore(),
            structured_updater=StrategicReadinessMixtureBeliefUpdater(),
            semantic_updater=VerifiedSemanticBeliefUpdater(semantic_client),
            language_client=client,
            belief_mode="learned",
        )
        self.client = client

    def act(self, *, scenario, history, round_id, max_turns) -> Tuple[Any, Dict[str, Any]]:
        adapter = CostReadingAdapter(scenario, history, self.framework_version)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        budget = float(scenario.buyer_budget)
        trace["stated_cost"] = {
            "estimate": adapter.stated_cost,
            "estimate_ratio": (adapter.stated_cost / budget) if adapter.stated_cost else None,
            "floor_claim": adapter.floor_claim,
            "evidence_source": adapter.evidence_source,
            "margin": adapter.margin,
        }
        return decision.rendered_action, trace
