"""V13: a Bayesian posterior over the seller's cost, updated from their language.

Why this variant, and what it replaces
--------------------------------------
Iterations 1-4 searched concession *shapes* and plateaued between 0.47 and 0.54.
An exact offline evaluation against the measured seller response surface showed
the plateau is a property of the family, not of the tuning: the best possible
single ramp scores 0.4744 and the best ramp conditioned on prompt-visible
scenario features scores 0.4891, while an oracle that knows the seller's cost
scores 0.9400.  The whole problem is locating the cost, and every belief this
project had built consumed only prices.

Three measured facts collapse the decision problem:

* acceptance is impossible below the seller's cost -- 0 of 6,094 below-cost
  offers in mutual-interest scenarios were ever accepted;
* acceptance does not reward a larger margin above cost (+0-2%: 0.289,
  +25% or more: 0.219, pooled over turns), so the cheapest acceptable price is
  also close to the most likely to be accepted;
* probing under the cost is free early -- 0 of 3,819 below-cost offers in rounds
  1-2 drew a walk-away -- and expensive late (0.55 at round 5, 0.90 at round 6).

So the policy is a *search*: probe where the posterior says it is cheap to learn,
then land just above the posterior's lower tail while the seller's readiness is
high.  ``framework/reservation_belief.py`` holds the posterior; the planner is
the same optimal stopping as V12, reading ``p_above_cost`` instead of a single
stated figure.

Offline component ablation (identical prior, identical response surface, only the
observation model changes):

    no language signal                      0.4265
    hand-written keyword rule (LR 5.09)     0.5405
    learned Talk classifier (AUC 0.9595)    0.6132

against 0.5337 for the best possible single ramp on the same surface, 0.4527 for
V11c, 0.8883 for the cost-knowing oracle, and 0.7664 reported by the paper.  So
restructuring the planner buys +0.080 over the whole ramp family, and the trained
probe is worth +0.187 of that.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from experiments.model_clients import ModelClient
from framework import (
    BroadPriorBeliefStore,
    StrategicReadinessMixtureBeliefUpdater,
    UniversalNegotiationEngine,
    VerifiedSemanticBeliefUpdater,
)
from framework.private_reasoning import strip_private_reasoning
from framework.reservation_belief import (
    AboveCostProbe,
    ProbeObservation,
    ReservationBelief,
    ScenarioCostPrior,
)
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, OpponentBelief
from framework.stated_cost_planner import StatedCostPlanner

from Simple_Env.buyer.elicitation_generator import ElicitationGeneratorMixin
from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, UniversalFrameworkV59Buyer, _clamp

#: Posterior quantile to aim at, per turn, from offline coordinate ascent against
#: the learned probe on the *step-dependent* response surface.  Tuned as a block,
#: so individual entries are not meaningful on their own.
#:
#: The first tuning used a surface indexed by margin-over-cost and produced
#: (0.25, 0.25, 0.35, 0.35, 0.35, 0.25).  That surface was mis-specified: the
#: walk-away hazard depends on our *concession step*, not on how far above cost we
#: are.  14 of the 15 mutual-interest walk-aways in the first V12 run had our last
#: offer above the seller's cost, and 32.9% of consecutive offers were bit-identical
#: -- the seller exits on absence of movement, which is the iteration-1 V7 finding.
#: Re-measured conditional on the step, above cost: holding still gives
#: accept 0.564 / walk 0.077, a step of 5-11% gives accept 0.210 / walk 0.006.
DEFAULT_QUANTILES = (0.40, 0.40, 0.40, 0.40, 0.40, 0.10)
#: Margin over the targeted quantile, as a fraction of budget.
DEFAULT_MARGIN = 0.01
#: Quit outright when the posterior says the budget almost certainly cannot cover
#: the seller's cost.  This is the conflict-of-interest case the paper scores with
#: ``ci_rational_walkaway_rate``; continuing cannot beat the outside option.
CI_QUIT_THRESHOLD = 0.10
#: Candidate prices are drawn around the target so the planner still owns the
#: accept/continue boundary rather than being handed a single action.
CANDIDATE_SPREAD = (0.985, 1.0, 1.015)


@dataclass(frozen=True)
class SearchConfig:
    quantiles: Tuple[float, ...] = DEFAULT_QUANTILES
    margin: float = DEFAULT_MARGIN
    ci_quit_threshold: float = CI_QUIT_THRESHOLD
    #: Likelihood exponent for the cost posterior; below 1 widens it.
    temperature: float = 1.0

    @classmethod
    def load(cls) -> "SearchConfig":
        raw = os.environ.get("NEGOTIATION_SEARCH_JSON")
        if not raw:
            return cls()
        from pathlib import Path

        blob = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).exists() else json.loads(raw)
        kwargs: Dict[str, Any] = {}
        if "quantiles" in blob:
            kwargs["quantiles"] = tuple(float(x) for x in blob["quantiles"])
        for key in ("margin", "ci_quit_threshold", "temperature"):
            if key in blob:
                kwargs[key] = float(blob[key])
        return cls(**kwargs)

    def quantile_for(self, turn: int, max_turns: int) -> float:
        n = len(self.quantiles)
        if n == 0:
            return 0.5
        index = turn - 1 if max_turns == n else int(round((turn - 1) / max(1, max_turns - 1) * (n - 1)))
        return float(self.quantiles[min(max(index, 0), n - 1)])


class BeliefSearchAdapter(SimpleEnvAdapter):
    """Candidates placed by a posterior over ``cost / budget``."""

    def __init__(self, *args: Any, prior: ScenarioCostPrior, probe: Optional[AboveCostProbe],
                 config: SearchConfig, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.prior = prior
        self.probe = probe
        self.config = config
        self.belief: Optional[ReservationBelief] = None

    def _build_belief(self, max_turns: int) -> ReservationBelief:
        """Prior from the scenario, then one update per reply we have drawn."""
        budget = max(1e-9, float(self.scenario.buyer_budget))
        reference = float(getattr(self.scenario, "reference_price", 0.0) or (budget / 0.8))
        mean = self.prior.mean(reference, str(getattr(self.scenario, "category", "") or ""))
        belief = ReservationBelief(mean, self.prior.residual_sd, probe=self.probe,
                                  temperature=self.config.temperature)

        pending: Optional[float] = None
        for turn in self.history:
            role = str(turn.get("role") or "")
            action = turn.get("action") if isinstance(turn.get("action"), dict) else {}
            price = (action or {}).get("price")
            if role == "buyer":
                pending = float(price) / budget if price is not None else None
                continue
            if role != "seller" or pending is None:
                continue
            verb = str((action or {}).get("action") or "").lower()
            ask = float(price) / budget if price is not None else 1.0
            belief.update(
                ProbeObservation(
                    offer_level=pending,
                    turn=int(turn.get("round") or 1),
                    # Always Talk-only, never ``public_message``: the probe was
                    # fitted on ``strip_private_reasoning`` output, so feeding it
                    # the full message when redaction is off would be a train /
                    # inference mismatch.  It also makes this belief behave
                    # identically in the leaky and redacted settings, which is
                    # what makes V13 a clean control rather than a leak consumer.
                    talk=strip_private_reasoning(turn.get("message")),
                    seller_rejected=verb in {"reject", "walk_away"},
                    seller_ask_ratio=ask,
                    seller_accepted=verb == "accept",
                ),
                max_turns=max_turns,
            )
            pending = None
        return belief

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        self.belief = self._build_belief(int(state.max_turns))
        cfg = self.config

        out: List[CandidateAction] = []
        quit_candidate = CandidateAction(
            candidate_id="quit",
            action_type="quit",
            counterparty_id=state.counterparty_id,
            offer=None,
            own_utility=0.0,
            own_utility_normalized=0.0,
            opponent_value_proxy=0.0,
            base_acceptance=0.0,
            rationale="exercise outside option",
            metadata={"price_ratio": 0.0, "belief": self.belief.summary()},
        )
        if self.belief.p_at_or_above(1.0) < cfg.ci_quit_threshold:
            # No price inside budget is likely to clear the seller's cost.
            return [quit_candidate]

        target_ratio = self.belief.quantile(cfg.quantile_for(int(state.turn), int(state.max_turns))) + cfg.margin
        target = min(budget, max(0.01, target_ratio * budget))
        if last_buyer is not None:
            target = max(target, float(last_buyer))
        if seller_offer is not None:
            target = min(target, float(seller_offer) * 0.995)

        prices = sorted({round(target * m, 2) for m in CANDIDATE_SPREAD})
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
                rationale="posterior-quantile probe over the seller's cost",
                metadata={
                    "price_ratio": _clamp(price / max(1e-9, budget)),
                    "p_above_cost": self.belief.p_at_or_above(price / max(1e-9, budget)),
                    "target_ratio": target_ratio,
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
                              "p_above_cost": self.belief.p_at_or_above(price / max(1e-9, budget))},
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
                metadata={"price_ratio": seller_offer / max(1e-9, budget)},
            ))
        out.append(quit_candidate)
        return out


class BeliefSearchBuyer(UniversalFrameworkV59Buyer):
    """V13: posterior over the seller's cost + optimal stopping on it."""

    framework_version = "v5_9"
    variant_name = "universal_framework_v13_belief_search"

    def __init__(self, client: ModelClient, max_tokens: int = 0, temperature: float = 0.0,
                 top_p: float = 1.0, candidate_offer_k: int = 5,
                 planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del max_tokens, temperature, top_p, candidate_offer_k, continuous_planner_params_json
        self.variant = self.variant_name
        self.config = SearchConfig.load()
        self.prior = ScenarioCostPrior()
        try:
            self.probe: Optional[AboveCostProbe] = AboveCostProbe()
        except Exception as exc:  # pragma: no cover - surfaced in the trace instead
            self.probe = None
            self.probe_error = repr(exc)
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
        adapter = BeliefSearchAdapter(scenario, history, self.framework_version,
                                      prior=self.prior, probe=self.probe, config=self.config)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        trace["reservation_belief"] = {
            "summary": adapter.belief.summary() if adapter.belief else None,
            "observations": adapter.belief.observations if adapter.belief else [],
            "prior_cv_mae": self.prior.metadata.get("cv_mae"),
            "probe_cv_auc": self.probe.metadata.get("grouped_cv_auc") if self.probe else None,
            "quantile_this_turn": self.config.quantile_for(round_id, max_turns),
        }
        return decision.rendered_action, trace


class BeliefSearchNoProbeBuyer(BeliefSearchBuyer):
    """V13 ablation: same prior and planner, but the language channel removed.

    Offline this scores 0.4980 against 0.6546, which is the measurement that
    attributes the gain to the trained component rather than to the restructured
    planner.
    """

    variant_name = "universal_framework_v13_no_probe"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.probe = None
        self.variant = self.variant_name


class _ElicitingBeliefSearchAdapter(ElicitationGeneratorMixin, BeliefSearchAdapter):
    """V13's candidate placement with the disclosure-seeking generator prompt."""


class BeliefSearchElicitBuyer(BeliefSearchBuyer):
    """V13e: V13 with the generator asked to request a disclosure.

    Planner, prices, belief, protocol and validator are identical to V13, so the
    only moving part is the wording of the buyer's ``Talk``.  That makes the paired
    difference against V13 an attribution of reward to the language channel, which
    the observational regression in ``Simple_Env/buyer/elicitation_generator.py``
    cannot provide on its own.
    """

    variant_name = "universal_framework_v13e_elicit"

    def act(self, *, scenario, history, round_id, max_turns):
        adapter = _ElicitingBeliefSearchAdapter(scenario, history, self.framework_version,
                                                prior=self.prior, probe=self.probe, config=self.config)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant_name
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        trace["reservation_belief"] = {
            "summary": adapter.belief.summary() if adapter.belief else None,
            "observations": adapter.belief.observations if adapter.belief else [],
            "generator": "elicitation",
            "quantile_this_turn": self.config.quantile_for(round_id, max_turns),
        }
        return decision.rendered_action, trace


class BeliefDPAdapter(BeliefSearchAdapter):
    """V14: hand the whole posterior to the DP instead of one quantile of it.

    V13 selected a price by reading one order statistic off the posterior, with the
    quantile per turn fitted offline.  V12b showed on the same surface that *which
    path* the offers trace is worth far more than which single price they land on:
    knowing the cost exactly and holding at it scored 0.5885 live, while planning
    the path with the cost known is worth 0.8883 offline.  This adapter therefore
    publishes the posterior itself and lets ``BeliefDPPlanner`` choose.
    """

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        last_level = (float(last_buyer) / budget) if last_buyer is not None else None
        self.belief = self._build_belief(int(state.max_turns))
        cfg = self.config

        grid = self.belief.grid
        post = self.belief.posterior
        quit_candidate = CandidateAction(
            candidate_id="quit",
            action_type="quit",
            counterparty_id=state.counterparty_id,
            offer=None,
            own_utility=0.0,
            own_utility_normalized=0.0,
            opponent_value_proxy=0.0,
            base_acceptance=0.0,
            rationale="exercise outside option",
            metadata={"price_ratio": 0.0, "belief": self.belief.summary()},
        )
        if self.belief.p_at_or_above(1.0) < cfg.ci_quit_threshold:
            return [quit_candidate]

        from framework.belief_dp_planner import BeliefDPPlanner

        planner = getattr(self, "_dp", None) or BeliefDPPlanner()
        self._dp = planner
        target_ratio, _, _ = planner.plan(grid, post, int(state.turn), int(state.max_turns), last_level)
        self.dp_target = target_ratio
        target = min(budget, max(0.01, (target_ratio + cfg.margin) * budget))
        if last_buyer is not None:
            target = max(target, float(last_buyer))
        if seller_offer is not None:
            target = min(target, float(seller_offer) * 0.995)

        shared = {"cost_grid": grid.tolist(), "cost_posterior": post.tolist(),
                  "last_own_level": last_level, "dp_target": target_ratio}
        out: List[CandidateAction] = []
        for index, price in enumerate(sorted({round(target * m, 2) for m in (0.985, 1.0, 1.015)})):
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
                rationale="level chosen by optimal stopping over the cost posterior",
                metadata={"price_ratio": _clamp(price / max(1e-9, budget)),
                          "p_above_cost": self.belief.p_at_or_above(price / max(1e-9, budget)),
                          **shared},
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
                              "p_above_cost": self.belief.p_at_or_above(price / max(1e-9, budget)),
                              **shared},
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
                metadata={"price_ratio": seller_offer / max(1e-9, budget), **shared},
            ))
        out.append(quit_candidate)
        return out


class BeliefDPBuyer(BeliefSearchBuyer):
    """V14: cost posterior + optimal stopping over (turn, our last offer)."""

    variant_name = "universal_framework_v14_belief_dp"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        from framework.belief_dp_planner import BeliefDPPlanner

        self.variant = self.variant_name
        self.engine.planner = BeliefDPPlanner()

    def act(self, *, scenario, history, round_id, max_turns):
        adapter = BeliefDPAdapter(scenario, history, self.framework_version,
                                  prior=self.prior, probe=self.probe, config=self.config)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant_name
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        trace["reservation_belief"] = {
            "summary": adapter.belief.summary() if adapter.belief else None,
            "observations": adapter.belief.observations if adapter.belief else [],
            "dp_target_level": getattr(adapter, "dp_target", None),
            "probe_cv_auc": self.probe.metadata.get("grouped_cv_auc") if self.probe else None,
        }
        return decision.rendered_action, trace


class BeliefDPTemperedBuyer(BeliefDPBuyer):
    """V14t: V14 with the cost posterior deliberately widened.

    V14 prices exactly the risk its posterior describes.  If that posterior is
    over-confident the plan is confidently wrong, and the symptom offline was that
    a six-parameter quantile rule sitting permanently below the posterior median
    beat both the QMDP DP (0.6224 against 0.6029) and a one-step information
    lookahead (0.5921).  Tempering the likelihood is the direct test: if widening
    the posterior recovers the gap, the DP's problem is belief mis-specification
    rather than the planning objective.
    """

    variant_name = "universal_framework_v14t_belief_dp_tempered"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        from dataclasses import replace

        if not os.environ.get("NEGOTIATION_SEARCH_JSON"):
            self.config = replace(self.config, temperature=0.5)
        self.variant = self.variant_name


class BeliefDPNoProbeBuyer(BeliefDPBuyer):
    """V14 ablation: same prior, same planner, the language channel removed.

    The probe was worth +0.1626 [+0.0495, +0.2803] live under V13's quantile rule
    and a prior that turned out to be biased out of sample.  This variant repeats
    the ablation under the planner and prior that actually work, so the attribution
    is made in the configuration being claimed rather than in a superseded one.
    """

    variant_name = "universal_framework_v14_no_probe"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.probe = None
        self.variant = self.variant_name
