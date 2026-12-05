"""V16: spend the two free rounds on information, then re-anchor and plan.

The measurement that motivates this
-----------------------------------
V14's posterior barely moves.  Over the 120 mutual-interest episodes of
``runs/simple/iter10_probe_ablation``, the absolute error of the posterior mean
against the true ``cost / budget`` goes

    round 1  0.1704      round 4  0.1235
    round 2  0.1622      round 5  0.1275
    round 3  0.1339      round 6  0.1184

a total improvement of 0.036, against a constant-prediction baseline of 0.1850.
Yet accuracy is what pays: bucketing the same episodes by final posterior error
gives mean reward 0.636 / 0.701 / 0.660 / **0.470** for error quartiles
0.022 / 0.074 / 0.142 / 0.301.  So roughly 0.23 of reward is sitting behind the
cost uncertainty, and six observations from a probe with grouped-CV AUC 0.954 are
not extracting it.

The reason is the planner, and it is the QMDP myopia showing up exactly where it
was predicted to.  ``BeliefDPPlanner`` ignores the value of information, so at
round 1 it offers 0.389 while believing the cost is near 0.66.  That offer is
almost certainly below cost, the probe duly says "below cost", and we learn
something we already believed -- an observation with almost no information.  A
binary test is most informative at the *median* of the posterior, not in its lower
tail.

Two facts make the first two rounds the right place to pay for information:

* below-cost offers in rounds 1-2 drew ``walk_away`` **0 times out of 3,819**, and
  above-cost ones 0.000 / 0.011, so a probe there costs no exit risk;
* acceptance in those rounds is 0.018 / 0.074, so a probe rarely ends the episode
  by accident, and when it does it closes near the posterior median, which is a
  reasonable price rather than a bad one.

What makes this newly possible
------------------------------
Every variant in this project refused to lower its own offer.  That constraint is
**ours, not the environment's**: ``validate_buyer_action`` checks only that a
``[DEAL]`` matches the seller's last formal offer and that a ``[BUY]`` is inside
budget.  There is no monotonicity rule.  Until now that meant a high probe was a
permanent commitment, which is why probing high was expensive and the tuned
policies all probed low.

Existing logs cannot say whether lowering an offer is safe: only 46 of 20,567
transitions decrease (0.22%), all from the free-text baselines, all tiny (median
-0.025), with ``walk_away`` 0.109 against 0.123 for a held offer -- statistically
indistinguishable on n=46 and nothing like the large drop this policy needs.  So
this variant *tests* that, rather than assuming it.

Design, and the one deliberate conservatism
-------------------------------------------
Rounds 1-2 offer the posterior median.  Round 3 re-anchors: the DP is solved with
no previous offer, so it may choose any level including one far below the probes.
From round 4 on the DP is monotone again.  The DP is never allowed to *plan*
through the negative-step region, because the response surface there rests on 46
events; only the single re-anchoring step uses it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from framework.belief_dp_planner import BeliefDPPlanner
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, OpponentBelief

from Simple_Env.buyer.belief_search_buyer import BeliefDPBuyer, BeliefSearchAdapter
from Simple_Env.buyer.universal_framework import _clamp

#: Rounds spent on information rather than on closing.  Both have a measured
#: below-cost exit hazard of exactly 0.
PROBE_ROUNDS = 2
#: Posterior quantile to probe at.  0.5 maximises the expected entropy reduction
#: of a binary above/below test.
PROBE_QUANTILE = 0.5


class ProbeThenPlanAdapter(BeliefSearchAdapter):
    """Median probes in the free rounds, then a re-anchored DP."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.dp_target: Optional[float] = None
        self.phase = "probe"

    def candidates(self, state: CanonicalState, belief: OpponentBelief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        last_level = (float(last_buyer) / budget) if last_buyer is not None else None
        turn, max_turns = int(state.turn), int(state.max_turns)
        self.belief = self._build_belief(max_turns)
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

        planner = getattr(self, "_dp", None) or BeliefDPPlanner()
        self._dp = planner

        if turn <= PROBE_ROUNDS:
            self.phase = "probe"
            target_ratio = self.belief.quantile(PROBE_QUANTILE)
            enforce_monotone = False
        else:
            self.phase = "plan"
            # Round PROBE_ROUNDS + 1 re-anchors: no previous offer is passed, so the
            # DP may pick a level below the probes.  Afterwards it is monotone.
            anchor = None if turn == PROBE_ROUNDS + 1 else last_level
            target_ratio, _, _ = planner.plan(grid, post, turn, max_turns, anchor)
            target_ratio += cfg.margin
            enforce_monotone = turn > PROBE_ROUNDS + 1
        self.dp_target = target_ratio

        target = min(budget, max(0.01, target_ratio * budget))
        if enforce_monotone and last_buyer is not None:
            target = max(target, float(last_buyer))
        if seller_offer is not None:
            target = min(target, float(seller_offer) * 0.995)

        shared = {"cost_grid": grid.tolist(), "cost_posterior": post.tolist(),
                  "last_own_level": last_level if enforce_monotone else None,
                  "dp_target": target_ratio, "phase": self.phase}
        out: List[CandidateAction] = []
        for index, price in enumerate(sorted({round(target * m, 2) for m in (0.985, 1.0, 1.015)})):
            if price <= 0 or price > budget:
                continue
            if seller_offer is not None and price >= seller_offer:
                continue
            if enforce_monotone and last_buyer is not None and price + 1e-9 < last_buyer:
                continue
            own = budget - price
            ratio = _clamp(price / max(1e-9, budget))
            out.append(CandidateAction(
                candidate_id=f"offer_{index}_{price:g}",
                action_type="offer",
                counterparty_id=state.counterparty_id,
                offer=CanonicalOffer(price=price),
                own_utility=own,
                own_utility_normalized=own / max(1e-9, budget),
                opponent_value_proxy=ratio,
                base_acceptance=self._base_acceptance(price, seller_offer, budget),
                information_gain=1.0 if self.phase == "probe" else 0.0,
                feasibility_margin=own / max(1e-9, budget),
                rationale=("median probe for information" if self.phase == "probe"
                           else "level chosen by optimal stopping over the cost posterior"),
                metadata={"price_ratio": ratio,
                          "p_above_cost": self.belief.p_at_or_above(ratio),
                          **shared},
            ))
        if not out:
            high = min(budget, (seller_offer * 0.995) if seller_offer else budget)
            low = max(last_buyer or 0.0, 0.01) if enforce_monotone else 0.01
            price = round(max(low, min(high, target)), 2)
            if 0 < price <= budget and (seller_offer is None or price < seller_offer):
                own = budget - price
                ratio = _clamp(price / max(1e-9, budget))
                out.append(CandidateAction(
                    candidate_id=f"offer_fallback_{price:g}",
                    action_type="offer",
                    counterparty_id=state.counterparty_id,
                    offer=CanonicalOffer(price=price),
                    own_utility=own,
                    own_utility_normalized=own / max(1e-9, budget),
                    opponent_value_proxy=ratio,
                    base_acceptance=self._base_acceptance(price, seller_offer, budget),
                    feasibility_margin=own / max(1e-9, budget),
                    rationale="tightest legal offer under the seller's ask",
                    metadata={"price_ratio": ratio,
                              "p_above_cost": self.belief.p_at_or_above(ratio), **shared},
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


class ProbeThenPlanBuyer(BeliefDPBuyer):
    """V16: two free median probes, then a re-anchored belief DP."""

    variant_name = "universal_framework_v16_probe_then_plan"

    def act(self, *, scenario, history, round_id, max_turns) -> Tuple[Any, Dict[str, Any]]:
        adapter = ProbeThenPlanAdapter(scenario, history, self.framework_version,
                                       prior=self.prior, probe=self.probe, config=self.config)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant_name
        decision = self.engine.decide(state, adapter)
        trace = decision.trace()
        trace["reservation_belief"] = {
            "summary": adapter.belief.summary() if adapter.belief else None,
            "observations": adapter.belief.observations if adapter.belief else [],
            "dp_target_level": adapter.dp_target,
            "phase": adapter.phase,
        }
        return decision.rendered_action, trace
