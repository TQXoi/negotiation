"""V9: V5.9's candidate generation scored by the measured response model.

Iteration history that produced this variant:

* V5.9 offers 0.449 / 0.632 / 0.707 / 0.816 / 0.843 / 0.874 of budget by round and
  settles at 0.788.  The settlement price needed for the paper's bargained ratio
  of 0.8385 is 0.709, which V5.9 already passes through at round 3 -- it cannot
  hold.
* V7 held the ceiling flat.  Settlement price fell only 0.010 while
  ``seller_quit`` rose from 16.4% to 25.8%; net paired -0.0597 [-0.1197, 0.0000].
  The seller exits on absence of movement, so the exit hazard is endogenous to
  our concession pattern.
* V9 stops hand-tuning the envelope and instead lets a fitted, action-conditional
  ``P(accept, counter, quit | level, step, turn, ask)`` decide, inside
  finite-horizon optimal stopping.  The trade-off V7 got wrong -- price level
  against exit risk against remaining turns -- is exactly what that objective
  prices.

Belief, generator, protocol, validator and candidate grid are unchanged from
V5.9, so the only moving part is the planner.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from experiments.model_clients import ModelClient
from framework import (
    BroadPriorBeliefStore,
    StrategicReadinessMixtureBeliefUpdater,
    UniversalNegotiationEngine,
    VerifiedSemanticBeliefUpdater,
)
from framework.response_planner import ResponseModelPlanner

from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, UniversalFrameworkV59Buyer


class ResponseModelAdapter(SimpleEnvAdapter):
    """V5.9 candidates, annotated with the price ratio the planner needs."""

    def candidates(self, state, belief):
        out = super().candidates(state, belief)
        budget = max(1e-9, float(self.scenario.buyer_budget))
        for c in out:
            if c.offer is not None and c.offer.price is not None:
                c.metadata = {**(c.metadata or {}), "price_ratio": float(c.offer.price) / budget}
            else:
                c.metadata = {**(c.metadata or {}), "price_ratio": 0.0}
        return out


class ResponseModelBuyer(UniversalFrameworkV59Buyer):
    """V9: V5.9 belief + response-model optimal-stopping planner."""

    framework_version = "v5_9"

    def __init__(self, client: ModelClient, max_tokens: int = 0, temperature: float = 0.0,
                 top_p: float = 1.0, candidate_offer_k: int = 5,
                 planner_client: Optional[ModelClient] = None,
                 continuous_planner_params_json: Optional[str] = None):
        del max_tokens, temperature, top_p, candidate_offer_k, continuous_planner_params_json
        self.variant = "universal_framework_v9_response_planner"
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
        adapter = ResponseModelAdapter(scenario, history, self.framework_version)
        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["framework_version"] = self.variant
        decision = self.engine.decide(state, adapter)
        return decision.rendered_action, decision.trace()
