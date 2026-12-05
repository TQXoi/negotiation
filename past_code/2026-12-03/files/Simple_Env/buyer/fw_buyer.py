"""Simple/AmazonHistoryPrice buyer: feasibility x willingness + optimal stopping.

This variant replaces three deployed components at once and keeps everything
else (protocol, renderer, validator) identical to V5.9:

* belief   -> ``FeasibilityWillingnessBelief`` (calibrated ``F * W``)
* planner  -> ``OptimalStoppingPlanner`` (no tunable weights)
* candidates -> denser price grid; the deployed 5-point grid was measured to be
  the binding constraint (mean 8.17 candidates/turn, learned residual found no
  exploitable advantage inside it).

``W`` is fit offline by maximum likelihood on *training* scenarios only and is
loaded from a frozen JSON checkpoint; no hidden seller cost is used at runtime.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.model_clients import ModelClient
from framework.feasibility_willingness_belief import (
    FeasibilityWillingnessBelief,
    ReservationPosterior,
    WillingnessModel,
)
from framework.optimal_stopping_planner import OptimalStoppingPlanner
from framework.schemas import CandidateAction, CanonicalOffer, CanonicalState, IssueSpec

from Simple_Env.buyer.universal_framework import SimpleEnvAdapter, _clamp
from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import ParsedAction


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints" / "simple" / "fw_belief_checkpoint.json"


class _AcceptanceAdapter:
    """Expose the F x W belief through the planner's acceptance interface."""

    def __init__(self, belief: FeasibilityWillingnessBelief, max_turns: int):
        self.belief = belief
        self.max_turns = max_turns

    def p_accept_at(self, own_utility_normalized: float, price_ratio: float, turn: int) -> float:
        feasible = self.belief.posterior.cdf(price_ratio)
        willing = self.belief.willingness.by_progress[
            min(len(self.belief.willingness.by_progress) - 1, max(0, int(turn) - 1))
        ]
        room = self.belief.remaining_room()
        if room is not None:
            import math

            logit = math.log(max(1e-6, willing) / max(1e-6, 1.0 - willing))
            logit += self.belief.willingness.room_coefficient * float(room)
            willing = 1.0 / (1.0 + math.exp(-logit))
        willing = min(self.belief.willingness.ceiling, max(self.belief.willingness.floor, willing))
        return max(0.0, min(1.0, feasible * willing))

    def p_quit_at(self, turn: int) -> float:
        return self.belief.willingness.quit_hazard(turn)


class FWSimpleAdapter(SimpleEnvAdapter):
    """V5.9 protocol with a denser, belief-anchored price grid."""

    GRID_POINTS = 17

    def candidates(self, state: CanonicalState, belief) -> List[CandidateAction]:
        budget = float(self.scenario.buyer_budget)
        seller_offer = self._last_price("seller")
        last_buyer = self._last_price("buyer")
        fw: FeasibilityWillingnessBelief = state.metadata["fw_belief"]

        low = max(0.01, budget * 0.20)
        high = budget * 0.99
        if seller_offer is not None:
            high = min(high, seller_offer * 0.995)
        if last_buyer is not None:
            low = max(low, last_buyer)
        if high <= low:
            high = low * 1.001

        prices = {round(low + (high - low) * i / (self.GRID_POINTS - 1), 2) for i in range(self.GRID_POINTS)}
        # Anchor on the sharply identified part of the posterior.
        for level in (0.05, 0.25, 0.50, 0.75, 0.95):
            prices.add(round(_clamp(fw.posterior.quantile(level), 0.0, 1.0) * budget, 2))
        if fw.min_observed_ask is not None:
            prices.add(round(fw.min_observed_ask * budget * 0.995, 2))

        out: List[CandidateAction] = []
        for index, price in enumerate(sorted(prices)):
            if price <= 0 or price > budget:
                continue
            if seller_offer is not None and price >= seller_offer:
                continue
            if last_buyer is not None and price + 1e-9 < last_buyer:
                continue
            ratio = price / max(1e-9, budget)
            own = budget - price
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
                    information_gain=0.0,
                    feasibility_margin=own / max(1e-9, budget),
                    rationale="price candidate on a dense frontier",
                    metadata={"price_ratio": ratio},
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


class FeasibilityWillingnessBuyer:
    """Belief -> planner -> locked renderer with the simplified core."""

    framework_version = "fw_v1"
    variant = "universal_framework_fw_v1"

    def __init__(
        self,
        client: ModelClient,
        max_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        candidate_offer_k: int = 5,
        planner_client: Optional[ModelClient] = None,
        continuous_planner_params_json: Optional[str] = None,
    ):
        del max_tokens, temperature, top_p, candidate_offer_k, planner_client
        # ``--continuous-planner-params-json`` is a *shared* CLI flag: the factory
        # forwards it to every buyer variant, and V6.3 uses it for its conservative
        # AWR checkpoint.  Consuming it unconditionally made this variant load the
        # AWR file, fail the schema check, and abort every episode -- which is how a
        # whole 512-episode arm was silently lost to `--max-episode-errors-per-variant`.
        # Accept the flag only when it actually points at an F x W checkpoint.
        candidates = []
        if continuous_planner_params_json:
            candidates.append(Path(continuous_planner_params_json))
        candidates.append(DEFAULT_CHECKPOINT)
        payload = None
        tried = []
        for path in candidates:
            tried.append(str(path))
            if not path.exists():
                continue
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if blob.get("schema_version") == "feasibility_willingness_v1":
                payload = blob
                break
        if payload is None:
            raise ValueError(
                "universal_framework_fw_v1 needs a checkpoint with "
                f"schema_version='feasibility_willingness_v1'; tried {tried}"
            )
        self._prior_mass = [float(x) for x in payload["prior_mass"]]
        self._willingness = WillingnessModel(
            by_progress=tuple(float(x) for x in payload["willingness_by_turn"]),
            quit_by_progress=tuple(float(x) for x in payload.get(
                "quit_by_turn", (0.0, 0.0, 0.02, 0.09, 0.26, 0.41))),
            room_coefficient=float(payload.get("room_coefficient", -1.20)),
        )
        self.client = client
        self.planner = OptimalStoppingPlanner()
        self._belief: Optional[FeasibilityWillingnessBelief] = None
        self._consumed = 0
        self._applied = 0

    def _fresh(self) -> FeasibilityWillingnessBelief:
        posterior = ReservationPosterior(mass=list(self._prior_mass), prior=list(self._prior_mass))
        return FeasibilityWillingnessBelief(posterior=posterior, willingness=self._willingness)

    def act(
        self,
        *,
        scenario: Any,
        history: Sequence[Dict[str, Any]],
        round_id: int,
        max_turns: int,
    ) -> Tuple[ParsedAction, Dict[str, Any]]:
        if round_id <= 1:
            self._belief = self._fresh()
            self._consumed = 0
        assert self._belief is not None
        budget = float(scenario.buyer_budget)
        adapter = FWSimpleAdapter(scenario, history, self.framework_version)

        # Fold every seller event not yet consumed into the belief.
        events = adapter._observations()
        pending_buyer_price: Optional[float] = None
        for item in history:
            parsed = adapter._parsed(item)
            price = getattr(parsed, "price", None)
            if item.get("role") == "buyer":
                if getattr(parsed, "action", None) == "offer" and price is not None:
                    pending_buyer_price = float(price) / budget
            elif item.get("role") == "seller":
                self._consumed += 1
                if self._consumed <= getattr(self, "_applied", 0):
                    continue
                act_name = getattr(parsed, "action", None)
                ask = float(price) / budget if price is not None else None
                state_stub = CanonicalState(
                    session_id=str(scenario.item_id), environment_id="simple_price_negotiation",
                    self_id="buyer", role="buyer", counterparty_id="seller",
                    turn=round_id, max_turns=max_turns,
                    issues=[IssueSpec(name="price", kind="price")], own_value_scale=1.0,
                )

                class _Obs:
                    response_type = "accept" if act_name == "accept" else "reject"

                self._belief.observe(_Obs(), state_stub, pending_buyer_price,
                                     ask if act_name in {"offer", "counter"} else None)
                pending_buyer_price = None
        self._applied = self._consumed
        del events

        state = adapter.state(round_id, max_turns, "learned")
        state.metadata["fw_belief"] = self._belief
        state.metadata["acceptance_model"] = _AcceptanceAdapter(self._belief, max_turns)
        state.metadata["framework_version"] = self.variant

        candidates = adapter.candidates(state, None)
        ranked = self.planner.rank(state, None, candidates)
        selected = ranked[0]
        rendered = adapter.render_locked(state, None, selected, self.client)
        rendered, validation = adapter.validate_locked(state, selected, rendered)
        trace = {
            "framework_version": self.variant,
            "turn": round_id,
            "selected_candidate_id": selected.candidate.candidate_id,
            "candidates": len(candidates),
            "p_accept": selected.p_accept,
            "score": selected.score,
            "belief": self._belief.diagnostics(
                selected.candidate.metadata.get("price_ratio", 0.0), state
            ),
            "planner": selected.diagnostics,
            "validation": validation,
        }
        return rendered, trace
