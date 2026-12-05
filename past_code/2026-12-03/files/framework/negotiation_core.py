"""The negotiation framework, as the portable thing it turned out to be.

What eleven iterations on Simple_Env established
------------------------------------------------
The framework is **two pieces of logic plus three measurements**, and only the
logic transfers.  On the paper-comparable 128-item holdout, with the private-
reasoning leak closed and a prior that is genuinely out of sample for that
holdout, this assembly scores reward 0.6120 against 0.4700 for the best possible
hand-designed concession ramp -- a scenario-paired +0.1420 [+0.0842, +0.2022] --
and it is the first configuration in this project to raise *both* factors of
``reward ~= deal_rate x bargained_ratio`` at once (0.725 -> 0.883 and
0.6915 -> 0.7390).

The logic:

1. a grid posterior over the counterparty's reservation ratio, updated from what
   they *say* (``ReservationBelief``);
2. optimal stopping over ``(turn, our own last offer)`` against a response
   surface indexed by our **concession step** (``BeliefDPPlanner``).

The measurements, which are properties of a *counterparty prompt* and must be
re-derived per environment by ``tools/measure_negotiation_surface.py``:

1. the step-indexed response surface;
2. the above-reservation probe over the counterparty's words;
3. a prior on the reservation ratio from pre-dialogue features.

Why the second state dimension is not optional.  Iteration 2 lost 0.0965 by
recursing on the turn index alone.  Iteration 5 then read the counterparty's cost
exactly -- mean absolute error 0.0005 of budget -- offered a hair above it, reached
a bargained ratio of 0.9186 (above the 0.8385 the RLVR paper reports) and still
scored only 0.5322, because 34.4% of episodes ended in a walk-away and 14 of the
15 mutual-interest walk-aways had our last offer already *above* the counterparty's
cost.  32.9% of consecutive offers were bit-identical.  Handing the same estimate
to this planner instead of holding at it took reward to 0.7487.  **The path is
worth more than the estimate.**

Three things that did *not* work, recorded so a port does not retry them:

* **Widening the posterior.** With a biased prior it looked like it helped
  (+0.0434); with an honest prior it is significantly harmful (-0.0966 at
  temperature 0.5, -0.1220 at 0.7).  It was compensating for a broken prior.
* **A one-step information lookahead.** Offline 0.5921 against 0.6224 for the
  plain planner, at sixteen times the cost.
* **Categorical prior features.** Best inside the fit pool, worse than a constant
  baseline on a category-blocked holdout (MAE 0.1891 against 0.1834, correlation
  -0.211).  Use features that vary continuously across groups.

Porting checklist
-----------------
1. Write ``<env>_to_canonical.py`` (see ``tools/simple_env_to_canonical.py``).
2. **Check whether the host forwards the counterparty's private reasoning.**  In
   Simple_Env it did, and the seller named its own cost in 97.7% of messages, so
   every number had to be reported twice.  ``tools/measure_negotiation_surface.py
   --strip-private-thought`` measures the closed-leak version.
3. Run the measurement tool and read the four structural facts it prints.  The
   planner's objective assumes acceptance is impossible below the reservation
   value; if that count is not ~0 in the new environment, the objective needs
   changing before anything else.
4. Assemble with ``BeliefPlannerFramework.from_directory``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .belief_dp_planner import BeliefDPPlanner
from .reservation_belief import (
    ACCEPT_BY_TURN,
    AboveCostProbe,
    ProbeObservation,
    ReservationBelief,
    ScenarioCostPrior,
)
from .step_response_surface import StepResponseSurface


@dataclass(frozen=True)
class FrameworkConfig:
    """The tuned configuration. Every value here was settled by a live comparison."""

    #: Margin over the level the planner picks, as a fraction of our own cap.
    margin: float = 0.01
    #: Quit outright when the posterior says our cap almost certainly cannot clear
    #: the counterparty's reservation value.  Matches the paper's
    #: ``ci_rational_walkaway_rate``: continuing cannot beat the outside option.
    quit_threshold: float = 0.10
    #: Likelihood exponent for the posterior.  **1.0 is the tuned value.**  Lower
    #: values were significantly worse once the prior was honest
    #: (-0.0966 at 0.5, -0.1220 at 0.7, both n=128).
    temperature: float = 1.0
    #: Refuse to lower our own offer.  The environment does not require this --
    #: Simple_Env's validator checks only budget and DEAL-matching -- but lifting it
    #: to buy information made things worse in iteration 11, so it stays on.
    monotone_offers: bool = True


@dataclass
class Decision:
    """What the framework wants to do this turn, before any renderer touches it."""

    action: str                      # "offer" | "accept" | "quit"
    level: Optional[float]           # fraction of our own cap, None for quit
    p_accept: float
    p_walk: float
    p_above_reservation: Optional[float]
    planner_target: Optional[float]
    belief: Dict[str, Any]
    rationale: str


class BeliefPlannerFramework:
    """Portable assembly of the belief and the planner.

    Environment-agnostic by construction: it consumes offer *levels* (fractions of
    our own cap) and the counterparty's message text, and returns a level.  Prices,
    protocol tokens, message rendering and action locking stay with the host
    adapter, which is what kept the generator from drifting the price in every
    Simple_Env variant.
    """

    def __init__(self, surface: StepResponseSurface,
                 probe: Optional[AboveCostProbe] = None,
                 prior: Optional[ScenarioCostPrior] = None,
                 config: Optional[FrameworkConfig] = None,
                 accept_by_turn: Sequence[float] = ACCEPT_BY_TURN):
        self.surface = surface
        self.probe = probe
        self.prior = prior
        self.config = config or FrameworkConfig()
        self.planner = BeliefDPPlanner(surface)
        self.accept_by_turn = tuple(accept_by_turn)

    @classmethod
    def from_directory(cls, path: str | Path, config: Optional[FrameworkConfig] = None,
                       require_probe: bool = True) -> "BeliefPlannerFramework":
        """Load the three artifacts written by ``tools/measure_negotiation_surface.py``."""
        root = Path(path)
        surface = StepResponseSurface(root / "step_response_surface.npz")
        probe = None
        probe_path = root / "above_cost_probe.pkl"
        if probe_path.exists():
            probe = AboveCostProbe(probe_path)
        elif require_probe:
            raise FileNotFoundError(f"no probe at {probe_path}; pass require_probe=False to run without it")
        prior = None
        prior_path = root / "scenario_prior.json"
        if prior_path.exists():
            prior = ScenarioCostPrior(prior_path)
        return cls(surface, probe, prior, config)

    # -- per-episode ----------------------------------------------------------
    def start_episode(self, prior_mean: Optional[float] = None,
                      prior_sd: Optional[float] = None) -> ReservationBelief:
        """Open a belief.  Falls back to a broad prior when none was measured."""
        mean = prior_mean if prior_mean is not None else 0.6
        sd = prior_sd if prior_sd is not None else (self.prior.residual_sd if self.prior else 0.22)
        return ReservationBelief(mean, sd, probe=self.probe,
                                 accept_by_turn=self.accept_by_turn,
                                 temperature=self.config.temperature)

    def prior_for(self, reference_price: float, category: str = "") -> Tuple[float, float]:
        if self.prior is None:
            return 0.6, 0.22
        return self.prior.mean(reference_price, category), self.prior.residual_sd

    def observe(self, belief: ReservationBelief, *, offer_level: float, turn: int,
                opponent_text: str, opponent_rejected: bool, opponent_ask_ratio: float,
                opponent_accepted: bool = False, max_turns: int = 6) -> Dict[str, Any]:
        """Fold one ``(our offer, their reply)`` pair into the posterior."""
        return belief.update(ProbeObservation(
            offer_level=float(offer_level), turn=int(turn), talk=str(opponent_text or ""),
            seller_rejected=bool(opponent_rejected),
            seller_ask_ratio=float(opponent_ask_ratio),
            seller_accepted=bool(opponent_accepted),
        ), max_turns=max_turns)

    def decide(self, belief: ReservationBelief, *, turn: int, max_turns: int,
               last_own_level: Optional[float], opponent_ask_level: Optional[float] = None,
               outside_option: float = 0.0) -> Decision:
        """Pick this turn's action.

        ``opponent_ask_level`` enables the accept branch: their standing offer is
        taken when its utility beats the planner's continuation value.
        """
        cfg = self.config
        summary = belief.summary()
        if belief.p_at_or_above(1.0) < cfg.quit_threshold:
            return Decision("quit", None, 0.0, 1.0, belief.p_at_or_above(1.0), None, summary,
                            "posterior says our cap cannot clear their reservation value")

        target, continuation, _ = self.planner.plan(
            belief.grid, belief.posterior, int(turn), int(max_turns),
            last_own_level if cfg.monotone_offers else None, outside_option)

        if opponent_ask_level is not None and opponent_ask_level <= 1.0:
            accept_utility = 1.0 - float(opponent_ask_level)
            if accept_utility > continuation:
                return Decision("accept", float(opponent_ask_level), 1.0, 0.0, 1.0, target, summary,
                                "their standing offer beats the planner's continuation value")

        level = min(1.0, max(0.01, target + cfg.margin))
        if cfg.monotone_offers and last_own_level is not None:
            level = max(level, float(last_own_level))
        if opponent_ask_level is not None:
            level = min(level, float(opponent_ask_level) * 0.995)
        step = 0.0 if last_own_level is None else max(0.0, level - float(last_own_level))
        mass = belief.p_at_or_above(level)
        pa_up, ph_up = self.surface.probabilities(turn, max_turns, step, True)
        _, ph_dn = self.surface.probabilities(turn, max_turns, step, False)
        return Decision("offer", level, mass * pa_up,
                        mass * ph_up + (1.0 - mass) * ph_dn, mass, target, summary,
                        "level chosen by optimal stopping over the reservation posterior")

    # -- reporting ------------------------------------------------------------
    def provenance(self) -> Dict[str, Any]:
        """Everything a results table needs to state about where the numbers came from."""
        return {
            "surface_turns": int(self.surface.turns),
            "surface_step_buckets": int(self.surface.W.shape[1]),
            "probe": dict(self.probe.metadata) if self.probe else None,
            "prior": dict(self.prior.metadata) if self.prior else None,
            "config": {
                "margin": self.config.margin,
                "quit_threshold": self.config.quit_threshold,
                "temperature": self.config.temperature,
                "monotone_offers": self.config.monotone_offers,
            },
        }
