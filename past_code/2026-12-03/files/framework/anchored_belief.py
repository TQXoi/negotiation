"""Anchor-relative opponent belief: scale-free, prior-robust, densely observed.

Why this replaces a posterior over the opponent's absolute cost
---------------------------------------------------------------
Measured on 820 logged Simple/AmazonHistoryPrice episodes (2026-09-22):

* The opponent's cost ratio ``r = cost / budget`` is **not identifiable inside
  an episode**.  Every within-episode estimator loses to simply quoting the
  population mean (MAE 0.246-0.347 vs 0.218), and the natural bracket
  ``[max_rejected, min_ask]`` contains the true ``r`` only **34.4%** of the
  time -- both "bounds" sit *above* it (``min_ask - r = +0.272``,
  ``max_reject - r = +0.200``).  The opponent simply never concedes near cost.
* A population prior over ``r`` is also fragile: it is a property of the
  scenario generator, not of the opponent.  Changing the scenario seed moved
  ``mean(r)`` from 0.626 to 0.902 and made a cost-prior planner never issue a
  feasible offer.
* Quantities normalized by the opponent's **own opening anchor** are stable:
  ``min_ask / first_ask`` has CV **0.079** and ``final_price / min_ask`` CV
  **0.058**, versus CV **0.399** for ``r`` -- and both hold flat across the
  full range of scenario difficulty.
* They are also sufficient for the decision: predicting the settlement price
  from ``min_ask`` gives MAE **0.0286**, while using the opponent's *true cost*
  gives MAE **0.2775**.

So the latent variable worth inferring is not the opponent's cost.  It is the
**floor their concession trajectory is heading toward, expressed relative to
their own anchor** -- observed densely (every opponent turn yields an ask,
against ~9% acceptance labels) and transferable across scenario distributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple


GRID_SIZE = 201
GRID: Tuple[float, ...] = tuple(i / (GRID_SIZE - 1) for i in range(GRID_SIZE))


@dataclass
class AnchoredFloorPosterior:
    """Posterior over ``floor / first_ask`` -- the opponent's relative floor."""

    mass: List[float] = field(default_factory=lambda: [1.0 / GRID_SIZE] * GRID_SIZE)
    prior: List[float] = field(default_factory=lambda: [1.0 / GRID_SIZE] * GRID_SIZE)

    @classmethod
    def from_population(cls, ratios: Sequence[float], bandwidth: float = 0.05) -> "AnchoredFloorPosterior":
        if not ratios:
            return cls()
        mass = []
        for x in GRID:
            acc = 0.0
            for value in ratios:
                z = (x - float(value)) / bandwidth
                acc += math.exp(-0.5 * z * z)
            mass.append(acc)
        total = sum(mass) or 1.0
        mass = [m / total for m in mass]
        return cls(mass=list(mass), prior=list(mass))

    def _renormalize(self) -> None:
        total = sum(self.mass)
        self.mass = list(self.prior) if total <= 1e-12 else [m / total for m in self.mass]

    def observe_ask(self, ask_ratio: float, softness: float = 0.05) -> None:
        """An ask at ``a`` (relative to anchor) implies the floor is at most ``a``."""
        self.mass = [m if x <= ask_ratio else m * softness for m, x in zip(self.mass, GRID)]
        self._renormalize()

    def observe_accept(self, price_ratio: float) -> None:
        self.mass = [m if x <= price_ratio else 0.0 for m, x in zip(self.mass, GRID)]
        self._renormalize()

    def observe_refusal(self, price_ratio: float, willingness: float) -> None:
        """Weak evidence only: refusing is cheap while the deadline is far."""
        keep = max(1e-3, 1.0 - float(willingness))
        self.mass = [m if x > price_ratio else m * keep for m, x in zip(self.mass, GRID)]
        self._renormalize()

    def cdf(self, ratio: float) -> float:
        return sum(m for m, x in zip(self.mass, GRID) if x <= ratio)

    def quantile(self, level: float) -> float:
        acc = 0.0
        for m, x in zip(self.mass, GRID):
            acc += m
            if acc >= level:
                return x
        return GRID[-1]

    def mean(self) -> float:
        return sum(m * x for m, x in zip(self.mass, GRID))


class AnchoredOpponentBelief:
    """Opponent model in the opponent's own units.

    State is ``(anchor, floor posterior, concession trajectory)``.  Nothing is
    normalized by our own budget, so a shift in the scenario distribution does
    not invalidate the prior.
    """

    def __init__(
        self,
        posterior: Optional[AnchoredFloorPosterior] = None,
        willingness: Sequence[float] = (0.04, 0.045, 0.092, 0.276, 0.365, 0.391),
        quit_hazard: Sequence[float] = (0.0, 0.0, 0.031, 0.098, 0.287, 0.355),
    ):
        self.posterior = posterior or AnchoredFloorPosterior()
        self.willingness = tuple(float(x) for x in willingness)
        self.quit = tuple(float(x) for x in quit_hazard)
        self.anchor: Optional[float] = None
        self.min_ask: Optional[float] = None
        self.last_ask: Optional[float] = None
        self.concession: float = 0.0
        self.observed_asks: int = 0

    # -- policy factors ------------------------------------------------
    def willing(self, turn: int) -> float:
        return self.willingness[min(len(self.willingness) - 1, max(0, int(turn) - 1))]

    def quit_hazard(self, turn: int) -> float:
        return self.quit[min(len(self.quit) - 1, max(0, int(turn) - 1))]

    # -- updates -------------------------------------------------------
    def observe_ask(self, ask: float) -> None:
        if self.anchor is None:
            self.anchor = float(ask)
        if self.last_ask is not None:
            self.concession = 0.65 * self.concession + 0.35 * (self.last_ask - ask)
        self.last_ask = float(ask)
        self.min_ask = float(ask) if self.min_ask is None else min(self.min_ask, float(ask))
        self.observed_asks += 1
        if self.anchor:
            self.posterior.observe_ask(float(ask) / self.anchor)

    def observe_response(self, tested_price: Optional[float], accepted: bool, turn: int) -> None:
        if tested_price is None or not self.anchor:
            return
        ratio = float(tested_price) / self.anchor
        if accepted:
            self.posterior.observe_accept(ratio)
        else:
            self.posterior.observe_refusal(ratio, self.willing(turn))

    # -- prediction ----------------------------------------------------
    def floor_estimate(self, level: float = 0.5) -> Optional[float]:
        """Settlement floor in absolute units, or ``None`` before any ask."""
        if self.anchor is None:
            return None
        return self.posterior.quantile(level) * self.anchor

    def p_accept(self, price: float, turn: int) -> float:
        """``P(floor <= price) * P(willing to close at this turn)``.

        Before the opponent has revealed an anchor the model abstains to its
        willingness factor rather than inventing a feasibility number.
        """
        willing = self.willing(turn)
        if self.anchor is None:
            return max(0.0, min(1.0, 0.5 * willing))
        feasible = self.posterior.cdf(float(price) / self.anchor)
        return max(0.0, min(1.0, feasible * willing))

    def diagnostics(self, price: float, turn: int) -> dict:
        return {
            "anchor": self.anchor if self.anchor is not None else float("nan"),
            "min_ask": self.min_ask if self.min_ask is not None else float("nan"),
            "relative_floor_mean": self.posterior.mean(),
            "relative_floor_p10": self.posterior.quantile(0.10),
            "relative_floor_p90": self.posterior.quantile(0.90),
            "floor_absolute": self.floor_estimate() if self.anchor else float("nan"),
            "concession_ema": self.concession,
            "observed_asks": self.observed_asks,
            "willingness": self.willing(turn),
            "quit_hazard": self.quit_hazard(turn),
            "p_accept": self.p_accept(price, turn),
        }
