"""Feasibility x willingness opponent belief.

Motivation (measured on logged Simple/AmazonHistoryPrice runs, 2026-09-22):

* ``P(accept | p < r) = 0.0000`` over 867 logged offers.  The counterparty's
  reservation level is a *hard* necessary condition.
* ``P(accept | p >= r) = 0.2337``.  Clearing the reservation level is therefore
  far from sufficient: most profitable offers are still refused.
* Controlling for surplus margin, acceptance is dominated by deadline pressure
  (0.06 -> 0.94 across rounds inside a fixed margin band), while margin itself
  enters with a *negative* sign because it proxies the counterparty's remaining
  bargaining room.
* The reservation level is only weakly identified: observations bound it from
  above (an ask ``a`` implies ``r <= a``) but barely from below.

The deployed ``StrategicReadinessMixtureBeliefUpdater`` collapses these into a
single logistic on ``compatibility - reservation_ratio_mean`` and then blends
toward an adapter heuristic.  That over-predicts acceptance by ~3.5x.

This module keeps the two factors separate:

    P(accept | offer p, turn t) = F(p) * W(t, room)

``F`` is the posterior CDF of the reservation ratio -- a full distribution, not
a point estimate.  ``W`` is a policy model of the counterparty's willingness to
close, fit by maximum likelihood and never allowed to exceed its own ceiling.
Reliability is *measured* from the running prediction error rather than assumed
from an evidence count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schemas import CanonicalState, NegotiationObservation, OpponentBelief


GRID_LOW = 0.0
GRID_HIGH = 1.6
GRID_SIZE = 321


def _grid() -> List[float]:
    step = (GRID_HIGH - GRID_LOW) / (GRID_SIZE - 1)
    return [GRID_LOW + step * i for i in range(GRID_SIZE)]


GRID = _grid()


@dataclass
class WillingnessModel:
    """Counterparty closing policy: how ready they are to end the deal.

    ``by_progress`` maps a discretized negotiation progress bucket to the
    probability of accepting an offer that is already feasible.  Values are
    fit offline by maximum likelihood (see ``fit_willingness``) and frozen at
    deployment; no hidden opponent utility is used.
    """

    by_progress: Tuple[float, ...] = (0.03, 0.08, 0.15, 0.45, 0.70, 0.70)
    # Measured seller exit hazard per turn. Logged cross-tab shows quitting is a
    # pure deadline phenomenon: P(quit)=0.000 in rounds 1-2 for every price band
    # including the most aggressive, then 0.021 / 0.090 / 0.259 / 0.411.
    quit_by_progress: Tuple[float, ...] = (0.0, 0.0, 0.02, 0.09, 0.26, 0.41)
    room_coefficient: float = -1.20
    floor: float = 0.005
    ceiling: float = 0.97

    def bucket(self, state: CanonicalState) -> int:
        n = len(self.by_progress)
        turn = max(1, int(state.turn))
        return min(n - 1, turn - 1)

    def quit_hazard(self, turn: int) -> float:
        n = len(self.quit_by_progress)
        return float(self.quit_by_progress[min(n - 1, max(0, int(turn) - 1))])

    def value(self, state: CanonicalState, remaining_room: Optional[float] = None) -> float:
        base = self.by_progress[self.bucket(state)]
        if remaining_room is None:
            return min(self.ceiling, max(self.floor, base))
        # More remaining room for the counterparty means less pressure to close.
        logit = math.log(max(1e-6, base) / max(1e-6, 1.0 - base))
        logit += self.room_coefficient * float(remaining_room)
        value = 1.0 / (1.0 + math.exp(-logit))
        return min(self.ceiling, max(self.floor, value))


@dataclass
class ReservationPosterior:
    """Grid posterior over the counterparty's reservation ratio."""

    mass: List[float] = field(default_factory=lambda: [1.0 / GRID_SIZE] * GRID_SIZE)
    prior: List[float] = field(default_factory=lambda: [1.0 / GRID_SIZE] * GRID_SIZE)

    @classmethod
    def from_population(cls, samples: Sequence[float], bandwidth: float = 0.06) -> "ReservationPosterior":
        """Population prior over counterparty types, estimated from history."""
        if not samples:
            return cls()
        mass = []
        for x in GRID:
            acc = 0.0
            for s in samples:
                z = (x - float(s)) / bandwidth
                acc += math.exp(-0.5 * z * z)
            mass.append(acc)
        total = sum(mass) or 1.0
        mass = [m / total for m in mass]
        return cls(mass=list(mass), prior=list(mass))

    def _renormalize(self) -> None:
        total = sum(self.mass)
        if total <= 1e-12:
            self.mass = list(self.prior)
            return
        self.mass = [m / total for m in self.mass]

    def observe_accept(self, price_ratio: float) -> None:
        """Acceptance at ``p`` proves ``r <= p``."""
        self.mass = [m if x <= price_ratio else 0.0 for m, x in zip(self.mass, GRID)]
        self._renormalize()

    def observe_ask(self, ask_ratio: float, leak: float = 1e-4) -> None:
        """An ask ``a`` is strong evidence ``r <= a``: nobody asks below cost."""
        self.mass = [m if x <= ask_ratio else m * leak for m, x in zip(self.mass, GRID)]
        self._renormalize()

    def observe_refusal(self, price_ratio: float, willingness: float) -> None:
        """A refusal of ``p`` is *weak* evidence.

        ``P(not accept | r) = 1`` when ``r > p`` and ``1 - W`` otherwise.  Early
        in a negotiation ``W`` is small, so a refusal is almost uninformative --
        which is exactly what the logs show.  The likelihood ratio grows only as
        the deadline makes refusal costly.
        """
        keep = max(1e-3, 1.0 - float(willingness))
        self.mass = [m if x > price_ratio else m * keep for m, x in zip(self.mass, GRID)]
        self._renormalize()

    def cdf(self, price_ratio: float) -> float:
        return sum(m for m, x in zip(self.mass, GRID) if x <= price_ratio)

    def quantile(self, level: float) -> float:
        acc = 0.0
        for m, x in zip(self.mass, GRID):
            acc += m
            if acc >= level:
                return x
        return GRID[-1]

    def mean(self) -> float:
        return sum(m * x for m, x in zip(self.mass, GRID))

    def interval(self, level: float = 0.90) -> Tuple[float, float]:
        tail = (1.0 - level) / 2.0
        return self.quantile(tail), self.quantile(1.0 - tail)


@dataclass
class CalibrationTracker:
    """Reliability measured from realized prediction error, not assumed.

    ``reliability`` is the Brier skill of this belief's own past acceptance
    predictions against a moving base rate.  A belief that has not yet earned
    trust cannot claim it.
    """

    squared_error: float = 0.0
    base_squared_error: float = 0.0
    count: int = 0
    running_rate: float = 0.10

    def record(self, predicted: float, outcome: int) -> None:
        self.squared_error += (float(predicted) - outcome) ** 2
        self.base_squared_error += (self.running_rate - outcome) ** 2
        self.count += 1
        self.running_rate = 0.9 * self.running_rate + 0.1 * float(outcome)

    @property
    def reliability(self) -> float:
        if self.count < 2 or self.base_squared_error <= 1e-9:
            return 0.10
        skill = 1.0 - self.squared_error / self.base_squared_error
        confidence = 1.0 - math.exp(-self.count / 6.0)
        return max(0.05, min(0.95, confidence * max(0.0, skill)))


class FeasibilityWillingnessBelief:
    """Per-counterparty belief maintaining ``F`` and ``W`` separately."""

    def __init__(
        self,
        posterior: Optional[ReservationPosterior] = None,
        willingness: Optional[WillingnessModel] = None,
    ):
        self.posterior = posterior or ReservationPosterior()
        self.willingness = willingness or WillingnessModel()
        self.calibration = CalibrationTracker()
        self.min_observed_ask: Optional[float] = None
        self.last_ask: Optional[float] = None
        self.ask_concession: float = 0.0

    # ---- prediction -------------------------------------------------
    def remaining_room(self) -> Optional[float]:
        """Counterparty's own slack: current ask minus posterior lower bound."""
        if self.last_ask is None:
            return None
        return max(0.0, float(self.last_ask) - self.posterior.quantile(0.10))

    def p_accept(self, price_ratio: float, state: CanonicalState) -> float:
        feasible = self.posterior.cdf(price_ratio)
        willing = self.willingness.value(state, self.remaining_room())
        return max(0.0, min(1.0, feasible * willing))

    def diagnostics(self, price_ratio: float, state: CanonicalState) -> Dict[str, float]:
        low, high = self.posterior.interval()
        return {
            "feasibility": self.posterior.cdf(price_ratio),
            "willingness": self.willingness.value(state, self.remaining_room()),
            "reservation_p05": low,
            "reservation_p95": high,
            "reservation_interval_width": high - low,
            "reservation_upper_bound": self.min_observed_ask if self.min_observed_ask is not None else float("nan"),
            "measured_reliability": self.calibration.reliability,
            "remaining_room": self.remaining_room() if self.remaining_room() is not None else float("nan"),
        }

    # ---- update -----------------------------------------------------
    def observe(
        self,
        observation: NegotiationObservation,
        state: CanonicalState,
        tested_ratio: Optional[float],
        ask_ratio: Optional[float],
    ) -> None:
        willing = self.willingness.value(state, self.remaining_room())
        if observation.response_type == "accept" and tested_ratio is not None:
            self.calibration.record(self.p_accept(tested_ratio, state), 1)
            self.posterior.observe_accept(tested_ratio)
        elif observation.response_type in {"reject", "counter", "offer", "quit"} and tested_ratio is not None:
            self.calibration.record(self.p_accept(tested_ratio, state), 0)
            self.posterior.observe_refusal(tested_ratio, willing)
        if ask_ratio is not None:
            if self.last_ask is not None:
                self.ask_concession = 0.65 * self.ask_concession + 0.35 * (self.last_ask - ask_ratio)
            self.last_ask = ask_ratio
            self.min_observed_ask = (
                ask_ratio if self.min_observed_ask is None else min(self.min_observed_ask, ask_ratio)
            )
            self.posterior.observe_ask(ask_ratio)

    # ---- projection onto the shared schema --------------------------
    def project(self, belief: OpponentBelief) -> None:
        """Write the distribution onto ``PreferenceBelief`` without faking a point.

        ``reservation_ratio_mean`` is kept for backward compatibility, but the
        interval is the honest object and ``reliability`` is measured.
        """
        low, high = self.posterior.interval()
        preference = belief.preference
        preference.reservation_ratio_low = low
        preference.reservation_ratio_mean = self.posterior.mean()
        preference.reservation_ratio_high = high
        preference.reliability = self.calibration.reliability
        belief.response_policy.reliability = self.calibration.reliability


def fit_willingness(
    episodes: Iterable[Sequence[Tuple[int, float, int]]],
    posteriors: Iterable[Sequence[float]],
    buckets: int = 6,
) -> Tuple[float, ...]:
    """Maximum-likelihood ``W`` per progress bucket given feasibility ``F``.

    ``P(accept) = F * W`` with ``F`` supplied, so the MLE for a bucket is the
    ratio of observed acceptances to summed feasibility in that bucket.  No
    hidden opponent cost is used at any point.
    """
    num = [0.0] * buckets
    den = [0.0] * buckets
    for rows, feasibilities in zip(episodes, posteriors):
        for (turn, _price, outcome), feasible in zip(rows, feasibilities):
            b = min(buckets - 1, max(0, int(turn) - 1))
            num[b] += float(outcome)
            den[b] += float(feasible)
    return tuple(
        min(0.97, max(0.005, (num[b] + 0.5) / (den[b] + 2.0))) for b in range(buckets)
    )
