"""The seller's measured response as a function of our own concession step.

Why this replaces the earlier margin-indexed table
--------------------------------------------------
The first version of this surface was indexed by how far our offer sat *above the
seller's cost*.  It was mis-specified, and the first live V12 run showed it
plainly: 14 of the 15 mutual-interest walk-aways happened with our last offer
already **above** the seller's cost, and 32.9% of consecutive offers were
bit-identical.  One episode offered 0.347 of budget four times unchanged against a
cost of 0.250 -- comfortably profitable for the seller -- and was still walked on.

The seller exits on *absence of movement*.  That is the same mechanism iteration 1
found when V7 held its ceiling flat, and the earlier action-conditional response
model had it too (fitted coefficient -0.415 on the concession step for quit); it
was lost when the table was re-cut by margin.

Re-measured over 14,396 ``(our offer, the reply it drew)`` events that have a
previous own offer, conditional on being at or above the seller's cost:

    step = 0           n=  259   accept 0.564   walk 0.077
    step < 0.25%       n=  427   accept 0.487   walk 0.077
    step 0.25-1.5%     n= 2456   accept 0.413   walk 0.054
    step 1.5-5%        n= 2017   accept 0.350   walk 0.016
    step 5-11%         n= 3287   accept 0.210   walk 0.006
    step > 11%         n= 1867   accept 0.167   walk 0.004

so a small step raises acceptance *and* the exit hazard together -- holding still
is the most likely to be accepted and the most likely to be walked away from.
That trade-off is what makes this a stopping problem rather than a schedule.

Below cost, acceptance stays exactly 0 (0 of 6,094) and the exit hazard is 0 in
rounds 1-2, 0.02-0.20 in rounds 3-4, and 0.40-0.92 in rounds 5-6, so early probes
under the cost remain free and late ones are fatal.

Corrected policy-class values on this surface, over the 880 mutual-interest
scenarios of the 930-item split:

    best single concession ramp                       0.5337
    V11c, V10, V5.9 replayed                   0.4527 / 0.4336 / 0.4627
    oracle knowing the cost, DP over (turn, last)     0.8883
    paper's reported RLVR-trained result              0.7664
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np

DEFAULT_SURFACE = Path(__file__).resolve().parents[1] / "checkpoints" / "simple" / "step_response_surface_v1.npz"

#: Same override as ``framework.reservation_belief``: a holdout must be scored with a
#: surface fitted on its own complement.
ARTIFACTS_DIR_ENV = "NEGOTIATION_ARTIFACTS_DIR"


class StepResponseSurface:
    """``P(accept)`` and ``P(walk)`` indexed by turn, step bucket, and above-cost."""

    def __init__(self, path: str | Path | None = None):
        if path is None:
            override = os.environ.get(ARTIFACTS_DIR_ENV)
            candidate = Path(override) / DEFAULT_SURFACE.name if override else None
            path = candidate if (candidate and candidate.exists()) else DEFAULT_SURFACE
        blob = np.load(Path(path), allow_pickle=True)
        schema = str(blob["schema_version"]) if "schema_version" in blob else ""
        if "step_response_surface_v1" not in schema:
            raise ValueError(f"unexpected surface schema: {schema!r}")
        self.W = np.asarray(blob["W"], dtype=float)      # (turns, step buckets, above)
        self.H = np.asarray(blob["H"], dtype=float)
        self.step_edges = np.asarray(blob["step_edges"], dtype=float)
        self.turns = self.W.shape[0]

    def step_bucket(self, step: float) -> int:
        n = self.W.shape[1]
        for k in range(n):
            if self.step_edges[k] <= step < self.step_edges[k + 1]:
                return k
        return n - 1

    def _turn_index(self, turn: int, max_turns: int) -> int:
        if max_turns == self.turns:
            index = turn - 1
        else:
            index = int(round((turn - 1) / max(1, max_turns - 1) * (self.turns - 1)))
        return min(max(index, 0), self.turns - 1)

    def probabilities(self, turn: int, max_turns: int, step: float, above_cost: bool) -> Tuple[float, float]:
        """``(P(accept), P(walk))`` for one offer."""
        t = self._turn_index(turn, max_turns)
        s = self.step_bucket(float(step))
        a = 1 if above_cost else 0
        return float(self.W[t, s, a]), float(self.H[t, s, a])
