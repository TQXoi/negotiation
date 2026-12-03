"""A posterior over *who the counterparty is*, for environments where the
reservation value is common knowledge.

Why the latent variable changes
-------------------------------
The Simple_Env framework put a posterior on the counterparty's reservation value,
because that was the unknown that mattered: 880 distinct costs, hidden, and an
oracle that knew them scored 0.8883 against 0.5337 for the best possible fixed
concession ramp.

NegotiationArena's buy/sell setting has no such unknown.
``run_opponent_simulation_setting.py`` hard-codes ``buyer reward = 63 - deal
price; seller reward = deal price - 43``, so both reservation values are constants
of the benchmark and the same in every episode.  Measured over its 306 logged
episodes: exactly **one** distinct ``(cap, reservation)`` pair, against 880 in
Simple_Env.  Porting a cost posterior there would test a mechanism with nothing to
infer.

What Arena does vary is *who is on the other side*: six author personas
(``cunning``, ``desperate``, ``rational``, ``tit_for_tat``, ``fairness``,
``emotional``) plus the authors' ``strategic_brainstorming`` acting policy, and a
preference-switch mechanism that makes the opponent non-stationary mid-run.

So the latent variable becomes the counterparty's **type**, and the structure of
the framework is unchanged: a posterior over a latent, updated from the
counterparty's language, feeding optimal stopping over ``(turn, our last offer)``
against a measured response surface.  The surface is now indexed by type instead
of by above/below-reservation, and the above/below term becomes *exact* because the
reservation value is known.

This also buys a test Simple_Env cannot provide.  A preference switch is a
distribution shift at a known moment; a belief that updates should detect it and
change behaviour, and a fixed concession curve cannot.  That is direct evidence for
the value of a belief under non-stationarity, in the same environment as a
published inference-time-scaling baseline.

Labels are verifiable, which is what made the Simple_Env components trustworthy:
we set the opponent's persona, so the type classifier has ground truth and its
calibration is measurable rather than asserted.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The six personas released by the Opponent Simulation authors, plus the acting
#: policy their main setting uses for both players.  ``strategic_brainstorming`` is
#: last so it can serve as the reference type.
DEFAULT_TYPES: Tuple[str, ...] = (
    "cunning", "desperate", "rational", "tit_for_tat", "fairness", "emotional",
    "strategic_brainstorming",
)
#: Bands of ``our price - their reservation``, as a fraction of our own cap.
#:
#: Arena prices are integers and the whole zone of agreement is 20 units wide
#: (reservation 43, cap 63), so the first few bands are **one unit each**.  That
#: granularity is not cosmetic: pooling "exactly at the reservation value" with "one
#: unit above it" reported acceptance 0.124 for both, while the direct measurement at
#: margin exactly 0 is **0.050** overall and **0.000** in rounds 1-2 (n=67).  A DP fed
#: the pooled number planned to sit at the reservation value for eight turns.
#:
#: The band structure itself was chosen by measurement, and it is the opposite of what
#: Simple_Env needed: here acceptance rises steeply with margin and our concession
#: *step* does not move it once margin is fixed, whereas in Simple_Env acceptance fell
#: with margin and the step drove the exit hazard.  Arena's opponent never walks away
#: (``P(walk)`` 0.000 for every type), so that mechanism is absent.
MARGIN_EDGES: Tuple[float, ...] = (-1e9, 0.0, 0.008, 0.024, 0.040, 0.087, 1e9)
_DIGITS_RE = re.compile(r"[0-9][0-9,\.]*")


def margin_band(margin: float, edges: Sequence[float] = MARGIN_EDGES) -> int:
    """Which band ``our price - their reservation`` falls in, as a fraction of cap."""
    for k in range(len(edges) - 1):
        if edges[k] <= margin < edges[k + 1]:
            return k
    return len(edges) - 2


class PersonaClassifier:
    """``P(type | what the counterparty just said)``.

    Fitted the same way as the Simple_Env probe, and for the same reasons: digits
    are masked because a price identifies an episode rather than a personality, and
    folds are grouped so the same opponent run cannot appear on both sides of a
    split.  Persona is the grouping unit here only if there are many runs per
    persona; otherwise group by run.
    """

    def __init__(self, path: str | Path):
        blob = pickle.loads(Path(path).read_bytes())
        if blob.get("schema_version") != "persona_classifier_v1":
            raise ValueError(f"unexpected classifier schema: {blob.get('schema_version')!r}")
        self.vectorizer = blob["vectorizer"]
        self.model = blob["model"]
        self.types: Tuple[str, ...] = tuple(blob["types"])
        self.mask_digits = bool(blob.get("mask_digits", True))
        self.metadata = {k: blob[k] for k in
                         ("n_messages", "n_runs", "grouping", "grouped_cv_accuracy",
                          "grouped_cv_logloss", "chance_accuracy") if k in blob}

    def predict(self, text: str) -> np.ndarray:
        """Probabilities in ``self.types`` order; uniform when there is no text."""
        raw = str(text or "")
        if not raw.strip():
            return np.full(len(self.types), 1.0 / len(self.types))
        if self.mask_digits:
            raw = _DIGITS_RE.sub(" NUM ", raw)
        probs = self.model.predict_proba(self.vectorizer.transform([raw]))[0]
        order = list(self.model.classes_)
        out = np.full(len(self.types), 1e-6)
        for index, label in enumerate(order):
            if label in self.types:
                out[self.types.index(label)] = probs[index]
        return out / out.sum()


class PersonaResponseSurface:
    """``P(accept)`` and ``P(walk)`` indexed by ``(turn, margin band, type)``.

    The margin is exact, because the counterparty's reservation value is a constant
    of the benchmark rather than something to be inferred.  The latent left over is
    the type, and it matters: pooled over the +1..6 margin bands, acceptance runs
    from 0.214 (``cunning``) to 0.700 (``rational``).
    """

    def __init__(self, path: str | Path):
        blob = np.load(Path(path), allow_pickle=True)
        schema = str(blob["schema_version"]) if "schema_version" in blob else ""
        if "persona_response_surface_v2" not in schema:
            raise ValueError(f"unexpected surface schema: {schema!r}")
        self.W = np.asarray(blob["W"], dtype=float)      # (turns, margin bands, types)
        self.H = np.asarray(blob["H"], dtype=float)
        self.N = np.asarray(blob["N"], dtype=float)
        self.margin_edges = tuple(float(x) for x in blob["margin_edges"])
        self.types: Tuple[str, ...] = tuple(str(x) for x in blob["types"])
        self.turns = int(self.W.shape[0])

    def turn_index(self, turn: int, max_turns: int) -> int:
        if max_turns == self.turns:
            index = turn - 1
        else:
            index = int(round((turn - 1) / max(1, max_turns - 1) * (self.turns - 1)))
        return min(max(index, 0), self.turns - 1)

    def marginal(self, posterior: np.ndarray, turn: int, max_turns: int,
                 margin: float) -> Tuple[float, float]:
        """Type-marginalised ``(P(accept), P(walk))`` for one candidate offer."""
        t = self.turn_index(turn, max_turns)
        b = margin_band(margin, self.margin_edges)
        weights = np.asarray(posterior, dtype=float)
        weights = weights / max(1e-12, weights.sum())
        return float(weights @ self.W[t, b]), float(weights @ self.H[t, b])


@dataclass
class PersonaBelief:
    """Categorical posterior over the counterparty's type.

    Two independent factors per observation, mirroring the Simple_Env belief:

    * what they *said*, through ``PersonaClassifier``, applied as probabilistic
      evidence against the prior mix rather than as a hard label;
    * what they *did*, through the type-conditional surface: an offer that was not
      accepted has likelihood ``1 - W[type]``, and one that drew a walk-away has
      likelihood ``H[type]``.

    The behavioural factor is the part a text-only classifier cannot supply, and it
    is what should detect a mid-run preference switch even when the wording does not
    change.
    """

    types: Tuple[str, ...] = DEFAULT_TYPES
    log_posterior: np.ndarray = field(default=None)  # type: ignore[assignment]
    classifier: Optional[PersonaClassifier] = None
    surface: Optional[PersonaResponseSurface] = None
    #: Likelihood exponent.  1.0 is the tuned value in Simple_Env; lowering it there
    #: was significantly harmful once the prior was honest, so it stays at 1.0 until
    #: an Arena measurement says otherwise.
    temperature: float = 1.0
    observations: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.log_posterior is None:
            self.log_posterior = np.full(len(self.types), -np.log(len(self.types)))

    @property
    def posterior(self) -> np.ndarray:
        shifted = self.log_posterior - np.max(self.log_posterior)
        p = np.exp(shifted)
        total = p.sum()
        return p / total if total > 1e-300 else np.full_like(p, 1.0 / len(p))

    def update(self, *, opponent_text: str = "", reply: str = "", turn: int = 1,
               max_turns: int = 10, our_margin: float = 0.0) -> Dict[str, Any]:
        record: Dict[str, Any] = {"turn": turn, "reply": reply, "margin": our_margin}
        logl = np.zeros(len(self.types))

        if self.classifier is not None and str(opponent_text or "").strip():
            probs = self.classifier.predict(opponent_text)
            uniform = 1.0 / len(self.types)
            logl = logl + np.log(np.maximum(probs, 1e-9) / uniform)
            record["classifier"] = {t: round(float(p), 4) for t, p in zip(self.types, probs)}

        if self.surface is not None and reply:
            t = self.surface.turn_index(turn, max_turns)
            b = margin_band(our_margin, self.surface.margin_edges)
            w = np.clip(self.surface.W[t, b], 1e-6, 1 - 1e-6)
            h = np.clip(self.surface.H[t, b], 1e-6, 1 - 1e-6)
            verb = reply.lower()
            if verb == "accept":
                logl = logl + np.log(w)
            elif verb in {"walk_away", "withdraw", "quit"}:
                logl = logl + np.log(h)
            else:
                logl = logl + np.log(np.maximum(1e-6, 1.0 - w - h))
            record["behaviour_used"] = True

        self.log_posterior = self.log_posterior + self.temperature * logl
        if not np.isfinite(self.log_posterior).any():
            self.log_posterior = np.full(len(self.types), -np.log(len(self.types)))
        self.observations.append(record)
        return record

    def summary(self) -> Dict[str, Any]:
        post = self.posterior
        order = np.argsort(post)[::-1]
        entropy = float(-(post * np.log(np.maximum(post, 1e-12))).sum())
        return {
            "top": self.types[int(order[0])],
            "top_p": float(post[int(order[0])]),
            "entropy_bits": entropy / np.log(2.0),
            "posterior": {t: round(float(p), 4) for t, p in zip(self.types, post)},
            "n_observations": len(self.observations),
        }


class PersonaDPPlanner:
    """Optimal stopping over ``(turn, our last offer)`` with the type marginalised.

    Same recursion as ``framework/belief_dp_planner.BeliefDPPlanner`` -- the second
    state dimension is the part that mattered in Simple_Env, where adding it moved
    reward from 0.5322 to 0.7487 with the belief unchanged -- but the acceptance
    probability is now a posterior-weighted average across types rather than a
    posterior mass over feasible prices.
    """

    def __init__(self, surface: PersonaResponseSurface, levels: Sequence[float],
                 reservation_ratio: float):
        self.surface = surface
        self.levels = np.asarray(levels, dtype=float)
        self.reservation_ratio = float(reservation_ratio)

    def _tables(self, posterior: np.ndarray, turn: int, max_turns: int):
        """``(P(accept), P(walk))`` per destination level, broadcast over origins.

        Acceptance depends on the level we land on, not on where we came from --
        measured: within a margin band, our concession step does not move it.  So the
        tables are one-dimensional in the destination and the origin only constrains
        which destinations are legal.
        """
        bands = np.array([margin_band(float(level) - self.reservation_ratio,
                                      self.surface.margin_edges) for level in self.levels])
        t = self.surface.turn_index(turn, max_turns)
        weights = np.asarray(posterior, dtype=float)
        weights = weights / max(1e-12, weights.sum())
        pa = (self.surface.W[t] @ weights)[bands]
        ph = (self.surface.H[t] @ weights)[bands]
        return pa[None, :], ph[None, :]

    def plan(self, posterior: np.ndarray, turn: int, max_turns: int,
             last_level: Optional[float], outside: float = 0.0):
        """Return ``(best next level, continuation value, its value)``."""
        n = len(self.levels)
        denom = max(1e-9, 1.0 - self.reservation_ratio)
        utility = np.clip((1.0 - self.levels) / denom, -1.0, 1.0)
        allowed = np.triu(np.ones((n, n), dtype=bool))
        V = np.full((max_turns + 2, n), outside, dtype=float)
        for t in range(max_turns, turn - 1, -1):
            pa, ph = self._tables(posterior, t, max_turns)
            nxt = V[t + 1][None, :] if t < max_turns else np.full((1, n), outside)
            value = pa * utility[None, :] + (1.0 - pa) * ((1.0 - ph) * nxt + ph * outside)
            V[t] = np.maximum(np.where(allowed, value, -np.inf).max(axis=1), outside)
        i0 = 0 if last_level is None else min(int(np.searchsorted(self.levels, last_level - 1e-9)), n - 1)
        pa, ph = self._tables(posterior, turn, max_turns)
        nxt = V[turn + 1] if turn < max_turns else np.full(n, outside)
        value = pa[0] * utility + (1.0 - pa[0]) * ((1.0 - ph[0]) * nxt + ph[0] * outside)
        value[:i0] = -np.inf
        j = int(np.argmax(value))
        continuation = float(V[turn + 1, i0]) if turn < max_turns else outside
        return float(self.levels[j]), continuation, float(value[j])
