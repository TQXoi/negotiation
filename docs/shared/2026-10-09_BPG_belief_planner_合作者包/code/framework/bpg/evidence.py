"""Language evidence: the LLM reads a seller message, calibration turns it into a likelihood.

The split is deliberate.  Reading "that's below my cost" or "this is my final
price" is language understanding, which an LLM does well.  Turning several such
readings into a calibrated probability over the seller's reservation price is
aggregation, which LLMs measurably do badly (a directly prompted P(accept) was
3.4x over-confident).  So the LLM only emits discrete labels, and each label's
meaning is *measured*: on logged dialogues with known ``r`` we estimate
``P(label | how far the referenced price is from r)``, which, read as a function
of ``r``, is exactly the likelihood Bayes needs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .dialogue import Episode, SellerResponse
from .llm import parse_json_object
from .seller_model import GRID, TINY

OFFER_LABELS = ("below_cost", "too_low", "close", "acceptable", "not_mentioned")
FIRM_LABELS = ("final", "firm", "flexible", "neutral")
ACTIONS = ("accept", "counter", "reject", "walk")

#: Bins of ``d = (price the label refers to - r) / B``.
OFFER_EDGES = np.array([-np.inf, -0.30, -0.15, -0.08, -0.03, 0.0, 0.03, 0.08, 0.15, 0.30, np.inf])
FIRM_EDGES = np.array([-np.inf, 0.03, 0.08, 0.15, 0.30, 0.60, np.inf])
FLOOR_EDGES = np.concatenate([[-2.0], np.arange(-0.50, 1.5001, 0.05), [5.0]])

EXTRACTION_PROMPT = """You are analysing one message written by a SELLER in a price negotiation. Classify what the seller's words reveal. Do not negotiate.

Product: {title}
List price: ${list_price:.2f}
Buyer's current offer the seller is responding to: {offer}
Seller's own previous counter-offer: {prev_counter}
Seller's action in this message: {action}

Seller's message: "{talk}"

Return a JSON object with exactly these fields:
- "offer_assessment": how the seller characterises the buyer's current offer. One of
    "below_cost"    - says the offer is below their cost, would be a loss, or they cannot sell at that price at all;
    "too_low"       - says it is too low, without claiming a loss;
    "close"         - says it is close, nearly there, or they can almost do it;
    "acceptable"    - says it is acceptable or agrees to it;
    "not_mentioned" - does not evaluate the buyer's offer.
- "firmness": how firm the seller is about their own price. One of "final" (explicitly last/final/best price), "firm" (insists, signals little room), "flexible" (signals room to move), "neutral".
- "stated_floor": a number if the seller explicitly states the lowest price they can accept or their cost (NOT merely their counter-offer), otherwise null.
- "quote": the shortest phrase from the message that supports your labels.
Output only the JSON object."""


def _money(v: Optional[float]) -> str:
    return f"${v:.2f}" if v is not None else "none"


def _action_text(resp: SellerResponse) -> str:
    if resp.action == "counter":
        return f"counter-offer at {_money(resp.price)}"
    if resp.action == "accept":
        return "accepts the buyer's offer"
    if resp.action == "walk":
        return "quits the negotiation"
    return "rejects the offer without a counter-offer"


def extraction_prompt(resp: SellerResponse, ep: Episode) -> str:
    return EXTRACTION_PROMPT.format(
        title=ep.title[:160], list_price=ep.list_price, offer=_money(resp.buyer_offer),
        prev_counter=_money(resp.prev_counter), action=_action_text(resp),
        talk=resp.talk.replace('"', "'")[:800],
    )


@dataclass
class LanguageEvidence:
    offer_assessment: str = "not_mentioned"
    firmness: str = "neutral"
    stated_floor: Optional[float] = None
    quote: str = ""
    parsed: bool = False

    @classmethod
    def from_text(cls, text: str) -> "LanguageEvidence":
        blob = parse_json_object(text) or {}
        oa = str(blob.get("offer_assessment", "")).strip().lower()
        fm = str(blob.get("firmness", "")).strip().lower()
        floor = blob.get("stated_floor")
        try:
            floor = float(str(floor).replace("$", "").replace(",", "")) if floor not in (None, "", "null") else None
        except ValueError:
            floor = None
        return cls(
            offer_assessment=oa if oa in OFFER_LABELS else "not_mentioned",
            firmness=fm if fm in FIRM_LABELS else "neutral",
            stated_floor=floor if (floor is not None and floor > 0) else None,
            quote=str(blob.get("quote", ""))[:200],
            parsed=bool(blob),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"offer_assessment": self.offer_assessment, "firmness": self.firmness,
                "stated_floor": self.stated_floor, "quote": self.quote}


def _bin(edges: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)


class LanguageEvidenceModel:
    """Calibrated ``P(label | d)`` tables; see module docstring."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.offer_table: Optional[np.ndarray] = None   # [action, d-bin, label]
        self.firm_table: Optional[np.ndarray] = None    # [d-bin, label]
        self.floor_density: Optional[np.ndarray] = None
        self.meta: Dict[str, Any] = {}

    def fit(self, rows: Iterable[Tuple[SellerResponse, Episode, LanguageEvidence]]) -> "LanguageEvidenceModel":
        offer = np.zeros((len(ACTIONS), len(OFFER_EDGES) - 1, len(OFFER_LABELS)))
        firm = np.zeros((len(FIRM_EDGES) - 1, len(FIRM_LABELS)))
        floors: List[float] = []
        n = 0
        for resp, ep, ev in rows:
            if ep.seller_reservation is None:
                continue
            n += 1
            b, r = ep.budget, ep.seller_reservation / ep.budget
            if resp.buyer_offer is not None:
                k = int(_bin(OFFER_EDGES, np.array([resp.buyer_offer / b - r]))[0])
                offer[ACTIONS.index(resp.action), k, OFFER_LABELS.index(ev.offer_assessment)] += 1
            if resp.action == "counter" and resp.price is not None:
                k = int(_bin(FIRM_EDGES, np.array([resp.price / b - r]))[0])
                firm[k, FIRM_LABELS.index(ev.firmness)] += 1
            if ev.stated_floor is not None:
                floors.append(ev.stated_floor / b - r)
        # Shrink each action's table toward the action-pooled table, so sparse
        # cells (e.g. accept below cost) borrow strength instead of going flat.
        pooled = offer.sum(axis=0, keepdims=True)
        pooled = (pooled + self.alpha) / (pooled + self.alpha).sum(axis=2, keepdims=True)
        self.offer_table = (offer + 5.0 * pooled) / (offer + 5.0 * pooled).sum(axis=2, keepdims=True)
        self.firm_table = (firm + self.alpha) / (firm + self.alpha).sum(axis=1, keepdims=True)
        counts, _ = np.histogram(np.clip(floors, FLOOR_EDGES[0], FLOOR_EDGES[-1] - 1e-9), bins=FLOOR_EDGES)
        probs = (counts + 0.5) / (counts.sum() + 0.5 * len(counts))
        self.floor_density = probs / np.diff(FLOOR_EDGES)
        self.meta = {"rows": n, "floors": len(floors),
                     "offer_counts": offer.sum(axis=(0, 1)).tolist(),
                     "firm_counts": firm.sum(axis=0).tolist()}
        return self

    def log_likelihood(self, resp: SellerResponse, ep: Episode, ev: LanguageEvidence,
                       r: np.ndarray = GRID, use: Sequence[str] = ("offer", "firm", "floor")) -> np.ndarray:
        b = ep.budget
        ll = np.zeros_like(r)
        if "offer" in use and resp.buyer_offer is not None:
            k = _bin(OFFER_EDGES, resp.buyer_offer / b - r)
            ll += np.log(self.offer_table[ACTIONS.index(resp.action), k, OFFER_LABELS.index(ev.offer_assessment)])
        if "firm" in use and resp.action == "counter" and resp.price is not None:
            k = _bin(FIRM_EDGES, resp.price / b - r)
            ll += np.log(self.firm_table[k, FIRM_LABELS.index(ev.firmness)])
        if "floor" in use and ev.stated_floor is not None:
            k = _bin(FLOOR_EDGES, ev.stated_floor / b - r)
            ll += np.log(np.maximum(self.floor_density[k], TINY))
        return ll

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "schema_version": "bpg_language_evidence_v1",
            "offer_table": self.offer_table.tolist(), "firm_table": self.firm_table.tolist(),
            "floor_density": self.floor_density.tolist(), "meta": self.meta,
        }))

    @classmethod
    def load(cls, path: str | Path) -> "LanguageEvidenceModel":
        blob = json.loads(Path(path).read_text())
        if blob.get("schema_version") != "bpg_language_evidence_v1":
            raise ValueError(f"unexpected schema {blob.get('schema_version')!r}")
        m = cls()
        m.offer_table = np.asarray(blob["offer_table"])
        m.firm_table = np.asarray(blob["firm_table"])
        m.floor_density = np.asarray(blob["floor_density"])
        m.meta = blob["meta"]
        return m


# ---------------------------------------------------------------------------
# Supervised probe: an LLM fine-tuned to read "is the offer above the seller's
# floor?" from the seller's reply.  Same inputs the zero-shot extractor sees;
# the label comes from the true cost on fit-pool items.  Its probability enters
# the belief exactly like the TF-IDF probe: a factor on {r < x} vs {r >= x}.
# ---------------------------------------------------------------------------

PROBE_PROMPT = """You are analysing one message written by a SELLER in a price negotiation.
Product: {title}
List price: ${list_price:.2f}
Round {round} of {max_turns}
Buyer's current offer the seller is responding to: {offer}
Seller's own previous counter-offer: {prev_counter}
Seller's action in this message: {action}

Seller's message: "{talk}"

Judging only from what the seller said and did, is the buyer's current offer above or below the seller's private cost? Answer with one word: above or below."""


def probe_prompt(resp: SellerResponse, ep: Episode) -> str:
    return PROBE_PROMPT.format(
        title=ep.title[:160], list_price=ep.list_price, round=resp.round, max_turns=ep.max_turns,
        offer=_money(resp.buyer_offer), prev_counter=_money(resp.prev_counter), action=_action_text(resp),
        talk=resp.talk.replace('"', "'")[:800],
    )


def probe_log_likelihood(q: float, x: float, base_rate: float, r: np.ndarray = GRID) -> np.ndarray:
    """Likelihood factor of a probe output ``q = P(x >= r | text)`` on the r grid."""
    q = min(max(q, 1e-3), 1 - 1e-3)
    return np.where(r <= x, np.log(q / base_rate), np.log((1 - q) / (1 - base_rate)))
