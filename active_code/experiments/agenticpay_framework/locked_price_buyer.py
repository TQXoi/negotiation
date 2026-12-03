"""AgenticPay buyer with a hard action lock on the price.

Why a lock, and why implemented as a rewrite
--------------------------------------------
Every AgenticPay buyer in this project so far -- including the framework variants --
lets the language model choose the number.  ``NativeBuyerNaturalizer`` wraps the
upstream ``BuyerAgent`` and appends format instructions to its prompt; it does not
override the price.  In Simple_Env, taking that choice away from the generator was
the single largest effect measured: free-text buyers settled at a bargained ratio of
0.086-0.127 with a median of exactly 0, while locking the price to a planner's choice
put the same model at 0.61-0.79.

The lock here is applied as a **rewrite of the emitted message** rather than a
from-scratch render.  AgenticPay spans eight task families whose envelopes differ
(price tags, ``<contract>`` JSON, per-seller threads, "I choose Seller N"), and the
upstream agent already produces a valid envelope for each.  Rewriting only the number
keeps format correctness free and confines this class to the decision it is meant to
own.  If the rewrite cannot find a number to replace, the native output is passed
through untouched and the event is counted -- silently emitting an unlocked price
would make the arm uninterpretable.

The policy, and why it is this shape
------------------------------------
Measured on 1,235 canonical episodes / 3,505 offer-reply pairs from real AgenticPay
logs (``tools/agenticpay_to_canonical.py`` + ``tools/measure_negotiation_surface.py``):

* ``P(walk)`` is **0.000** in every cell -- the seller never abandons the
  negotiation, so patience costs nothing but the round discount (γ = 0.99);
* acceptance **falls** with how far above the seller's reservation value we offer
  (0.481 at +0-2% of cap, down to 0.124 at +12-25%), so there is nothing to buy by
  offering more than necessary;
* acceptance **rises** with our own concession step (0.291 when holding, 0.585 at a
  5-11% step), the opposite of Simple_Env -- so visible movement is worth making;
* the reservation ratio is nearly constant (p10 0.567, median 0.869, p90 0.900), and a
  fitted prior is *worse* than a constant (CV R² = −0.168).  There is almost nothing
  to infer, so the policy targets a fraction of our own cap rather than a posterior.

Hence three parameters: where to open, where to end up, and how convex the path is.
They are deliberately few because they are meant to be **trained against the official
BuyerScore**, which the environment computes and which cannot be re-derived from the
task summary fields -- 549 agreed records match ``γ^R·(20 + 80·u_b)`` only 14.9% of
the time, because the official score aggregates over sub-negotiations.  A small policy
optimised against the environment's own number needs no such decomposition.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

_PRICE_TAG_RE = re.compile(r"(###\s*BUYER_PRICE\(\s*\$?)([0-9]+(?:\.[0-9]+)?)(\s*\)\s*###)")
_CONTRACT_RE = re.compile(r"(<contract>\s*)(\{.*?\})(\s*</contract>)", re.DOTALL)
_SELLER_PRICE_RE = re.compile(r"###\s*SELLER_PRICE\(\s*\$?([0-9]+(?:\.[0-9]+)?)\s*\)\s*###")


@dataclass(frozen=True)
class ConcessionPolicy:
    """A strictly advancing ramp: where to start, how big each step is, where to stop.

    Four parameters, all fractions of the buyer's own cap except ``step``, which is a
    stride.  They are few on purpose -- they are meant to be trained against the
    official BuyerScore, which the environment computes and which cannot be
    re-derived from the task summary fields (549 agreed records match
    ``γ^R·(20 + 80·u_b)`` only 14.9% of the time, because the official score
    aggregates over sub-negotiations).

    Why *strictly advancing*, with a floor on the stride.  AgenticPay has exactly one
    trap, and it is narrow.  A deal struck below the selected seller's floor is scored
    ``-Fb*(1 - γ^R)`` -- about -0.3 where the same episode would otherwise earn ~95 --
    and sellers do accept such offers, but only just below the floor.  Measured over
    831 below-floor offers:

        within 2% of cap below the floor   n=167   accepted 0.2695
        2-5% below                         n=234   accepted 0.0000
        5-10% below                        n=188   accepted 0.0000
        10-20% below                       n=213   accepted 0.0000
        more than 20% below                n= 78   accepted 0.0000

    Standing anywhere except that band is free, so the risk is governed by *how many
    rounds are spent in it*.  Since the floor is unknown, the band cannot be avoided
    by choosing levels -- but advancing every round bounds the exposure to a single
    round per episode instead of one per round, and a stride wider than the band means
    the ramp usually steps over it entirely.

    Everything else about the shape follows from two more measurements: ``P(walk)`` is
    0.000 in every cell, so waiting costs only the γ = 0.99 round discount; and
    acceptance falls with how far above the floor we offer (0.481 at +0-2% of cap down
    to 0.124 at +12-25%), so there is nothing to buy by overshooting.  Hence: start
    below the floor distribution, walk up in strides, stop just above its top.
    """

    #: Opening level.  Below the 10th percentile of the measured floor distribution
    #: (``min/cap``: p10 0.772, median 0.805, p90 0.899, range 0.533-0.924).
    open: float = 0.60
    #: Stride per round.  Must exceed the 2%-of-cap danger band; 0.035 leaves margin.
    step: float = 0.035
    #: Terminal level.  Must clear the top of the floor distribution or the ramp never
    #: crosses it: a single offer at 0.86 of cap clears the floor in only 55.8% of
    #: scenarios, at 0.95 in all of them.
    end: float = 0.95
    #: Accept the seller's standing ask at or below this fraction of cap.  Accepting can
    #: never void a deal -- the ask is the seller's own proposal, hence at or above its
    #: floor -- so this is purely a question of whether waiting can do better.
    accept_at: float = 0.92

    def level(self, round_index: int, max_rounds: int) -> float:
        del max_rounds  # the ramp is indexed by absolute round, not by progress
        return min(self.end, self.open + max(0, int(round_index) - 1) * self.step)

    @classmethod
    def from_env(cls) -> "ConcessionPolicy":
        """Load from ``AGENTICPAY_POLICY_JSON`` so a search can vary it per run."""
        import os
        from pathlib import Path

        raw = os.environ.get("AGENTICPAY_POLICY_JSON")
        if not raw:
            return cls()
        blob = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).exists() else json.loads(raw)
        return cls(**{k: float(v) for k, v in blob.items() if k in cls.__dataclass_fields__})


class LockedPriceBuyerAgent:
    """Delegate the message to the native buyer, then overwrite the number.

    Deliberately not a subclass of the upstream ``BuyerAgent``: it holds one and
    forwards everything it does not own, so upstream changes to prompting or to the
    per-family envelope do not have to be mirrored here.
    """

    def __init__(self, inner: Any, buyer_max_price: Optional[float],
                 policy: Optional[ConcessionPolicy] = None,
                 max_rounds_hint: int = 8):
        self.inner = inner
        self.buyer_max_price = float(buyer_max_price) if buyer_max_price else None
        self.policy = policy or ConcessionPolicy.from_env()
        self.max_rounds_hint = int(max_rounds_hint)
        self.last_offer: Optional[float] = None
        self.audit: Dict[str, int] = {"locked": 0, "passthrough_no_number": 0,
                                      "accepted_ask": 0, "rounds": 0}
        self.trace: List[Dict[str, Any]] = []

    # -- forwarding ------------------------------------------------------------
    def __getattr__(self, item: str) -> Any:
        return getattr(self.__dict__["inner"], item)

    def initialize(self, context: Dict[str, Any]) -> None:
        self.inner.initialize(context)

    # -- the decision this class owns -----------------------------------------
    def _round_index(self, current_state: Dict[str, Any]) -> int:
        for key in ("current_round", "round", "round_index"):
            value = current_state.get(key)
            if isinstance(value, (int, float)):
                return max(1, int(value))
        return len(self.trace) + 1

    def _max_rounds(self, current_state: Dict[str, Any]) -> int:
        for key in ("max_rounds", "total_rounds", "num_rounds"):
            value = current_state.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return int(value)
        return self.max_rounds_hint

    @staticmethod
    def _seller_ask(text: str) -> Optional[float]:
        asks = [float(m) for m in _SELLER_PRICE_RE.findall(text or "")]
        return min(asks) if asks else None

    def _target_price(self, current_state: Dict[str, Any],
                      conversation_history: List[Dict[str, Any]]) -> Optional[float]:
        if not self.buyer_max_price:
            return None
        cap = self.buyer_max_price
        round_index = self._round_index(current_state)
        max_rounds = self._max_rounds(current_state)

        #: The lowest standing ask across sellers, if any has named one.  Accepting it
        #: beats continuing once it is already inside the target band, because there is
        #: no walk-away risk to hedge against -- only the round discount.
        blob = " ".join(str(turn.get("content") or turn.get("message") or "")
                        for turn in (conversation_history or []))
        ask = self._seller_ask(blob)
        target = self.policy.level(round_index, max_rounds) * cap
        if ask is not None and ask <= self.policy.accept_at * cap:
            self.audit["accepted_ask"] += 1
            target = min(target, ask)
        #: Monotone: retreating from our own offer was measured to collapse acceptance
        #: in Simple_Env (0.688 -> 0.014) and is never useful here either.
        if self.last_offer is not None:
            target = max(target, self.last_offer)
        if ask is not None:
            target = min(target, ask)
        return max(0.01, min(cap, round(target, 2)))

    def _rewrite(self, text: str, price: float) -> tuple[str, bool]:
        """Replace the emitted number with ``price`` in whichever encoding is used."""
        changed = False

        def sub_tag(match: re.Match) -> str:
            nonlocal changed
            changed = True
            return f"{match.group(1)}{price:g}{match.group(3)}"

        out = _PRICE_TAG_RE.sub(sub_tag, text or "")

        def sub_contract(match: re.Match) -> str:
            nonlocal changed
            try:
                blob = json.loads(match.group(2))
            except json.JSONDecodeError:
                return match.group(0)
            if "price" not in blob:
                return match.group(0)
            blob["price"] = price
            changed = True
            return f"{match.group(1)}{json.dumps(blob, ensure_ascii=False, indent=2)}{match.group(3)}"

        out = _CONTRACT_RE.sub(sub_contract, out)
        return out, changed

    def respond(self, conversation_history: List[Dict[str, Any]],
                current_state: Dict[str, Any]) -> str:
        native = self.inner.respond(conversation_history, current_state)
        self.audit["rounds"] += 1
        price = self._target_price(current_state, conversation_history)
        if price is None:
            return native
        out, changed = self._rewrite(native, price)
        if changed:
            self.last_offer = price
            self.audit["locked"] += 1
        else:
            #: No number to replace.  Passing the native text through keeps the episode
            #: valid, but the price for that turn is the model's, so it is counted and
            #: must be reported rather than assumed negligible.
            self.audit["passthrough_no_number"] += 1
        self.trace.append({
            "round": self._round_index(current_state),
            "target_price": price,
            "locked": changed,
            "policy": {"open": self.policy.open, "step": self.policy.step,
                       "end": self.policy.end, "accept_at": self.policy.accept_at},
        })
        return out


def wrap_native_buyer(inner: Any, buyer_max_price: Optional[float],
                      policy: Optional[ConcessionPolicy] = None) -> LockedPriceBuyerAgent:
    return LockedPriceBuyerAgent(inner=inner, buyer_max_price=buyer_max_price, policy=policy)


class FloorProbeGate:
    """Refuse to stand in the one band where a deal can be voided.

    The measured trap, over 831 below-floor offers in real AgenticPay logs::

        within 2% of cap below the floor   n=167   accepted 0.2695
        2-5% below                         n=234   accepted 0.0000
        5-10% below                        n=188   accepted 0.0000
        10-20% below                       n=213   accepted 0.0000
        more than 20% below                n= 78   accepted 0.0000

    An accepted below-floor offer is scored ``-Fb*(1 - γ^R)`` -- about -1 where the
    same episode would otherwise earn 70-95 -- so the band immediately under the
    floor is the only place a price must never sit.  ``ConcessionPolicy`` already
    bounds the exposure by advancing every round, but it cannot *see* the band,
    because the floor is private.

    The probe can.  ``checkpoints/agenticpay/above_cost_probe.pkl`` predicts
    ``P(our offer >= their floor)`` from the seller's own words plus the turn, our
    level, whether they rejected, and their standing ask, at scenario-grouped CV
    **AUC 0.9715**.  Crucially its input includes the offer level, so it can be asked
    counterfactually: *given what they just said, how likely is level L to be above
    their floor?*  Levels whose answer is neither clearly below nor clearly above are
    exactly the ambiguous near-floor zone, and are the ones to step over.

    This is the same role the Simple_Env probe turned out to play.  There, removing it
    left the bargained ratio essentially unchanged (0.7877 against 0.7906) while the
    walk-away rate rose from 23.4% to 30.5%: it bought deal rate, not price.  Here the
    failure it prevents is a voided deal rather than a walk-away, but it is the same
    quantity being estimated.
    """

    def __init__(self, probe: Any, ambiguous_low: float = 0.15, ambiguous_high: float = 0.85):
        self.probe = probe
        self.ambiguous_low = float(ambiguous_low)
        self.ambiguous_high = float(ambiguous_high)
        self.audit: Dict[str, int] = {"queried": 0, "skipped_band": 0, "no_signal": 0}

    def adjust(self, *, level: float, cap: float, turn: int, opponent_text: str,
               opponent_rejected: bool, opponent_ask_ratio: float,
               step: float, end: float) -> float:
        """Return a level that is not in the ambiguous near-floor band, if one exists.

        Only ever moves *upward*: retreating was measured to be harmful in Simple_Env
        (acceptance 0.688 -> 0.014) and cannot help here either.  If no candidate
        within reach is unambiguous, the original level is returned rather than
        forcing a large concession -- paying surplus to dodge a 27% risk on one round
        is not obviously right, and pretending otherwise would hide the trade-off.
        """
        if self.probe is None:
            self.audit["no_signal"] += 1
            return level
        self.audit["queried"] += 1
        candidates = [level] + [min(end, level + k * step) for k in (1, 2, 3)]
        for candidate in candidates:
            try:
                p = self.probe.predict(str(opponent_text or ""), int(turn), float(candidate),
                                      bool(opponent_rejected), float(opponent_ask_ratio))
            except Exception:
                self.audit["no_signal"] += 1
                return level
            if p <= self.ambiguous_low or p >= self.ambiguous_high:
                if candidate > level:
                    self.audit["skipped_band"] += 1
                return candidate
        return level
