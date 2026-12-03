"""BPG buyer for the paper-era AgenticPay protocol (arXiv 2602.06008, upstream commit 1a347cf).

Protocol facts this module relies on (read from the 1a347cf code):
* every message carries one ``### BUYER_PRICE($X) ###`` / ``### SELLER_PRICE($X) ###``;
* within a round the buyer speaks first, then the seller; a deal closes when the
  two prices are within ``price_tolerance`` (0.0 in the config template) and the
  deal price is their mean -- no explicit MAKE_DEAL is required;
* BuyerScore = gamma^(t-1) * (D + W * (p_max - p) / (p_max - p_min) + E) if
  p_min <= p <= p_max, else the failure penalty -F * (1 - gamma^(T-1));
  D, W, E, F, gamma = 30, 55, 15, 15, 0.99 and T = 20.

The official objective itself depends on the seller's hidden minimum p_min, both
through the normalisation and through validity, so the belief over p_min enters
the planner directly.

Components, per negotiation thread (one buyer object may talk to several sellers):
* belief  -- grid posterior over m = p_min / L (L = list price the buyer sees),
             prior and likelihoods fitted on native self-play traces with the
             evaluated task's scenario held out;
* planner -- expected official score over offer schedules for the remaining
             rounds, with survival conditioning, plus the option of meeting the
             seller's last price;
* generator -- the backbone LLM (Qwen3-14B, thinking off) writes <=80 words;
             the price tag is inserted by code, so the offer cannot drift.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

GAMMA, D, W, E, F = 0.99, 30.0, 55.0, 15.0, 15.0
T_MAX = 20
R_GRID = np.linspace(0.15, 1.40, 126)          # m / L
PRICE_RE = re.compile(r"###\s*(?:BUYER_PRICE|SELLER_PRICE)\s*\(\$([\d,]+\.?\d*)\)\s*###")
SCENARIO_RE = re.compile(r"_s(\d+)_")


def scenario_group(task: str) -> str:
    m = SCENARIO_RE.search(task)
    return f"s{m.group(1)}" if m else "basic"


def list_price(product_info: Any) -> Optional[float]:
    """Total list price the buyer is shown (sum over products for bundles)."""
    if isinstance(product_info, str):
        try:
            product_info = ast.literal_eval(product_info)
        except Exception:
            return None
    if isinstance(product_info, dict):
        if isinstance(product_info.get("products"), list):
            prices = [p.get("price") for p in product_info["products"] if isinstance(p, dict)]
            prices = [float(p) for p in prices if isinstance(p, (int, float))]
            return float(sum(prices)) if prices else None
        if isinstance(product_info.get("price"), (int, float)):
            return float(product_info["price"])
    if isinstance(product_info, list):
        prices = [p.get("price") for p in product_info if isinstance(p, dict) and isinstance(p.get("price"), (int, float))]
        return float(sum(prices)) if prices else None
    return None


def msg_price(content: Any) -> Optional[float]:
    m = PRICE_RE.findall(str(content or ""))
    return float(m[-1].replace(",", "")) if m else None


def official_buyer_score(p: np.ndarray, m: np.ndarray, pmax: float, t: int) -> np.ndarray:
    """Expected-score building block: score of a deal at p given seller minimum m (arrays broadcast)."""
    z = np.maximum(pmax - m, 1e-6)
    valid = (p >= m - 1e-9) & (p <= pmax + 1e-9)
    ok = GAMMA ** max(t - 1, 0) * (D + W * np.clip((pmax - p) / z, 0.0, 1.0) + E)
    return np.where(valid, ok, -F * (1.0 - GAMMA ** (T_MAX - 1)))


NO_DEAL = -F * (1.0 - GAMMA ** (T_MAX - 1))


# ---------------------------------------------------------------------------
# Seller model (fitted by tools/fit_agenticpay_seller_model.py)
# ---------------------------------------------------------------------------
#
# Measured on native Qwen3-14B self-play (1a347cf, tolerance 0): a deal needs the
# seller to repeat the buyer's price exactly.  The seller does so 63% of the time
# when the buyer offers exactly the seller's last ask, 2% when the buyer offers
# *more* than the ask (it keeps restating its ask and the talk deadlocks), and 6-7%
# when the buyer is below it.  When it does not agree, the seller gives up a
# fraction delta of the gap (ask - max(offer, minimum)); delta averages 0.40 in
# rounds 0-1, 0.22 in rounds 2-4 and ~0.05 afterwards.  Asks never went below the
# minimum.

ROUND_BUCKETS = (2, 5, 99)            # delta / agreement tables by round: [0,2), [2,5), [5,..)
DELTA_EDGES = np.array([-0.5, -0.01, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5])


def _bucket(t: int) -> int:
    for i, b in enumerate(ROUND_BUCKETS):
        if t < b:
            return i
    return len(ROUND_BUCKETS) - 1


class SellerModel:
    def __init__(self, blob: Dict[str, Any]):
        self.prior_edges = np.asarray(blob["prior_edges"])
        self.prior_density = np.asarray(blob["prior_density"])
        self.p_equal = float(blob["p_agree_equal"])
        self.p_above = float(blob["p_agree_above"])
        self.p_below = np.asarray(blob["p_agree_below_by_round"])          # offer below ask (and >= min)
        self.p_below_min = float(blob["p_agree_below_min"])               # offer below the seller minimum
        self.delta_density = np.asarray(blob["delta_density_by_round"])   # [bucket, bins]
        self.delta_mean = np.asarray(blob["delta_mean_by_round"])
        self.ask_violation = float(blob["ask_below_min_rate"])
        self.meta = blob.get("meta", {})

    def prior(self, r: np.ndarray = R_GRID) -> np.ndarray:
        idx = np.clip(np.searchsorted(self.prior_edges, r, side="right") - 1, 0, len(self.prior_density) - 1)
        p = self.prior_density[idx] + 1e-6
        return p / p.sum()

    def p_agree(self, x, ask, m, t):
        """P(seller repeats price x) given its last ask and minimum m (broadcast arrays)."""
        x, ask, m = np.broadcast_arrays(np.asarray(x, float), np.asarray(ask, float), np.asarray(m, float))
        eq = np.abs(x - ask) < 1e-6
        p = np.where(eq, self.p_equal, np.where(x > ask, self.p_above, self.p_below[_bucket(t)]))
        return np.where((x < m - 1e-6) & ~eq, self.p_below_min, p)

    def delta_loglik(self, delta, t):
        bins = np.clip(np.searchsorted(DELTA_EDGES, delta, side="right") - 1, 0, len(DELTA_EDGES) - 2)
        dens = self.delta_density[_bucket(t)]
        return np.log(np.maximum(dens[bins], 1e-4))


# ---------------------------------------------------------------------------
# Belief
# ---------------------------------------------------------------------------

def thread_pairs(history: List[Dict[str, Any]]) -> List[Tuple[int, Optional[float], Optional[float], Optional[float]]]:
    """(round, buyer offer x_t, seller price s_t, seller's previous price) per completed round."""
    by_round: Dict[int, Dict[str, Optional[float]]] = {}
    for h in history or []:
        r = int(h.get("round", 0) or 0)
        by_round.setdefault(r, {})[h.get("role")] = msg_price(h.get("content"))
    out, s_prev = [], None
    for r in sorted(by_round):
        x, s = by_round[r].get("buyer"), by_round[r].get("seller")
        if s is not None:
            out.append((r, x, s, s_prev))
            s_prev = s
    return out


#: True seller minimums of the running task, registered by the harness (tools/agenticpay_paper_repro.py) for the
#: oracle diagnostic arm only; the deployed buyer never reads it.
TRUE_SELLER_MINS: List[float] = []


class AskHazard:
    """P(an ask is below the seller's own minimum | how hard the seller is being pressed): logistic model fitted
    leave-one-scenario-group-out by tools/fit_agenticpay_ask_hazard.py.  Replaces the constant ask_violation rate."""

    def __init__(self, blob: Dict[str, Any], multi_buyer: bool, multi_seller: bool):
        self.feats, self.coef, self.b = blob["features"], np.asarray(blob["coef"]), float(blob["intercept"])
        self.flags = {"mb": float(multi_buyer), "ms": float(multi_seller)}

    def __call__(self, z: Dict[str, float]) -> float:
        v = self.b + float(np.dot(self.coef, [z.get(f, self.flags.get(f, 0.0)) for f in self.feats]))
        return float(np.clip(1.0 / (1.0 + np.exp(-v)), 1e-4, 0.5))

    def array(self, **z) -> np.ndarray:
        """Vectorised: keyword arrays (broadcastable) for the features; flags filled in."""
        v = self.b
        for c, f in zip(self.coef, self.feats):
            v = v + c * np.asarray(z.get(f, self.flags.get(f, 0.0)), dtype=float)
        return np.clip(1.0 / (1.0 + np.exp(-v)), 1e-4, 0.5)


def posterior(model: SellerModel, L: float, history: List[Dict[str, Any]], t_max: int = T_MAX,
              prior: Optional[np.ndarray] = None, hazard: Optional[Callable] = None) -> Tuple[np.ndarray, List[Dict]]:
    """Grid posterior over m / L.  Factors: asks (almost) never below m; agreement or not at the
    buyer's price; and the size of the seller's concession, which depends on m through
    the gap (ask - max(offer, m)) the concession fraction is taken of.  With ``hazard``, the chance that an
    ask is below m depends on how hard the seller is being pressed instead of being a constant."""
    m = R_GRID * L
    logp = np.log(model.prior() if prior is None else prior)
    ledger = []
    pairs = thread_pairs(history)
    s0 = pairs[0][2] if pairs else None
    for r, x, s, s_prev in pairs:
        h = model.ask_violation
        if hazard is not None:
            h = hazard({"cum": 1 - s / s0 if s0 else 0.0, "sL": s / L, "xL": (x if x is not None else s) / L,
                        "gap": (s - x) / s if (x is not None and s) else 0.0, "t": r / 20})
        f = np.where(s >= m - 1e-6, np.log(1 - h), np.log(h + 1e-9))
        if x is not None and s_prev is not None:
            agreed = abs(s - x) < 1e-6
            pa = np.clip(model.p_agree(x, s_prev, m, r), 1e-6, 1 - 1e-6)
            f = f + (np.log(pa) if agreed else np.log(1 - pa))
            if not agreed:
                # Concession fraction delta = (s_prev - s) / (s_prev - max(x, m)) is only defined
                # where that gap is real.  Where it is not (m at or above the old ask), a seller that
                # still lowers its ask would be going below its minimum, which it (almost) never does.
                raw_gap = s_prev - np.maximum(x, m)
                floor = 0.01 * L
                gap = np.maximum(raw_gap, floor)
                delta = (s_prev - s) / gap
                defined = raw_gap > floor
                conceded = s < s_prev - 1e-6
                f = f + np.where(defined, model.delta_loglik(delta, r) - np.log(gap / L),
                                 np.where(conceded, np.log(h + 1e-9), 0.0))
        logp = logp + f
        ledger.append({"round": r, "buyer": x, "seller": s})
    p = np.exp(logp - logp.max())
    return p / p.sum(), ledger


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

def plan(model: SellerModel, post: np.ndarray, L: float, pmax: float, t: int, last_offer: Optional[float],
         s_prev: Optional[float], t_max: int = T_MAX) -> Dict[str, Any]:
    """Open-loop feedback control over plans "offer x_0..x_{j-1}, then meet the seller's ask
    from round j on".  For every m on the grid the seller's asks are rolled forward with the
    mean concession fraction, deals are valued with the official score, and plans are ranked
    by their expected score under the posterior."""
    m = R_GRID * L
    K = max(1, t_max - t)
    ask0 = s_prev if s_prev is not None else max(L, pmax)
    lo = last_offer if last_offer is not None else 0.35 * min(ask0, pmax)
    hi = min(pmax, ask0) - 0.01 * max(pmax, 1.0)
    hi = max(hi, lo)
    firsts = np.unique(np.round(np.linspace(lo, hi, 21), 2))
    shapes = (0.5, 1.0, 2.0)
    best = None
    for j in range(0, min(K, 8) + 1):                  # round (relative) from which we meet the ask
        if j == 0 and s_prev is None:
            continue                                   # nothing to meet yet
        for x0 in firsts:
            for x1 in np.linspace(x0, hi, 6):
                for g in shapes:
                    if j <= 1 and (x1 != x0 or g != 1.0):
                        continue
                    frac = np.arange(max(j, 1)) / max(1, j - 1)
                    offers = x0 + (x1 - x0) * frac ** g
                    value = np.zeros_like(m)
                    alive = np.ones_like(m)
                    ask = np.full_like(m, ask0)
                    for k in range(K):
                        tr = t + k
                        if k < j:
                            x = np.full_like(m, offers[k])
                            pa = model.p_agree(x, ask, m, tr)
                            value += alive * pa * official_buyer_score(x, m, pmax, tr + 1)
                            alive = alive * (1 - pa)
                            dm = model.delta_mean[_bucket(tr)]
                            ask = ask - dm * np.maximum(ask - np.maximum(x, m), 0.0)
                        else:
                            # meeting the ask is only possible within budget; above it we can
                            # only offer the budget, which the seller treats as a low offer
                            price = np.minimum(ask, pmax)
                            pa = np.where(ask <= pmax + 1e-9, model.p_equal, model.p_agree(price, ask, m, tr))
                            value += alive * pa * official_buyer_score(price, m, pmax, tr + 1)
                            alive = alive * (1 - pa)
                    value += alive * NO_DEAL
                    v = float(value @ post)
                    if best is None or v > best[0]:
                        best = (v, j, float(offers[0]) if j > 0 else None)
    v, j, x = best
    if j == 0:
        if s_prev <= pmax + 1e-9:
            return {"action": "ACCEPT", "price": float(s_prev), "value": v, "meet_from": 0}
        return {"action": "OFFER", "price": float(pmax), "value": v, "meet_from": 0}
    return {"action": "OFFER", "price": x, "value": v, "meet_from": j}


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

GEN_PROMPT = """You are a buyer negotiating to purchase: {product}
Your requirement: {requirement}

Conversation so far with this seller:
{transcript}

Decision already made: {move}
Write your next message to the seller in at most 80 words: courteous, confident, give a brief reason, and do not reveal your maximum budget. {extra}
Do not write any price tag or other prices; the price will be attached for you. Output only the message."""


def _transcript(history: List[Dict[str, Any]]) -> str:
    if not history:
        return "(no messages yet)"
    return "\n".join(f"[Round {h.get('round')}] {str(h.get('role', '')).upper()}: {h.get('content')}" for h in history[-8:])


class Generator:
    def __init__(self, endpoint: str, served_model: str):
        import requests
        self.endpoint, self.model = endpoint, served_model
        self.session = requests.Session()

    def __call__(self, context: Dict[str, Any], history: List[Dict[str, Any]], decision: Dict[str, Any],
                 extra: str = "") -> str:
        price = decision["price"]
        if decision["action"] == "ACCEPT":
            move = f"accept the seller's price of ${price:,.2f}"
            extra_move = "Say clearly that you accept this price."
        else:
            move = f"offer ${price:,.2f} (total)"
            extra_move = "Present the offer as a fair, well-reasoned number and invite the seller to agree."
        prompt = GEN_PROMPT.format(product=str(context.get("product_info"))[:600],
                                   requirement=str(context.get("user_requirement", ""))[:200],
                                   transcript=_transcript(history), move=move, extra=extra_move + extra)
        try:
            r = self.session.post(self.endpoint, timeout=300, json={
                "model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
                "max_tokens": 300, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            text = ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
        text = PRICE_RE.sub("", text)
        text = re.sub(r"MAKE_DEAL", "", text, flags=re.I).strip() or "Here is my offer."
        tag = f"### BUYER_PRICE(${price:.2f}) ###"
        tail = " MAKE_DEAL" if decision["action"] == "ACCEPT" else ""
        return f"{text}\n\n{tag}{tail}"


# ---------------------------------------------------------------------------
# Entry point used by tools/agenticpay_paper_repro.py --buyer-impl bpg
# ---------------------------------------------------------------------------

def make_buyer_respond(endpoint: str, served_model: str, repo_root: str, task: str, family: str) -> Callable:
    group = scenario_group(task)
    # The runner executes each example from its own directory, so relative paths are
    # resolved against the repository root, never the current directory.
    resolve = lambda p: Path(p) if Path(p).is_absolute() else Path(repo_root) / p
    art = resolve(os.environ.get("BPG_AP_ARTIFACTS", "checkpoints/bpg/agenticpay_paper"))
    model = SellerModel(json.loads((art / f"seller_model_heldout_{group}.json").read_text()))
    gen = Generator(endpoint, served_model)
    log_path = resolve(os.environ["BPG_AP_DECISIONS"]) if os.environ.get("BPG_AP_DECISIONS") else None
    # Ablations: "full" (belief updated from the dialogue), "frozen" (belief stays at the
    # prior; C2), "meet_ask" (no bargaining: meet the seller's first ask; value of belief+planner),
    # "uniform_frozen" (no prior knowledge of the seller's minimum, never updated), "uniform_full"
    # (flat prior, updated from the dialogue), "oracle" (the true minimum; diagnostic upper bound, used only
    # when the task has a single seller minimum, otherwise falls back to "full" and logs it).
    mode = os.environ.get("BPG_AP_MODE", "full")
    # Generator ablation (C3): "llm" writes the message; "minimal" sends only a fixed
    # sentence with the locked price tag, so any difference is due to language alone.
    gen_mode = os.environ.get("BPG_AP_GEN", "llm")
    lock = threading.Lock()
    # "joint" / "joint_nolever": one belief and one planner per buyer over all of its sellers
    # (framework/bpg/agenticpay_joint.py); tasks with one seller per buyer keep the per-thread path ("full").
    joint = None
    # "joint_indep": the same planner and message, but each seller keeps its own per-thread belief (no shared level).
    # "joint_safe": joint + a safety floor at the 30% quantile of each seller's minimum (no deal below it).
    # "*_hazard": the belief's chance that an ask is below the minimum comes from the pressure-dependent
    # hazard model (checkpoints/bpg/agenticpay_ask_hazard, same held-out scenario group) -- experiment E4.
    hazard = None
    if mode.endswith("_hazard"):
        hz = resolve(os.environ.get("BPG_AP_HAZARD", "checkpoints/bpg/agenticpay_ask_hazard"))
        hazard = AskHazard(json.loads((hz / f"hazard_heldout_{group}.json").read_text()),
                           multi_buyer="multi_buyer" in family, multi_seller="multi_seller" in family)
    base_mode = mode[: -len("_hazard")] if mode.endswith("_hazard") else mode
    if base_mode in ("joint", "joint_nolever", "joint_indep", "joint_safe"):
        from .agenticpay_joint import JointBuyer
        joint = JointBuyer(model, gen, lever=base_mode != "joint_nolever", couple=base_mode != "joint_indep",
                           floor_q=0.3 if base_mode == "joint_safe" else None, hazard=hazard)

    def respond(self, conversation_history, current_state):
        pmax = float(self.buyer_max_price or self.context.get("max_price"))
        L = list_price(self.context.get("product_info")) or pmax / 0.8
        t = int((current_state or {}).get("current_round", 0) or 0)
        if joint is not None:
            res = joint.decide(self, conversation_history, current_state, pmax, t)
            if res is not None:
                decision, info, th = res
                decision["price"] = round(min(decision["price"], pmax), 2)
                text = joint.message(self, decision, info, th)
                if log_path:
                    with lock, open(log_path, "a") as f:
                        f.write(json.dumps({"task": task, "family": family, "group": group, "agent": self.name,
                                            "mode": mode, "round": t, "pmax": pmax, "decision": decision,
                                            **info, "true_mins": list(TRUE_SELLER_MINS)}, default=float) + "\n")
                return text
        pairs = thread_pairs(conversation_history)
        s_prev = pairs[-1][2] if pairs else None
        offers = [msg_price(h.get("content")) for h in conversation_history or [] if h.get("role") == "buyer"]
        offers = [o for o in offers if o is not None]
        oracle_used = False
        flat = np.full(len(R_GRID), 1.0 / len(R_GRID))
        if mode == "frozen":
            post, ledger = model.prior(), []
        elif mode == "uniform_frozen":
            post, ledger = flat, []
        elif mode == "uniform_full":
            post, ledger = posterior(model, L, conversation_history, prior=flat)
        elif mode == "oracle" and len(set(TRUE_SELLER_MINS)) == 1:
            m_true = TRUE_SELLER_MINS[0] / L
            post = np.exp(-0.5 * ((R_GRID - m_true) / 0.005) ** 2) + 1e-12
            post, ledger, oracle_used = post / post.sum(), [], True
        else:
            post, ledger = posterior(model, L, conversation_history)
        if mode == "meet_ask":
            if s_prev is not None and s_prev <= pmax + 1e-9:
                decision = {"action": "ACCEPT", "price": float(s_prev), "value": float("nan")}
            else:
                decision = {"action": "OFFER", "price": float(min(pmax, s_prev if s_prev is not None else pmax)),
                            "value": float("nan")}
        else:
            decision = plan(model, post, L, pmax, t, offers[-1] if offers else None, s_prev)
        decision["price"] = round(min(decision["price"], pmax), 2)
        if gen_mode == "minimal":
            tag = f"### BUYER_PRICE(${decision['price']:.2f}) ###"
            text = (f"I accept your price. {tag} MAKE_DEAL" if decision["action"] == "ACCEPT"
                    else f"I can offer {tag}.")
        else:
            text = gen(self.context, conversation_history, decision)
        if log_path:
            q = np.cumsum(post)
            summ = {k: float(np.interp(v, q, R_GRID) * L) for k, v in (("m_q10", .1), ("m_q50", .5), ("m_q90", .9))}
            with lock, open(log_path, "a") as f:
                f.write(json.dumps({"task": task, "family": family, "group": group, "agent": self.name, "mode": mode, "gen": gen_mode,
                                    "round": t, "pmax": pmax, "list_price": L, "seller_last": s_prev,
                                    "decision": decision, "belief": summ, "oracle_used": oracle_used,
                                    "true_min": TRUE_SELLER_MINS[0] if len(set(TRUE_SELLER_MINS)) == 1 else None}) + "\n")
        return text

    return respond
