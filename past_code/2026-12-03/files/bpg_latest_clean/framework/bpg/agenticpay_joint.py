"""Buyer-level joint belief and planner for multi-seller AgenticPay tasks (paper version 1a347cf).

The per-thread BPG buyer (``agenticpay_paper.py``) treats every buyer-seller conversation on its own: one belief
per seller, one planner per seller, and whichever seller repeats our price first closes the deal.  Here one buyer
keeps a single belief over all of its sellers and plans over all of them at once.

Belief.  Seller j's minimum is r_j = m_j / L_j (L_j: list price of seller j's offer, as the buyer sees it).  In the
task configurations the minimums of one task's sellers sit close together relative to their list prices
(within-task sd of log r ~ 0.05, every scenario group), so they share a level mu:
    log r_j = log mu + eps_j,  eps_j ~ N(0, SIGMA_W^2),  mu ~ the per-thread prior (held-out seller model).
Given mu the sellers are independent; each thread contributes the per-thread likelihood of
``agenticpay_paper.posterior`` (asks never below m, agreement at the buyer's price, concession sizes).  What one
seller reveals therefore moves the belief about the others.

Planner.
* Parallel tasks (every round the buyer writes to every seller; the first seller to repeat the buyer's price
  closes, the cheaper one on a tie): each seller gets a plan from the per-thread plan family ("offer x_0..x_{k-1},
  then meet the ask"); plans are chosen jointly by coordinate ascent on the expected official score
      E_mu [ sum_t sum_j  P(j closes in round t at its price, nobody closed before, no cheaper close in t) * score ]
  with the per-seller survival curves computed on the r grid and conditioned on mu, so the coupling is exact under
  the model.  Pressing one seller hard while another is likely to close cheaper falls out of this.
* Sequential tasks (one seller per round, chosen by the buyer): first every seller is asked once (survey); then the
  seller whose best single-seller plan has the highest expected score under the joint belief is chosen, and that
  plan's first move is played.  The message
  names only that seller, so the harness's regex picks it.
Safety floor (optional, ``floor_q``): no deal below the floor_q-quantile of the seller's minimum under the joint
belief -- offers start at or above it, an ask below it is answered with the floor instead of being accepted.
Generator ("lever" on): the message may cite the lowest price another seller has actually asked (truthful
competitive pressure); other sellers are only called "another vendor".

Single-seller tasks never reach this module (the per-thread code path is kept unchanged).
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .agenticpay_paper import (NO_DEAL, PRICE_RE, R_GRID, SellerModel, _bucket, _transcript, list_price, msg_price,
                               official_buyer_score, posterior, thread_pairs)

SIGMA_W = 0.06          # within-task sd of log(m / L) across sellers (task configs, leave-one-group-out ~0.05)
FLAT = np.full(len(R_GRID), 1.0 / len(R_GRID))
_KEY_SELLER = re.compile(r"^conversation_history_seller(\d+)$")
_KEY_PAIR = re.compile(r"^conversation_history_b(\d+)s(\d+)$")
_PREFIX = re.compile(r"^\[Seller (\d+)\]\s*")
_SELLER_WORDS = re.compile(r"\b(seller\s*\d+|seller\s+(one|two|three)|(first|second|third)\s+seller)\b", re.I)


# ---------------------------------------------------------------------------
# Threads of one buyer
# ---------------------------------------------------------------------------

def own_threads(history: List[Dict[str, Any]], state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Identify the buyer's seller threads.

    Returns {"mode": "parallel"|"sequential", "threads": {seller: history}, "target": seller or None, "buyer": b}
    or None for a task with one seller per buyer (handled by the per-thread code).
    """
    if not isinstance(state, dict):
        return None
    if "instruction" in state and any(_PREFIX.match(str(h.get("content", ""))) for h in history or []) \
            or "instruction" in state and "choose ONE seller" in str(state.get("instruction")):
        threads: Dict[int, List[Dict[str, Any]]] = {}
        for h in history or []:
            m = _PREFIX.match(str(h.get("content", "")))
            if not m:
                continue
            threads.setdefault(int(m.group(1)), []).append({**h, "content": _PREFIX.sub("", str(h["content"]), 1)})
        n = _n_sellers(state)
        for k in range(1, n + 1):
            threads.setdefault(k, [])
        for k in threads:
            threads[k].sort(key=lambda h: (int(h.get("round", 0) or 0), 0 if h.get("role") == "buyer" else 1))
        return {"mode": "sequential", "threads": threads, "target": None, "buyer": None} if len(threads) >= 2 else None
    key = next((k for k, v in state.items() if v is history), None)
    if key is None:
        return None
    m = _KEY_SELLER.match(key)
    if m:
        th = {int(_KEY_SELLER.match(k).group(1)): v for k, v in state.items() if _KEY_SELLER.match(k)}
        return {"mode": "parallel", "threads": th, "target": int(m.group(1)), "buyer": None} if len(th) >= 2 else None
    m = _KEY_PAIR.match(key)
    if m:
        b = int(m.group(1))
        th = {int(_KEY_PAIR.match(k).group(2)): v for k, v in state.items()
              if _KEY_PAIR.match(k) and int(_KEY_PAIR.match(k).group(1)) == b}
        return {"mode": "parallel", "threads": th, "target": int(m.group(2)), "buyer": b} if len(th) >= 2 else None
    return None


def _n_sellers(state: Dict[str, Any]) -> int:
    ks = {int(_KEY_SELLER.match(k).group(1)) for k in state if _KEY_SELLER.match(k)}
    ks |= {int(_KEY_PAIR.match(k).group(2)) for k in state if _KEY_PAIR.match(k)}
    text = str(state.get("instruction", "")).lower()
    n = 3 if "three sellers" in text else (2 if "two sellers" in text else 0)
    return max([n] + list(ks))


def seller_list_prices(context: Dict[str, Any], sellers, pmax: float) -> Dict[int, float]:
    out = {}
    for k in sellers:
        L = list_price((context or {}).get(f"seller{k}_product_info")) or list_price((context or {}).get("product_info"))
        out[k] = L or pmax / 0.8
    return out


# ---------------------------------------------------------------------------
# Joint belief
# ---------------------------------------------------------------------------

class JointBelief:
    """Grid posterior over the shared level mu and each seller's r_j = m_j / L_j."""

    def __init__(self, model: SellerModel, Ls: Dict[int, float], threads: Dict[int, List[Dict[str, Any]]],
                 sigma_w: Optional[float] = SIGMA_W, hazard=None):
        self.sellers = sorted(threads)
        if sigma_w is None:
            # no coupling: each seller keeps its per-thread posterior (the "joint_indep" ablation); one dummy mu
            self.mu = np.ones(1)
            self.cond = {j: posterior(model, Ls[j], threads[j], hazard=hazard)[0][:, None] for j in self.sellers}
            return
        g = np.log(R_GRID)
        kern = np.exp(-0.5 * ((g[:, None] - g[None, :]) / sigma_w) ** 2)        # [r, mu]
        self.kern = kern / kern.sum(0, keepdims=True)                         # p(r | mu), columns sum to 1
        self.lik = {j: posterior(model, Ls[j], threads[j], prior=FLAT, hazard=hazard)[0] for j in self.sellers}   # ∝ likelihood
        msg = {j: self.lik[j] @ self.kern for j in self.sellers}               # [mu]: p(data_j | mu) (scaled)
        logp = np.log(model.prior())
        for j in self.sellers:
            logp = logp + np.log(np.maximum(msg[j], 1e-300))
        p = np.exp(logp - logp.max())
        self.mu = p / p.sum()                                                  # p(mu | all data)
        # p(r_j | mu, data_j), columns normalised: [r, mu]
        self.cond = {}
        for j in self.sellers:
            c = self.lik[j][:, None] * self.kern
            self.cond[j] = c / np.maximum(c.sum(0, keepdims=True), 1e-300)

    def marginal(self, j: int) -> np.ndarray:
        p = self.cond[j] @ self.mu
        return p / p.sum()


# ---------------------------------------------------------------------------
# Per-seller plan curves (the plan family of agenticpay_paper.plan)
# ---------------------------------------------------------------------------

def plan_curves(model: SellerModel, L: float, pmax: float, t: int, last_offer: Optional[float],
                s_prev: Optional[float], t_max: int = 20, n_first: int = 15, floor: Optional[float] = None,
                hazard=None, s0: Optional[float] = None, h_now: float = 0.0):
    """For every plan of the per-thread family ("offer x_0..x_{j-1}, then meet the ask"): per round k, over the r grid,
    close[k] = P(seller closes in round k, not before), val[k] = E[1{close in k} * score], alive[k] = P(open after k).
    All plans are rolled forward together; the loop is over rounds only."""
    m = R_GRID * L
    K = max(1, t_max - t)
    ask0 = s_prev if s_prev is not None else max(L, pmax)
    lo = last_offer if last_offer is not None else 0.35 * min(ask0, pmax)
    if floor is not None:
        lo = max(lo, min(floor, pmax))                     # safety floor: never offer below it
    hi = max(min(pmax, ask0) - 0.01 * max(pmax, 1.0), lo)
    firsts = np.unique(np.round(np.linspace(lo, hi, n_first), 2))
    plans, rows = [], []
    for jm in range(0, min(K, 8) + 1):
        if jm == 0 and s_prev is None:
            continue
        for x0 in firsts:
            for x1 in np.linspace(x0, hi, 6):
                for gsh in (0.5, 1.0, 2.0):
                    if jm <= 1 and (x1 != x0 or gsh != 1.0):
                        continue
                    if jm == 0 and x0 != firsts[0]:
                        continue                           # "meet the ask now" does not depend on x0
                    frac = np.arange(max(jm, 1)) / max(1, jm - 1)
                    offers = x0 + (x1 - x0) * frac ** gsh
                    row = np.full(K, np.nan)
                    row[:min(jm, K)] = offers[:min(jm, K)]
                    plans.append({"meet_from": jm, "first": float(offers[0]) if jm > 0 else None,
                                  "flat_low": bool(jm > 0 and x0 == firsts[0] and x1 == x0)})
                    rows.append(row)
    X = np.asarray(rows)                                   # [P, K], NaN once the plan meets the ask
    P = len(plans)
    close = np.zeros((P, K, len(m)), np.float32)
    val = np.zeros((P, K, len(m)), np.float32)
    alive_out = np.zeros((P, K, len(m)), np.float32)
    alive = np.ones((P, len(m)))
    ask = np.full((P, len(m)), ask0)
    mm = m[None, :]
    # E4: probability that the seller's standing ask is already below its minimum.  It starts at the hazard of the
    # current ask and grows with every round the plan keeps pressing (the hazard model says lower offers and bigger
    # concessions make it likelier); meeting such an ask is a deal under the minimum, scored as a failure.
    inv = np.full((P, len(m)), h_now if hazard is not None else 0.0)
    first_ask = s0 if s0 else ask0
    for k in range(K):
        tr = t + k
        offering = ~np.isnan(X[:, k])
        x = np.where(offering, X[:, k], 0.0)[:, None] * np.ones_like(ask)
        pa_o = model.p_agree(x, ask, mm, tr)
        sc_o = official_buyer_score(x, mm, pmax, tr + 1)
        dm = model.delta_mean[_bucket(tr)]
        ask_o = ask - dm * np.maximum(ask - np.maximum(x, mm), 0.0)
        price = np.minimum(ask, pmax)
        if floor is not None:
            price = np.minimum(np.maximum(price, floor), pmax)   # an ask below the floor is answered with the floor
        pa_m = np.where((ask <= pmax + 1e-9) & (np.abs(price - ask) < 1e-6), model.p_equal,
                        model.p_agree(price, ask, mm, tr))
        sc_m = official_buyer_score(price, mm, pmax, tr + 1)
        if hazard is not None:
            sc_m = (1.0 - inv) * sc_m + inv * NO_DEAL
        o = offering[:, None]
        pa = np.where(o, pa_o, pa_m)
        sc = np.where(o, sc_o, sc_m)
        close[:, k] = alive * pa
        val[:, k] = alive * pa * sc
        alive = alive * (1 - pa)
        alive_out[:, k] = alive
        if hazard is not None:
            a_n = np.maximum(ask_o, 1e-9)
            h_k = hazard.array(cum=1.0 - a_n / first_ask, sL=a_n / L, xL=x / L, gap=(a_n - x) / a_n, t=(tr + 1) / 20)
            inv = np.where(o, 1.0 - (1.0 - inv) * (1.0 - h_k), inv)
        ask = np.where(o, ask_o, ask)
    return plans, close, val, alive_out


def _first_move(plan: Dict[str, Any], s_prev: Optional[float], pmax: float,
                floor: Optional[float] = None) -> Dict[str, Any]:
    if plan["meet_from"] == 0:
        if s_prev is not None and s_prev <= pmax + 1e-9 and (floor is None or s_prev >= floor - 1e-6):
            return {"action": "ACCEPT", "price": float(s_prev)}
        if s_prev is not None and floor is not None and s_prev < floor:
            return {"action": "OFFER", "price": float(min(floor, pmax)), "floor_blocked_accept": True}
        return {"action": "OFFER", "price": float(pmax)}
    return {"action": "OFFER", "price": float(plan["first"])}


# ---------------------------------------------------------------------------
# Joint planners
# ---------------------------------------------------------------------------

def _seller_state(hist: List[Dict[str, Any]]):
    pairs = thread_pairs(hist)
    s_prev = pairs[-1][2] if pairs else None
    offers = [msg_price(h.get("content")) for h in hist if h.get("role") == "buyer"]
    offers = [o for o in offers if o is not None]
    return s_prev, (offers[-1] if offers else None)


def _hazard_kw(hazard, hist: List[Dict[str, Any]], L: float) -> Dict[str, Any]:
    """plan_curves arguments for the pressure hazard: the thread's first ask and the hazard of the current ask."""
    if hazard is None:
        return {}
    pairs = thread_pairs(hist)
    if not pairs:
        return {"hazard": hazard}
    s0 = pairs[0][2]
    r, x, s, _ = pairs[-1]
    h_now = hazard({"cum": 1 - s / s0 if s0 else 0.0, "sL": s / L, "xL": (x if x is not None else s) / L,
                    "gap": (s - x) / s if (x is not None and s) else 0.0, "t": r / 20})
    return {"hazard": hazard, "s0": s0, "h_now": h_now}


def safety_floors(jb: "JointBelief", Ls: Dict[int, float], q: Optional[float]) -> Dict[int, Optional[float]]:
    """Price below which a deal with seller j is more likely than 1 - q to fall under its minimum (invalid)."""
    if q is None:
        return {j: None for j in jb.sellers}
    return {j: float(np.interp(q, np.cumsum(jb.marginal(j)), R_GRID) * Ls[j]) for j in jb.sellers}


def plan_parallel(model: SellerModel, jb: JointBelief, Ls: Dict[int, float], threads, pmax: float, t: int,
                  iters: int = 4, floor_q: Optional[float] = None, hazard=None) -> Dict[int, Dict[str, Any]]:
    """Joint plans by coordinate ascent (best response per seller) from several starts: every seller on its own best
    plan, and, for each seller f, f on its own best plan while every other seller is pressed with the lowest opening
    offer and never met.  The single start alone falls into "everyone concedes" (if the others will close soon at a
    high price, waiting is worthless for each seller), so the best final assignment over all starts is kept."""
    sellers = jb.sellers
    keep = jb.mu > 1e-5 * jb.mu.max()
    w_mu = jb.mu[keep] / jb.mu[keep].sum()                                 # [M]
    floors = safety_floors(jb, Ls, floor_q)
    data, own, hold = {}, {}, {}
    for j in sellers:
        s_prev, last = _seller_state(threads[j])
        plans, close, val, alive = plan_curves(model, Ls[j], pmax, t, last, s_prev, floor=floors[j],
                                               **_hazard_kw(hazard, threads[j], Ls[j]))
        C = jb.cond[j][:, keep]                                            # [r, M]
        data[j] = {"plans": plans, "s_prev": s_prev,
                   "close": close @ C, "val": val @ C, "alive": alive @ C}  # [P, K, M]
        own[j] = int(np.argmax((val.sum(1) + alive[:, -1] * NO_DEAL) @ jb.marginal(j)))
        lows = [i for i, p in enumerate(plans) if p.get("flat_low") and p["meet_from"] == max(q["meet_from"] for q in plans)]
        hold[j] = lows[0] if lows else own[j]
    K = min(d["close"].shape[1] for d in data.values())

    def parts(j, idx=None):
        d = data[j]
        sl = slice(None) if idx is None else idx
        c, v, a = d["close"][sl, :K], d["val"][sl, :K], d["alive"][sl, :K]
        before = np.concatenate([np.ones_like(a[..., :1, :]), a[..., :-1, :]], axis=-2)
        return c, v, a, before

    def best_response(j, cur):
        others = [i for i in sellers if i != j]
        oc = {i: parts(i, cur[i]) for i in others}
        block = {i: oc[i][3] - 0.5 * oc[i][0] for i in others}            # open before k, no close at k (tie: half)
        c, v, a, before = parts(j)                                         # [P, K, M]
        prod_others = np.ones((K, len(w_mu)))
        for i in others:
            prod_others = prod_others * block[i]
        total = (v * prod_others[None]).sum(1)                             # j closes
        for i in others:
            rest = np.ones((K, len(w_mu)))
            for l in others:
                if l != i:
                    rest = rest * block[l]
            total = total + (oc[i][1][None] * (before - 0.5 * c) * rest[None]).sum(1)   # i closes
        end_others = np.ones(len(w_mu))
        for i in others:
            end_others = end_others * oc[i][2][-1]
        total = total + NO_DEAL * a[:, -1, :] * end_others[None]
        return total @ w_mu                                                # [P]: joint value of each plan of j

    def ascend(start):
        cur, value = dict(start), None
        for _ in range(iters):
            changed = False
            for j in sellers:
                score = best_response(j, cur)
                b = int(np.argmax(score))
                if score[b] > score[cur[j]] + 1e-9:
                    cur[j], changed = b, True
                value = float(score[cur[j]])
            if not changed:
                break
        return cur, value

    starts = [dict(own)] + [{j: (own[j] if j == f else hold[j]) for j in sellers} for f in sellers]
    best = None
    for st in starts:
        cur, value = ascend(st)
        if best is None or value > best[1]:
            best = (cur, value, st)
    cur, value, st = best
    out = {}
    for j in sellers:
        p = data[j]["plans"][cur[j]]
        out[j] = {**_first_move(p, data[j]["s_prev"], pmax, floors[j]), "meet_from": p["meet_from"],
                  "joint_value": value, "start": "own" if st == own else "press_others", "floor": floors[j]}
    return out


def plan_sequential(model: SellerModel, jb: JointBelief, Ls: Dict[int, float], threads, pmax: float, t: int,
                    t_max: int = 20, floor_q: Optional[float] = None, hazard=None):
    """Survey first: while some seller has never quoted and rounds remain, open with it (one round costs 1% of the
    score; sellers' minimums in a task differ by 5-10% of list price, and every quote also sharpens the shared level).
    Afterwards, talk to the seller whose best single-seller plan has the highest expected score under the joint belief."""
    floors = safety_floors(jb, Ls, floor_q)
    unseen = [j for j in jb.sellers if _seller_state(threads[j])[0] is None]
    if unseen and t_max - t > len(unseen) + 2:
        j = unseen[0]
        s_prev, last = _seller_state(threads[j])
        plans, close, val, alive = plan_curves(model, Ls[j], pmax, t, last, s_prev, floor=floors[j],
                                               **_hazard_kw(hazard, threads[j], Ls[j]))
        v = (val.sum(1) + alive[:, -1] * NO_DEAL) @ jb.marginal(j)
        k = int(np.argmax(v))
        return j, {**_first_move(plans[k], s_prev, pmax, floors[j]), "meet_from": plans[k]["meet_from"],
                   "joint_value": float(v[k]), "survey": True, "floor": floors[j]}
    best = None
    values = {}
    for j in jb.sellers:
        s_prev, last = _seller_state(threads[j])
        plans, close, val, alive = plan_curves(model, Ls[j], pmax, t, last, s_prev, floor=floors[j],
                                               **_hazard_kw(hazard, threads[j], Ls[j]))
        v = (val.sum(1) + alive[:, -1] * NO_DEAL) @ jb.marginal(j)
        k = int(np.argmax(v))
        values[j] = float(v[k])
        if best is None or v[k] > best[0]:
            best = (float(v[k]), j, plans[k], s_prev)
    v, j, p, s_prev = best
    return j, {**_first_move(p, s_prev, pmax, floors[j]), "meet_from": p["meet_from"], "joint_value": v,
               "values": values, "floor": floors[j]}


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------

LEVER = (" If it helps, you may say that another vendor has quoted ${other:,.2f} for a comparable offer (call it only"
         " 'another vendor'), and ask this seller to do better.")


def joint_message(gen, context, history, decision, *, other_ask: Optional[float], lever: bool,
                  name_seller: Optional[int]) -> str:
    extra_lever = LEVER.format(other=other_ask) if (lever and other_ask is not None
                                                     and decision["action"] == "OFFER") else ""
    text = gen(context, history, decision, extra=extra_lever)
    body, sep, tag = text.rpartition("\n\n")
    if not sep:
        body, tag = "", text
    body = _SELLER_WORDS.sub("another vendor", body)
    if name_seller is not None:
        body = f"I want to negotiate with seller {name_seller}. {body}".strip()
    return f"{body}\n\n{tag}"


# ---------------------------------------------------------------------------
# respond() factory, used by agenticpay_paper.make_buyer_respond for the joint modes
# ---------------------------------------------------------------------------

class JointBuyer:
    def __init__(self, model: SellerModel, gen, lever: bool, couple: bool = True, floor_q: Optional[float] = None,
                 hazard=None):
        self.model, self.gen, self.lever = model, gen, lever
        self.sigma_w = SIGMA_W if couple else None
        self.floor_q = floor_q
        self.hazard = hazard
        self.cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.lock = threading.Lock()

    def decide(self, agent, history, state, pmax: float, t: int):
        """Returns (decision, info) for this call, or None if the task has one seller per buyer."""
        th = own_threads(history, state)
        if th is None:
            return None
        Ls = seller_list_prices(getattr(agent, "context", {}) or {}, th["threads"], pmax)
        if th["mode"] == "parallel":
            key = (id(agent), t)
            with self.lock:
                plan = self.cache.get(key)
            if plan is None:
                jb = JointBelief(self.model, Ls, th["threads"], self.sigma_w, self.hazard)
                plan = {"moves": plan_parallel(self.model, jb, Ls, th["threads"], pmax, t, floor_q=self.floor_q, hazard=self.hazard), "jb": jb}
                with self.lock:
                    self.cache[key] = plan
            target = th["target"]
            decision = dict(plan["moves"][target])
            jb = plan["jb"]
        else:
            jb = JointBelief(self.model, Ls, th["threads"], self.sigma_w, self.hazard)
            target, decision = plan_sequential(self.model, jb, Ls, th["threads"], pmax, t, floor_q=self.floor_q, hazard=self.hazard)
        asks = {j: _seller_state(th["threads"][j])[0] for j in th["threads"]}
        other = [a for j, a in asks.items() if j != target and a is not None]
        info = {"joint_mode": th["mode"], "target": target, "buyer_index": th["buyer"],
                "other_ask": min(other) if other else None, "asks": asks,
                "belief": {j: _summ(jb.marginal(j), Ls[j]) for j in jb.sellers},
                "mu_q50": float(np.interp(0.5, np.cumsum(jb.mu), R_GRID)) if len(jb.mu) == len(R_GRID) else None}
        return decision, info, th

    def message(self, agent, decision, info, th) -> str:
        hist = th["threads"][info["target"]]
        other = info["other_ask"]
        cur_ask = info["asks"].get(info["target"])
        if other is not None and cur_ask is not None and other >= cur_ask:
            other = None                     # only cite a competitor that is actually cheaper
        return joint_message(self.gen, getattr(agent, "context", {}), hist, decision, other_ask=other,
                             lever=self.lever, name_seller=info["target"] if th["mode"] == "sequential" else None)


def _summ(p: np.ndarray, L: float) -> Dict[str, float]:
    q = np.cumsum(p)
    return {k: float(np.interp(v, q, R_GRID) * L) for k, v in (("m_q10", .1), ("m_q50", .5), ("m_q90", .9))}
