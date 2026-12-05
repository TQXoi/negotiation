"""BPG on NegotiationArena buy/sell, and Opponent Simulation with our model as the simulator.

Buyer setting of the OS paper: the seller (Player RED) opens, the buyer (Player BLUE) answers; 10 iterations, so
each side makes at most 4 proposals.  The BPG components (fitted on Simple_Env, variant ``bpgF_dt``; ``bpgA_dt`` has the
seller model refitted on Arena games against training sellers) see the game through the Simple_Env view they were fitted on:

  seller's opening ask      -> a seller counter in round 0 (no buyer offer yet);
  buyer's k-th message      -> round k (k = 1..4, ``max_turns`` = 4); the seller's reply to it is in round k;
  seller ACCEPT / REJECT    -> accept / walk (REJECT ends an Arena game); a seller PROPOSAL -> counter.

The budget B is the buyer's value (63 ZUP).  Prices are whole ZUP.  The planner maximises the Arena reward 63 - P
(utility ``(B - P) / B``), not the Simple_Env normalised objective.

``ArenaBPGBuyer``    our buyer: belief (prior + seller model + language channel; with memory on, the evidence of the
                     earlier games against the same seller is kept), DT planner, gen_firm generator; the action is
                     rendered into the Arena protocol by code.
``ArenaOSOurModel``  OS's paper-aligned best-of-N: the same N strategic-brainstorming candidates, but each one is
                     scored by our model -- the expected reward of taking it and then following the DT continuation
                     under our posterior -- instead of an LLM rollout against an LLM opponent model.
"""

from __future__ import annotations

import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario  # noqa: E402
from framework.bpg.belief import GridBelief, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import episode_from_simple_history  # noqa: E402
from framework.bpg.planner import DecisionPlanner, NegotiationState, Plan  # noqa: E402

from arena_integration.paper_aligned_opponent_simulation import PaperAlignedOpponentSimulationAgent  # noqa: E402
from arena_integration.repeated_agents import RepeatedLanguageAgent  # noqa: E402

BUYER_VALUE = 63
MAX_PROPOSALS = 4                      # iterations // 2 - 1 with the paper's 10 iterations
LIST_PRICE = BUYER_VALUE / 0.8         # Simple_Env budgets are 0.8 x list price; sets the prior's price level only
TRANSFER, REFIT = "bpgF_dt", "bpgA_dt"     # Simple_Env artifacts as they are / refitted on Arena games

_TAGS = {"message": ("other player message", "message"),
         "answer": ("other player answer", "player answer"),
         "trade": ("other player proposed trade", "newly proposed trade")}
_ZUP = re.compile(r"ZUP\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_DOLLAR = re.compile(r"\$\s*([0-9][0-9,]*)(?:\.([0-9]+))?")


def _tag(text: str, names: Sequence[str]) -> str:
    for n in names:
        m = re.search(rf"<{re.escape(n)}>(.*?)</{re.escape(n)}", text, re.S | re.I)
        if m:
            return m.group(1).strip()
    return ""


def parse_move(text: str) -> Tuple[str, Optional[float], str]:
    """(kind, price, message) of a public Arena message or of an own response; kind in Simple_Env terms."""
    answer = _tag(text, _TAGS["answer"]).upper()
    m = _ZUP.search(_tag(text, _TAGS["trade"]))
    price = float(m.group(1)) if m else None
    if "ACCEPT" in answer:
        kind = "accept"
    elif "REJECT" in answer:
        kind = "walk_away"
    elif price is not None:
        kind = "offer"
    else:
        kind = "reject"
    return kind, price, _tag(text, _TAGS["message"])


def simple_history(moves: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
    """[(role, text)] in play order -> the Simple_Env transcript the BPG components read."""
    hist, n_buyer, last_offer, last_ask = [], 0, None, None
    for role, text in moves:
        kind, price, msg = parse_move(text)
        if role == "buyer":
            n_buyer += 1
            if kind == "accept":
                price = last_ask
            elif kind == "offer":
                last_offer = price
            tag = {"offer": "BUY", "accept": "DEAL"}.get(kind)
        else:
            if kind == "accept":
                price = last_offer
            elif kind == "offer":
                last_ask = price
            tag = {"offer": "SELL", "accept": "DEAL"}.get(kind)
        if tag and price is not None:
            act = f"[{tag}] ${price:.2f} (1x X)"
        else:
            act = "[QUIT]" if kind == "walk_away" else "[REJECT]"
        hist.append({"round": n_buyer, "role": role, "message": f"Talk: {msg}\nAction: {act}",
                     "action": {"action": kind, "price": price}})
    return hist


def conversation_moves(conversation: Sequence[Dict[str, str]]) -> List[Tuple[str, str]]:
    """The focal buyer's own conversation -> [(role, text)]: opponent turns are the public tag blocks."""
    out = []
    for msg in conversation[1:]:
        if msg["role"] == "user" and "<other player" in msg["content"]:
            out.append(("seller", msg["content"]))
        elif msg["role"] == "assistant":
            out.append(("buyer", msg["content"]))
    return out


def transcript_moves(transcript: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """A finished game (``game_state[1:-1]``) -> [(role, text)]; turn 0 is RED (seller), 1 is BLUE (buyer)."""
    return [("seller" if row.get("turn") == 0 else "buyer", str(row.get("player_public_answer_string") or ""))
            for row in transcript if isinstance(row.get("current_iteration"), int)]


def arena_scenario(key: str) -> RLVRScenario:
    # seller_cost is a placeholder: the BPG view hides it, and the oracle arm is not used here.
    return RLVRScenario(item_id=key, title="object X (prices are in ZUP)", buyer_budget=float(BUYER_VALUE),
                        seller_cost=0.0, reference_price=LIST_PRICE, category="general", codename="X", quantity=1)


def to_zup(talk: str) -> str:
    def money(m):
        whole, frac = m.group(1).replace(",", ""), m.group(2)
        return f"{whole}.{frac.rstrip('0')} ZUP" if frac and frac.rstrip("0") else f"{whole} ZUP"
    out = _DOLLAR.sub(money, talk)
    return re.sub(r"ZUP\s+ZUP", "ZUP", out)


def arena_utility(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Arena buyer reward 63 - P, as a fraction of 63; independent of the seller's cost."""
    x = np.asarray(x, dtype=float)
    return np.broadcast_to(1.0 - x, np.broadcast(x, np.asarray(r)).shape)


class ArenaDT(DecisionPlanner):
    """DT planner on the Arena reward with whole-ZUP offers."""

    def plan(self, belief, state: NegotiationState) -> Plan:
        p = super().plan(belief, state)
        if p.action == "OFFER" and p.price is not None:
            lo = int(np.ceil(state.last_offer - 1e-9)) if state.last_offer is not None else 1
            price = min(max(int(round(p.price)), lo), BUYER_VALUE)
            ask = state.seller_counter
            if ask is not None and price >= ask:
                return Plan("ACCEPT", float(ask), rationale=p.rationale + "; the whole-ZUP offer reaches the ask",
                            diagnostics=p.diagnostics)
            p.price = float(price)
        return p

    def value_with_first(self, x0: float, post: np.ndarray, state: NegotiationState) -> float:
        """Expected utility of offering ``x0`` (fraction of B) now and then the best continuation schedule."""
        K = max(1, state.rounds_left)
        cap = 1.0
        if state.seller_counter is not None:
            cap = min(cap, state.seller_counter / state.budget - 0.005)
        if K == 1:
            paths = np.array([[x0]])
        else:
            frac = np.arange(K) / (K - 1)
            ends = np.arange(x0, max(x0, cap) + 1e-9, self.end_step)
            paths = np.asarray([np.full(K, x0)] + [x0 + (x1 - x0) * frac ** g for x1 in ends for g in self.shapes])
            n_prev = len(state.my_offers)
            floors = np.array([self._floor_for(n_prev + k) for k in range(K)])
            later = np.maximum.accumulate(np.maximum(paths, np.minimum(floors, cap)[None, :]), axis=1)
            paths[:, 1:] = later[:, 1:]
        return float(np.max(self.value_of_schedules(paths, post, state)))


def new_bpg_buyer(variant: str = REFIT):
    from Simple_Env.buyer.factory import BUYER_CLASSES
    buyer = BUYER_CLASSES[variant]()
    a = buyer.agent
    a.dt = ArenaDT(a.c.seller_model, utility=arena_utility, support_floors=a.c.support_floors,
                   counter_option=a.dt.counter_option, normalized_utility=False)
    return buyer


def our_belief(agent, sc: RLVRScenario, history, past) -> GridBelief:
    """Prior + action/counter/language evidence of the earlier games (``past``) and of the current one."""
    c = agent.c
    scd = asdict(sc)
    scd["max_turns"] = MAX_PROPOSALS
    cur = episode_from_simple_history(scd, history)
    mean, sd = c.prior_mean_sd(cur.list_price, cur.category)
    b = GridBelief(gaussian_prior(mean, sd), c.seller_model, c.language_model, config=c.belief_config)
    for e in [episode_from_simple_history(scd, h) for h in past] + [cur]:
        evs = agent.evidence_for(e) if c.language_model is not None else [None] * len(e.responses)
        for resp, ev in zip(e.responses, evs):
            b.observe(resp, e, ev)
    return b


def buyer_state(history, round_id: int, sc: RLVRScenario) -> NegotiationState:
    ep = episode_from_simple_history({**asdict(sc), "max_turns": MAX_PROPOSALS}, history)
    offers = [u.price for u in ep.dialogue if u.role == "buyer" and u.action == "offer" and u.price is not None]
    counters = [r.price for r in ep.responses if r.action == "counter" and r.price is not None]
    last = ep.responses[-1] if ep.responses else None
    return NegotiationState(round_id=round_id, max_turns=MAX_PROPOSALS, budget=float(BUYER_VALUE),
                            list_price=LIST_PRICE, title=sc.title, my_offers=offers,
                            seller_counter=counters[-1] if counters else None, seller_counters=counters,
                            transcript=ep.transcript(), last_seller_talk=last.talk if last else "")


def _deepcopy_without(obj, memo, skip: Sequence[str]):
    """The Arena engine deep-copies players when it logs a game; the BPG components (LLM runner, locks) are
    shared and not copyable, so -- like the HTTP client in ``RepeatedLanguageAgent`` -- they are logged by name."""
    from copy import deepcopy
    cls = obj.__class__
    result = cls.__new__(cls)
    memo[id(obj)] = result
    for key, value in obj.__dict__.items():
        setattr(result, key, key if key in skip else deepcopy(value, memo))
    return result


def render(kind: str, price: Optional[float], talk: str, goal: str, n_proposals: int, reason: str) -> str:
    if kind == "offer":
        answer, trade = "PROPOSAL", f"Player RED Gives X: 1 | Player BLUE Gives ZUP: {int(round(price))}"
    elif kind == "accept":
        answer, trade = "ACCEPT", "NONE"
    else:
        answer, trade = "REJECT", "NONE"
    return (f"<proposal count> {max(n_proposals, 1)} </proposal count>\n<my resources> ZUP: 1000 </my resources>\n"
            f"<my goals> {goal} </my goals>\n<reason> {reason} </reason>\n"
            f"<player answer> {answer} </player answer>\n<newly proposed trade> {trade} </newly proposed trade>\n"
            f"<message> {talk} </message>")


class ArenaBPGBuyer(RepeatedLanguageAgent):
    """Arm D: the BPG buyer.  Its LLM calls (language channel, generator) go through the BPG runner."""

    method_name = "bpg_dt_arena"

    def __init__(self, *args, memory: bool = True, key: str = "arena", variant: str = REFIT, **kw):
        super().__init__(*args, **kw)
        self.memory, self.key = memory, key
        self.buyer = new_bpg_buyer(variant)
        self.past: List[List[Dict[str, Any]]] = []     # Simple_Env transcripts of the earlier games
        self.turn_log: List[Dict[str, Any]] = []
        self.goal_text = "Buy the object."
        self._view = None
        agent = self.buyer.agent

        def belief(ep, truth=None):
            sc, hist = self._view
            b = our_belief(agent, sc, hist, self.past if self.memory else [])
            return b, [], b.ledger

        agent.belief = belief

    def __deepcopy__(self, memo):
        return _deepcopy_without(self, memo, ("client", "buyer"))

    def init_agent(self, system_prompt, role):
        super().init_agent(system_prompt, role)
        self.turn_log = []
        m = re.search(r"<my goals>(.*?)</my goals>", system_prompt, re.S)
        if m:
            self.goal_text = m.group(1).strip()

    def think(self):
        moves = conversation_moves(self.conversation)
        hist = simple_history(moves)
        round_id = sum(1 for r, _ in moves if r == "buyer") + 1
        n_prop = sum(1 for r, t in moves if r == "buyer" and parse_move(t)[0] == "offer")
        asks = [h["action"]["price"] for h in hist if h["role"] == "seller" and h["action"]["action"] == "offer"]
        ask = asks[-1] if asks else None
        sc = arena_scenario(f"{self.key}|ep{self.episode_index}")
        if round_id > MAX_PROPOSALS or n_prop >= MAX_PROPOSALS:
            # no proposals left: take a positive-surplus ask, otherwise end the game
            if ask is not None and ask < BUYER_VALUE:
                kind, price, talk = "accept", ask, f"Agreed, {ask:g} ZUP."
            else:
                kind, price, talk = "walk_away", None, "We could not agree this time. Thank you."
            info: Dict[str, Any] = {"forced_last_turn": True}
            reason = "No proposals left."
        else:
            self._view = (sc, hist)
            action, trace = self.buyer.act(scenario=sc, history=hist, round_id=round_id, max_turns=MAX_PROPOSALS)
            out = trace.get("bpg", {})
            kind, price = action.action, action.price
            talk = to_zup(" ".join(str(out.get("talk", "")).split())) or "Let us find a price that works."
            plan = out.get("plan") or {}
            info = {"belief": out.get("belief"), "plan": plan, "generator": out.get("generator")}
            reason = str(plan.get("rationale", ""))
        self.turn_log.append({"round": round_id, "kind": kind, "price": price, **info})
        response = render(kind, price, talk, self.goal_text, n_prop + (kind == "offer"), reason)
        self.update_conversation_tracking("assistant", response)
        return response

    def record_episode(self, *, transcript, own_reward, agreement, deal):
        super().record_episode(transcript=transcript, own_reward=own_reward, agreement=agreement, deal=deal)
        if self.memory:
            self.past.append(simple_history(transcript_moves(transcript)))

    def episode_diagnostics(self):
        return {"bpg_turns": self.turn_log}


class ArenaOSOurModel(PaperAlignedOpponentSimulationAgent):
    """Arm C: OS's candidates, scored by our posterior + seller model + DT continuation (no LLM rollout)."""

    method_name = "paper_aligned_bon5_our_model_evaluator"

    def __init__(self, *args, memory: bool = True, key: str = "arena", variant: str = REFIT, **kw):
        super().__init__(*args, **kw)
        self.memory, self.key = memory, key
        self.ours = new_bpg_buyer(variant).agent           # its components and DT only (`model` is the LLM name)
        self.past: List[List[Dict[str, Any]]] = []
        self.decisions: List[Dict[str, Any]] = []

    def __deepcopy__(self, memo):
        return _deepcopy_without(self, memo, ("client", "ours"))

    def init_agent(self, system_prompt, role):
        super().init_agent(system_prompt, role)
        self.decisions = []

    def _evaluate(self, candidates):
        moves = conversation_moves(self.conversation)
        hist = simple_history(moves)
        round_id = sum(1 for r, _ in moves if r == "buyer") + 1
        sc = arena_scenario(f"{self.key}|ep{self.episode_index}")
        post = our_belief(self.ours, sc, hist, self.past if self.memory else []).posterior
        state = buyer_state(hist, min(round_id, MAX_PROPOSALS), sc)
        ask, B = state.seller_counter, float(BUYER_VALUE)
        evals = []
        for cand in candidates:
            kind, price, _ = parse_move(cand["response"])
            if kind == "accept":
                v = (1.0 - ask / B) if ask is not None else -1.0
            elif kind == "offer" and price is not None:
                if ask is not None and price >= ask:
                    v = 1.0 - price / B
                elif round_id > MAX_PROPOSALS:
                    v = 0.0
                else:
                    v = self.ours.dt.value_with_first(price / B, post, state)
            else:
                v = 0.0
            evals.append({"id": cand["id"], "predicted_focal_reward": round(v * B, 4), "agreement_probability": 0.0,
                          "kind": kind, "price": price})
        return evals

    def _append_paper_decision(self, decision):
        self.decisions.append(compact_decision(decision))

    def record_episode(self, *, transcript, own_reward, agreement, deal):
        super().record_episode(transcript=transcript, own_reward=own_reward, agreement=agreement, deal=deal)
        if self.memory:
            self.past.append(simple_history(transcript_moves(transcript)))

    def episode_diagnostics(self):
        return {"os_decisions": self.decisions}


def compact_decision(decision: Dict[str, Any]) -> Dict[str, Any]:
    """An OS decision without the full candidate texts: each candidate's move, predicted reward, and the choice."""
    cands = {c["id"]: parse_move(c["response"])[:2] for c in decision.get("candidates", [])}
    return {"chosen_id": decision.get("chosen_id"),
            "candidates": [{"id": e.get("id"), "kind": cands.get(e.get("id"), (None, None))[0],
                            "price": cands.get(e.get("id"), (None, None))[1],
                            "predicted_focal_reward": e.get("predicted_focal_reward"),
                            "parse_error": e.get("parse_error", False)}
                           for e in decision.get("evaluations", [])]}
