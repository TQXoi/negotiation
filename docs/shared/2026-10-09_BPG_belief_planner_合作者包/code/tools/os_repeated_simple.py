#!/usr/bin/env python
"""Opponent Simulation (arXiv 2602.19309) reproduced on Simple_Env, against BPG -- repeated and from-scratch play.

Design and pre-registered criteria: docs/simple/2026-10-01_OS复现_重复博弈对比设计_CN.md.

Settings
  R  the same item and seller (fixed cost) for T episodes; both sides see the public record
     (Talk + Action + outcome) of the earlier episodes, as in OS's repeated protocol;
  S  the same T episodes with no memory on either side;
  Rb as R, but only the buyer remembers (the seller starts every episode fresh) -- separates the
     seller's adaptation from the buyer's own use of memory.
Buyer arms
  A  llm      the RLVR paper's buyer prompt (+ memory in R), validated actions;
  B  os       OS: strategic brainstorming of N candidates, each simulated to the end of the episode
              against an LLM opponent model (in-context summary of the seller's past behaviour + optimism);
  C  os_bpg   the same BoN, but the simulated seller is our belief + seller-response model
              (r drawn from the posterior, which accumulates evidence across episodes in R);
  D  bpg      our DT planner on our belief (belief accumulates across episodes in R);
  E  bpg_decay as D, but earlier episodes' evidence is discounted: episode k back gets weight alpha * lam**(k-1)
              (--decay lam, --alpha alpha), so the belief neither collapses nor ignores a seller that changes;
  F  bpg_decay_rep  as E, with the seller model refitted on repeated-game games on training items
              (variant bpgF_dt_rep, artifacts checkpoints/bpg/simple_first128_v2b_rep);
  G  bpg_tough  BPG whose belief also tracks the seller's toughness (framework/bpg/toughness.py, parameters from
              --tough-params) and whose DT planner averages a toughness-tilted forward model over the joint posterior;
              in R both r and toughness accumulate across games.
B and C differ only in the opponent model, so C - B compares the two "beliefs".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("NEGOTIATION_REDACT_PRIVATE_THOUGHT", "1")
os.environ.setdefault("OPENAI_API_KEY", "dummy")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import requests  # noqa: E402

from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import (  # noqa: E402
    RLVRScenario, RegulatedLLMSeller, format_action_message, format_transcript, last_price, parse_action,
    run_episode, validate_buyer_action)
from experiments.model_clients import make_model_client  # noqa: E402
from framework.bpg.belief import GridBelief, gaussian_prior  # noqa: E402
from framework.bpg.dialogue import episode_from_simple_history  # noqa: E402
from framework.bpg.seller_model import GRID, Context  # noqa: E402
from Simple_Env.buyer.rlvr_paper_baseline import RLVRPaperUntrainedBuyer  # noqa: E402

TEST = "Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl"
_SC = {f.name for f in fields(RLVRScenario)}
ANCHOR = "\nConversation so far:"


# ------------------------------------------------------------------ LLM access
class Chat:
    def __init__(self, base_url: str, model: str):
        self.url, self.model = base_url.rstrip("/") + "/chat/completions", model
        self.s = requests.Session()
        self.s.mount("http://", requests.adapters.HTTPAdapter(pool_connections=512, pool_maxsize=512))

    def __call__(self, prompt: str, temperature: float = 1.0, max_tokens: int = 600) -> str:
        for attempt in range(3):
            try:
                r = self.s.post(self.url, timeout=600, json={
                    "model": self.model, "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature, "top_p": 1.0, "max_tokens": max_tokens,
                    "seed": random.SystemRandom().getrandbits(24)})
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                time.sleep(2 + 3 * attempt)
        return ""


class _Inject:
    """Model-client wrapper that inserts a memory block before the transcript of any prompt."""

    def __init__(self, client):
        self.client, self.block = client, ""

    def generate(self, prompt, **kw):
        if self.block:
            prompt = prompt.replace(ANCHOR, "\n" + self.block + ANCHOR, 1)
        return self.client.generate(prompt, **kw)


# ------------------------------------------------------------------ memory
_TALK = re.compile(r"Talk:\s*(.*)", re.I)
_ACT = re.compile(r"Action:\s*(.*)", re.I)


def digest(k: int, rec: Dict[str, Any]) -> str:
    lines = [f"Negotiation {k}:"]
    for t in rec["transcript"]:
        msg = t.get("message") or ""
        talk = (_TALK.search(msg).group(1).strip() if _TALK.search(msg) else "")[:160]
        act = (_ACT.search(msg).group(1).strip() if _ACT.search(msg) else "")[:60]
        lines.append(f"  round {t['round']} {t['role'].upper()}: {talk} | {act}")
    out = (f"deal at ${rec['final_price']:.2f}" if rec["status"] == "deal" and rec.get("final_price") is not None
           else {"walk_away": "no deal (someone quit)", "no_deal": "no deal (turns ran out)"}.get(rec["status"], rec["status"]))
    lines.append(f"  outcome: {out}")
    return "\n".join(lines)


def memory_block(past: Sequence[Dict[str, Any]], who: str) -> str:
    if not past:
        return ""
    other = "seller" if who == "buyer" else "buyer"
    head = (f"Previous negotiations with this same {other} over this same product (oldest first). "
            f"The {other}'s private limit is the same in every negotiation.")
    return head + "\n" + "\n".join(digest(i + 1, r) for i, r in enumerate(past)) + "\n"


# ------------------------------------------------------------------ A: LLM buyer (also the OS base policy)
class LLMBuyer:
    def __init__(self, chat: Chat, temperature: float = 1.0):
        self.chat, self.temperature, self.past = chat, temperature, []

    def prompt(self, sc, history, round_id, max_turns) -> str:
        p = RLVRPaperUntrainedBuyer._paper_buyer_prompt(None, sc, history, round_id, max_turns)
        block = memory_block(self.past, "buyer")
        if block:
            p = p.replace(ANCHOR, "\n" + block + "Use what you learned about this seller.\n" + ANCHOR, 1)
        return p

    def respond(self, prompt, sc, history, round_id, max_turns):
        raw = self.chat(prompt, self.temperature, 600)
        action, _ = validate_buyer_action(parse_action("buyer", raw), sc, history, round_id, max_turns)
        return action

    def act(self, *, scenario, history, round_id, max_turns):
        a = self.respond(self.prompt(scenario, history, round_id, max_turns), scenario, history, round_id, max_turns)
        return a, {"arm": "llm"}


# ------------------------------------------------------------------ opponent models
OPP_PROMPT = """You are simulating a seller in a price negotiation so that a buyer can anticipate the seller's reply.
Predict, as accurately as possible, the next message this particular seller will send.
The seller wants to sell as high as possible and never sells below its private cost, which you do not know.
The seller replies in this format:
Thought: <its private reasoning>
Talk: <what it says>
Action: one of [SELL] $M ({qty}x {code}) to propose a price, [REJECT], [DEAL] $M ({qty}x {code}) to accept the buyer's last offer exactly, or [QUIT].

Product: codename {code}, "{title}", list price ${lp:.2f}.
What this seller did in previous negotiations with the same buyer: {summary}

Conversation so far:
{transcript}
Current round: {round_id}/{max_turns}.
If you are unsure how the seller would respond, predict the reply that is most favourable to the buyer.
Return only the seller's next message in the Thought/Talk/Action format."""

SUMMARY_PROMPT = """Below are previous price negotiations between the same buyer and seller over "{title}" (list price ${lp:.2f}).
Summarize the seller's behaviour in at most 5 sentences: how high it opens, how fast and in what steps it concedes,
which buyer offers it accepted or rejected, the lowest price it ever offered or accepted, and when it walked away.

{digests}"""


class LLMOpponent:
    def __init__(self, chat: Chat):
        self.chat, self.summary = chat, "none (this is the first negotiation)."

    def start_episode(self, sc, past):
        if past:
            s = self.chat(SUMMARY_PROMPT.format(title=sc.title, lp=sc.reference_price,
                                                digests="\n".join(digest(i + 1, r) for i, r in enumerate(past))), 0.3, 400)
            self.summary = s or "unknown."
        else:
            self.summary = "none (this is the first negotiation)."

    def reply(self, sc, h, round_id, max_turns, rng):
        raw = self.chat(OPP_PROMPT.format(qty=sc.quantity, code=sc.codename_or_default(), title=sc.title,
                                          lp=sc.reference_price, summary=self.summary,
                                          transcript=format_transcript(h, viewer_role="seller"),
                                          round_id=round_id, max_turns=max_turns), 0.7, 500)
        a = parse_action("seller", raw)
        if not a.valid or a.action not in {"offer", "accept", "reject", "walk_away"}:
            raw = "Thought: (unclear)\nTalk: I can't accept that.\nAction: [REJECT]"
            a = parse_action("seller", raw)
        return a, raw


class BeliefTracker:
    """Our belief, accumulating evidence across the episodes against the same seller."""

    def __init__(self, bpg_buyer, decay: float = 1.0, alpha: float = 1.0):
        self.agent = bpg_buyer.agent
        self.c = self.agent.c
        self.decay, self.alpha = decay, alpha

    def _observe(self, b, e):
        evs = self.agent.evidence_for(e) if self.c.language_model is not None else [None] * len(e.responses)
        for resp, ev in zip(e.responses, evs):
            b.observe(resp, e, ev)

    def belief(self, sc, history, past, max_turns):
        scd = asdict(sc); scd["max_turns"] = max_turns
        cur = episode_from_simple_history(scd, history)
        mean, sd = self.c.prior_mean_sd(cur.list_price, cur.category)
        prior = gaussian_prior(mean, sd)
        if self.decay == 1.0 and self.alpha == 1.0:
            b = GridBelief(prior, self.c.seller_model, self.c.language_model, config=self.c.belief_config)
            for r in past:
                self._observe(b, episode_from_simple_history(scd, r["transcript"]))
        else:
            # each past episode's evidence, measured from a flat start, is added with a discounted weight
            logp = np.log(np.maximum(prior, 1e-300))
            flat = np.full(len(GRID), 1.0 / len(GRID))
            n = len(past)
            for k, r in enumerate(past):
                bk = GridBelief(flat, self.c.seller_model, self.c.language_model, config=self.c.belief_config)
                self._observe(bk, episode_from_simple_history(scd, r["transcript"]))
                logp = logp + self.alpha * self.decay ** (n - 1 - k) * (bk.log_post - np.log(flat))
            p = np.exp(logp - logp.max())
            b = GridBelief(p / p.sum(), self.c.seller_model, self.c.language_model, config=self.c.belief_config)
        self._observe(b, cur)
        return b


class BPGOpponent:
    """Seller simulated from our belief: r ~ posterior once per rollout, actions ~ seller-response model."""

    def __init__(self, tracker: BeliefTracker):
        self.t, self.sm, self.post = tracker, tracker.c.seller_model, None

    def start_decision(self, sc, history, past, max_turns):
        self.post = self.t.belief(sc, history, past, max_turns).posterior

    def draw_r(self, rng):
        return float(rng.choice(GRID, p=self.post))

    def reply(self, sc, h, round_id, max_turns, rng, r):
        B = sc.buyer_budget
        offers = [t["action"]["price"] for t in h if t["role"] == "buyer" and (t.get("action") or {}).get("action") == "offer"
                  and (t.get("action") or {}).get("price") is not None]
        counters = [t["action"]["price"] for t in h if t["role"] == "seller" and (t.get("action") or {}).get("action") == "offer"
                    and (t.get("action") or {}).get("price") is not None]
        x = offers[-1] / B if offers else None
        ctx = Context.build(x, offers[-2] / B if len(offers) > 1 else None, counters[-1] / B if counters else None,
                            round_id, max_turns, sc.reference_price / B)
        probs = self.sm.action_probs(ctx, np.array([r]))
        acts = ["accept", "counter", "reject", "walk"]
        p = np.array([float(probs.get(a, np.zeros(1))[0]) for a in acts])
        if x is None or x < r:
            p[0] = 0.0
        p = p / p.sum() if p.sum() > 0 else np.array([0, 1.0, 0, 0])
        a = acts[int(rng.choice(4, p=p))]
        if a == "accept":
            raw = format_action_message("seller", "DEAL", offers[-1], sc, "Alright, deal.")
        elif a == "counter":
            table = self.sm.counter_tables[min(len(counters), self.sm.N_ORDINALS - 1)]
            idx = int(np.clip(np.round((r - GRID[0]) / (GRID[1] - GRID[0])), 0, len(GRID) - 1))
            edges = table.EDGES
            lo = max(r, (x or 0.0) + 0.005)
            w = table.table[idx] * np.diff(edges) * (edges[1:] > lo)
            if w.sum() <= 0:
                c = max(lo, sc.reference_price / B)
            else:
                k = int(rng.choice(len(w), p=w / w.sum()))
                c = float(rng.uniform(max(edges[k], lo), min(edges[k + 1], max(edges[k], lo) + 0.1)))
            raw = format_action_message("seller", "SELL", round(c * B, 2), sc, "I can let it go for this price.")
        elif a == "reject":
            raw = "Thought: (simulated)\nTalk: I can't accept that offer.\nAction: [REJECT]"
        else:
            raw = "Thought: (simulated)\nTalk: We are too far apart.\nAction: [QUIT]"
        return parse_action("seller", raw), raw


# ------------------------------------------------------------------ B / C: OS best-of-N with opponent simulation
BRAINSTORM = ("Before replying, brainstorm exactly {n} distinct high-level negotiation strategies for your next message, "
              "using what you know about this seller. Output only a numbered list, one strategy per line, formatted as "
              "'1. <name>: <one-sentence description>'.")
FOLLOW = "Write your next message following this strategy: {s}\nReturn only your next buyer message in the required Thought/Talk/Action format."


class OSBuyer(LLMBuyer):
    def __init__(self, chat: Chat, opponent, n: int = 5):
        super().__init__(chat)
        self.opp, self.n, self.episode_started = opponent, n, False
        self.pool = ThreadPoolExecutor(max_workers=n)

    def new_episode(self, sc):
        if isinstance(self.opp, LLMOpponent):
            self.opp.start_episode(sc, self.past)

    def _terminal_after_buyer(self, a, h, B):
        if a.action == "accept":
            s = last_price(h[:-1], "seller")
            return (B - a.price) if (s is not None and a.price is not None and abs(a.price - s) <= 1e-6) else 0.0
        if a.action == "walk_away" or not a.valid:
            return 0.0
        return None

    def simulate(self, sc, history, round_id, max_turns, cand_action, cand_raw, seed):
        rng = np.random.default_rng(seed)
        B = sc.buyer_budget
        r = self.opp.draw_r(rng) if isinstance(self.opp, BPGOpponent) else None
        h = list(history) + [{"round": round_id, "role": "buyer", "message": cand_action.raw, "action": cand_action.to_dict()}]
        v = self._terminal_after_buyer(cand_action, h, B)
        rd = round_id
        seller_turn = cand_action.action != "reject"      # as in run_episode: a buyer [REJECT] gets no reply that round
        while v is None:
            if seller_turn:
                if isinstance(self.opp, BPGOpponent):
                    s, sraw = self.opp.reply(sc, h, rd, max_turns, rng, r)
                else:
                    s, sraw = self.opp.reply(sc, h, rd, max_turns, rng)
                h.append({"round": rd, "role": "seller", "message": sraw, "action": s.to_dict()})
                if s.action == "accept":
                    return (B - s.price) if s.price is not None and s.price <= B + 1e-9 else 0.0
                if s.action == "walk_away":
                    return 0.0
            rd += 1
            if rd > max_turns:
                return 0.0
            a = self.respond(self.prompt(sc, h, rd, max_turns), sc, h, rd, max_turns)
            h.append({"round": rd, "role": "buyer", "message": a.raw, "action": a.to_dict()})
            v = self._terminal_after_buyer(a, h, B)
            seller_turn = a.action != "reject"
        return v

    def act(self, *, scenario, history, round_id, max_turns):
        sc = scenario
        if round_id == 1 or not self.episode_started:
            self.new_episode(sc)
            self.episode_started = True
        base = self.prompt(sc, history, round_id, max_turns)
        head = base.rsplit("\nReturn only", 1)[0]
        lines = self.chat(head + "\n\n" + BRAINSTORM.format(n=self.n), 1.0, 700)
        strategies = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in lines.splitlines() if re.match(r"^\s*\d+[.)]", l)]
        strategies = (strategies + ["make a reasonable offer that moves toward a deal"] * self.n)[: self.n]
        cands = list(self.pool.map(lambda s: self.respond(head + "\n\n" + FOLLOW.format(s=s), sc, history, round_id, max_turns),
                                   strategies))
        if isinstance(self.opp, BPGOpponent):
            self.opp.start_decision(sc, history, self.past, max_turns)
        seeds = [random.SystemRandom().getrandbits(31) for _ in cands]
        vals = list(self.pool.map(lambda kc: self.simulate(sc, history, round_id, max_turns, kc[1], kc[1].raw, seeds[kc[0]]),
                                  list(enumerate(cands))))
        best = [i for i, v in enumerate(vals) if v >= max(vals) - 1e-9]
        k = random.SystemRandom().choice(best)          # ties (e.g. all rollouts end without a deal) broken at random
        return cands[k], {"arm": "os", "strategies": strategies, "candidates": [c.to_dict() for c in cands],
                          "sim_values": vals, "chosen": k}


# ------------------------------------------------------------------ D: BPG with memory
def make_bpg_buyer(tracker_holder: Dict[str, Any], decay: float = 1.0, alpha: float = 1.0, variant: str = "bpgF_dt"):
    from Simple_Env.buyer.factory import BUYER_CLASSES
    buyer = BUYER_CLASSES[variant]()
    tracker = BeliefTracker(buyer, decay, alpha)
    agent = buyer.agent

    def belief(ep, truth=None):
        sc, history, max_turns = tracker_holder["state"]
        b = tracker.belief(sc, history, tracker_holder["past"], max_turns)
        return b, [], b.ledger

    agent.belief = belief
    orig_act = buyer.act

    def act(*, scenario, history, round_id, max_turns):
        tracker_holder["state"] = (scenario, history, max_turns)
        return orig_act(scenario=scenario, history=history, round_id=round_id, max_turns=max_turns)

    buyer.act = act
    return buyer, tracker


# ------------------------------------------------------------------ G: BPG with seller toughness
class ToughTracker(BeliefTracker):
    def __init__(self, bpg_buyer, tm):
        super().__init__(bpg_buyer)
        self.tm = tm

    def belief(self, sc, history, past, max_turns):
        from framework.bpg.toughness import ToughBelief
        scd = asdict(sc); scd["max_turns"] = max_turns
        cur = episode_from_simple_history(scd, history)
        mean, sd = self.c.prior_mean_sd(cur.list_price, cur.category)
        b = ToughBelief(gaussian_prior(mean, sd), self.tm, self.c.language_model, self.c.belief_config)
        for e in [episode_from_simple_history(scd, r["transcript"]) for r in past] + [cur]:
            evs = self.agent.evidence_for(e) if self.c.language_model is not None else [None] * len(e.responses)
            for resp, ev in zip(e.responses, evs):
                b.observe(resp, e, ev)
        return b


def make_tough_buyer(tracker_holder: Dict[str, Any], params_path: str):
    from Simple_Env.buyer.factory import BUYER_CLASSES
    from framework.bpg.toughness import ToughnessModel, ToughPlanner
    buyer = BUYER_CLASSES["bpgF_dt"]()
    agent = buyer.agent
    tm = ToughnessModel(agent.c.seller_model, json.loads(Path(params_path).read_text())["fit"]["params"])
    tracker = ToughTracker(buyer, tm)
    agent.dt = ToughPlanner(agent.c.seller_model, tm, support_floors=agent.c.support_floors,
                            counter_option=agent.dt.counter_option)

    def belief(ep, truth=None):
        sc, history, max_turns = tracker_holder["state"]
        b = tracker.belief(sc, history, tracker_holder["past"], max_turns)
        return b, [], []

    agent.belief = belief
    orig_act = buyer.act

    def act(*, scenario, history, round_id, max_turns):
        tracker_holder["state"] = (scenario, history, max_turns)
        return orig_act(scenario=scenario, history=history, round_id=round_id, max_turns=max_turns)

    buyer.act = act
    return buyer


# ------------------------------------------------------------------ driver
def run_item(arm, setting, sc, args, chat, seller_client, out_path, done, lock):
    T = args.episodes
    past = list(done)
    holder = {"past": past}
    if arm == "llm":
        buyer = LLMBuyer(chat)
    elif arm == "os":
        buyer = OSBuyer(chat, LLMOpponent(chat), args.n)
    elif arm == "os_bpg":
        bpg, tracker = make_bpg_buyer(holder)
        buyer = OSBuyer(chat, BPGOpponent(tracker), args.n)
    elif arm == "bpg_decay":
        buyer, _ = make_bpg_buyer(holder, args.decay, args.alpha)
    elif arm == "bpg_tough":
        buyer = make_tough_buyer(holder, str(ROOT / args.tough_params))
    elif arm == "bpg_decay_rep":
        buyer, _ = make_bpg_buyer(holder, args.decay, args.alpha, variant="bpgF_dt_rep")
    else:
        buyer, _ = make_bpg_buyer(holder)
    inject = _Inject(seller_client)
    seller = RegulatedLLMSeller(inject, 4000, 0.7, 1.0, "neutral")
    for t in range(len(past), T):
        mem = past if setting in ("R", "Rb") else []
        holder["past"] = mem
        if hasattr(buyer, "past"):
            buyer.past = mem
        if isinstance(buyer, OSBuyer):
            buyer.episode_started = False
        inject.block = memory_block(mem, "seller") if setting == "R" else ""
        ep = run_episode(variant=f"{arm}_{setting}", scenario=sc, rollout=t, buyer=buyer, seller=seller,
                         max_turns=args.max_turns)
        rec = {"arm": arm, "setting": setting, "item": sc.item_id, "episode": t, **asdict(ep)}
        past.append(rec)
        with lock, open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if isinstance(buyer, OSBuyer):
        buyer.pool.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="llm,os,os_bpg,bpg")
    ap.add_argument("--settings", default="R,S")
    ap.add_argument("--items", type=int, default=32)
    ap.add_argument("--item-offset", type=int, default=0, help="first item (file order of first-128)")
    ap.add_argument("--scenarios", default=TEST, help="scenario file (default: first-128 test split)")
    ap.add_argument("--tough-params", default="runs/bpg/toughness_eval_v2/report.json")
    ap.add_argument("--decay", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="Qwen3-30B-A3B-Instruct-2507-base")
    ap.add_argument("--out", default="runs/os_repeated")
    args = ap.parse_args()
    os.environ.setdefault("NEGOTIATION_BPG_MODEL", f"openai@{args.base_url}:{args.model}")
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NEGOTIATION_BPG_CACHE", str(out / "bpg_llm_cache.jsonl"))
    scen = [RLVRScenario(**{k: v for k, v in json.loads(l).items() if k in _SC}) for l in open(ROOT / args.scenarios) if l.strip()]
    scen = scen[args.item_offset: args.item_offset + args.items]
    chat = Chat(args.base_url, args.model)
    seller_client = make_model_client(f"openai@{args.base_url}:{args.model}")
    lock = threading.Lock()
    jobs = []
    for arm in args.arms.split(","):
        for setting in args.settings.split(","):
            path = out / f"{arm}_{setting}.jsonl"
            prev: Dict[str, List[Dict]] = {}
            if path.exists():
                for line in open(path):
                    r = json.loads(line); prev.setdefault(r["item"], []).append(r)
            for sc in scen:
                done = sorted(prev.get(sc.item_id, []), key=lambda r: r["episode"])
                if len(done) < args.episodes:
                    jobs.append((arm, setting, sc, path, done))
    print(f"{len(jobs)} item-jobs to run", flush=True)

    def go(job):
        arm, setting, sc, path, done = job
        try:
            run_item(arm, setting, sc, args, chat, seller_client, path, done, lock)
        except Exception as exc:  # one item failing must not stop the others
            import traceback
            print(f"FAILED {arm} {setting} {sc.item_id}: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(go, jobs))
    print("done", flush=True)


if __name__ == "__main__":
    main()
