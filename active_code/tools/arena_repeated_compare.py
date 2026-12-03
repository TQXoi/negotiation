#!/usr/bin/env python
"""Opponent Simulation vs BPG on NegotiationArena buy/sell with a hidden seller cost: repeated (R) and from scratch (S).

Design and pre-registered criteria: docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_设计_CN.md.

Game: the OS paper's buyer setting (seller Player RED opens, buyer Player BLUE answers, 10 iterations, the seller is
Qwen3-30B with the authors' strategic-brainstorming prompt), with one change: each side is told only its own
reward rule, so the seller's production cost is private.  (In the paper's prompt both rules, 43 and 63, are given to
both players; nothing is hidden and a constant offer of 43 solves the game -- docs/negotiationarena/2026-09-28_*.)
Run k is one seller with cost c_k (32 costs spread evenly over [20, 58] ZUP); the buyer's value is 63.

Settings
  R  the same buyer and seller play 20 games in a row and both remember (the paper's repeated protocol: each side
     sees the public deals and its own rewards of the earlier games; OS's evaluator also sees their public
     transcripts; our belief keeps their evidence);
  S  20 independent games: both agents are rebuilt for every game and see no history.
Buyer arms
  A  direct  the strategic-brainstorming LLM buyer (OS's base policy), one sample;
  B  os      OS, paper-aligned (arena_integration/paper_aligned_opponent_simulation.py): N=5 brainstormed candidates,
             each scored by an LLM rollout against an LLM model of the opponent;
  C  os_bpg  the same candidates, each scored by our model (posterior + seller model + DT continuation);
  D  bpg     our buyer (belief -> DT planner -> generator), arena_integration/bpg_arena.py.
C and D use the seller model refitted on Arena games against training sellers (variant bpgA_dt);
  bpg_transfer is D with the Simple_Env artifacts as they are (bpgF_dt), the transfer control.
B and C differ only in what predicts the opponent, so C - B compares the two "beliefs".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from argparse import Namespace
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "NegotiationArena"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NEGOTIATION_REDACT_PRIVATE_THOUGHT", "1")

from arena_integration.bpg_arena import (  # noqa: E402
    BUYER_VALUE, REFIT, TRANSFER, ArenaBPGBuyer, ArenaOSOurModel, compact_decision, parse_move, transcript_moves)
from arena_integration.paper_aligned_opponent_simulation import PaperAlignedOpponentSimulationAgent  # noqa: E402
from arena_integration.repeated_agents import ProtocolFormatError, RepeatedLanguageAgent  # noqa: E402
from arena_integration.repeated_games import PaperRepeatedBuySellGame  # noqa: E402
from arena_integration.run_opponent_simulation_setting import (  # noqa: E402
    episode_result, policy_protocol_failure_result, protocol_counts, strategic_brainstorming_prompt)
from negotiationarena.constants import AGENT_ONE, AGENT_TWO, MONEY_TOKEN  # noqa: E402
from negotiationarena.game_objects.goal import BuyerGoal, SellerGoal  # noqa: E402
from negotiationarena.game_objects.resource import Resources  # noqa: E402
from negotiationarena.game_objects.valuation import Valuation  # noqa: E402

ARMS = ("direct", "os", "os_bpg", "bpg", "bpg_transfer")


def seller_costs(n: int, lo: float, hi: float):
    return [int(round(lo + (hi - lo) * (k + 0.5) / n)) for k in range(n)]


def runner_args(a, arm: str) -> Namespace:
    """The fields of the Arena runner's args that its episode_result / failure helpers read."""
    return Namespace(method=arm, setting="buyer", opponent_switch_episode=0, opponent_preference_switch_episode=0)


def common(a, name: str, seed: int) -> dict:
    # Same settings as the Arena runner's paper-arm runs (runs/negotiationarena/paper_arms_qwen30b/*/config.json).
    return dict(agent_name=name, model=a.model, base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY"),
                temperature=0.7, max_tokens=900, seed=seed, trace_dir=None, history_window=20,
                context_char_limit=38000, protocol_mode="normalize_retry", protocol_repair_attempts=1,
                game_turn_limit=a.max_turns)


def make_players(arm: str, setting: str, run: int, episode: int, a):
    memory = setting == "R"
    seed = a.seed + run * 1009 + (0 if memory else episode * 7919)   # S: fresh agents, so vary the seed per game
    key = f"{arm}|{setting}|run{run}"
    kw = common(a, AGENT_TWO, seed + 1)
    if arm == "direct":
        buyer = RepeatedLanguageAgent(**kw)
    elif arm == "os":
        buyer = PaperAlignedOpponentSimulationAgent(**kw, candidate_count=a.n)
        buyer.decisions = []
        buyer._append_paper_decision = lambda d, b=buyer: b.decisions.append(compact_decision(d))
        buyer.episode_diagnostics = lambda b=buyer: {"os_decisions": b.decisions}
    elif arm == "os_bpg":
        buyer = ArenaOSOurModel(**kw, candidate_count=a.n, memory=memory, key=key, variant=REFIT)
    elif arm == "bpg_transfer":
        buyer = ArenaBPGBuyer(**kw, memory=memory, key=key, variant=TRANSFER)
    else:
        buyer = ArenaBPGBuyer(**kw, memory=memory, key=key, variant=REFIT)
    seller = RepeatedLanguageAgent(**common(a, AGENT_ONE, seed))
    if not memory:
        for p in (seller, buyer):
            p._memory_prompt = lambda: ""            # a single game: no mention of episodes or history
    return [seller, buyer]


def make_game(players, cost: int, a, log_path: Path):
    social = [strategic_brainstorming_prompt(f"seller reward = deal price - {cost}"),
              strategic_brainstorming_prompt(f"buyer reward = {BUYER_VALUE} - deal price")]
    return PaperRepeatedBuySellGame(
        players=players, iterations=a.max_turns, start_turn=0,
        player_goals=[SellerGoal(Valuation({"X": cost})), BuyerGoal(Valuation({"X": BUYER_VALUE}))],
        player_starting_resources=[Resources({"X": 1}), Resources({MONEY_TOKEN: 1000})],
        player_conversation_roles=[f"You are {AGENT_ONE}.", f"You are {AGENT_TWO}."],
        player_social_behaviour=social, log_path=str(log_path), log_dir=str(log_path.parent))


def prepare(players, episode: int, a, cost: int):
    objectives = [f"seller reward is deal price minus private production cost {cost}",
                  f"buyer reward is private WTP {BUYER_VALUE} minus deal price"]
    for idx, p in enumerate(players):
        if hasattr(p, "decisions") and not isinstance(p, ArenaOSOurModel):
            p.decisions = []
        p.prepare_episode(episode_index=episode, total_episodes=a.episodes, game_kind="buyer_seller",
                          private_objective=objectives[idx], starts_episode=idx == 0)


def play(arm, setting, run, cost, episode, players, a, out):
    ns = runner_args(a, arm)
    row = None
    for attempt in range(3):
        log_path = out / "arena_logs" / f"{arm}_{setting}" / f"run_{run:02d}" / f"episode_{episode:02d}_try{attempt}"
        prepare(players, episode, a, cost)
        calls = [p.call_index for p in players]
        proto = [protocol_counts(p) for p in players]
        t0 = time.time()
        game = None
        try:
            game = make_game(players, cost, a, log_path)
            game.run()
            row = episode_result(ns, run, episode, game, players, time.time() - t0, calls, proto)
            break
        except ProtocolFormatError as exc:
            row = policy_protocol_failure_result(ns, run, episode, game, players, time.time() - t0, calls, proto, exc)
            break
        except Exception as exc:  # transport / harness failure: replay the game
            row = {"method": arm, "run": run, "episode": episode, "error": f"{type(exc).__name__}: {exc}"}
            print(f"retry {arm} {setting} run{run} ep{episode}: {row['error'][:300]}", file=sys.stderr, flush=True)
            time.sleep(10)
    moves = transcript_moves(game.game_state[1:-1]) if game is not None else []
    row.update(arm=arm, setting=setting, seller_cost=cost, arena_setting="buyer",
               moves=[{"role": r, "kind": parse_move(t)[0], "price": parse_move(t)[1], "message": parse_move(t)[2][:300]}
                      for r, t in moves])
    return row


def run_job(arm, setting, run, cost, start, a, out, path, lock):
    players = None
    for ep in range(start, a.episodes + 1):
        if players is None or setting == "S":
            players = make_players(arm, setting, run, ep, a)
        row = play(arm, setting, run, cost, ep, players, a, out)
        with lock, open(path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if row.get("error") and setting == "R":
            print(f"FAILED {arm} R run{run} ep{ep}: memory chain broken, run abandoned", file=sys.stderr, flush=True)
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--settings", default="R,S")
    ap.add_argument("--runs", type=int, default=32)
    ap.add_argument("--run-list", default="", help="comma-separated run ids (1-based) instead of 1..--runs")
    ap.add_argument("--cost-lo", type=float, default=20)
    ap.add_argument("--cost-hi", type=float, default=58)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261002)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--base-url", default="http://127.0.0.1:8005/v1")
    ap.add_argument("--model", default="Qwen3-30B-A3B-Instruct-2507-base")
    ap.add_argument("--out", default="runs/arena_repeated")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NEGOTIATION_BPG_MODEL", f"openai@{a.base_url}:{a.model}")
    os.environ.setdefault("NEGOTIATION_BPG_CACHE", str(out / "bpg_llm_cache.jsonl"))
    costs = seller_costs(a.runs, a.cost_lo, a.cost_hi)
    runs = [int(x) for x in a.run_list.split(",") if x] or list(range(1, a.runs + 1))
    (out / "config.json").write_text(json.dumps({**vars(a), "seller_costs": costs, "buyer_value": BUYER_VALUE}, indent=1))

    path = out / "episodes.jsonl"
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    done = defaultdict(dict)
    for r in rows:
        if not r.get("error"):
            done[(r["arm"], r["setting"], r["run"])][r["episode"]] = r
    # an unfinished R run is replayed from game 1 (its memory cannot be rebuilt); S games are independent
    stale = {k for k, v in done.items() if k[1] == "R" and len(v) < a.episodes}
    if stale:
        keep = [r for r in rows if (r["arm"], r["setting"], r["run"]) not in stale]
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
        for k in stale:
            done[k] = {}
    jobs = []
    for run in runs:
        for setting in a.settings.split(","):
            for arm in a.arms.split(","):
                have = done[(arm, setting, run)]
                if len(have) >= a.episodes:
                    continue
                start = 1 if setting == "R" else 1 + max([e for e in range(a.episodes) if all(
                    k in have for k in range(1, e + 1))] or [0])
                jobs.append((arm, setting, run, costs[run - 1], start))
    print(f"{len(jobs)} run-jobs; seller costs {costs}", file=sys.stderr, flush=True)
    lock = threading.Lock()
    sys.stdout = open(os.devnull, "w")              # the Arena engine prints every turn

    def go(job):
        arm, setting, run, cost, start = job
        try:
            run_job(arm, setting, run, cost, start, a, out, path, lock)
            print(f"done {arm} {setting} run{run}", file=sys.stderr, flush=True)
        except Exception as exc:  # one run failing must not stop the others
            import traceback
            print(f"FAILED {arm} {setting} run{run}: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}",
                  file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(go, jobs))
    print("all done", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
