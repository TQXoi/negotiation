"""Oracle ceiling of the BPG planner structure on AgenticPay (2026-11-23). A DIAGNOSTIC ARM, never a method.

Question (user, 2026-11-23): with a perfect response model and a perfect belief, how
far can BPG's planner structure get above OG? If even this cannot clear the +3 bar,
the limit is the structure / the environment, not the seller model or the fitting.

What is perfect here:
  belief          the seller's TRUE minimum (read from the live seller object). The
                  protected candidate paths use it as their floor.
  response model  the REAL seller. Every candidate path is played out against a copy
                  of the live environment (official step, deal rule and BuyerScore)
                  and a copy of the live seller agent (same model, prompt, and the
                  constraint guard when it is on), with the same LLM narrator writing
                  the buyer's messages. At temperature 0 this is the seller's own
                  continuation, up to server-side numerical nondeterminism.

What is kept from the prior-free BPG arm (framework/ap_information_ablation_20261119.py):
  the candidate bank (`candidate_rows`, OG first, the same caps), the action rule
  (accept the standing ask when it is within the planned offer and above the path's
  floor), and the narrator. What is removed: the two-observation gate and the 0.25
  margin; the candidate with the highest simulated BuyerScore is played (ties: OG).
  The first buyer turn (no seller ask yet) is OG, as in every arm.

LLM-proposed plans (config ``proposals: "bank+llm"``, user request of 2026-11-23): at
every simulated decision the buyer's own LLM (the narrator model, temperature 0) is
also asked for N different plans from PUBLIC information only (product, budget, round,
the dialogue, the public scoring rules; never the minimum). A plan is a list of the
next offers (the last one repeated afterwards) and the highest seller ask to accept at
once. LLM plans are not capped by the bank's early cap. They join the bank's
candidates and are valued by the same rollouts; the best of the union is played.

Rollouts are open-loop (each candidate's path is followed to the end) and re-planned
at every buyer turn. They never touch the live environment or seller, and never write
to the trace; seller calls in rollouts DO pass through the constraint guard and are
logged in its log (counted separately in the decision record).
"""
import contextlib
import copy
import io
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from framework import ap_information_ablation_20261119 as info_mod

p = info_mod.p                       # framework.ap_belief_adaptive_20261111
SIM = dict(env=None, seller=None, respond=None, role=None)
_print_lock = threading.Lock()


# ---------------------------------------------------------------- hooks (task child process)

def install_hooks(agenticpay_pkg, sa, role):
    """Call after the seller guard (if any) and before the trace wrapper is captured.

    Records the live environment (every example builds it with ``agenticpay.make``), the
    live seller (at every ``initialize``, i.e. every negotiation), and the seller's
    respond function as it stands here: the official one, wrapped by the guard when on.
    """
    SIM['respond'], SIM['role'] = sa.SellerAgent.respond, role
    inner_init = sa.SellerAgent.initialize

    def initialize(self, *args, **kwargs):
        SIM['seller'] = self
        return inner_init(self, *args, **kwargs)
    sa.SellerAgent.initialize = initialize
    inner_make = agenticpay_pkg.make

    def make(*args, **kwargs):
        env = inner_make(*args, **kwargs)
        SIM['env'] = env
        return env
    agenticpay_pkg.make = make


def clone_env(env):
    """Independent copy of the environment; agents (and their model clients) are shared, not copied."""
    from agenticpay.agents.base_agent import BaseAgent
    memo = {id(v): v for v in vars(env).values() if isinstance(v, BaseAgent)}
    return copy.deepcopy(env, memo)


def clone_seller(seller):
    s = copy.copy(seller)
    s.context = dict(seller.context or {})
    return s


def seller_minimum(seller):
    m = seller.seller_min_price or (seller.context or {}).get('min_price')
    return float(m)


# ---------------------------------------------------------------- one candidate, played out

def step_action(path, k, floor, budget, ask, accept_at_most=None):
    """The arm's action rule at step k of a candidate path (same as info_mod.choose).

    ``accept_at_most`` (LLM plans only) also accepts any ask at or below that price."""
    planned = min(math.floor(budget*100)/100, round(float(path[min(k, len(path)-1)]), 2))
    limit = planned if accept_at_most is None else max(planned, float(accept_at_most))
    accept = ask is not None and 0 <= ask <= min(budget, limit) and ask >= floor
    return dict(action='ACCEPT' if accept else 'OFFER', price=float(ask if accept else planned))


PLAN_PROMPT = """You are planning a buyer's next moves in a price negotiation.
Product: {product}
Buyer requirement: {requirement}
Your maximum budget (private, never exceed it): ${budget:,.2f}
It is round {round} of at most {horizon}; with no deal by then the negotiation fails.
The seller's current asking price: {ask}

Conversation so far:
{transcript}

How your result is scored: a deal happens only when you and the seller state exactly the same price. A valid deal scores higher the lower the price, and every extra round multiplies the score by 0.99. A deal below the seller's hidden minimum price is invalid and scores about -1. No deal scores about -3.

Propose {n} clearly different plans for your offers from now on, for example aggressive, patient, split-the-difference, quick close. Each plan has:
- "offers": your offer prices for the next 1 to 6 rounds, one per round (the last one is repeated after that), never above your budget;
- "accept_ask_at_most": if the seller asks this price or less, you accept the seller's price at once.
Reply with JSON only, in this form:
{{"plans": [{{"name": "...", "offers": [..], "accept_ask_at_most": ..}}]}}"""


def parse_plans(text, budget, n):
    """Valid plans from the LLM's reply: offers within [0.01, budget], at most 6; acceptance price within [0, budget]."""
    import re
    m = re.search(r'\{.*\}', text or '', re.S)
    try:
        blob = json.loads(m.group() if m else text)
        raw = blob['plans'] if isinstance(blob, dict) else blob
    except (ValueError, TypeError, KeyError, AttributeError):
        return []
    plans = []
    for x in raw if isinstance(raw, list) else []:
        try:
            offers = [min(math.floor(budget*100)/100, round(float(v), 2)) for v in list(x['offers'])[:6]]
            accept = x.get('accept_ask_at_most')
            accept = None if accept is None else min(budget, max(0., float(accept)))
        except (TypeError, ValueError, KeyError):
            continue
        if offers and all(v > 0 and math.isfinite(v) for v in offers):
            plans.append(dict(name=str(x.get('name', 'plan'))[:40], offers=offers, accept_ask_at_most=accept))
    return plans[:n]


def llm_plans(model, public, history, budget, ask, n):
    """(plans, record). Public information only; one retry on an unusable reply."""
    prompt = PLAN_PROMPT.format(product=str(public['product'])[:600],
                                requirement=str(public['buyer_context'].get('user_requirement', ''))[:200],
                                budget=budget, round=public['round'], horizon=public['max_rounds'],
                                ask='none yet' if ask is None else f'${ask:,.2f}', transcript=p.core._transcript(history), n=n)
    replies = []
    for _ in range(2):
        text = model.generate(prompt, temperature=0., max_tokens=700)
        replies.append(text if isinstance(text, str) else repr(text))
        plans = parse_plans(text if isinstance(text, str) else '', budget, n)
        if plans:
            return plans, dict(replies=replies, parsed=len(plans))
    return [], dict(replies=replies, parsed=0)


def last_ask(history):
    asks = [p.base.price(h.get('content')) for h in history if h.get('role') == 'seller']
    asks = [x for x in asks if x is not None]
    return asks[-1] if asks else None


def rollout(env, seller, proxy, sid, budget, path, floor, state, narrate, seller_respond, role, max_steps=40,
            accept_at_most=None):
    """Play one candidate path to the end of the negotiation. Returns the official outcome."""
    e, s = clone_env(env), clone_seller(seller)
    obs = copy.deepcopy(state)
    calls = 0
    first = None
    for k in range(max_steps):
        h = obs['conversation_history']
        d = step_action(path, k, floor, budget, last_ask(h), accept_at_most)
        public = p.base.view(proxy, h, obs)
        buyer_text = narrate(proxy.model, public, h, d, sid)
        updated = list(h)+[dict(role='buyer', content=buyer_text, round=obs.get('current_round', 0))]
        role.seller = True
        try:
            seller_text = seller_respond(s, updated, obs)
        finally:
            role.seller = False
        calls += 2
        if first is None:
            first = dict(buyer=d, seller_price=p.base.price(seller_text))
        obs, _, terminated, truncated, info = e.step(buyer_action=buyer_text, seller_action=seller_text)
        if terminated or truncated:
            # Not every environment has `state` (only_multi_products/Task1 does not): prefer the step's own info.
            price = info.get('agreed_price', getattr(getattr(e, 'state', None), 'agreed_price', None)) if terminated else None
            return dict(score=float(info['buyer_score']), agreed=bool(terminated), steps=k+1,
                        price=price, calls=calls, first=first)
    raise RuntimeError('Rollout did not end within max_steps')


# ---------------------------------------------------------------- decision

def unique_rows(rows):
    """Rows (name, path, floor[, accept_at_most, source]) without duplicates; earlier rows win."""
    seen, out = set(), []
    for row in rows:
        name, path, floor = row[:3]
        accept = row[3] if len(row) > 3 else None
        source = row[4] if len(row) > 4 else 'bank'
        key = (tuple(round(float(x), 2) for x in path), round(float(floor), 2), None if accept is None else round(float(accept), 2))
        if key not in seen:
            seen.add(key)
            out.append((name, path, floor, accept, source))
    return out


def best(outcomes):
    """Index of the highest simulated score; ties go to the earliest row (OG is row 0)."""
    scores = [o['score'] for o in outcomes]
    top = max(scores)
    return next(i for i, x in enumerate(scores) if x >= top-1e-9)


def decide(proxy, h, sid, public, state, threads, rollout_fn=None, proposals='bank', n_llm=5, plan_fn=None):
    budget, t, horizon = public['buyer_budget'], public['round'], public['max_rounds']
    ask = last_ask(public['current_dialogue'])
    default = dict(**p.action(p.og_offer(budget, t, horizon), budget, ask), policy='og', deviated=False)
    if ask is None:
        return dict(**default, reason='og_opening', oracle_used=False)
    env, seller = SIM['env'], SIM['seller']
    m = seller_minimum(seller)
    scale = p.core.list_price(public['product']) or budget/.8
    rows = [(*r, None, 'bank') for r in info_mod.candidate_rows(h, budget, t, horizon, scale, dict(cost_q25_q50_q75=[m, m, m]),
                                                                  bank='native')]
    llm_record = None
    if proposals == 'bank+llm':
        # Public information only: the planner LLM never sees the minimum or the seller's prompt.
        plans, llm_record = (plan_fn or llm_plans)(proxy.model, public, h, budget, ask, n_llm)
        rows += [('llm_'+x['name'], x['offers'], 0., x['accept_ask_at_most'], 'llm') for x in plans]
    elif proposals != 'bank':
        raise ValueError(proposals)
    rows = unique_rows(rows)
    assert rows[0][0] == 'og'
    play = rollout_fn or (lambda row: rollout(env, seller, proxy, sid, budget, row[1], row[2], state, p.narrate,
                                              SIM['respond'], SIM['role'], accept_at_most=row[3]))
    sink = io.StringIO()
    with _print_lock, contextlib.redirect_stdout(sink):   # the official step prints every reward line
        with ThreadPoolExecutor(max_workers=max(1, threads)) as pool:
            outcomes = list(pool.map(play, rows))
    i = best(outcomes)
    name, path, floor, accept, source = rows[i]
    d = step_action(path, 0, floor, budget, ask, accept)
    return dict(**d, policy='oracle_'+name, chosen_source=source, deviated=any(d[k] != default[k] for k in d),
                reason='oracle_rollout', proposals=proposals, llm_proposals=llm_record,
                oracle_used=True, true_minimum_used=True, predicted_score=outcomes[i]['score'],
                predicted_og_score=outcomes[0]['score'], predicted_next_seller_price=outcomes[i]['first']['seller_price'],
                simulated_calls=sum(o['calls'] for o in outcomes),
                candidates=[dict(policy=r[0], source=r[4], first_offer=float(r[1][0]), floor=float(r[2]), accept_at_most=r[3],
                                 score=o['score'], agreed=o['agreed'], steps=o['steps'], price=o['price'])
                            for r, o in zip(rows, outcomes)])


def install(config):
    threads = int(os.environ.get('AP_ORACLE_THREADS', '8'))

    def factory(endpoint, served_model, repo_root, task, family):
        dest = Path(os.environ['BPG_AP_DECISIONS'])

        def respond(agent, history, state):
            proxy, h, sid = p.public_adapter(agent, history, state)
            public = p.base.view(proxy, h, state)
            d = decide(proxy, h, sid, public, state, threads, proposals=config.get('proposals', 'bank'),
                       n_llm=int(config.get('n_llm', 5)))
            text = p.narrate(proxy.model, public, h, d, sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task, family=family, version=config['id'], round=public['round'],
                                        pmax=public['buyer_budget'], horizon=public['max_rounds'], decision=d,
                                        oracle_used=d['oracle_used'], public_history=public['current_dialogue'],
                                        output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond = factory
