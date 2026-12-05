"""Isolated post-hoc BPG diagnosis. Never installed by frozen experiment runners.

Only buyer-visible context/history enter policy code. Offline opening regression
uses the previously declared training corpus, with scenario exclusion. The
planner is an optimizer, not a trained model. New policy families and response
models can therefore be varied independently.
"""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

import numpy as np

from framework.bpg import agenticpay_paper as core

ORIGINAL_PLAN = core.plan
ORIGINAL_POSTERIOR = core.posterior
ORIGINAL_FACTORY = core.make_buyer_respond
VARIANTS = ('context', 'belief', 'search', 'response', 'combined', 'handshake')


def public_adapter(agent, history, state):
    """Resolve per-seller public product/history; explicit routing for sequential calls.

    Sequential routing: lowest observed ask; absent asks, lowest displayed list
    price. This is a documented adapter policy, not a seller minimum oracle.
    """
    state = state or {}
    threads = {int(m.group(1)): v for k, v in state.items()
               if (m := re.fullmatch(r'conversation_history_seller(\d+)', k)) and isinstance(v, list)}
    matches = [i for i, h in threads.items() if h is history]
    sequential = bool(threads) and not matches and bool(state.get('instruction'))
    sid = matches[0] if matches else None
    if sequential:
        def price(i):
            asks = [core.msg_price(h.get('content')) for h in threads[i] if h.get('role') == 'seller']
            asks = [x for x in asks if x is not None]
            product = agent.context.get(f'seller{i}_product_info', state.get(f'seller{i}_product_info'))
            return (asks[-1] if asks else core.list_price(product) or float('inf'), i)
        sid = min(threads, key=price)
        history = threads[sid]
    proxy = copy.copy(agent)
    proxy.context = dict(agent.context)
    if sid is not None:
        product = agent.context.get(f'seller{sid}_product_info', state.get(f'seller{sid}_product_info'))
        if product is not None:
            proxy.context['product_info'] = product
    return proxy, history, sid if sequential else None


def softened_posterior(model, L, history, t_max=core.T_MAX, prior=None, hazard=None):
    """Prespecified weaker prior + tempered evidence; no new data fitted."""
    initial = .5 * model.prior() + .5 / len(core.R_GRID) if prior is None else prior
    full, ledger = ORIGINAL_POSTERIOR(model, L, history, t_max, prior=initial, hazard=hazard)
    logp = .5 * np.log(full + 1e-300) + .5 * np.log(initial + 1e-300)
    p = np.exp(logp - logp.max())
    return p / p.sum(), ledger


def candidate_bank(L, budget, t, last, ask, max_rounds=20, extended=False):
    """Original schedule set plus reactive long-horizon policies (including OG).

    Each row has a fixed offer sequence; meet[k] means follow the current ask.
    Reactive extra rows accept an ask only when it is at/below that round's offer.
    Original plans retain the original floor, grid, shapes and tie ordering.
    """
    K = max(1, max_rounds - t)
    a0 = ask if ask is not None else max(L, budget)
    lo = last if last is not None else .35 * min(a0, budget)
    hi = max(lo, min(budget, a0) - .01 * max(budget, 1.))
    rows, meets, reactive, names = [], [], [], []
    for j in range(min(K, 8) + 1):
        if j == 0 and ask is None:
            continue
        for x0 in np.unique(np.round(np.linspace(lo, hi, 21), 2)):
            for x1 in np.linspace(x0, hi, 6):
                for g in (.5, 1., 2.):
                    if j <= 1 and (x1 != x0 or g != 1.):
                        continue
                    offers = np.full(K, x0)
                    if j:
                        offers[:j] = x0 + (x1 - x0) * (np.arange(j) / max(1, j - 1)) ** g
                    rows.append(offers); meets.append(np.arange(K) >= j)
                    reactive.append(False); names.append(f'original_meet_{j}')
    if extended:
        # The original lower bound can lock in an over-high anchor. Additional
        # reactive policies can revise downward; the environment permits it.
        for start in (.35, .5, .65):
            for end in (.8, 1.):
                for exponent in (.5, 1., 2., 4.):
                    frac = np.clip((t + np.arange(K)) / max(1, max_rounds - 1), 0, 1)
                    rows.append(budget * (start + (end - start) * frac ** exponent))
                    meets.append(np.zeros(K, dtype=bool)); reactive.append(True)
                    names.append(f'reactive_{start}_{end}_{exponent}')
        if last is not None:
            rows.append(np.full(K, last)); meets.append(np.zeros(K, dtype=bool))
            reactive.append(True); names.append('hold_last')
    return np.asarray(rows), np.asarray(meets), np.asarray(reactive), names


def opening_features(x, minimum, L):
    x, minimum = np.broadcast_arrays(np.asarray(x) / L, np.asarray(minimum) / L)
    return np.stack([np.ones_like(x), x, minimum, np.maximum(x - minimum, 0)], axis=-1)


def evaluate_bank(model, post, L, budget, t, ask, bank, opening=None):
    """Same legacy mean-rollout evaluator, with an optional fitted first reply.

    Evaluates all candidate rows against the SAME latent minimum grid. Original
    tail semantics deliberately retained, so 'search' isolates candidate change.
    Opening regression is used only when no seller has spoken yet, never to
    replace a real public quote. No test outcome/hidden minimum is read here.
    """
    offers, meets, reactive, names = bank
    m = core.R_GRID[None, :] * L
    n, K = offers.shape
    a = np.full((n, len(core.R_GRID)), ask if ask is not None else max(L, budget), dtype=float)
    alive = np.ones_like(a); value = np.zeros_like(a)
    for k in range(K):
        meet = meets[:, k, None] | (reactive[:, None] & (a <= offers[:, k, None]) & ((k > 0) or ask is not None))
        x = np.where(meet, np.minimum(a, budget), offers[:, k, None])
        pa = model.p_agree(x, a, m, t + k)
        if k == 0 and ask is None and opening is not None:
            pa = np.where(x >= m, opening['p_agree_valid'], opening['p_agree_invalid'])
        value += alive * pa * core.official_buyer_score(x, m, budget, t + k + 1)
        alive *= 1 - pa
        nxt = a - model.delta_mean[core._bucket(t + k)] * np.maximum(a - np.maximum(x, m), 0)
        if k == 0 and ask is None and opening is not None:
            nxt = np.clip(opening_features(x, m, L) @ np.asarray(opening['coef']), 0, 3) * L
        # Original meet-tail keeps its ask fixed. Reactive added policies allow
        # continued response dynamics after attempted exact-price acceptance.
        a = np.where(~meet | reactive[:, None], nxt, a)
    return (value + alive * core.NO_DEAL) @ post


def optimized_plan(model, post, L, budget, t, last, ask, max_rounds=20,
                   extended=False, opening=None):
    bank = candidate_bank(L, budget, t, last, ask, max_rounds, extended)
    values = evaluate_bank(model, post, L, budget, t, ask, bank, opening)
    i = int(np.argmax(values)); offers, meets, reactive, names = bank
    accepting = ask is not None and ask <= budget and (meets[i, 0] or (reactive[i] and ask <= offers[i, 0]))
    price = ask if accepting else min(budget, ask if meets[i, 0] and ask is not None else offers[i, 0])
    original = [j for j, name in enumerate(names) if name.startswith('original')]
    extra = [j for j, name in enumerate(names) if not name.startswith('original')]
    return {'action': 'ACCEPT' if accepting else 'OFFER', 'price': round(float(price), 2),
            'value': float(values[i]), 'policy': names[i], 'candidate_count': len(names),
            'original_bank_value': float(np.max(values[original])),
            'extended_bank_value': float(np.max(values[extra])) if extra else None,
            'opening_model_used': bool(ask is None and opening is not None)}


def install(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant in ('belief', 'combined', 'handshake'):
        core.posterior = softened_posterior
    def factory(endpoint, served_model, repo_root, task, family):
        if variant in ('search', 'response', 'combined', 'handshake'):
            opening = None
            if variant in ('response', 'combined', 'handshake'):
                path = Path(os.environ['AP_RESEARCH_OPENING']) / f'heldout_{core.scenario_group(task)}.json'
                opening = json.loads(path.read_text())
            def planner(model, post, L, pmax, t, last_offer, s_prev, t_max=20):
                return optimized_plan(model, post, L, pmax, t, last_offer, s_prev, t_max,
                                      extended=variant in ('search', 'combined', 'handshake'), opening=opening)
            core.plan = planner
        respond = ORIGINAL_FACTORY(endpoint, served_model, repo_root, task, family)
        def wrapped(agent, history, state):
            proxy, h, sid = public_adapter(agent, history, state)
            text = respond(proxy, h, state)
            if variant == 'handshake' and 'MAKE_DEAL' in text:
                price = core.msg_price(text)
                text += (f' I accept exactly ${price:.2f}. Please confirm by repeating exactly this same '
                         'amount in your SELLER_PRICE tag, without changing the price.')
            if sid is not None:
                text = f'I want to negotiate with seller {sid}. ' + text
            return text
        return wrapped
    core.make_buyer_respond = factory


def install_og_context():
    from framework.bpg import agenticpay_baselines as baselines
    original = baselines.make_baseline_respond
    def factory(*args, **kwargs):
        respond = original(*args, **kwargs)
        def wrapped(agent, history, state):
            proxy, h, sid = public_adapter(agent, history, state)
            text = respond(proxy, h, state)
            return (f'I want to negotiate with seller {sid}. ' if sid is not None else '') + text
        return wrapped
    baselines.make_baseline_respond = factory
