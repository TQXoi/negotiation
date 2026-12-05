"""OG-anchored, public-episode policy improvement. Experimental, not confirmed.

Revision r1 handles the official final callback at t == max_rounds.
Each candidate changes only the current price; all simulated continuations use
the same OG rule. The robust gate is a model-based heuristic, NOT a calibrated
confidence bound or a guarantee of improvement against the real opponent.
No fitted artifacts or cross-episode memory are read. Existing runs are untouched.
"""
import json
import os
from pathlib import Path
import re

import numpy as np

from framework.ap_public_portfolio_20261110 import infer
from framework.ap_research_20261103 import public_adapter
from framework.ap_refinement_20261104 import confirmation
from framework.bpg import agenticpay_baselines as baseline
from framework.bpg import agenticpay_paper as core


def og_offer(budget, t, horizon):
    return budget * (.5 + .5 * min(1., max(0., t / max(1, horizon - 1))))


def action(offer, budget, ask):
    # Use the actual baseline's cent projection and exact-ask matching.
    d = baseline.normalize(json.dumps(dict(price=float(offer), accept=False)), budget, ask)
    return dict(action='ACCEPT' if d['accept'] else 'OFFER', price=d['price'])


def candidates(history, budget, t, horizon, ask):
    offer = og_offer(budget, t, horizon)
    step = .5 * budget / max(1, horizon - 1)
    raw = [('og', offer), ('one_step_slower', offer-step), ('one_step_faster', offer+step)]
    offers = [baseline.price(h.get('content')) for h in history if h.get('role') == 'buyer']
    offers = [x for x in offers if x is not None]
    if offers:
        raw.append(('hold_near_og', float(np.clip(offers[-1], offer-step, offer+step))))
    result = []
    for name, price in raw:
        d = action(price, budget, ask)
        if not any((r['action'], r['price']) == (d['action'], d['price']) for r in result):
            result.append(dict(name=name, **d))
    return result


def paired_rollouts(cs, ask, budget, t, horizon, m, rate, p_confirm):
    """Per-hypothesis returns; row zero is OG under exactly the same hypotheses.

    After the first locked action, every row applies OG to its own evolving ask.
    Reward integrates both valid and below-floor deals; cheap agreement alone
    is not assumed to be a good outcome under the official AgenticPay score.
    """
    a = np.full((len(cs), len(m)), ask)
    alive = np.ones_like(a)
    value = np.zeros_like(a)
    for k in range(max(1, horizon-t)):
        if k == 0:
            x = np.broadcast_to(np.array([c['price'] for c in cs])[:, None], a.shape)
            match = np.broadcast_to(np.array([c['action'] == 'ACCEPT' for c in cs])[:, None], a.shape)
        else:
            offer = action(og_offer(budget, t+k, horizon), budget, None)['price']
            match = (a >= 0) & (a <= budget) & (a <= offer)
            x = np.where(match, a, offer)
        spontaneous = .03 * np.exp(-np.maximum(a-x, 0) / (.08*budget)) * (x >= m)
        pa = np.where(match, p_confirm, spontaneous)
        value += alive * pa * core.official_buyer_score(x, m, budget, t+k+1)
        alive *= 1-pa
        next_ask = a-rate[None, :] / (1+k/3.) * np.maximum(a-np.maximum(x, m[None, :]), 0)
        a = np.where(match, a, next_ask)
    return value + alive * core.NO_DEAL


def select(values, weights, min_gain=1., robust=True):
    """Compare paired advantage, not separate lower tails of policy values."""
    summaries = []
    for v in values:
        delta = v-values[0]
        order = np.argsort(delta)
        qindex = min(len(order)-1, int(np.searchsorted(np.cumsum(weights[order]), .10)))
        mean = float(delta @ weights)
        lower = float(delta[order[qindex]])
        eligible = mean >= min_gain and (not robust or lower > 0.)
        summaries.append(dict(mean_advantage=mean, advantage_q10=lower,
                              probability_better=float(weights[delta > 0.].sum()), eligible=bool(eligible)))
    allowed = [i for i in range(1, len(values)) if summaries[i]['eligible']]
    return max(allowed, key=lambda i: summaries[i]['mean_advantage']) if allowed else 0, summaries


def choose(config, history, budget, t, horizon=20):
    if not np.isfinite(budget) or budget <= 0 or t < 0 or horizon < 1:
        raise ValueError('Expected positive budget, nonnegative round and positive horizon')
    asks = [baseline.price(h.get('content')) for h in history if h.get('role') == 'seller']
    asks = [x for x in asks if x is not None]
    ask = asks[-1] if asks else None
    default = dict(**action(og_offer(budget, t, horizon), budget, ask), policy='og',
                   offline_artifacts=[], deviated=False)
    if ask is None:
        return dict(**default, reason='no_public_ask')
    m, rate, weights, p_confirm, nobs = infer(history, budget)
    if nobs < int(config.get('min_observations', 2)):
        return dict(**default, reason='insufficient_public_transitions', public_transitions=nobs)
    cs = candidates(history, budget, t, horizon, ask)
    values = paired_rollouts(cs, ask, budget, t, horizon, m, rate, p_confirm)
    selected, summaries = select(values, weights, float(config.get('min_gain', 1.)),
                                 bool(config.get('robust', True)))
    chosen = cs[selected]
    return dict(action=chosen['action'], price=chosen['price'], policy=chosen['name'],
                offline_artifacts=[], deviated=selected != 0,
                reason='positive_paired_advantage' if selected else 'gate_keeps_og',
                candidates=[dict(**c, **s) for c, s in zip(cs, summaries)],
                belief=dict(floor_mean=float(m @ weights), rate_mean=float(rate @ weights),
                            p_confirm=p_confirm, public_transitions=nobs),
                continuation='OG after first action; replanned at the next real turn',
                gate_is_calibrated=False)


def narrate(model, public, history, decision, sid=None):
    p = decision['price']
    accept = decision['action'] == 'ACCEPT'
    move = f"accept the seller's price of ${p:,.2f}" if accept else f'offer ${p:,.2f} (total)'
    extra = 'Say clearly that you accept this price.' if accept else 'Present the offer as a fair, well-reasoned number and invite the seller to agree.'
    prompt = core.GEN_PROMPT.format(product=str(public['product'])[:600],
        requirement=str(public['buyer_context'].get('user_requirement', ''))[:200],
        transcript=core._transcript(history), move=move, extra=extra)
    raw = model.generate(prompt, temperature=0., max_tokens=300)
    if not isinstance(raw, str) or not raw.strip() or raw.startswith('__ERROR__'):
        raise RuntimeError('Narrator failed')
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.S | re.I)
    text = baseline.render(dict(price=p, accept=accept, message=raw))
    if sid is not None:
        text = f'I want to negotiate with seller {sid}. ' + text
    return confirmation(text)


def install(config):
    if config['kind'] == 'og':
        from framework.ap_refinement_20261104 import install as original
        original('og_handshake')
        return
    if config['kind'] != 'og_residual':
        raise ValueError(config['kind'])
    def factory(endpoint, served_model, repo_root, task, family):
        dest = Path(os.environ['BPG_AP_DECISIONS'])
        def respond(agent, history, state):
            proxy, h, sid = public_adapter(agent, history, state)
            public = baseline.view(proxy, h, state)
            d = choose(config, public['current_dialogue'], public['buyer_budget'], public['round'], public['max_rounds'])
            text = narrate(proxy.model, public, h, d, sid)
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task, family=family, version=config['id'],
                    round=public['round'], pmax=public['buyer_budget'], decision=d,
                    oracle_used=False, public_history=public['current_dialogue'], output=text))+'\n')
            return text
        return respond
    core.make_buyer_respond = factory
