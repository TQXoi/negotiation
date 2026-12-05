"""Public-history-only refinements, isolated from the frozen v1 experiment.

Configuration is frozen per version. No task name, seller identity, hidden
minimum, final outcome or cross-episode memory enters these decisions.
"""
import json
import os
import threading

import numpy as np
from framework import ap_refinement_20261104 as parent
from framework import ap_research_20261103 as old


def feedback(history, budget):
    """Extract only completed public price transitions and failed acceptances."""
    pairs = old.core.thread_pairs(history)
    transitions = [(r, x, s, prev) for r, x, s, prev in pairs
                   if x is not None and prev is not None]
    messages = {(int(h.get('round', 0) or 0), h.get('role')): str(h.get('content', ''))
                for h in history or []}
    attempts = [(r, x, s, prev) for r, x, s, prev in transitions
                if 'MAKE_DEAL' in messages.get((r, 'buyer'), '')]
    failed = [a for a in attempts if abs(a[1] - a[2]) > .011]
    latest_failed = bool(pairs and failed and pairs[-1][0] == failed[-1][0]
                         and failed[-1][2] > failed[-1][1] + .011)
    return dict(transitions=transitions, quote_count=len(pairs), attempts=attempts,
                failed=failed, latest_failed=latest_failed,
                latest_failed_price=failed[-1][1] if latest_failed else None)


def response_estimates(model, info, L, t):
    """Shrink public within-thread evidence toward the offline model.

    Concession fractions are conditional on each hypothetical minimum. Quote
    increases are retained as negative rates instead of being forced to zero.
    Exact-price repeat probability receives two prior pseudo-observations.
    """
    m = old.core.R_GRID * L
    prior = np.full_like(m, model.delta_mean[old.core._bucket(t)])
    numerator, denominator = 2 * prior, np.full_like(m, 2.)
    for r, x, s, prev in info['transitions'][-4:]:
        if abs(x-prev) <= .011:
            continue  # matching an ask has separate confirmation dynamics
        gap = prev - np.maximum(x, m)
        valid = gap > .01 * L
        rate = np.clip((prev-s) / np.maximum(gap, .01*L), -.5, 1.)
        numerator += np.where(valid, rate, 0.)
        denominator += valid
    rates = numerator / denominator
    attempts = info['attempts'][-6:]
    successes = sum(abs(x-s) <= .011 for _, x, s, _ in attempts)
    peq = (2 * model.p_equal + successes) / (2 + len(attempts))
    return rates, float(peq)


def evaluate(model, post, L, budget, t, ask, bank, info):
    """Two public-history-informed response scenarios; same candidate bank.

    Mean and a moderately more concessive scenario retain option value rather
    than extrapolating only the late-round offline average. Both scenarios use
    unchanged official utility; this is an explicit modeling assumption.
    """
    offers, meets, reactive, _ = bank
    minimum = old.core.R_GRID[None, :] * L
    rates, peq = response_estimates(model, info, L, t)
    output = []
    for offset in (0., .15):
        rate = np.clip(rates + offset, -.5, 1.)[None, :]
        a = np.full((len(offers), len(old.core.R_GRID)), ask, dtype=float)
        alive = np.ones_like(a); value = np.zeros_like(a)
        for k in range(offers.shape[1]):
            match = meets[:, k, None] | (reactive[:, None] & (a <= offers[:, k, None]))
            x = np.where(match, np.minimum(a, budget), offers[:, k, None])
            equal = np.abs(x-a) < 1e-6
            pa = np.where(equal, peq, model.p_agree(x, a, minimum, t+k))
            value += alive * pa * old.core.official_buyer_score(x, minimum, budget, t+k+1)
            alive *= 1-pa
            # If exact confirmation fails, preserve the quoted price here.
            # Real quote escalation is handled by the separate reconfirm arm.
            a = np.where(equal, a, np.maximum(0., a-rate*np.maximum(a-np.maximum(x, minimum), 0.)))
        output.append((value+alive*old.core.NO_DEAL)@post)
    return .5*(output[0]+output[1])


def decide(config, base_plan, model, post, L, budget, t, last, ask, t_max, history):
    base = base_plan(model, post, L, budget, t, last, ask, t_max)
    info = feedback(history, budget)
    if ask is None:
        return {**base, 'iterative_version': config['id'], 'public_quote_count': info['quote_count']}
    if config.get('reconfirm') and info['latest_failed'] and t < t_max-2:
        return dict(action='OFFER', price=round(min(budget, info['latest_failed_price']), 2),
                    value=None, policy='hold_price_after_failed_exact_accept',
                    iterative_version=config['id'], failed_confirmations=len(info['failed']),
                    previous_action=base['action'], previous_price=base['price'])
    bank = old.candidate_bank(L, budget, t, last, ask, t_max, extended=True)
    values = (evaluate(model, post, L, budget, t, ask, bank, info)
              if config.get('public_dynamics') else old.evaluate_bank(model, post, L, budget, t, ask, bank))
    offers, meets, reactive, names = bank
    accepts = (ask <= budget) & (meets[:, 0] | (reactive & (ask <= offers[:, 0])))
    first = np.where(accepts, ask, np.minimum(budget, offers[:, 0]))
    allowed = np.ones(len(first), dtype=bool)
    guard_applied = False
    guard = int(config.get('guard_rounds', 0))
    ceiling = budget*(.5+.5*min(1.,t/max(1,t_max-1)))
    # Deliberately labeled rule-assisted planner, not a pure belief improvement.
    # Restrict early choices to a slow-concession envelope; still rank plans.
    if t < guard and ask > ceiling + .011:
        ceiling = max(ceiling, last or 0.)
        allowed = (~accepts) & (first <= ceiling + .011)
        guard_applied = bool(allowed.any())
        if not guard_applied: allowed[:] = True
    i = int(np.argmax(np.where(allowed, values, -np.inf)))
    return dict(action='ACCEPT' if accepts[i] else 'OFFER', price=round(float(first[i]), 2),
                value=float(values[i]), policy=names[i], iterative_version=config['id'],
                candidate_count=len(names), allowed_candidates=int(allowed.sum()),
                guard_applied=guard_applied, public_quote_count=info['quote_count'],
                failed_confirmations=len(info['failed']), base_action=base['action'],
                base_price=base['price'], base_value=base.get('value'),
                public_dynamics=bool(config.get('public_dynamics')))


def install(config):
    if config.get('baseline') == 'og':
        parent.install('og_handshake'); return
    parent.install('v1_probe')
    if config.get('baseline') == 'v1': return
    factory = old.core.make_buyer_respond
    def make(*args, **kwargs):
        respond = factory(*args, **kwargs)
        base_plan = old.core.plan
        local = threading.local()
        def plan(model, post, L, budget, t, last, ask, t_max=20):
            return decide(config, base_plan, model, post, L, budget, t, last, ask, t_max,
                          getattr(local, 'history', []))
        old.core.plan = plan
        def wrapped(agent, history, state):
            _, public_history, _ = old.public_adapter(agent, history, state)
            local.history = public_history
            try: return respond(agent, history, state)
            finally: local.history = []
        return wrapped
    old.core.make_buyer_respond = make
