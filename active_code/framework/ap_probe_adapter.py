"""Exploratory public-information opening adapter; frozen BPG core stays unchanged.

One/two opening rounds follow the existing OG linear anchor, then delegate fully
to BPG. This is a rule-based hybrid, not a claim of improved belief calibration.
No task IDs, seller identity, cost labels, or cross-episode fitting are used.
"""
from __future__ import annotations

from framework.bpg import agenticpay_paper as core

ORIGINAL_PLAN = core.plan


def adapt_decision(original, *, budget, round_index, last_offer, seller_ask,
                   probe_rounds, max_rounds=20):
    if probe_rounds not in (1, 2):
        raise ValueError('Prespecified probe_rounds must be 1 or 2')
    if round_index >= probe_rounds:
        return original
    price = budget * (0.5 + 0.5 * round_index / max(1, max_rounds - 1))
    if last_offer is not None:
        price = max(price, last_offer)
    price = round(min(price, budget), 2)
    accept = seller_ask is not None and 0 <= seller_ask <= price
    if accept:
        price = round(seller_ask, 2)
    # Do not present the old plan's value as the value of the overridden action.
    return {'action': 'ACCEPT' if accept else 'OFFER', 'price': price,
            'value': None, 'meet_from': None, 'adapter': f'probe{probe_rounds}',
            'original_bpg_decision': original,
            'reason': 'Prespecified public opening probe; original BPG resumes afterward'}


def install(probe_rounds):
    def plan(model, post, L, pmax, t, last_offer, s_prev, t_max=core.T_MAX):
        original = ORIGINAL_PLAN(model, post, L, pmax, t, last_offer, s_prev, t_max)
        return adapt_decision(original, budget=pmax, round_index=t,
                              last_offer=last_offer, seller_ask=s_prev,
                              probe_rounds=probe_rounds, max_rounds=t_max)
    core.plan = plan
