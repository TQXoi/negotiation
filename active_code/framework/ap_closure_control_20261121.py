"""OG with two publicly triggered, closure-aware interventions. Training-free.

EXPERIMENTAL AND UNCONFIRMED. Written 2026-11-21 after the completed negative
campaign runs/ap_action_repair_20261120; no old source is modified.

Motivation (docs/shared/2026-11-21_BPG_codebase_analysis_and_proposal_EN.md):
the official score is decided by whether the seller confirms a price, and the
chance of confirmation in a thread falls with every unconfirmed accept. The
earlier planners ranked price moves with an evaluator that could not see this.

Policy: play the fair OG rule unless a trigger computed from the public
dialogue fires. With no trigger the emitted action and the selected seller are
exactly the legacy OG ones, so the request stream is byte-identical to OG.

  switch   sequential multi-seller tasks only. Once the thread OG would use has
           `switch_after` unconfirmed accepts, negotiate with a seller whose
           thread has fewer, running the same OG schedule at the current round.
  rising   no accept has been tried in the thread, OG would still be offering
           below the ask, and the ask rose in each of the last `rising_k`
           seller turns: accept the standing ask instead of chasing it.

Defaults (switch_after=2, rising_k=2) were read off DEVELOPMENT-VISIBLE logs of
the 11/20 campaign. They are hand-set assumptions, not fitted parameters and not
calibrated probabilities. Nothing here reads a task or model name, a seller
minimum, a result file or a fitted artifact.

A third idea, "counter once below the ask before re-accepting", was dropped
before implementation: conditioned on the number of earlier unconfirmed accepts
the logs show no benefit (24% vs 20% after one, 0-7% vs 2-3% after two or more).
"""
import copy
import json
import math
import os
import re
from pathlib import Path

from framework import ap_information_ablation_20261119 as old
from framework.ap_refinement_20261104 import confirmation

p = old.p
EPS = .011
DEFAULTS = dict(switch=True, switch_after=2, rising_accept=True, rising_k=2)
OTHER_SELLER = {1: r'seller\s*[23]|second\s+seller|seller\s*two|third\s+seller|seller\s*three',
                2: r'seller\s*3|third\s+seller|seller\s*three',
                3: r'$^'}


def thread_state(history):
    """Public summary of one buyer-seller thread, in message order.

    An accept attempt is a buyer price equal to the seller's standing ask. It is
    unconfirmed when the seller's next message does not state that same price,
    including a reply with no parsable price.
    """
    ask = None
    asks = []
    attempts = failed = 0
    pending = None
    for h in history or []:
        price = p.core.msg_price(h.get('content'))
        if h.get('role') == 'buyer':
            if pending is not None:
                failed += 1
            pending = None
            if price is not None and ask is not None and abs(price-ask) < EPS:
                attempts += 1
                pending = price
        elif h.get('role') == 'seller':
            if pending is not None:
                failed += not (price is not None and abs(price-pending) < EPS)
                pending = None
            if price is not None:
                ask = price
                asks.append(price)
    rising = 0
    for i in range(len(asks)-1, 0, -1):
        if asks[i] <= asks[i-1]+EPS:
            break
        rising += 1
    return dict(ask=ask, seller_turns=len(asks), accept_attempts=attempts,
                unconfirmed_accepts=int(failed), rising_run=rising)


def og_action(history, budget, t, horizon):
    d = old.choose(dict(kind='og'), history, budget, t, horizon)
    return dict(action=d['action'], price=d['price'])


def settings(config):
    if config.get('kind') not in ('og', 'closure'):
        raise ValueError(config.get('kind'))
    unknown = set(config)-set(DEFAULTS)-{'kind', 'id'}
    if unknown:
        raise ValueError(f'Unknown settings: {sorted(unknown)}')
    cfg = {**DEFAULTS, **{k: v for k, v in config.items() if k in DEFAULTS}}
    if config['kind'] == 'og':
        cfg.update(switch=False, rising_accept=False)
    for key in ('switch_after', 'rising_k'):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    return cfg


def choose(config, dialogues, legacy, budget, t, horizon=20, order=None):
    """dialogues: {seller id: public thread}; legacy: the seller OG would address.

    `order` maps a seller id to the legacy routing key (last ask, else displayed
    list price); it only ranks sellers that are still eligible.
    """
    if not math.isfinite(budget) or budget <= 0 or t < 0 or horizon < 1:
        raise ValueError('Invalid public state')
    if legacy not in dialogues:
        raise ValueError('Legacy seller has no thread')
    cfg = settings(config)
    states = {i: thread_state(h) for i, h in dialogues.items()}
    baseline = og_action(dialogues[legacy], budget, t, horizon)
    sid, triggers = legacy, []
    if cfg['switch'] and len(dialogues) > 1:
        live = [i for i in dialogues if states[i]['unconfirmed_accepts'] < cfg['switch_after']]
        if live and legacy not in live:
            rank = order or {i: (states[i]['ask'] if states[i]['ask'] is not None else math.inf, i)
                             for i in dialogues}
            sid = min(live, key=lambda i: rank[i])
            triggers.append('switch_after_unconfirmed_accepts')
    state = states[sid]
    chosen = baseline if sid == legacy else og_action(dialogues[sid], budget, t, horizon)
    if (cfg['rising_accept'] and chosen['action'] == 'OFFER' and state['ask'] is not None
            and state['accept_attempts'] == 0 and state['rising_run'] >= cfg['rising_k']
            and 0 <= state['ask'] <= budget):
        chosen = dict(action='ACCEPT', price=float(state['ask']))
        triggers.append('accept_rising_ask')
    deviated = sid != legacy or chosen != baseline
    return dict(**chosen, seller=sid, policy='closure_'+'+'.join(triggers) if triggers else 'og',
                triggers=triggers, deviated=deviated,
                reason='public_trigger' if triggers else 'no_trigger_keeps_og',
                og_reference=dict(**baseline, seller=legacy), threads=states, settings=cfg,
                cost_prior='none', offline_artifacts=[], gate_is_calibrated=False,
                continuation='OG rule; triggers are re-evaluated from the public dialogue each turn')


def routes_elsewhere(text, sid):
    """True if the official parser would send this message to a higher-numbered seller."""
    return bool(re.search(OTHER_SELLER.get(sid, r'$^'), text.lower()))


def install(config):
    settings(config)

    def factory(endpoint, served_model, repo_root, task, family):
        dest = Path(os.environ['BPG_AP_DECISIONS'])

        def respond(agent, history, state):
            proxy, h, legacy = p.public_adapter(agent, history, state)
            public = p.base.view(proxy, h, state)
            threads = {}
            if legacy is not None:
                threads = {int(m.group(1)): v for k, v in (state or {}).items()
                           if (m := re.fullmatch(r'conversation_history_seller(\d+)', k)) and isinstance(v, list)}
            if threads:
                dialogues = {i: p.base.public_history(v) for i, v in threads.items()}
                product = lambda i: agent.context.get(f'seller{i}_product_info', (state or {}).get(f'seller{i}_product_info'))
                # Same key as public_adapter, so an untriggered turn routes exactly like OG.
                order = {i: ((s['ask'] if (s := thread_state(dialogues[i]))['ask'] is not None
                              else p.core.list_price(product(i)) or math.inf), i) for i in dialogues}
            else:
                dialogues, order = {legacy: public['current_dialogue']}, None
            d = choose(config, dialogues, legacy, public['buyer_budget'], public['round'], public['max_rounds'], order)
            sid = d['seller']
            if sid != legacy:
                proxy = copy.copy(agent)
                proxy.context = dict(agent.context)
                if product(sid) is not None:
                    proxy.context['product_info'] = product(sid)
                h = threads[sid]
                public = p.base.view(proxy, h, state)
            text = p.narrate(proxy.model, public, h, d, sid)
            # Before any switch the message is left exactly as OG would send it.
            guarded = False
            if sid is not None and (sid != legacy or sum(bool(v) for v in threads.values()) > 1) \
                    and routes_elsewhere(text, sid):
                plain = p.base.render(dict(price=d['price'], accept=d['action'] == 'ACCEPT', message=''))
                text = confirmation(f'I want to negotiate with seller {sid}. '+plain)
                guarded = True
            d['route_guard'] = guarded
            with dest.open('a') as f:
                f.write(json.dumps(dict(task=task, family=family, version=config['id'], round=public['round'],
                    pmax=public['buyer_budget'], horizon=public['max_rounds'], decision=d, oracle_used=False,
                    public_history=public['current_dialogue'],
                    public_threads=dialogues if threads else None, output=text))+'\n')
            return text
        return respond
    p.core.make_buyer_respond = factory
