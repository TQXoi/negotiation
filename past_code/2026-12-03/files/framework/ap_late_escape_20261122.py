"""OG with one late, publicly triggered escape from a thread that will not close. Training-free.

EXPERIMENTAL AND UNCONFIRMED. Written 2026-11-22 after the negative development
campaign runs/ap_closure_control_20261121/development_r0; no old source is
modified. The closure module of 11/21 is imported and reused, never edited.

Motivation (development-visible logs only). In the 56 OG episodes of that
campaign against the Llama seller, 13 reached five unconfirmed accepts in the
thread OG was using and 12 of those 13 timed out; 12 of all 13 OG timeouts
passed through that state. The buyer and the seller are then in a loop: the
buyer accepts the standing ask, the seller answers with a different price, the
buyer accepts that one, and so on. The earlier switch trigger fired after two
unconfirmed accepts, where OG still closes about half of the time.

Policy: play the fair OG rule. Once the thread OG would use has `escape_after`
unconfirmed accepts, apply ONE escape action, chosen by `action`:

  switch   sequential multi-seller tasks only: negotiate with a seller whose
           thread has fewer unconfirmed accepts (the 11/21 switch rule with a
           later threshold).
  hold     stop following the seller. Accept the standing ask when the seller
           has just repeated it, or when it is not above the buyer's own last
           price; otherwise restate the buyer's own last price.
  plain    keep the OG action but send it as the fixed plain template instead
           of the narrated message (the seller's replies in the loop copy the
           wording of its own earlier replies to the narrated messages).

`escape_after`=5 was read off DEVELOPMENT-VISIBLE logs. It is a hand-set
assumption, not a fitted parameter. Nothing here reads a task or model name, a
seller minimum, a result file or a fitted artifact. Before the trigger the
emitted action, seller and message are exactly the OG ones.
"""
from framework import ap_closure_control_20261121 as c
from framework.ap_refinement_20261104 import confirmation

EPS = c.EPS
# Bound at import: install() below replaces c.choose with this module's rule, which itself needs the 11/21 one.
closure_choose = c.choose
ACTIONS = ('switch', 'hold', 'plain')
DEFAULTS = dict(escape_after=5, action='hold')


def settings(config):
    if config.get('kind') not in ('og', 'late_escape'):
        raise ValueError(config.get('kind'))
    unknown = set(config)-set(DEFAULTS)-{'kind', 'id'}
    if unknown:
        raise ValueError(f'Unknown settings: {sorted(unknown)}')
    cfg = {**DEFAULTS, **{k: v for k, v in config.items() if k in DEFAULTS}, 'kind': config['kind']}
    if cfg['action'] not in ACTIONS:
        raise ValueError(cfg['action'])
    if not isinstance(cfg['escape_after'], int) or isinstance(cfg['escape_after'], bool) or cfg['escape_after'] < 1:
        raise ValueError('escape_after must be a positive integer')
    return cfg


def prices(history, role):
    found = [c.p.core.msg_price(h.get('content')) for h in history or [] if h.get('role') == role]
    return [x for x in found if x is not None]


def hold_action(history, budget):
    """The hold rule for one thread. Returns (action dict, trigger name) or None."""
    asks, own = prices(history, 'seller'), prices(history, 'buyer')
    ask = asks[-1] if asks else None
    last = own[-1] if own else None
    repeated = len(asks) >= 2 and abs(asks[-1]-asks[-2]) < EPS
    if ask is not None and 0 <= ask <= budget and (repeated or last is None or ask <= last+EPS):
        return dict(action='ACCEPT', price=float(ask)), 'accept_repeated_ask' if repeated else 'accept_lower_ask'
    if last is not None and 0 < last <= budget:
        return dict(action='OFFER', price=float(last)), 'hold_own_price'
    return None


def choose(config, dialogues, legacy, budget, t, horizon=20, order=None):
    cfg = settings(config)
    base = closure_choose(dict(kind='og'), dialogues, legacy, budget, t, horizon, order)
    out = dict(base, settings=cfg, plain_message=False, escape_state=False,
               continuation='OG rule; the escape rule is re-evaluated from the public dialogue each turn')
    if cfg['kind'] == 'og':
        return out
    k = cfg['escape_after']
    if cfg['action'] == 'switch':
        d = closure_choose(dict(kind='closure', switch=True, switch_after=k, rising_accept=False),
                     dialogues, legacy, budget, t, horizon, order)
        fired = bool(d['triggers'])
        return dict(d, settings=cfg, plain_message=False, escape_state=fired,
                    triggers=['late_switch'] if fired else [], policy='late_escape_switch' if fired else 'og',
                    continuation=out['continuation'])
    if base['threads'][legacy]['unconfirmed_accepts'] < k:
        return out
    reference = dict(action=base['action'], price=base['price'])
    if cfg['action'] == 'plain':
        return dict(out, escape_state=True, plain_message=True, triggers=['plain_message'], deviated=True,
                    policy='late_escape_plain', reason='public_trigger')
    hit = hold_action(dialogues[legacy], budget)
    if hit is None:
        return dict(out, escape_state=True)
    chosen, name = hit
    changed = chosen != reference
    return dict(out, **chosen, escape_state=True, triggers=[name] if changed else [], deviated=changed,
                policy='late_escape_'+name if changed else 'og', hold_rule=name,
                reason='public_trigger' if changed else 'escape_rule_agrees_with_og')


def plain_text(decision, sid=None):
    text = c.p.base.render(dict(price=decision['price'], accept=decision['action'] == 'ACCEPT', message=''))
    if sid is not None:
        text = f'I want to negotiate with seller {sid}. '+text
    return confirmation(text)


def install(config, wrap=None):
    """Install through the 11/21 runner hook. `wrap` may decorate `choose` (fixed-state branches)."""
    settings(config)
    narrate = c.p.narrate

    def narrator(model, public, history, decision, sid=None):
        if decision.get('plain_message'):
            return plain_text(decision, sid)
        return narrate(model, public, history, decision, sid)

    def chosen(_, dialogues, legacy, budget, t, horizon=20, order=None):
        return choose(config, dialogues, legacy, budget, t, horizon, order)
    c.p.narrate = narrator
    c.choose = wrap(chosen) if wrap else chosen
    c.install(dict(id=config['id'], kind='closure'))
