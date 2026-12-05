"""Fixed-state branches for the 2026-11-21 closure-control triggers.

Run inside an isolated official-task process. The logged prefix is replayed
without inference by framework.ap_counterfactual_20261119.install_replay; the
first live buyer callback is checked against the recorded public state and the
expected first action, then the branch continues in the real environment.

Arms:
  og                     OG rule at the trigger state and on every later turn.
  closure                Closure-control policy at the trigger state and after.
  first_action_then_og   Closure-control decides the first live turn only, then
                         OG. Defined only when the intervention stays with the
                         seller OG would address (the rising-ask trigger).

No seller minimum, outcome or task/model name reaches the policy.
"""
import json
import os
from pathlib import Path

from framework import ap_closure_control_20261121 as c
from framework.ap_counterfactual_20261119 import install_replay  # noqa: F401  (used by the child process)

ARMS = ('og', 'closure', 'first_action_then_og')


def install_policy():
    cfg = json.loads(Path(os.environ['AP_COUNTERFACTUAL_FILE']).read_text())
    if cfg.get('replay_all'):
        # Full replay performs no live buyer callback; install OG so any unexpected one is ordinary.
        c.install(dict(id='replay_check', kind='og'))
        return
    arm, settings = cfg['arm'], cfg['settings']
    if arm not in ARMS:
        raise ValueError(arm)
    live = [0]
    original = c.choose

    def choose(config, dialogues, legacy, budget, t, horizon=20, order=None):
        first = live[0] == 0
        live[0] += 1
        if first:
            assert dialogues[legacy] == cfg['public_history'], 'Branch public history mismatch'
            assert t == cfg['round'] and budget == cfg['budget'], 'Branch round or budget mismatch'
        kind = 'og' if arm == 'og' or (arm == 'first_action_then_og' and not first) else 'closure'
        d = original(dict(settings, kind=kind), dialogues, legacy, budget, t, horizon, order)
        if first:
            got = dict(action=d['action'], price=d['price'], seller=d['seller'])
            assert got == cfg['expected_first_action'], (got, cfg['expected_first_action'])
        d['counterfactual'] = dict(arm=arm, live_call=live[0]-1, kind=kind)
        return d
    c.choose = choose
    c.install(dict(id='fixed_state_'+arm, kind='closure', **settings))
