"""Fixed-state branches for the 2026-11-22 late-escape actions.

Run inside an isolated official-task process. The logged OG prefix is replayed
without inference by framework.ap_counterfactual_20261119.install_replay; the
first live buyer callback is checked against the recorded public state and the
expected first action, then the branch continues in the real environment.

Arms: og, switch, hold, plain (see framework/ap_late_escape_20261122.py). Each
escape arm keeps its rule for the rest of the episode.

No seller minimum, outcome or task/model name reaches the policy.
"""
import json
import os
from pathlib import Path

from framework import ap_late_escape_20261122 as e
from framework.ap_counterfactual_20261119 import install_replay  # noqa: F401  (used by the child process)

ARMS = ('og', 'switch', 'hold', 'plain')


def arm_config(arm, settings):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == 'og':
        return dict(id='late_escape_fixed_og', kind='og')
    return dict(id='late_escape_fixed_'+arm, kind='late_escape', action=arm, escape_after=settings['escape_after'])


def install_policy():
    cfg = json.loads(Path(os.environ['AP_COUNTERFACTUAL_FILE']).read_text())
    if cfg.get('replay_all'):
        # Full replay performs no live buyer callback; install OG so any unexpected one is ordinary.
        e.install(dict(id='replay_check', kind='og'))
        return
    arm, expected = cfg['arm'], cfg['expected_first_action']
    live = [0]

    def wrap(choose):
        def checked(config, dialogues, legacy, budget, t, horizon=20, order=None):
            first = live[0] == 0
            live[0] += 1
            if first:
                assert dialogues[legacy] == cfg['public_history'], 'Branch public history mismatch'
                assert t == cfg['round'] and budget == cfg['budget'], 'Branch round or budget mismatch'
            d = choose(config, dialogues, legacy, budget, t, horizon, order)
            if first:
                got = dict(action=d['action'], price=d['price'], plain_message=d['plain_message'])
                want = {k: expected[k] for k in got}
                assert got == want, (got, want)
                # The seller a switch lands on depends on displayed list prices; only "not the stuck one" is fixed.
                assert (d['seller'] != legacy) == expected['leaves_thread'], (d['seller'], legacy)
            d['counterfactual'] = dict(arm=arm, live_call=live[0]-1)
            return d
        return checked
    e.install(arm_config(arm, cfg['settings']), wrap)
