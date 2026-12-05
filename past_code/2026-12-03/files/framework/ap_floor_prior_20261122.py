"""OG (or OG + rising-ask accept) with an early accept near a PRIOR estimate of the seller's floor.

EXPERIMENTAL, UNCONFIRMED, AND NOT TRAINING-FREE. Written 2026-11-22; no old
source is modified. This is the "needs a prior" side of the project: the floor
estimate is an OFFLINE-FITTED quantity read from hidden seller minimums of
OTHER tasks (tools/fit_floor_prior_20261122.py). It must be reported separately
from the training-free versions and only evaluated on tasks whose own minimum
did not enter the estimate.

Why (development-visible logs). Against the Qwen seller, 10 of 56 OG episodes
end in a deal BELOW the seller's hidden minimum (score about -1). In every one
the seller itself lowered its ask below its minimum within two or three turns,
before the OG offer had risen to meet it. Nothing in the dialogue identifies
these episodes (AUC 0.42-0.66); only knowing roughly where the floor is does.
The ask is still above the floor for the first one or two turns, so the only
lever is to accept EARLIER, while the ask is in a window just above the floor.

Rule. Play the base policy (`base`='og', or 'rising' = the 11/21 rising-ask
trigger only, option A). When the base would still OFFER below the standing
ask and

        floor <= ask <= min(budget, floor * (1 + margin))

accept the standing ask. `floor` = floor_ratio * budget. An ask already below
the estimated floor is left to the base policy: the logs show no way to close
above a seller's own ask (0 of 621 such buyer prices were confirmed).

`floor_ratio` is given to `choose` as a number. The rule never reads a task or
model name, an outcome, or the task's own minimum. The installer looks the
number up per task in a fitted table; how that table was fitted, and from which
tasks, is the artifact's responsibility and is recorded in it.
"""
import math

from framework import ap_closure_control_20261121 as c

EPS = c.EPS
BASES = dict(og=dict(kind='og'), rising=dict(kind='closure', switch=False, rising_accept=True))
DEFAULTS = dict(base='og', margin=.15)
# Bound at import: install() replaces c.choose with this module's rule.
closure_choose = c.choose


def settings(config):
    if config.get('kind') not in ('base', 'floor_prior'):
        raise ValueError(config.get('kind'))
    unknown = set(config)-set(DEFAULTS)-{'kind', 'id', 'floor_table', 'artifact_sha256'}
    if unknown:
        raise ValueError(f'Unknown settings: {sorted(unknown)}')
    cfg = {**DEFAULTS, **{k: v for k, v in config.items() if k in DEFAULTS}, 'kind': config['kind']}
    if cfg['base'] not in BASES:
        raise ValueError(cfg['base'])
    if not isinstance(cfg['margin'], (int, float)) or isinstance(cfg['margin'], bool) or not 0 <= cfg['margin'] <= 1:
        raise ValueError('margin must be a number in [0, 1]')
    return cfg


def choose(config, floor_ratio, dialogues, legacy, budget, t, horizon=20, order=None):
    """floor_ratio: prior estimate of (seller floor / buyer budget) for this negotiation, or None for no prior."""
    cfg = settings(config)
    base = closure_choose(BASES[cfg['base']], dialogues, legacy, budget, t, horizon, order)
    out = dict(base, settings=cfg, floor_ratio=floor_ratio, cost_prior='none',
               continuation='base rule; the floor window is re-evaluated from the public dialogue each turn')
    if cfg['kind'] == 'base' or floor_ratio is None:
        return out
    if not isinstance(floor_ratio, (int, float)) or not math.isfinite(floor_ratio) or not 0 < floor_ratio <= 1:
        raise ValueError('floor_ratio must lie in (0, 1]')
    floor = floor_ratio*budget
    ask = base['threads'][base['seller']]['ask']
    out.update(cost_prior='offline floor ratio fitted on other tasks', offline_artifacts=['floor_prior'],
               floor_estimate=floor, window=[floor, min(budget, floor*(1+cfg['margin']))])
    if base['action'] == 'OFFER' and ask is not None and floor-EPS <= ask <= min(budget, floor*(1+cfg['margin']))+EPS:
        return dict(out, action='ACCEPT', price=float(ask), triggers=base['triggers']+['accept_near_floor'], deviated=True,
                    policy='floor_prior_accept_near_floor', reason='ask_inside_prior_floor_window')
    return out


def install(config):
    """Install through the 11/21 runner hook. config['floor_table'] maps 'family/task' to a floor ratio (or null)."""
    settings(config)
    table = dict(config.get('floor_table') or {})
    current = {}

    def chosen(_, dialogues, legacy, budget, t, horizon=20, order=None):
        return choose(config, current['floor_ratio'], dialogues, legacy, budget, t, horizon, order)
    c.choose = chosen
    c.install(dict(id=config['id'], kind='closure'))
    inner = c.p.core.make_buyer_respond

    def factory(endpoint, served_model, repo_root, task, family):
        key = f'{family}/{task}'
        # One official task per process: a second task would silently reuse the first one's prior.
        assert current.get('key', key) == key, 'One task per process'
        if config['kind'] == 'floor_prior' and key not in table:
            raise KeyError(f'No floor prior for {key}; pass null explicitly to run it without one')
        current.update(key=key, floor_ratio=table.get(key))
        return inner(endpoint, served_model, repo_root, task, family)
    c.p.core.make_buyer_respond = factory
