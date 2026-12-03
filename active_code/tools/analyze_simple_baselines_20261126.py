#!/usr/bin/env python
"""Baseline + calibration table for the SimpleEnv runs of 2026-11-26 (read-only, no model calls).

User request (2026-11-25/26): "先跑 baseline 和校准实验" -- add baselines to the SimpleEnv main table and check whether
the RLVR paper's untrained Qwen3-30B row reproduces on our 128-item split (paper split unreleased).

Stage r0: runs/simple/baselines_20261126/r0_neutral/neutral, r0_personas/{begging,insulting,unyielding}
Stage r1: runs/simple/baselines_20261126/r1_neutral/neutral, r1_personas_<character>/<character>  (ICL-AIF, ProCoT)
Each stage re-runs the anchors OG (og_narrator_v2) and No-fit (bpgCZ3) in the same batch; differences are computed
only against the OG of the same stage (same batch, same server).

Columns: reward, deal rate, reward if deal, walk-away, round limit, penalty (-1: over budget / format), seller
violation (the seller tried to go below cost and the turn was rewritten -- the 3 rewrite phrases).
Decomposition vs OG (exact):  dR = (P_A-P_OG)*E_OG[R|deal] + P_A*(E_A[R|deal]-E_OG[R|deal]); penalty episodes count
as deals with R=-1 only if status=='deal'; other -1 episodes are in neither term's deal part, so a third term
"penalty / other" = dR - both is reported. 95% CI: bootstrap over items (2000 draws), all rollouts of an item together.
Overall = equal weight per character.
Output: runs/simple/baselines_20261126/baseline_table_<stage>.json and markdown on stdout.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'runs/simple/baselines_20261126'
CHARS = ['neutral', 'begging', 'insulting', 'unyielding']
STAGES = {
    'r0': dict(dirs={'neutral': 'r0_neutral'} | {c: 'r0_personas' for c in CHARS[1:]},
               arms={'RLVR-paper untrained (no validator)': 'rlvr_paper_untrained_novalidator',
                     'Opponent simulation': 'opponent_simulation', 'ASTRA price': 'astra_price',
                     'Boulware + LLM': 'boulware_llm_v2', 'Bayes + LLM': 'zs_bayes_v2',
                     'OG': 'og_narrator_v2', 'No-fit': 'bpgCZ3'}),
    'r1': dict(dirs={'neutral': 'r1_neutral'} | {c: f'r1_personas_{c}' for c in CHARS[1:]},  # one GPU per character
               arms={'ICL-AIF': 'icl_aif', 'ProCoT': 'procot', 'OG': 'og_narrator_v2', 'No-fit': 'bpgCZ3'}),
}
PAPER_UNTRAINED = dict(neutral=0.0126, begging=-0.0165, insulting=-0.1582, unyielding=-0.3689)
PH = ["I need to keep the price above my cost.", "I cannot accept that offer, but I can counter.",
      "I can make a counteroffer that stays above my cost."]
NB = 2000


def load(stage):
    cfg = STAGES[stage]
    data = {}
    for c in CHARS:
        for a, f in cfg['arms'].items():
            p = BASE/cfg['dirs'][c]/c/'online'/f'{f}_episodes.jsonl'
            by = defaultdict(list)
            for line in open(p):
                d = json.loads(line)
                seller = [t for t in d['transcript'] if t['role'] == 'seller']
                viol = any(any(ph in (t.get('message') or '') for ph in PH) for t in seller)
                by[d['scenario']['item_id']].append(dict(
                    r=float(d['reward']), deal=d['status'] == 'deal', walk=d['status'] == 'walk_away',
                    timeout=d['status'] == 'no_deal', pen=float(d['reward']) <= -1+1e-9, viol=viol))
            data[c, a] = by
    return cfg, data


def stats(rows):
    r = np.array([x['r'] for x in rows]); deal = np.array([x['deal'] for x in rows])
    m = lambda k: float(np.mean([x[k] for x in rows]))
    return dict(n=len(rows), reward=float(r.mean()), deal=float(deal.mean()),
                reward_if_deal=float(r[deal].mean()) if deal.any() else float('nan'),
                walk=m('walk'), timeout=m('timeout'), penalty=m('pen'), violation=m('viol'))


def pooled(data, c, a, items):
    rows = [x for i in items for x in data[c, a][i]]
    r = np.array([x['r'] for x in rows]); deal = np.array([x['deal'] for x in rows])
    return r.mean(), deal.mean(), (r[deal].mean() if deal.any() else 0.)


def decomp(data, c, a, items):
    Ra, Pa, Qa = pooled(data, c, a, items); Ro, Po, Qo = pooled(data, c, 'OG', items)
    rate, qual = (Pa-Po)*Qo, Pa*(Qa-Qo)
    return np.array([Ra-Ro, rate, qual, (Ra-Ro)-rate-qual])


def main(stage):
    cfg, data = load(stage)
    items = sorted(data['neutral', 'OG'])
    for k, v in data.items():
        assert sorted(v) == items, k
    rng = np.random.default_rng(20261126)
    idx = [rng.integers(0, len(items), len(items)) for _ in range(NB)]
    out = dict(stage=stage, arms=cfg['arms'], per_character={}, overall={}, vs_og={})
    for c in CHARS:
        out['per_character'][c] = {a: stats([x for i in items for x in data[c, a][i]]) for a in cfg['arms']}
    for a in cfg['arms']:
        out['overall'][a] = {k: float(np.mean([out['per_character'][c][a][k] for c in CHARS]))
                             for k in ['reward', 'deal', 'reward_if_deal', 'walk', 'timeout', 'penalty', 'violation']}
    for a in [x for x in cfg['arms'] if x != 'OG']:
        res = {}
        for c in CHARS + ['overall']:
            cs = CHARS if c == 'overall' else [c]
            pt = np.mean([decomp(data, cc, a, items) for cc in cs], axis=0)
            bs = np.array([np.mean([decomp(data, cc, a, [items[j] for j in s]) for cc in cs], axis=0) for s in idx])
            lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
            res[c] = {k: [float(pt[n]), float(lo[n]), float(hi[n])]
                      for n, k in enumerate(['total', 'deal_rate_effect', 'deal_quality_effect', 'other'])}
        out['vs_og'][a] = res
    (BASE/f'baseline_table_{stage}.json').write_text(json.dumps(out, indent=1))

    f3 = lambda v: f'{v:.3f}'; pc = lambda v: f'{100*v:.0f}%'
    print(f'## stage {stage}\n')
    print('| Character | Arm | n | Reward | Deal | Reward if deal | Walk | Round limit | Penalty −1 | Seller violation |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for c in CHARS + ['overall']:
        for a in cfg['arms']:
            s = out['overall'][a] if c == 'overall' else out['per_character'][c][a]
            print(f"| {c} | {a} | {s.get('n', '')} | {f3(s['reward'])} | {pc(s['deal'])} | {f3(s['reward_if_deal'])} | "
                  f"{pc(s['walk'])} | {pc(s['timeout'])} | {100*s['penalty']:.1f}% | {100*s['violation']:.1f}% |")
    print('\n| Arm − OG | Character | Total | deal-rate effect | deal-quality effect |')
    print('|---|---|---|---|---|')
    g = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
    for a, res in out['vs_og'].items():
        for c in CHARS + ['overall']:
            print(f"| {a} | {c} | {g(res[c]['total'])} | {g(res[c]['deal_rate_effect'])} | {g(res[c]['deal_quality_effect'])} |")
    if stage == 'r0':
        a = 'RLVR-paper untrained (no validator)'
        print('\n| Calibration | ours | paper | diff |\n|---|---|---|---|')
        for c in CHARS:
            v = out['per_character'][c][a]['reward']
            print(f'| {c} | {v:+.4f} | {PAPER_UNTRAINED[c]:+.4f} | {v-PAPER_UNTRAINED[c]:+.4f} |')


if __name__ == '__main__':
    for st in (sys.argv[1:] or ['r0']):
        main(st)
