#!/usr/bin/env python
"""Main-table analysis of the SimpleEnv persona v3 run (2026-11-25, read-only, no model calls).

User request (2026-11-25): make the SimpleEnv table the main result and make it more solid:
 (1) decompose reward into the deal part and the no-deal part, since the deal rate is not better everywhere;
 (2) add an overall reward across seller characters.

Reward per episode: (B - p)/(B - C) for a deal (can be < 0 above budget), 0 for no deal (walk-away or round limit).
So  R = P(deal) * E[R | deal],  and for an arm A against OG:
    R_A - R_OG = (P_A - P_OG) * E_OG[R | deal]          deal-rate effect (more / fewer deals at OG's deal quality)
               + P_A * (E_A[R | deal] - E_OG[R | deal])  deal-quality effect (better / worse prices on the deals made)
Both terms are exact and sum to the difference. 95% intervals: bootstrap over the 128 items (all rollouts of a
resampled item go together; the same item draw is used for every character in the overall column).

Input:  runs/simple/concession_20261125/persona_v3_r0/<character>/online/<arm>_episodes.jsonl
Output: <run>/main_table_v3.json and a markdown table on stdout.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/'runs/simple/concession_20261125/persona_v3_r0'
CHARS = ['neutral', 'begging', 'insulting', 'unyielding']
ARMS = {'OG': 'og_narrator_v2', 'No-fit': 'bpgCZ3', 'Public-fit': 'bpgCF3', 'Seller-fit': 'bpgF_dt_reader'}
PH = ["I need to keep the price above my cost.", "I cannot accept that offer, but I can counter.",
      "I can make a counteroffer that stays above my cost."]
B = 2000
rng = np.random.default_rng(20261125)


def load():
    data = {}          # (char, arm) -> item -> list of (reward, deal, walk, timeout, violation)
    for c in CHARS:
        for a, f in ARMS.items():
            by = defaultdict(list)
            for line in open(RUN/c/'online'/f'{f}_episodes.jsonl'):
                d = json.loads(line)
                seller = [t for t in d['transcript'] if t['role'] == 'seller']
                viol = any(any(p in (t.get('message') or '') for p in PH) for t in seller)
                by[d['scenario']['item_id']].append((d['reward'], d['status'] == 'deal', d['status'] == 'walk_away',
                                                     d['status'] == 'no_deal', viol))
            data[c, a] = by
    return data


def stats(rows):
    r = np.array([x[0] for x in rows]); deal = np.array([x[1] for x in rows])
    return dict(n=len(rows), reward=r.mean(), deal=deal.mean(), reward_if_deal=r[deal].mean() if deal.any() else float('nan'),
                walk=np.mean([x[2] for x in rows]), timeout=np.mean([x[3] for x in rows]), violation=np.mean([x[4] for x in rows]),
                below_zero_deals=float(((r < 0) & deal).mean()))


def pooled(data, c, a, items):
    rows = [x for i in items for x in data[c, a][i]]
    r = np.array([x[0] for x in rows]); deal = np.array([x[1] for x in rows])
    return r.mean(), deal.mean(), (r[deal].mean() if deal.any() else 0.)


def decomposition(data, c, a, items):
    R_a, P_a, Q_a = pooled(data, c, a, items); R_o, P_o, Q_o = pooled(data, c, 'OG', items)
    return np.array([R_a-R_o, (P_a-P_o)*Q_o, P_a*(Q_a-Q_o)])


def ci(samples):
    s = np.array(samples); return [float(np.percentile(s, 2.5, axis=0)[k]) for k in range(s.shape[1])], \
        [float(np.percentile(s, 97.5, axis=0)[k]) for k in range(s.shape[1])]


def main():
    data = load()
    items = sorted(data['neutral', 'OG'])
    for c in CHARS:
        for a in ARMS:
            assert sorted(data[c, a]) == items, (c, a)
    out = dict(run=str(RUN), arms=ARMS, per_character={}, overall={}, decomposition={})
    for c in CHARS:
        out['per_character'][c] = {a: stats([x for i in items for x in data[c, a][i]]) for a in ARMS}
    # overall: equal weight per character
    for a in ARMS:
        keys = ['reward', 'deal', 'reward_if_deal', 'walk', 'timeout', 'violation']
        out['overall'][a] = {k: float(np.mean([out['per_character'][c][a][k] for c in CHARS])) for k in keys}
    # bootstrap: per-character decomposition and overall difference vs OG
    idx = [list(rng.integers(0, len(items), len(items))) for _ in range(B)]
    for a in [x for x in ARMS if x != 'OG']:
        res = {}
        for c in CHARS:
            point = decomposition(data, c, a, items)
            boots = [decomposition(data, c, a, [items[j] for j in s]) for s in idx]
            lo, hi = ci(boots)
            res[c] = dict(total=[point[0], lo[0], hi[0]], deal_rate_effect=[point[1], lo[1], hi[1]], deal_quality_effect=[point[2], lo[2], hi[2]])
        point = np.mean([decomposition(data, c, a, items) for c in CHARS], axis=0)
        boots = [np.mean([decomposition(data, c, a, [items[j] for j in s]) for c in CHARS], axis=0) for s in idx]
        lo, hi = ci(boots)
        res['overall'] = dict(total=[point[0], lo[0], hi[0]], deal_rate_effect=[point[1], lo[1], hi[1]], deal_quality_effect=[point[2], lo[2], hi[2]])
        out['decomposition'][a] = res
    (RUN/'main_table_v3.json').write_text(json.dumps(out, indent=1, default=float))

    f = lambda v: f'{v:.3f}'
    p = lambda v: f'{100*v:.0f}%'
    print('| Character | Arm | Reward | Deal rate | Reward if deal | Walk-away | Round limit | Seller violation |')
    print('|---|---|---|---|---|---|---|---|')
    for c in CHARS+['overall']:
        for a in ARMS:
            s = out['per_character'][c][a] if c != 'overall' else out['overall'][a]
            print(f"| {c} | {a} | {f(s['reward'])} | {p(s['deal'])} | {f(s['reward_if_deal'])} | {p(s['walk'])} | {p(s['timeout'])} | {100*s['violation']:.1f}% |")
    print()
    print('| Arm − OG | Character | Total | = deal-rate effect | + deal-quality effect |')
    print('|---|---|---|---|---|')
    g = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
    for a, res in out['decomposition'].items():
        for c in CHARS+['overall']:
            r = res[c]; print(f"| {a} | {c} | {g(r['total'])} | {g(r['deal_rate_effect'])} | {g(r['deal_quality_effect'])} |")


if __name__ == '__main__':
    main()
