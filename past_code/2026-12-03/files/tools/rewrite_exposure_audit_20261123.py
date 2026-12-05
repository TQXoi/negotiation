"""Rewrite-exposure audit for SimpleEnv runs (2026-11-23, read-only).

The reproduction's seller (`_PaperRegulatedLLMSeller` in
experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py) replaces an
invalid seller turn with a code-generated message priced at
cost + fixed concession schedule.  Those turns are recognised by three fixed phrases.

For each arm this prints: mean reward, share of episodes with a rewrite, reward and
deal rate in those episodes; then each arm minus the first arm, with bootstrap 95% CIs
over items, under four rules (all episodes = primary; paired exclusion = secondary).

Usage: python tools/rewrite_exposure_audit_20261123.py <run_dir> <base_arm,arm2,...>
"""
import json, sys, numpy as np
from collections import defaultdict
D = sys.argv[1]; arms = sys.argv[2].split(',')
PH = ["I need to keep the price above my cost.", "I cannot accept that offer, but I can counter.", "I can make a counteroffer that stays above my cost."]
data = {}
for a in arms:
    eps = {}
    for line in open(f"{D}/{a}_episodes.jsonl"):
        d = json.loads(line)
        sc = d['scenario']; sc = sc.get('scenario_id', sc.get('id', json.dumps(sc)[:80])) if isinstance(sc, dict) else sc
        msgs = [t for t in d['transcript'] if t['role'] == 'seller']
        rw_idx = [i for i, t in enumerate(msgs) if any(p in (t.get('message') or '') for p in PH)]
        eps[(sc, d['rollout'])] = dict(r=d['reward'], rw=bool(rw_idx), deal=d['status'] == 'deal')
    data[a] = eps
keys = sorted(set.intersection(*[set(v) for v in data.values()]))
print("paired episodes:", len(keys))
rng = np.random.default_rng(0)
items = sorted(set(k[0] for k in keys))
def boot(diff_by_item):
    v = np.array([np.mean(x) for x in diff_by_item.values()]); m = v.mean()
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]
    return m, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(v)
for a in arms:
    e = data[a]; r = np.array([e[k]['r'] for k in keys]); w = np.array([e[k]['rw'] for k in keys])
    dl = np.array([e[k]['deal'] for k in keys])
    print(f"{a:22s} all={r.mean():.3f}  rewrite_eps={w.mean()*100:.1f}%  reward|rewrite={r[w].mean() if w.any() else float('nan'):.3f}  deal|rewrite={dl[w].mean()*100 if w.any() else float('nan'):.0f}%  excl_own={r[~w].mean():.3f}")
base = arms[0]
for a in arms[1:]:
    for name, keep in [("all", lambda k: True),
                       ("drop pair if either rewrote", lambda k: not (data[a][k]['rw'] or data[base][k]['rw'])),
                       ("drop each arm's own rewrites (unpaired)", None)]:
        if keep is None:
            # unpaired: per item mean over kept episodes of each arm
            dd = {}
            for it in items:
                ra = [data[a][k]['r'] for k in keys if k[0] == it and not data[a][k]['rw']]
                rb = [data[base][k]['r'] for k in keys if k[0] == it and not data[base][k]['rw']]
                if ra and rb: dd[it] = [np.mean(ra) - np.mean(rb)]
        else:
            dd = defaultdict(list)
            for k in keys:
                if keep(k): dd[k[0]].append(data[a][k]['r'] - data[base][k]['r'])
        m, lo, hi, n = boot(dd)
        print(f"  {a} - {base} [{name}]: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  items={n}")
    bad = {k[0] for k in keys if data[a][k]['rw'] or data[base][k]['rw']}
    dd = defaultdict(list)
    for k in keys:
        if k[0] not in bad: dd[k[0]].append(data[a][k]['r'] - data[base][k]['r'])
    m, lo, hi, n = boot(dd); print(f"  {a} - {base} [drop whole item if any rewrite]: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  items={n}")
