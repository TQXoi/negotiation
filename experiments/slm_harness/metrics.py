"""Paired item-cluster intervals and observational calibration diagnostics."""
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np


def calibration(events):
    if not events:return dict(n=0)
    labels=('accept','counter','reject','walk');p=np.array([[e['prediction'][k] for k in labels] for e in events]);y=np.array([labels.index(e['outcome']) for e in events])
    onehot=np.eye(4)[y];acc=(y==0).astype(float);ece=0
    for i in range(10):
        mask=(p[:,0]>=i/10)&(p[:,0]<(i+1)/10 if i<9 else p[:,0]<=1)
        if mask.any():ece+=mask.mean()*abs(p[mask,0].mean()-acc[mask].mean())
    walk=(y==3).astype(float);w=np.clip(p[:,3],1e-9,1-1e-9)
    return dict(n=len(events),four_way_nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-9,1)).mean()),
                four_way_brier=float(((p-onehot)**2).sum(axis=1).mean()),accept_ece10=float(ece),
                walk_binary_nll=float(-(walk*np.log(w)+(1-walk)*np.log(1-w)).mean()),
                note='Executed offers only; on-policy arm populations differ. Use common replay for model comparisons.')


def episode_events(ep):
    seller={r['round']:r['action'] for r in ep['transcript'] if r['role']=='seller'}
    result=[]
    for trace in ep['framework_trace']:
        pred=trace.get('prediction');state=trace.get('public_state',{});actual=seller.get(state.get('round'))
        if pred and pred.get('action')=='offer' and actual:
            outcome={'offer':'counter','walk_away':'walk'}.get(actual['action'],actual['action'])
            if outcome in ('accept','counter','reject','walk'):result.append(dict(prediction=pred,outcome=outcome))
    return result


def paired_interval(left,right,seed=20261204,draws=2000):
    # Inputs map (item, persona, rollout) to reward; aggregate paired differences by item.
    common=sorted(set(left)&set(right));byitem=defaultdict(list)
    for key in common:byitem[key[0]].append(left[key]-right[key])
    if not byitem:return dict(paired_episodes=0,paired_items=0,ci95=None)
    values=np.array([np.mean(byitem[k]) for k in sorted(byitem)]);rng=np.random.default_rng(seed)
    samples=values[rng.integers(len(values),size=(draws,len(values)))].mean(axis=1)
    return dict(paired_episodes=len(common),paired_items=len(values),item_weighted_mean_delta=float(values.mean()),
                ci95=np.quantile(samples,[.025,.975]).tolist() if len(values)>1 else None,
                omitted_left=len(set(left)-set(right)),omitted_right=len(set(right)-set(left)))


def summarize(out,reference='direct'):
    out=Path(out);manifest=json.loads((out/'manifest.json').read_text());records=[json.loads(p.read_text()) for p in sorted((out/'episodes').glob('*.json'))]
    groups=defaultdict(list);errors=[];results={};reward_maps={}
    for r in records:
        if r['execution']=='complete':groups[r['job']['arm']].append(r)
        else:errors.append(dict(job=r['job'],error_type=r.get('error_type'),error=r.get('error')))
    for arm,rows in groups.items():
        eps=[r['episode'] for r in rows];events=sum((episode_events(e) for e in eps),[])
        reward_maps[arm]={(r['job']['item'],r['job']['persona'],r['job']['rollout']):r['episode']['reward'] for r in rows}
        tokens=lambda calls:sum(c.get('usage',{}).get('prompt_tokens',0)+c.get('usage',{}).get('completion_tokens',0) for c in calls)
        fallbacks=sum(any(('fallback' in k or 'parse_fail' in k or k=='generator_problems') and bool(v) for k,v in t.items()) for e in eps for t in e['framework_trace'])
        results[arm]=dict(complete=len(eps),mean_reward=float(np.mean([e['reward'] for e in eps])),
          deal_rate=float(np.mean([e['status']=='deal' for e in eps])),
          invalid_rate=float(np.mean([e['status']=='invalid' for e in eps])),
          seller_walk_rate=float(np.mean([any(x['role']=='seller' and x['action']['action']=='walk_away' for x in e['transcript']) for e in eps])),
          conditional_bargained_ratio=float(np.mean([e['buyer_bargained_ratio'] for e in eps if e['status']=='deal'])) if any(e['status']=='deal' for e in eps) else None,
          buyer_calls_per_episode=float(np.mean([len(r['buyer_calls']) for r in rows])),
          logical_buyer_tokens_per_episode=float(np.mean([tokens(r['buyer_calls']) for r in rows])),
          logical_seller_tokens_per_episode=float(np.mean([tokens(r['seller_calls']) for r in rows])),
          rounds_with_fallback_or_guard=fallbacks,
          fallback_round_fraction=fallbacks/max(1,sum(len(e['framework_trace']) for e in eps)),
          seller_guard_changes=sum(g['changed'] for r in rows for g in r.get('seller_guard_events',[])),
          mean_episode_wall_seconds=float(np.mean([r['wall_seconds'] for r in rows])),
          per_persona={p:dict(n=sum(r['job']['persona']==p for r in rows),mean_reward=float(np.mean([r['episode']['reward'] for r in rows if r['job']['persona']==p]))) for p in sorted({r['job']['persona'] for r in rows})},
          calibration=calibration(events))
    expected=len(manifest['jobs']);complete=sum(len(v) for v in groups.values());pairs={}
    if reference in reward_maps:
        pairs={a:paired_interval(v,reward_maps[reference]) for a,v in reward_maps.items() if a!=reference}
    return dict(result_label=manifest['result_label'],expected=expected,complete=complete,errors=errors,missing=expected-len(records),
                comparable_complete_matrix=complete==expected,arms=results,paired_vs_reference=reference,paired=pairs,
                caveats=['Infrastructure failures are separate, never scored as no-deal. Do not rank incomplete matrices.',
                         'Intervals resample items, not individual rollout/turn rows; development selection is exploratory.',
                         'Logical per-arm token cost includes cache hits. Physical ledger cost is reported separately.'])
