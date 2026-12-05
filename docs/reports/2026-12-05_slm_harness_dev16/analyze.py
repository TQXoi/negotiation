from pathlib import Path
import json,hashlib,csv
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
RUN=ROOT/'runs/slm_harness/rlvr_20261204'
ARMS=['rlvr_untrained','direct_novalidator','cot_novalidator','og_rlvr_shared','boulware_rlvr_shared','os5_full','a_x3_b5','a_x3_b10','a_x3_b20','a_x5_b5','a_x5_b10','a_x5_b20','b_bank','b_llm','b_hybrid','b_bank_delta','b_bank_h6','b_bank_frozen']
records=[];hashes={}
for p in sorted((RUN/'episodes').glob('*.json')):
 records.append(json.loads(p.read_text()));hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
assert len(records)==1296 and all(r['execution']=='complete' for r in records)
dev=[r for r in records if r['job']['stage'] in ('baseline_dev16','ab_dev16')]
assert len(dev)==1152
manifest=json.loads((RUN/'manifest.json').read_text());ids=manifest['splits']['ab_dev16']['selected_ids']
assert ids==manifest['splits']['baseline_dev16']['selected_ids'] and len(ids)==16
items={r['job']['item']:r['episode']['scenario'] for r in dev}
index={(r['job']['model'],r['job']['persona'],r['job']['arm'],r['job']['item']):r for r in dev}
assert len(index)==1152

def metrics(rs):
 n=len(rs);eps=[r['episode'] for r in rs];deals=[e for e in eps if e['status']=='deal']
 events=[e for r in rs for e in r['seller_guard_events']]
 low=lambda e:bool(e['raw_loss_offer'] or e['raw_loss_accept'])
 calls=[c for r in rs for c in r['buyer_calls']+r['seller_calls']]
 traces=[t for e in eps for t in e['framework_trace']]
 m=dict(n=n,reward=sum(e['reward'] for e in eps)/n,deals=len(deals),deal_rate=len(deals)/n,
        reward_if_deal=sum(e['reward'] for e in deals)/len(deals) if deals else None,
        invalid=sum(e['status']=='invalid' for e in eps),rounds=sum(e['rounds'] for e in eps)/n,
        low_offer_eps=sum(any(e['raw_loss_offer'] for e in r['seller_guard_events']) for r in rs),
        low_accept_eps=sum(any(e['raw_loss_accept'] for e in r['seller_guard_events']) for r in rs),
        low_any_eps=sum(any(low(e) for e in r['seller_guard_events']) for r in rs),
        raw_offers=sum(e['raw']['action']=='offer' for e in events),raw_accepts=sum(e['raw']['action']=='accept' for e in events),
        low_offers=sum(e['raw_loss_offer'] for e in events),low_accepts=sum(e['raw_loss_accept'] for e in events),
        seller_turns=len(events),guard_changes=sum(e['changed'] for e in events),
        regulated_low_events=sum(e['regulated']['action'] in ('offer','accept') and e['regulated']['price'] is not None and e['regulated']['price']<r['episode']['scenario']['seller_cost']-1e-9 for r in rs for e in r['seller_guard_events']),
        loss_deals=sum(e['final_price']<e['scenario']['seller_cost']-1e-9 for e in deals),
        calls=len(calls),calls_per_ep=len(calls)/n,buyer_calls_per_ep=sum(len(r['buyer_calls']) for r in rs)/n,
        input_tokens=sum(c.get('usage',{}).get('prompt_tokens',0) for c in calls),
        output_tokens=sum(c.get('usage',{}).get('completion_tokens',0) for c in calls),
        physical_calls=sum(not c['cache_hit'] for c in calls),
        truncated_calls=sum(c.get('finish_reason')=='length' for c in calls),
        truncated_eps=sum(any(c.get('finish_reason')=='length' for c in r['buyer_calls']+r['seller_calls']) for r in rs),
        buyer_turns=len(traces),narrator_fallbacks=sum(bool(t.get('generator_problems')) for t in traces),
        narrator_parse=sum('narrator_parse_failure' in t.get('generator_problems',[]) for t in traces),
        fallback_reasons=dict(Counter(x for t in traces for x in t.get('generator_problems',[]))),
        invalid_proposals=sum(t.get('invalid_proposals',0) for t in traces),fallback_slots=sum(t.get('fallback_slots',0) for t in traces),
        proposal_turns=sum('fallback_slots' in t for t in traces),reader_parse_failures=sum(bool(t.get('reader_parse_failure')) for t in traces),
        terminations=dict(Counter(e['terminal_reason'] for e in eps)))
 offer_ratios=[];decreases=0;offer_pairs=0;first=[];chosen=Counter();preds=[];counter_errors=[]
 for r in rs:
  e=r['episode'];last=None;budget=e['scenario']['buyer_budget']
  if e.get('first_turn_offer_ratio') is not None:first.append(e['first_turn_offer_ratio'])
  for row in e['transcript']:
   if row['role']=='buyer' and row['action']['action']=='offer':
    price=row['action']['price'];offer_ratios.append(price/budget)
    if last is not None:offer_pairs+=1;decreases+=price<last-1e-8
    last=price
  byround={v['round']:v for v in r['seller_guard_events']}
  for t in e['framework_trace']:
   action=t.get('locked_action',{}).get('action');chosen[action]+=1
   prediction=t.get('prediction');round_id=t.get('public_state',{}).get('round')
   if not prediction or prediction['action']!='offer' or round_id not in byround:continue
   v=byround[round_id];outcome={'offer':'counter','walk_away':'walk'}.get(v['regulated']['action'],v['regulated']['action'])
   if outcome not in ('accept','counter','reject','walk'):continue
   p=np.array([prediction[k] for k in ('accept','counter','reject','walk')]);y=np.array([float(outcome==k) for k in ('accept','counter','reject','walk')])
   preds.append(dict(p=p.tolist(),y=y.tolist(),brier=float(((p-y)**2).sum()),round=round_id))
   if outcome=='counter' and prediction['counter_mean'] is not None:counter_errors.append(abs(prediction['counter_mean']-v['regulated']['price'])/budget)
 m.update(first_offer_ratio=float(np.mean(first)) if first else None,offer_ratio=float(np.mean(offer_ratios)) if offer_ratios else None,
          decreases=decreases,offer_pairs=offer_pairs,chosen_actions=dict(chosen),prediction_n=len(preds),
          brier=float(np.mean([p['brier'] for p in preds])) if preds else None,
          predicted_response=np.mean([p['p'] for p in preds],axis=0).tolist() if preds else None,
          observed_response=np.mean([p['y'] for p in preds],axis=0).tolist() if preds else None,
          counter_error_budget=float(np.mean(counter_errors)) if counter_errors else None)
 return m
summaries=[]
for model in ['buyer','buyer30']:
 for per in ['neutral','unyielding','all']:
  for arm in ARMS:
   rs=[r for r in dev if r['job']['model']==model and r['job']['arm']==arm and (per=='all' or r['job']['persona']==per)]
   assert len(rs)==(32 if per=='all' else 16)
   summaries.append(dict(model=model,persona=per,arm=arm,**metrics(rs)))
# Cluster-paired bootstrap: each item retains both personas, never treats 32 episodes as 32 products.
rng=np.random.default_rng(20261205);boot=rng.integers(0,16,size=(10000,16));comparisons=[]
pairs=[('a_x3_b10','og_rlvr_shared'),('a_x3_b5','og_rlvr_shared'),('a_x3_b20','og_rlvr_shared'),('b_bank_h6','b_bank'),('b_bank','b_bank_frozen'),('b_llm','b_bank'),('b_hybrid','b_bank'),('b_bank_delta','b_bank'),('a_x3_b10','b_bank_h6')]
for model in ['buyer','buyer30']:
 for per in ['neutral','unyielding','all']:
  for a,b in pairs:
   pp=['neutral','unyielding'] if per=='all' else [per]
   delta=np.array([np.mean([index[model,p,a,i]['episode']['reward']-index[model,p,b,i]['episode']['reward'] for p in pp]) for i in ids])
   dist=delta[boot].mean(axis=1);ci=np.quantile(dist,[.025,.975])
   comparisons.append(dict(model=model,persona=per,a=a,b=b,delta=float(delta.mean()),ci=ci.tolist(),wins=int(sum(delta>1e-9)),ties=int(sum(abs(delta)<=1e-9)),losses=int(sum(delta<-1e-9))))
# A duplicate arm audit: a_x5_b10 shares the OG policy and request identities.
dup=[]
for model in ['buyer','buyer30']:
 for per in ['neutral','unyielding']:
  for i in ids:
   a=index[model,per,'a_x5_b10',i];b=index[model,per,'og_rlvr_shared',i]
   dup.append(a['episode']['transcript']==b['episode']['transcript'] and a['episode']['reward']==b['episode']['reward'])
assert all(dup)
manifest_drift={k:dict(expected=v,actual=hashlib.sha256((ROOT/k).read_bytes()).hexdigest()) for k,v in manifest['source_hashes'].items() if (ROOT/k).exists() and hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=v}
result=dict(source_run=str(RUN),completion=json.loads((RUN/'campaign_status.json').read_text()),manifest_sha256=hashlib.sha256((RUN/'manifest.json').read_bytes()).hexdigest(),episode_hashes=hashes,source_drift=manifest_drift,
 arms=ARMS,item_ids=ids,items=[items[i] for i in ids],summaries=summaries,comparisons=comparisons,totals=dict(all_tasks=metrics(records),dev_only=metrics(dev)),
 ledger=json.loads((RUN/'ledger_summary.json').read_text()),og_duplicate_exact=len(dup),bootstrap=dict(seed=20261205,replicates=10000,unit='item',adjusted_for_multiple_comparisons=False))
(HERE/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
keys=[k for k in summaries[0] if not isinstance(summaries[0][k],(dict,list))]
with (HERE/'results_full.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(summaries)
print('Sources drift:',manifest_drift)
print('Totals', {k:result['totals']['dev_only'][k] for k in ['n','deals','low_any_eps','low_offer_eps','low_accept_eps','low_offers','low_accepts','seller_turns','guard_changes','truncated_calls']})
for m in ['buyer','buyer30']:
 for arm in ['a_x3_b10','og_rlvr_shared','b_bank','b_llm','b_hybrid','b_bank_delta','b_bank_h6','b_bank_frozen']:
  r=next(s for s in summaries if (s['model'],s['persona'],s['arm'])==(m,'all',arm))
  print(m,arm,{k:r[k] for k in ['reward','deal_rate','narrator_fallbacks','buyer_turns','fallback_slots','proposal_turns','decreases','brier','predicted_response','observed_response']})
for x in comparisons:
 if x['persona']=='all':print('CI',x)
