"""Deterministic same-public-state comparison; no counterfactual reward claims."""
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from framework import ap_llama_repair_20261110 as repair


def reconstruct(row):
    # Numeric public history is sufficient for the price-only belief and planner.
    # MAKE_DEAL is reconstructed only for offers matching the last public ask.
    history=[];ask=None
    for role,r,p in row['hist']:
        if p is None:continue
        text=f'### {role.upper()}_PRICE(${p:.2f}) ###'
        if role=='buyer' and ask is not None and abs(p-ask)<=.011:text+=' MAKE_DEAL'
        if role=='seller':ask=p
        history.append(dict(role=role,round=r,content=text))
    return history


def main():
    source=ROOT/'runs/ap_iterative_20261109/transfer/unseen_seller/r1_dynamics/202611097'
    p=Path(json.loads((source/'valid_attempt.json').read_text())['out'])
    results=[]
    # Fixed diagnostic states chosen by task prefix/round, not repaired scores.
    for trace in sorted((p/'traces').glob('*.jsonl')):
        if trace.name.count('.')!=1 or not any('__'+t+'_' in trace.name for t in ['Task3','Task9','Task14']):continue
        rows=[json.loads(l) for l in trace.read_text().splitlines()]
        for row in rows:
            if row['role']!='buyer' or row['round'] not in [2,6,10,15]:continue
            h=reconstruct(row);pairs=repair.core.thread_pairs(h)
            if not pairs:continue
            budget=row['limit'];L=row['list_price'] or budget/.8;t=row['round'];ask=pairs[-1][2]
            last=next(p for role,r,p in reversed(row['hist']) if role=='buyer' and p is not None)
            group=repair.core.scenario_group(row['task'])
            model=repair.core.SellerModel(json.loads((ROOT/f'configs/wrapup_focus_20261102/artifacts/seller_model_heldout_{group}.json').read_text()))
            full,_=repair.old.softened_posterior(model,L,h)
            anchored,_=repair.anchored_posterior(model,L,h)
            bank=repair.old.candidate_bank(L,budget,t,last,ask,20,True)
            info=repair.previous.feedback(h,budget)
            plans={}
            for name,post,fn in [('r1_dynamics',full,repair.previous.evaluate),('quote_transition',full,repair.evaluate),
                                 ('anchor_belief',anchored,repair.previous.evaluate),('combined_repair',anchored,repair.evaluate)]:
                values=fn(model,post,L,budget,t,ask,bank,info,*([h] if fn is repair.evaluate else []))
                offers,meets,reactive,names=bank;i=int(np.argmax(values))
                accept=ask<=budget and (meets[i,0] or (reactive[i] and ask<=offers[i,0]))
                plans[name]=dict(action='ACCEPT' if accept else 'OFFER',price=round(float(ask if accept else min(budget,offers[i,0])),2),
                                 value=float(values[i]),policy=names[i],prob_minimum_above_ask=float(post[repair.core.R_GRID*L>ask].sum()))
            results.append(dict(task=row['task'],round=t,public_ask=ask,public_exact_failures=len(repair.public_failures(h)),
                                 shift_scenarios=repair.failed_quote_shifts(h,L),plans=plans))
    out=ROOT/'runs/ap_llama_repair_20261110/shadow_replay.json'
    out.write_text(json.dumps(dict(source=str(p),states=results,
        caveat='Numeric public-state replay; not a new environment rollout or a causal reward estimate. MAKE_DEAL reconstructed from numeric equality.'),indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
