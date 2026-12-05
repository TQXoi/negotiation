"""Fit acceptance on declared OLD traces only; leave scenario group out."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from framework.ap_refinement_20261104 import acceptance_features
from framework.bpg.agenticpay_paper import list_price,scenario_group


def main():
    provenance=json.loads((ROOT/'configs/wrapup_focus_20261102/provenance.json').read_text())
    rows=[];sources={}
    for directory in provenance['source_trace_dirs']:
        for p in sorted(Path(directory).glob('*.jsonl')):
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            assert h==provenance['source_trace_sha256'][str(p)]
            sources[str(p)]=h
            for line in p.read_text().splitlines():
                r=json.loads(line)
                if r.get('role')!='seller' or r.get('limit') is None or r.get('price') is None:continue
                history=r.get('hist') or []
                buyers=[h[2] for h in history if h[0]=='buyer' and h[2] is not None]
                asks=[h[2] for h in history if h[0]=='seller' and h[2] is not None]
                L=r.get('list_price') or list_price(r.get('product_info'))
                if not buyers or not L:continue
                x=buyers[-1];ask=asks[-1] if asks else L
                rows.append(dict(group=scenario_group(r['task']),first=not asks,
                                 x=acceptance_features(x,ask,r['limit'],r['round'],L,not asks).tolist(),
                                 y=float(abs(r['price']-x)<1e-6)))
    out=ROOT/'runs/ap_refinement_20261104/conditional_model';out.mkdir(parents=True,exist_ok=True)
    for group in sorted({r['group'] for r in rows}):
        train=[r for r in rows if r['group']!=group];valid=[r for r in rows if r['group']==group]
        X=np.asarray([r['x'] for r in train]);y=np.asarray([r['y'] for r in train])
        def loss(w):
            z=X@w;reg=w.copy();reg[0]=0
            p=1/(1+np.exp(-np.clip(z,-30,30)))
            return float(np.logaddexp(0,z).sum()-y@z+.5*(reg@reg)),X.T@(p-y)+reg
        result=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
        assert result.success,result.message
        V=np.asarray([r['x'] for r in valid]);vy=np.asarray([r['y'] for r in valid])
        pred=1/(1+np.exp(-np.clip(V@result.x,-30,30)))
        blob=dict(coef=result.x.tolist(),heldout_group=group,training_groups=sorted({r['group'] for r in train}),
                  train_n=len(train),heldout_n=len(valid),heldout_brier=float(np.mean((pred-vy)**2)),
                  source_sha256=sources,training_uses_hidden_minimum_labels=True,
                  planner_only=True,shrinkage=.5,l2=1.0,
                  features=['intercept','margin/list','ask_gap/list','exact_ask','below_minimum','round/20','first_reply'])
        p=out/f'heldout_{group}.json'
        if p.exists():assert json.loads(p.read_text())==blob
        else:p.write_text(json.dumps(blob,indent=2))
        print(group,len(train),len(valid),round(blob['heldout_brier'],4))


if __name__=='__main__':main()
