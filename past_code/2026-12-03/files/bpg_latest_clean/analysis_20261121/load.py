import json,glob,os,collections
import numpy as np
ROOT='/work5/qixint/negotiation_final/runs/ap_action_repair_20261120/development'
ARMS=['og','legacy_online','r1_semantic_online','r1_semantic_static','r2_response_online','r2_response_static']
SELLERS=['primary','unseen_seller'];SEEDS=['2026112021','2026112022']
def short(t):return t.split('_')[0]
def load():
    E={}
    for s in SELLERS:
        for a in ARMS:
            for sd in SEEDS:
                d=f'{ROOT}/{s}/{a}/{sd}/attempt_00/'
                rows=[json.loads(l) for l in open(d+'tasks.jsonl')]
                dec=collections.defaultdict(list)
                for l in open(d+'decisions.jsonl'):
                    x=json.loads(l);dec[x['task']].append(x)
                for r in rows:
                    sm=r['summary']
                    mins={k:v for k,v in sm.items() if k.endswith('_min_price')}
                    E[(s,a,sd,short(r['task']))]=dict(score=sm['buyer_score'],status=sm['status'],price=sm.get('final_deal_price'),
                        rounds=sm.get('total_rounds'),sel=sm.get('selected_seller'),B=sm.get('buyer_max_price'),mins=mins,
                        dec=dec[r['task']],task=r['task'],dir=d,summary=sm)
    return E
