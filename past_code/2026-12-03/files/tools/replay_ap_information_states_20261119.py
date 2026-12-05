"""Public-state sensitivity on historical OG development traces; no outcomes inferred."""
from collections import Counter,defaultdict
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from framework import ap_information_ablation_20261119 as a
OUT=ROOT/'runs/ap_information_ablation_20261119'

def main():
    stats={};sources={};events=[]
    for block in ['primary','unseen_seller']:
        counts=Counter();flips=Counter();priors={}
        for seed in [2026111221,2026111222]:
            dest=ROOT/'runs/ap_reaction_20261112'/('development_'+block)/block/'og'/str(seed)/'attempt_00'
            p=dest/'decisions.jsonl';sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
            traces={}
            for path in (dest/'traces').glob('*.jsonl'):
                if path.name.endswith(('.usage.jsonl','.baseline.jsonl')):continue
                rr=[json.loads(l) for l in path.read_text().splitlines()]
                traces[rr[0]['task']]=[r for r in rr if r['role']=='buyer']
            cursor=defaultdict(int)
            for d in [json.loads(l) for l in p.read_text().splitlines()]:
                task=d['task'];r=traces[task][cursor[task]];cursor[task]+=1
                assert r['output']==d['output']
                h=d['public_history'];b=d['pmax'];t=d['round'];scale=r['list_price'] or b/.8
                if a.observations(h)<2:continue
                counts['states']+=1
                group=a.p.core.scenario_group(task)
                if group not in priors:
                    path=ROOT/'configs/wrapup_focus_20261102/artifacts'/f'seller_model_heldout_{group}.json'
                    blob=json.loads(path.read_text());assert blob['meta']['held_out_group']==group
                    priors[group]=a.p.core.SellerModel(blob).prior()
                choices={};banks=[]
                for src,prior in [('uniform',None),('prior',priors[group])]:
                    for update in [False,True]:
                        key=src+('_online' if update else '_static')
                        decision=a.choose(dict(kind='adaptive',update=update),h,b,t,scale=scale,prior=prior)
                        choices[key]=[decision['action'],decision['price']]
                        counts[key+'_deviations']+=decision['deviated']
                        banks.append([(c['policy'],c['first_offer'],c['floor']) for c in decision['candidates']])
                assert all(bank==banks[0] for bank in banks)
                for left,right in [('uniform_online','uniform_static'),('prior_online','prior_static'),('prior_static','uniform_static'),('prior_online','uniform_online')]:
                    flips[left+'_vs_'+right]+=choices[left]!=choices[right]
                events.append(dict(block=block,seed=seed,task=task,round=t,choices=choices))
        stats[block]=dict(counts=counts,action_flips=flips)
    (OUT/'offline_state_replay.json').write_text(json.dumps(dict(stats=stats,sources=sources,events=events,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation='Same public historical state and shared candidates, only evaluator information changed. Repeated states within task are correlated. This is sensitivity, NOT counterfactual reward evidence.'),indent=2))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
