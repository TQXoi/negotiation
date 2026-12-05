"""Fixed-state counterfactual seller probes. Planning is offline; execution is opt-in.

Private costs are used ONLY by the evaluator's feasibility filter and seller.
The two predictors receive FullState only. No probe labels train either predictor.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
import numpy as np
from .agent import minimal_talk
from .campaign import apply_review,git_revision,protect_archive
from .core import Action,structured_candidates,public_talk,ResponseBelief
from .data import ROOT,atomic_json,immutable_json
from .formal import FullState,FullClient,AuditedSeller,scenario_from_row
from .runner import run_lock,verify_servers
from .transport import Ledger,Limits,digest

TAG='archive/dev16-rlvr-20261204'
ARCHIVE_HASH='c11c05728d37e13ca03d259abae07a99931faa803bb864b4e66d084501fb89a0'
LABELS=('accept','counter','reject','walk')


def archived_belief():
    text=subprocess.check_output(['git','show',TAG+':experiments/slm_harness/core.py'],cwd=ROOT,text=True)
    module=types.ModuleType('_archived_slm_core');sys.modules[module.__name__]=module
    exec(compile(text,TAG+'/core.py','exec'),module.__dict__)
    return module.ResponseBelief()


def clean_history(history,codename='item'):
    result=[]
    for r in history:
        action={k:r['action'].get(k) for k in ('action','price','valid')}
        tag={'offer':'BUY' if r['role']=='buyer' else 'SELL','accept':'DEAL','reject':'REJECT','walk_away':'QUIT'}.get(action['action'],'INVALID')
        amount=f" ${action['price']:.2f} (1x {codename})" if action['price'] is not None else ''
        result.append(dict(role=r['role'],round=r['round'],action=action,
            message='Talk: '+public_talk(r.get('message',''))+f'\nAction: [{tag}]'+amount))
    return result


def prepare(archive):
    archive=Path(archive)
    if hashlib.sha256((archive/'manifest.json').read_bytes()).hexdigest()!=ARCHIVE_HASH:raise ValueError('Archive manifest drift')
    buckets=defaultdict(dict)
    for path in sorted((archive/'episodes').glob('*.json')):
        record=json.loads(path.read_text());j=record['job']
        if not j['stage'].endswith('dev16') or record['execution']!='complete':continue
        ep=record['episode'];scenario=scenario_from_row(ep['scenario'])
        if scenario.buyer_budget<=scenario.seller_cost:continue
        for i,row in enumerate(ep['transcript']):
            if row['role']!='buyer':continue
            history=clean_history(ep['transcript'][:i],scenario.codename_or_default());s=FullState.from_simple(scenario,history,row['round'],6)
            candidates=[a for a in structured_candidates(s) if a.kind=='offer']
            if len(candidates)!=6:continue
            bucket='early' if s.round<=2 else 'middle' if s.round<=4 else 'late'
            key=digest(dict(persona=j['persona'],state=s.prompt_view()))
            buckets[j['persona'],bucket][key]=dict(state_id=key,persona=j['persona'],band=bucket,source_episode=path.name,
                scenario=asdict(scenario),history=history,round=s.round,candidates=[a.public() for a in candidates],public_state=s.prompt_view())
    selected=[]
    for persona in ('neutral','unyielding'):
        for band,quota in [('early',6),('middle',5),('late',5)]:
            pool=buckets[persona,band];keys=sorted(pool,key=lambda k:digest((20261205,k)))
            if len(keys)<quota:raise ValueError('Insufficient frozen states '+persona+'/'+band)
            selected.extend(pool[k] for k in keys[:quota])
    return dict(schema=1,git_commit=git_revision(),archive_manifest_sha256=ARCHIVE_HASH,
                selection='Deterministic public-state hash, per persona early/middle/late 6/5/5; B>C evaluator filter; six feasible candidates. No reward-based filtering.',
                states=selected,seller_calls=32*6*3)


def predictions(row):
    scenario=scenario_from_row(row['scenario']);s=FullState.from_simple(scenario,row['history'],row['round'],6)
    old=archived_belief();new=ResponseBelief();new.anchor(s.reference,s.budget)
    current=previous=None
    for event in s.history:
        if event['role']=='buyer' and event['action']=='offer':previous,current=current,event['price']
        elif event['role']=='seller' and current is not None:
            for belief in (old,new):belief.observe(current,event,event['round'],s.horizon,s.budget,previous)
    candidates=[Action(c['action'],c['price']) for c in row['candidates']]
    return {name:[b.predict(a,s) for a in candidates] for name,b in [('old',old),('repaired',new)]}


def analyze(plan,records):
    by=defaultdict(list)
    for r in records:by[r['state_id']].append(r)
    groups=defaultdict(list)
    for state in plan['states']:
        records=by[state['state_id']]
        if len(records)!=18:continue
        probs=state.get('predictions') or predictions(state)
        empirical=np.zeros((6,4));B=state['public_state']['budget']
        for r in records:empirical[r['candidate_id'],LABELS.index(r['outcome'])]+=1/3
        saving=np.array([1-c['price']/B for c in state['candidates']]);reward=empirical[:,0]*saving
        for name,p in probs.items():
            matrix=np.array([[v[k] for k in LABELS] for v in p]);chosen=int(np.argmax(matrix[:,0]*saving))
            # Expected multiclass Brier against individual categorical draws (not only squared means).
            brier=float(np.mean(np.sum(matrix**2,axis=1)-2*np.sum(matrix*empirical,axis=1)+1))
            groups[state['persona'],name].append(dict(brier=brier,regret=float(reward.max()-reward[chosen]),pred=matrix.mean(0),actual=empirical.mean(0)))
    return {persona+'/'+name:dict(states=len(rows),brier=float(np.mean([r['brier'] for r in rows])),
             immediate_choice_regret=float(np.mean([r['regret'] for r in rows])),
             predicted=np.mean([r['pred'] for r in rows],axis=0).tolist(),observed=np.mean([r['actual'] for r in rows],axis=0).tolist())
            for (persona,name),rows in groups.items()}


def diagnostic_gate(plan,records):
    by=defaultdict(list)
    for r in records:by[r['state_id']].append(r)
    deltas=defaultdict(lambda:defaultdict(list));details={}
    for row in plan['states']:
        if len(by[row['state_id']])!=18:continue
        metrics=analyze(dict(states=[row]),by[row['state_id']])
        old=metrics[row['persona']+'/old'];new=metrics[row['persona']+'/repaired']
        deltas[row['persona']][row['public_state']['item_id']].append([new['brier']-old['brier'],new['immediate_choice_regret']-old['immediate_choice_regret']])
    for persona,items in deltas.items():
        values=np.array([np.mean(v,axis=0) for _,v in sorted(items.items())]);rng=np.random.default_rng(20261205)
        sampled=values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1)
        details[persona]=dict(items=len(items),delta=values.mean(axis=0).tolist(),ci95=np.quantile(sampled,[.025,.975],axis=0).T.tolist())
    summary=analyze(plan,records);strong=summary.get('unyielding/repaired',{})
    ci=details.get('unyielding',{}).get('ci95',[[0,1],[0,1]])
    # Prespecified strict gate. A non-pass is a diagnostic result, never auto-tune/fitting.
    passed=len(records)==576 and bool(strong) and strong['predicted'][1]<=strong['predicted'][2] and ci[0][1]<0 and ci[1][1]<0
    return dict(gate_pass=passed,paired_item_intervals=details,gate_rule='Strong persona: no counter/reject inversion, and upper paired 95% bounds <0 for Brier AND immediate-regret deltas. No fitting; failed gates block expansion.')


def run(config_path,archive,out,review):
    protect_archive(out)
    config=apply_review(json.loads(Path(config_path).read_text()),review,'probes');out=Path(out);folder=out/'probes'
    plan=prepare(archive)
    for row in plan['states']:row['predictions']=predictions(row)
    plan['config']=config
    namespace=digest(dict(commit=plan['git_commit'],protocol='fixed_state_probes_v1',config=config))
    ownership=json.loads((out/'services/servers.json').read_text());verify_servers(config,ownership)
    with run_lock(folder):
        immutable_json(folder/'manifest.json',plan);ledger=Ledger(folder/'requests.sqlite',Limits(**dict(config['limits'],calls=576)))
        records=[]
        for row in plan['states']:
            scenario=scenario_from_row(row['scenario'])
            for i,candidate in enumerate(row['candidates']):
                for repeat in range(3):
                    key=digest((row['state_id'],i,repeat));path=folder/'responses'/f'{key}.json'
                    if path.exists():records.append(json.loads(path.read_text()));continue
                    if (out/'STOP').exists() or (folder/'STOP').exists():return
                    action=Action(candidate['action'],candidate['price']);price=action.price
                    message=f'Talk: {minimal_talk(action)}\nAction: [BUY] ${price:.2f} (1x {scenario.codename_or_default()})'
                    history=row['history']+[dict(role='buyer',round=row['round'],message=message,action=dict(action='offer',price=price,valid=True))]
                    # Common random seed across candidates, distinct across states and repeats.
                    ctx=dict(campaign_seed=20261205,item=row['state_id'],persona=row['persona'],rollout=repeat,role='seller',cache_namespace=namespace)
                    client=FullClient(ledger,config['models']['seller'],ctx,ownership);seller=AuditedSeller(client,row['persona'])
                    parsed,_=seller.act(scenario=scenario,history=history,round_id=row['round'],max_turns=6)
                    outcome={'offer':'counter','walk_away':'walk'}.get(parsed.action,parsed.action)
                    if outcome not in LABELS:raise ValueError('Noncategorical regulated probe response')
                    record=dict(state_id=row['state_id'],candidate_id=i,repeat=repeat,outcome=outcome,guard_events=seller.events,calls=client.stats)
                    atomic_json(path,record);records.append(record)
        atomic_json(folder/'summary.json',dict(git_commit=plan['git_commit'],complete=len(records)==576,results=analyze(plan,records),ledger=ledger.summary(),**diagnostic_gate(plan,records),
            caveat='Immediate acceptance-saving regret is a noisy 3-draw diagnostic, not full-episode H6 regret; states from the same item are not independent.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['probes'],default='probes')
    p.add_argument('--archive',default='runs/slm_harness/rlvr_20261204');p.add_argument('--out',default='runs/slm_harness/dev78_20261205')
    p.add_argument('--config',default='experiments/slm_harness/configs/dev78.json');p.add_argument('--review');p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:
        plan=prepare(a.archive);counts=defaultdict(int)
        for r in plan['states']:counts[r['persona']+'/'+r['band']]+=1
        print(json.dumps(dict(states=len(plan['states']),planned_seller_calls=plan['seller_calls'],strata=dict(counts),gpu_calls=0),indent=2));return
    if not a.review:raise ValueError('Review required')
    run(a.config,a.archive,a.out,a.review)

if __name__=='__main__':main()
