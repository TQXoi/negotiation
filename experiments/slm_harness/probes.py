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
from .formal import FullState,FullClient,AuditedSeller,scenario_from_row,NARRATOR_MODES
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


def prepare(archive,personas=None,narrator_mode=None):
    archive=Path(archive)
    manifest_bytes=(archive/'manifest.json').read_bytes();manifest=json.loads(manifest_bytes)
    source_hash=hashlib.sha256(manifest_bytes).hexdigest()
    legacy=source_hash==ARCHIVE_HASH
    if personas is None:
        if not legacy:raise ValueError('Archive manifest drift; current probes require explicit personas')
        personas=['neutral','unyielding']  # Offline historical diagnosis only.
    else:
        if legacy:raise ValueError('Current probes require new narrator trajectories, not historical personas')
        if manifest.get('git_commit')!=git_revision() or manifest.get('stages')!=['narrator']:
            raise ValueError('Probe source must be the current-commit narrator stage')
        if manifest['config']['personas']!=list(personas):raise ValueError('Probe source persona mismatch')
        if narrator_mode not in NARRATOR_MODES:
            raise ValueError('Lock narrator mode before selecting probe states')
        for job in manifest['jobs']:
            path=archive/'episodes'/f"{job['job_id']}.json"
            if not path.exists():raise ValueError('Incomplete narrator source')
            record=json.loads(path.read_text())
            if record['job']!=job or record['execution']!='complete' or record.get('campaign_stop_trigger'):
                raise ValueError('Failed or mismatched narrator source')
    expected_jobs={j['job_id'] for j in manifest['jobs']}
    buckets=defaultdict(dict)
    for path in sorted((archive/'episodes').glob('*.json')):
        record=json.loads(path.read_text());j=record['job']
        if record['execution']!='complete':continue
        if legacy:
            if not j['stage'].endswith('dev16'):continue
        elif j['job_id'] not in expected_jobs or j['stage']!='narrator' or j.get('narrator_mode')!=narrator_mode:continue
        if j['persona'] not in personas:continue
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
    for persona in personas:
        for band,quota in [('early',6),('middle',5),('late',5)]:
            pool=buckets[persona,band];keys=sorted(pool,key=lambda k:digest((20261205,k)))
            if len(keys)<quota:raise ValueError('Insufficient frozen states '+persona+'/'+band)
            selected.extend(pool[k] for k in keys[:quota])
    return dict(schema=2,git_commit=git_revision(),source_manifest_sha256=source_hash,source_directory=str(archive.resolve()),
                personas=list(personas),narrator_mode=narrator_mode,historical_diagnosis=legacy,
                selection='Deterministic public-state hash, per persona early/middle/late 6/5/5; B>C evaluator filter; six feasible candidates. No reward-based filtering.',
                states=selected,seller_calls=len(selected)*6*3)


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
    # No personality-independent assumption that rejection is more likely than countering.
    # Retain the conservative improvement gate separately for every configured persona.
    personas=plan.get('personas',sorted({r['persona'] for r in plan['states']}))
    per_persona={p:p in details and all(ci[1]<0 for ci in details[p]['ci95']) for p in personas}
    passed=bool(per_persona) and len(records)==plan['seller_calls'] and all(per_persona.values())
    return dict(gate_pass=passed,persona_gate_pass=per_persona,paired_item_intervals=details,
        gate_rule='Each configured persona: upper paired 95% bounds <0 for Brier AND immediate-regret deltas. Counter/reject frequencies reported without assumed ordering. No fitting; significance is diagnostic and does not exclude main variants.')


def run(config_path,archive,out,review):
    protect_archive(out)
    config=apply_review(json.loads(Path(config_path).read_text()),review,'probes');out=Path(out);folder=out/'probes'
    plan=prepare(archive,config['personas'],config['narrator_mode'])
    for row in plan['states']:row['predictions']=predictions(row)
    plan['config']=config
    namespace=digest(dict(commit=plan['git_commit'],protocol='fixed_state_probes_v1',config=config))
    ownership=json.loads((out/'services/servers.json').read_text());verify_servers(config,ownership)
    with run_lock(folder):
        immutable_json(folder/'manifest.json',plan);ledger=Ledger(folder/'requests.sqlite',Limits(**dict(config['limits'],calls=plan['seller_calls'])))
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
        atomic_json(folder/'summary.json',dict(git_commit=plan['git_commit'],personas=plan['personas'],narrator_mode=plan['narrator_mode'],complete=len(records)==plan['seller_calls'],results=analyze(plan,records),ledger=ledger.summary(),**diagnostic_gate(plan,records),
            caveat='Immediate acceptance-saving regret is a noisy 3-draw diagnostic, not full-episode H6 regret; states from the same item are not independent.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['probes'],default='probes')
    p.add_argument('--source',help='Completed current-commit narrator directory; defaults to OUT/narrator');p.add_argument('--out',default='runs/slm_harness/dev78_20261205')
    p.add_argument('--config',default='experiments/slm_harness/configs/dev78.json');p.add_argument('--review');p.add_argument('--execute',action='store_true');a=p.parse_args()
    source=a.source or str(Path(a.out)/'narrator')
    if not a.execute:
        config=json.loads(Path(a.config).read_text())
        mode=json.loads(Path(a.review).read_text()).get('narrator_mode') if a.review else config.get('narrator_mode')
        if not (Path(source)/'manifest.json').exists() or mode is None:
            print(json.dumps(dict(status='pending_narrator_trajectories_and_mode',source=source,personas=config['personas'],
                planned_states=16*len(config['personas']),planned_seller_calls=16*len(config['personas'])*18,gpu_calls=0),indent=2));return
        plan=prepare(source,config['personas'],mode);counts=defaultdict(int)
        for r in plan['states']:counts[r['persona']+'/'+r['band']]+=1
        print(json.dumps(dict(states=len(plan['states']),planned_seller_calls=plan['seller_calls'],strata=dict(counts),gpu_calls=0),indent=2));return
    if not a.review:raise ValueError('Review required')
    run(a.config,source,a.out,a.review)

if __name__=='__main__':main()
