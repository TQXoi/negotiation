"""Frozen-state action ranks: real seller continuation under shared OG policy."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from framework import ap_information_ablation_20261119 as a
OUT=ROOT/'runs/ap_information_ablation_20261119/diagnostics'
PRIOR=ROOT/'configs/wrapup_focus_20261102/artifacts'
SEEDS=[2026111911,2026111912,2026111913]


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)

def immutable(path,obj):
    if path.exists():assert json.loads(path.read_text())==obj,str(path)
    else:save(path,obj)


def prepare():
    selected=[];missing=[];census={}
    for block in ['primary','unseen_seller']:
        pool=defaultdict(list)
        for seed in [2026111221,2026111222]:
            dest=ROOT/'runs/ap_reaction_20261112'/('development_'+block)/block/'og'/str(seed)/'attempt_00'
            decisions=defaultdict(list)
            for d in rows(dest/'decisions.jsonl'):decisions[d['task']].append(d)
            for trace in sorted((dest/'traces').glob('*.jsonl')):
                if trace.name.endswith(('.usage.jsonl','.baseline.jsonl')):continue
                rr=rows(trace);buyer_index=0
                for i,r in enumerate(rr):
                    if r['role']!='buyer':continue
                    d=decisions[r['task']][buyer_index];buyer_index+=1
                    assert d['output']==r['output']
                    h=d['public_history'];pairs=a.p.core.thread_pairs(h)
                    if a.observations(h)<2:continue
                    _,x,ask,prev=pairs[-1]
                    # Public thread used by adapter; match seller by exact output.
                    last_seller=next((z['content'] for z in reversed(h) if z['role']=='seller'),None)
                    source_seller=next((z for z in reversed(rr[:i]) if z['role']=='seller' and z['output']==last_seller),None)
                    if source_seller is None:continue
                    cats=[]
                    if x is not None and prev is not None and abs(x-prev)<.011 and ask>x+.011:cats.append('accept_then_raise')
                    if ask<source_seller['limit']-.011:cats.append('below_floor_risk')
                    if x is not None and prev is not None and x<prev-.011 and ask>x+.011 and ask>=source_seller['limit']-.011:cats.append('ordinary_rejection')
                    cs=a.action_candidates(h,d['pmax'],d['round'],20)
                    if len(cs)<2:continue
                    entry=dict(block=block,source_seed=seed,source_trace=str(trace),source_trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                        source_tasks=str(dest/'tasks.jsonl'),task=r['task'],call_index=i,round=d['round'],
                        public_history=h,budget=d['pmax'],scale=r['list_price'] or d['pmax']/.8,
                        horizon=20,candidates=cs,
                        diagnostic_label_only=dict(seller_floor=source_seller['limit'],ask=ask),oracle_input_to_planner=False)
                    for category in cats:pool[category].append(entry)
        used=set()
        for category in ['ordinary_rejection','accept_then_raise','below_floor_risk']:
            census[block+'/'+category]=len(pool[category])
            available=sorted(pool[category],key=lambda r:(r['task'],r['round'],r['source_seed'],r['call_index']))
            available=[r for r in available if (r['source_trace'],r['call_index']) not in used]
            if not available:missing.append(block+'/'+category);continue
            e=available[0];used.add((e['source_trace'],e['call_index']))
            e=dict(e,id=block+'_'+category,category=category)
            group=a.p.core.scenario_group(e['task']);path=PRIOR/f'seller_model_heldout_{group}.json'
            blob=json.loads(path.read_text());assert blob['meta']['held_out_group']==group
            prior=a.p.core.SellerModel(blob).prior();predictions={}
            for src,dist in [('uniform',None),('prior',prior)]:
                for update in [False,True]:
                    name=src+('_online' if update else '_static')
                    vals=a.evaluate_actions(e['candidates'],e['public_history'],e['budget'],e['round'],20,e['scale'],dist,update)
                    predictions[name]=dict(values=vals,predicted_advantages=[v-vals[0] for v in vals],
                         preferred_index=int(np.argmax(vals)),offline_artifacts=[] if dist is None else [str(path)])
            e['predictions']=predictions;selected.append(e)
    result=dict(states=selected,missing_strata=missing,census=census,rollout_seeds=SEEDS,
      selection='First lexicographic eligible task/round/seed/callback from two fixed historical OG development seeds, no selection by branch outcomes.',
      limitation='Purposeful diagnostic strata, not representative benchmark performance. No fabricated state when a stratum is absent.',
      continuation='Actual official full multi-seller environment with all future buyer callbacks OG; evaluator approximates the selected seller thread.')
    immutable(OUT/'manifest.json',result)
    return result


def child_main():
    import agenticpay_baseline_repro as b
    original=b.child
    def child():
        s=original();anchor='import threading as _threading'
        s=s.replace(anchor,'sys.path.insert(0, repo_root)\nfrom framework.ap_request_cache_20261111 import install as install_cache\ninstall_cache(os.environ["AP_RESPONSE_CACHE"])\nfrom framework.ap_counterfactual_20261119 import install_policy, install_replay\ninstall_policy()\n'+anchor)
        anchor='_sa.SellerAgent.respond = _seller_respond'
        assert s.count(anchor)==1
        return s.replace(anchor,anchor+'\ninstall_replay(globals())')
    b.child=child;b.main()


def run_branch(state,index,seed,replay=False):
    name='replay_check' if replay else f'candidate_{index}/seed_{seed}'
    dest=OUT/state['id']/name
    if (dest/'passed.json').exists():return json.loads((dest/'passed.json').read_text())
    if (dest/'tasks.jsonl').exists():raise RuntimeError('Incomplete attempt retained: '+str(dest))
    config={k:state[k] for k in ['source_trace','call_index','public_history','budget','round']}
    config.update(action=state['candidates'][index],replay_all=replay)
    immutable(dest/'branch.json',config)
    env=os.environ.copy();env.update(AP_COUNTERFACTUAL_FILE=str(dest/'branch.json'),
        BPG_AP_DECISIONS=str(dest/'decisions.jsonl'),AP_RESPONSE_CACHE=str(OUT/'response_cache'),
        AP_CACHE_AUDIT=str(dest/'cache_audit.jsonl'),OPENAI_API_KEY='dummy',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    argv=[sys.executable,str(Path(__file__).resolve()),'--child','--buyer-impl','bpg',
        '--endpoint','http://127.0.0.1:8041/v1/chat/completions','--served-model','Qwen3-14B',
        '--seller-endpoint',f'http://127.0.0.1:{8042 if state["block"]=="unseen_seller" else 8041}/v1/chat/completions',
        '--seller-served-model','Meta-Llama-3.1-8B-Instruct' if state['block']=='unseen_seller' else 'Qwen3-14B',
        '--tasks','only_multi_seller/'+state['task']+'.py','--out',str(dest),'--workers','1','--seed',str(seed),'--thinking','off','--task-timeout','3600']
    immutable(dest/'job.json',dict(argv=argv,seed=seed,candidate=index,replay=replay))
    with (dest/'driver.log').open('w') as log:rc=subprocess.run(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    rr=rows(dest/'tasks.jsonl');assert rc==0 and len(rr)==1 and rr[0]['returncode']==0,str(dest)
    s=rr[0]['summary'];assert s and not s.get('error') and 'buyer_score' in s
    if replay:
        old=next(r['summary'] for r in rows(Path(state['source_tasks'])) if r['task']==state['task'])
        for k in ['buyer_score','success','total_rounds','final_deal_price','selected_seller']:
            assert s.get(k)==old.get(k),(k,s.get(k),old.get(k))
        assert sum(x['calls'] for x in rr[0]['inference'].values())==0
    else:
        decisions=rows(dest/'decisions.jsonl')
        assert decisions and decisions[0]['event']=='first_action'
        assert decisions[0]['action']==state['candidates'][index]
        assert all(d['event']=='og_continuation' for d in decisions[1:])
    result=dict(score=s['buyer_score'],success=s['success'],rounds=s['total_rounds'],
        final_price=s.get('final_deal_price'),candidate=index,seed=seed,replay=replay,
        prefix_verified=True,first_action_locked=not replay,source_trace_sha256=state['source_trace_sha256'])
    save(dest/'passed.json',result);return result


def analyze(manifest):
    out=[]
    for state in manifest['states']:
        values=[]
        for i,c in enumerate(state['candidates']):
            rr=[json.loads(p.read_text()) for p in (OUT/state['id']/f'candidate_{i}').glob('seed_*/passed.json')]
            if len(rr)!=3:continue
            values.append(dict(index=i,action=c,mean=float(np.mean([r['score'] for r in rr])),scores=[r['score'] for r in sorted(rr,key=lambda r:r['seed'])]))
        if len(values)!=len(state['candidates']):continue
        actual=np.array([v['mean'] for v in values]);evals={}
        for name,pred in state['predictions'].items():
            expected=np.array(pred['values']);prefer=pred['preferred_index']
            indices=[i for i in range(1,len(values)) if abs(actual[i]-actual[0])>1e-9]
            evals[name]=dict(preferred_index=prefer,chosen_real_advantage=float(actual[prefer]-actual[0]),
                empirical_best_index=int(np.argmax(actual)),empirical_regret=float(actual.max()-actual[prefer]),
                nontied_vs_og=len(indices),correct_signs=sum(np.sign(expected[i]-expected[0])==np.sign(actual[i]-actual[0]) for i in indices),
                predicted_advantages=pred['predicted_advantages'])
            evals[name]['correct_signs']=int(evals[name]['correct_signs'])
        out.append(dict(id=state['id'],task=state['task'],round=state['round'],actual=values,evaluators=evals))
    save(OUT/'analysis.json',dict(completed_states=len(out),planned_states=len(manifest['states']),states=out,
        missing_strata=manifest['missing_strata'],repeats=3,
        caveat='Diagnostic selection and three sampled continuations only; not proof of global advantage. Empirical best is noisy. Model values approximate a thread whereas official reward includes other sellers.'))


def main(execute=False):
    manifest=prepare();print(json.dumps(dict(states=len(manifest['states']),missing=manifest['missing_strata'],census=manifest['census'])),flush=True)
    if not execute:return
    for state in manifest['states']:
        assert hashlib.sha256(Path(state['source_trace']).read_bytes()).hexdigest()==state['source_trace_sha256']
        run_branch(state,0,SEEDS[0],True)
        for seed in SEEDS:
            for i in range(len(state['candidates'])):
                save(OUT/'status.json',dict(stage='running',state=state['id'],seed=seed,candidate=i,updated_epoch=time.time()))
                r=run_branch(state,i,seed);print(state['id'],seed,i,r['score'],flush=True)
        analyze(manifest)
    analyze(manifest);save(OUT/'status.json',dict(stage='complete',updated_epoch=time.time()))

if __name__=='__main__':
    if '--child' in sys.argv:
        sys.argv.remove('--child');child_main()
    else:
        parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');main(parser.parse_args().execute)
