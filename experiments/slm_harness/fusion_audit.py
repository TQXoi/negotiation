"""Read-only archive replay and verified canonical numerical-baseline reuse.

No network, model client, fitting, or archive writes. Empirical targets are
reported honestly; a failed gate is never converted into an approval.
"""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np
from .core import Action,ResponseBelief,json_object,parse_proposals
from .data import ROOT,atomic_json,source_hashes
from .formal import FullState
from .verbal import regex_read

BASELINE='3741d8fe0b55e888eea05ef75e99bbd06e444b1c'
ARCHIVE=ROOT/'runs/slm_harness/dev78_20261205'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def archive_index(root,stage):
    folder=Path(root)/stage;manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['git_commit']!=BASELINE:raise ValueError('Archive baseline mismatch')
    index={(j['arm'],j['model'],j['item'],j['persona'],j['rollout']):j for j in manifest['jobs']}
    return manifest,index


def historical_record(root,stage,arm,model,item,persona,rollout):
    _,index=archive_index(str(root),stage);job=index[arm,model,item,persona,rollout]
    path=Path(root)/stage/'episodes'/f"{job['job_id']}.json";record=json.loads(path.read_text())
    if record['execution']!='complete' or record['job']!=job or record.get('campaign_stop_trigger'):
        raise ValueError('Incomplete historical record')
    return record,path


def reuse_a_cap(job,config):
    if job['arm']!='a_cap' or job['model']!='deterministic_buyer':raise ValueError('Only canonical a_cap can be reused')
    root=ROOT/config['archive'];manifest,_=archive_index(str(root),job['stage']);old=manifest['config']
    for field in ('campaign_seed','personas','max_turns','train_pool','legacy_pool','dev_fold','dev_fold_mod'):
        if config[field]!=old[field]:raise ValueError('Historical protocol mismatch: '+field)
    if old['narrator_mode']!='minimal' or job['narrator_mode']!='minimal':raise ValueError('Narrator mismatch')
    if old['models']['seller']!=config['models']['seller']:raise ValueError('Seller settings mismatch')
    for field in ('seller_temperature','top_p','max_tokens'):
        if old['protocol_settings'][field]!=config['protocol_settings'][field]:raise ValueError('Wire protocol mismatch')
    env='experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py'
    if manifest['source_hashes'][env]!=sha(ROOT/env):raise ValueError('Environment changed; archive reuse forbidden')
    args=(job['item'],job['persona'],job['rollout'])
    a,pa=historical_record(root,job['stage'],'a_cap','buyer',*args)
    b,pb=historical_record(root,job['stage'],'a_cap','buyer30',*args)
    if a['buyer_calls'] or b['buyer_calls']:raise ValueError('Historical A-cap called a buyer model')
    for field in ('transcript','reward','status','final_price','scenario'):
        if a['episode'][field]!=b['episode'][field]:raise ValueError('Historical duplicate trajectories diverged: '+field)
    # Re-evaluate every historical decision with today's preserved A-cap controller.
    from .agent import HarnessBuyer
    from .formal import scenario_from_row
    buyer=HarnessBuyer('a_cap',None);ep=a['episode'];scenario=scenario_from_row(ep['scenario'])
    for i,event in enumerate(ep['transcript']):
        if event['role']!='buyer':continue
        state=FullState.from_simple(scenario,ep['transcript'][:i],event['round'],config['max_turns'])
        chosen=buyer.controller(state);old_action=event['action']
        if chosen.kind!={'walk_away':'walk'}.get(old_action['action'],old_action['action']) or chosen.price!=old_action['price']:
            raise ValueError('Current A-cap action differs from historical trajectory')
    result=deepcopy(a)
    result.update(job=job,protocol=config['protocol'],git_commit=config.get('git_commit'),
        result_label='VERIFIED_HISTORICAL_REUSE',wall_seconds=0.,
        reuse=dict(source_commit=BASELINE,canonical=str(pa),canonical_sha256=sha(pa),
                   duplicate=str(pb),duplicate_sha256=sha(pb),new_model_calls=0))
    for call in result['seller_calls']:
        call['historical_cache_hit']=call.get('cache_hit');call['cache_hit']=True;call['historical_reuse']=True
    return result


def proposal_replay(root,stages=('dev62',)):
    counts=Counter();failures=[];examples=[]
    for stage in stages:
        path=Path(root)/stage/'requests.sqlite'
        with sqlite3.connect(f'file:{path.resolve()}?mode=ro&immutable=1',uri=True) as conn:
            for key,body,raw_response in conn.execute("select key,body,response from requests where status='done'"):
                body=json.loads(body);messages=body.get('messages',[])
                if '30b' not in body.get('model','') or len(messages)!=2 or 'proposing' not in messages[0]['content']:continue
                choice=json.loads(raw_response)['choices'][0];text=choice['message'].get('content') or ''
                counts['total']+=1;old_ok=False
                try:old_ok=isinstance(json_object(text)['offers'],list)
                except (KeyError,ValueError,TypeError):pass
                counts['old_success' if old_ok else 'old_failure']+=1
                try:
                    prices,info=parse_proposals(text,choice.get('finish_reason'),legacy=True)
                    counts['new_success']+=1;counts['repaired_outer_brace']+=info['repaired_outer_brace']
                    if not old_ok:counts['old_failures_recovered']+=1
                    if info['repaired_outer_brace'] and len(examples)<8:examples.append(dict(key=key,stage=stage,raw=text,prices=prices))
                except (ValueError,TypeError) as exc:
                    counts['new_failure']+=1
                    if len(failures)<20:failures.append(dict(key=key,stage=stage,error=str(exc),raw=text[:1800]))
    counts=dict(counts);counts['recovery_rate']=counts.get('old_failures_recovered',0)/max(1,counts.get('old_failure',0))
    counts['failure_rate']=counts.get('new_failure',0)/max(1,counts.get('total',0))
    counts['gate_pass']=counts['total']==sum({'dev62':3821,'dev16':963}[stage] for stage in stages) and counts['recovery_rate']>.98 and counts['failure_rate']<.01
    return dict(**counts,failures=failures,recovered_examples=examples,
        scope='Legacy nested schema accepted only in replay; live v2 requires flat numbers. All returned prices remain subject to current feasibility validation.')


def probe_replay(root):
    from .probes import analyze
    folder=Path(root)/'probes';manifest=json.loads((folder/'manifest.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((folder/'responses').glob('*.json'))]
    rows=[];max_legacy_error=0.
    for row in manifest['states']:
        s=FullState(**row['public_state']);models={name:ResponseBelief(tempered=name!='baseline') for name in ('baseline','damping','damping_regex')}
        for b in models.values():b.anchor(s.reference,s.budget)
        previous=current=None
        for event in s.history:
            if event['role']=='buyer' and event['action']=='offer':previous,current=current,event['price']
            elif event['role']=='seller' and current is not None:
                for name,b in models.items():
                    reading=regex_read(event.get('talk',''),current,s.reference) if name=='damping_regex' else None
                    if reading and reading.get('price_role')=='verbal_counter_ask' and event['action']=='offer' and event.get('price')==reading.get('mentioned_price'):
                        reading=dict(reading,usable=False)
                    b.observe(current,event,event['round'],s.horizon,s.budget,previous,reading)
        actions=[Action(v['action'],v['price']) for v in row['candidates']]
        predictions={name:[b.predict(a,s) for a in actions] for name,b in models.items()}
        for old,new in zip(row['predictions']['repaired'],predictions['baseline']):
            max_legacy_error=max(max_legacy_error,max(abs(old[k]-new[k]) for k in ('accept','counter','reject','walk')))
        rows.append(dict(row,predictions=predictions))
    metrics=analyze(dict(states=rows),records)
    calibration_pass=True
    for persona in manifest['personas']:
        base=metrics[persona+'/baseline'];new=metrics[persona+'/damping']
        calibration_pass &= new['brier']<=base['brier']+1e-12 and new['immediate_choice_regret']<=base['immediate_choice_regret']+1e-12
    calibration_pass &= metrics['insulting/damping']['predicted'][0]<.06
    return dict(records=len(records),states=len(rows),baseline_max_probability_error=max_legacy_error,metrics=metrics,
        gate_pass=bool(len(records)==864 and max_legacy_error<1e-10 and calibration_pass),
        constants=dict(gamma=2.,early_readiness=[.25,.5],minimum=.10,terminal_surprise_multiplier=.5),
        limitation='Only immediate acceptance-saving regret is identifiable. Three response draws per action cannot establish multi-step policy regret. No parameters fitted or selected by this replay.')


def language_audit(root):
    counts=Counter();examples=defaultdict(list)
    # Canonical buyer label only: do not double-count numerical duplicate traces.
    for stage in ('dev16','dev62'):
        manifest,_=archive_index(str(root),stage)
        for job in manifest['jobs']:
            if job['model']!='buyer' or job['arm']!='a_cap':continue
            record,_=historical_record(root,stage,'a_cap','buyer',job['item'],job['persona'],job['rollout'])
            ep=record['episode']
            from .core import public_talk
            prev=None
            for row in ep['transcript']:
                if row['role']=='buyer' and row['action']['action']=='offer':prev=row['action']['price']
                elif row['role']=='seller':
                    talk=public_talk(row['message']);reading=regex_read(talk,prev,ep['scenario']['reference_price'])
                    role=reading['price_role'];counts[role]+=1
                    if len(examples[role])<6:examples[role].append(dict(item=job['item'],persona=job['persona'],talk=talk,reading=reading))
    return dict(scope='468 canonical A-cap episodes, seller public Talk only; regex coverage is not human-labeled accuracy.',counts=dict(counts),samples=dict(examples))


def archive_unchanged(inventory_path):
    inventory=json.loads(Path(inventory_path).read_text());root=Path(inventory['root'])
    now={str(p.relative_to(root)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}
    changed=sorted(k for k in set(now)|set(inventory['files']) if now.get(k)!=inventory['files'].get(k))
    return dict(unchanged=not changed,files=len(now),changed=changed,method='size and nanosecond mtime against pre-edit inventory; not a full content hash')


def audit(destination,root=ARCHIVE):
    from .campaign import git_revision,plan,protect_archive
    protect_archive(destination);dest=Path(destination)
    config=json.loads((ROOT/'experiments/slm_harness/configs/ab_fusion.json').read_text());manifest,_=plan(config)
    config['git_commit']=manifest['git_commit'];reuse=[]
    for job in manifest['jobs']:
        if job['arm']=='a_cap':reuse.append(reuse_a_cap(job,config)['reuse'])
    result=dict(protocol=config['protocol'],git_commit=git_revision(),source_hashes=source_hashes(),gpu_calls=0,
        parser=proposal_replay(root),parser_dev16_supplement=proposal_replay(root,('dev16',)),probes=probe_replay(root),language=language_audit(root),
        canonical_reuse=dict(verified=len(reuse),duplicate_trajectories_checked=len(reuse),new_model_calls=0),
        archive_integrity=archive_unchanged(ROOT/'local_artifacts/ab_trust_region/archive_inventory.json'),
        matrix=dict(records=len(manifest['jobs']),reused=len(reuse),new=len(manifest['jobs'])-len(reuse)))
    result['mechanism_gate_pass']=result['parser']['gate_pass'] and result['probes']['gate_pass'] and result['archive_integrity']['unchanged']
    atomic_json(dest/'offline_audit.json',result);return result


def validate_offline_gate(path,revision):
    if not path:raise ValueError('Offline evidence required before live evaluation')
    result=json.loads(Path(path).read_text())
    if result.get('git_commit')!=revision or result.get('source_hashes')!=source_hashes():raise ValueError('Offline evidence source mismatch')
    if not result.get('mechanism_gate_pass'):raise ValueError('Offline mechanism gate failed; do not start model experiments')
    tests=result.get('tests',{})
    if not tests.get('passed') or tests.get('returncode')!=0:raise ValueError('Successful offline test evidence required')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='runs/slm_harness/ab_fusion_20261206/offline');args=parser.parse_args()
    result=audit(args.out)
    print(json.dumps({k:result[k] for k in ('gpu_calls','matrix','canonical_reuse','mechanism_gate_pass')},indent=2))
