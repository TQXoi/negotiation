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
import subprocess
import sys
import types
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


@lru_cache(maxsize=1)
def frozen_dev78_belief():
    """Load the exact old predictor, never substitute today's changed grid."""
    path='experiments/slm_harness/core.py'
    source=subprocess.check_output(['git','show',BASELINE+':'+path],cwd=ROOT)
    manifest,_=archive_index(str(ARCHIVE),'dev62')
    if hashlib.sha256(source).hexdigest()!=manifest['source_hashes'][path]:raise ValueError('Frozen predictor hash mismatch')
    module=types.ModuleType('_frozen_dev78_core');sys.modules[module.__name__]=module
    exec(compile(source,BASELINE+'/'+path,'exec'),module.__dict__)
    return module.ResponseBelief


def probe_replay(root):
    from .probes import analyze
    folder=Path(root)/'probes';manifest=json.loads((folder/'manifest.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((folder/'responses').glob('*.json'))]
    expected={(s['state_id'],i,r) for s in manifest['states'] for i in range(6) for r in range(3)}
    keys=[(r['state_id'],r['candidate_id'],r['repeat']) for r in records]
    complete=len(keys)==len(set(keys))==864 and set(keys)==expected and len(manifest['states'])==48
    if not complete:raise ValueError('Incomplete or duplicate frozen probe responses')
    rows=[];max_legacy_error=0.
    for row in manifest['states']:
        s=FullState(**row['public_state']);models=dict(baseline=frozen_dev78_belief()(),
            damping_action=ResponseBelief(tempered=True),damping_regex=ResponseBelief(tempered=True))
        for b in models.values():b.anchor(s.reference,s.budget)
        previous=current=None
        for event in s.history:
            if event['role']=='buyer' and event['action']=='offer':previous,current=current,event['price']
            elif event['role']=='seller' and current is not None:
                for name,b in models.items():
                    reading=regex_read(event.get('talk',''),current,s.reference) if name=='damping_regex' else None
                    if reading and reading.get('price_role')=='verbal_counter_ask' and event['action']=='offer' and event.get('price')==reading.get('mentioned_price'):
                        reading=dict(reading,usable=False)
                    if name=='baseline':b.observe(current,event,event['round'],s.horizon,s.budget,previous)
                    else:b.observe(current,event,event['round'],s.horizon,s.budget,previous,reading)
        actions=[Action(v['action'],v['price']) for v in row['candidates']]
        predictions={name:[b.predict(a,s) for a in actions] for name,b in models.items()}
        for old,new in zip(row['predictions']['repaired'],predictions['baseline']):
            max_legacy_error=max(max_legacy_error,max(abs(old[k]-new[k]) for k in ('accept','counter','reject','walk')))
        rows.append(dict(row,predictions=predictions))
    metrics=analyze(dict(states=rows),records)
    r2plus=[r for r in rows if r['public_state']['round']>=2 and any(h['role']=='seller' for h in r['public_state']['history'])]
    metrics_r2plus=analyze(dict(states=r2plus),records)
    calibration_pass=True
    persona_gates={}
    for persona in manifest['personas']:
        base=metrics_r2plus.get(persona+'/baseline');new=metrics_r2plus.get(persona+'/damping_regex')
        checks=dict(brier_noninferior=bool(base and new and new['brier']<=base['brier']+1e-12),
                    regret_noninferior=bool(base and new and new['immediate_choice_regret']<=base['immediate_choice_regret']+1e-12))
        persona_gates[persona]=checks;calibration_pass &= all(checks.values())
    insulting_target=metrics_r2plus.get('insulting/damping_regex',{}).get('predicted',[1.])[0]<.06
    calibration_pass &= insulting_target
    return dict(records=len(records),states=len(rows),baseline_max_probability_error=max_legacy_error,metrics=metrics,
        metrics_r2plus=metrics_r2plus,states_r2plus=len(r2plus),persona_gates_r2plus=persona_gates,
        insulting_acceptance_target_pass=insulting_target,baseline_commit=BASELINE,
        gate_pass=bool(complete and max_legacy_error<1e-10 and calibration_pass),
        constants=dict(gamma=2.,early_readiness=[.25,.5],minimum=.03,terminal_surprise_multiplier=.5,
            end_grid=list(ResponseBelief.end_grid),hostile_damping=1.2,conceding_multiplier=1.1,conceding_maximum=1.25),
        gate_scope='R2+ with public seller history: regex Brier/regret noninferior per persona AND insulting predicted accept <6%; all 48 states still reported.',
        limitation='Only immediate acceptance-saving regret is identifiable. Three response draws per action cannot establish multi-step policy regret. No parameters fitted or selected by this replay.')


def trust_region_checks():
    """Predeclared synthetic states, independent of real response labels."""
    from .agent import HarnessBuyer
    from .formal import NoModelClient
    from dataclasses import replace
    s=FullState('synthetic','synthetic product',100.,125.,1,6,codename='synthetic')
    buyer=HarnessBuyer('ab_trust_action',NoModelClient({}));first,_,trace=buyer.decide(s)
    history=(dict(role='buyer',round=1,action='offer',price=30.,talk=''),
             dict(role='seller',round=1,action='offer',price=90.,talk=''),
             dict(role='buyer',round=2,action='offer',price=40.,talk=''),
             dict(role='seller',round=2,action='offer',price=75.,talk=''))
    favorable=replace(s,round=3,history=history)
    buyer.update(favorable)
    # An explicitly low-threshold, high-confidence posterior tests the mechanism,
    # not whether real observations produce that posterior.
    buyer.belief.weights[:]=0;buyer.belief.weights[np.flatnonzero(buyer.belief.grid[:,1]==.3)[0]]=1.
    action,_,trace=buyer.decide(favorable);reference=buyer.controller(favorable,'a_cap')
    b=ResponseBelief(tempered=True);b.anchor(125.,100.);late=replace(s,round=5)
    candidate=Action('offer',93.);one=b.score(candidate,late,depth=1,cap=.96);six=b.score(candidate,late,depth=6,cap=.96)
    checks=dict(r1_anchor=dict(passed=first.kind=='offer' and first.price==30. and first.source=='r1_skeleton_anchor',action=first.public()),
        downward_braking=dict(passed=action.kind=='offer' and action.price<reference.price,
            action=action.public(),a_cap=reference.public(),region=trace['region']),
        unlocked_cap_continuation=dict(passed=six>one>0.,cap=.96,offer=93.,round=5,h1=one,h6=six))
    return dict(gate_pass=all(v['passed'] for v in checks.values()),checks=checks,
        scope='Synthetic mechanics only; manually specified posterior is not fitted or evidence of achievable live performance.')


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


PARSER_BASELINE='e5c6887ee1e8e21fc6908c470d68f5ee97ebaa1b'
DEV16_ARCHIVE=ROOT/'runs/slm_harness/ab_fusion_20261206'


@lru_cache(maxsize=2)
def frozen_parser_module(name):
    """Exact reviewed v2 code, used only as a read-only replay comparator."""
    path=f'experiments/slm_harness/{name}.py'
    source=subprocess.check_output(['git','show',PARSER_BASELINE+':'+path],cwd=ROOT)
    manifest=json.loads((DEV16_ARCHIVE/'dev16/manifest.json').read_text())
    if manifest['git_commit']!=PARSER_BASELINE or hashlib.sha256(source).hexdigest()!=manifest['source_hashes'][path]:
        raise ValueError('Frozen parser source mismatch')
    module=types.ModuleType('experiments.slm_harness._frozen_parser_v2_'+name)
    module.__package__='experiments.slm_harness';sys.modules[module.__name__]=module
    exec(compile(source,PARSER_BASELINE+'/'+path,'exec'),module.__dict__)
    return module


def dev16_parser_replay():
    """Replay saved responses, never regenerate text or infer counterfactual rewards.

    Readers are counted once per unique database request (707/708). Narrators
    use every original full-arm turn (463/model), including cache hits.
    """
    from .verbal import validate_reading
    from .formal import extract_talk,validate_talk
    old_read=frozen_parser_module('verbal').validate_reading
    old_talk=frozen_parser_module('formal').validate_talk
    folder=DEV16_ARCHIVE/'dev16';manifest=json.loads((folder/'manifest.json').read_text())
    model_names={manifest['config']['models'][r]['model']:r for r in ('buyer','buyer30')}
    counts={r:{v:Counter() for v in ('before','after')} for r in model_names.values()}
    errors={r:{v:Counter() for v in ('before','after')} for r in model_names.values()}
    safety=[];reader_failures=[];narrators={r:Counter() for r in model_names.values()};narrator_errors={r:Counter() for r in model_names.values()}
    unsafe=[];narrator_failures=[];reader_keys=set();episode_reader_keys=set();narrator_keys=set()
    def evaluate(fn,data,payload):
        try:return fn(json_object(data),payload['talk'],payload['previous_buyer_offer'],payload['reference_price'])
        except (ValueError,TypeError,KeyError) as exc:return dict(usable=False,stance_usable=False,error='reader_parse_failure')
    with sqlite3.connect(f'file:{folder.resolve()}/requests.sqlite?mode=ro&immutable=1',uri=True) as conn:
        for key,body,response in conn.execute("select key,body,response from requests where status='done'"):
            body=json.loads(body)
            if body.get('model') not in model_names:continue
            try:task=json.loads(body['messages'][-1]['content'])
            except (ValueError,TypeError):continue
            if not isinstance(task,dict) or task.get('task')!='verbal_read':continue
            reader_keys.add(key);role=model_names[body['model']];payload=task['data']
            raw=json.loads(response)['choices'][0]['message'].get('content') or ''
            before=evaluate(old_read,raw,payload);after=evaluate(validate_reading,raw,payload)
            for name,result in (('before',before),('after',after)):
                c=counts[role][name];c['total']+=1;c['passed']+=not bool(result.get('error'))
                c['stance_usable']+=bool(result.get('stance_usable'));c['price_usable']+=bool(result.get('usable'))
                if result.get('error'):errors[role][name][result['error']]+=1
            if before.get('error') in ('unverified_price','implausible_floor_claim','invalid_price'):
                safety.append(dict(key=key,model=role,old_error=before['error'],blocked=not after.get('usable'),new_error=after.get('error')))
            if after.get('error'):reader_failures.append(dict(key=key,model=role,error=after['error'],stance_usable=after['stance_usable']))
        files=sorted((folder/'episodes').glob('*.json'))
        if len(files)!=len(manifest['jobs']) or len(files)!=1152:raise ValueError('Dev16 replay episode count mismatch')
        expected={j['job_id']:j for j in manifest['jobs']}
        for path in files:
            record=json.loads(path.read_text());j=record['job']
            if j!=expected[path.stem] or record['execution']!='complete':raise ValueError('Invalid frozen episode')
            episode_reader_keys.update(c['key'] for c in record['buyer_calls'] if c['task']=='verbal_read')
            if j['arm']!='ab_slm_full':continue
            role=j['model'];traces={t['public_state']['round']:t for t in record['episode']['framework_trace']}
            for call in record['buyer_calls']:
                if call['task']!='shared_narrator':continue
                key=call['key'];narrator_keys.add(key)
                response=conn.execute("select response from requests where key=? and status='done'",(key,)).fetchone()
                if response is None:raise ValueError('Missing narrator response')
                raw=json.loads(response[0])['choices'][0]['message'].get('content') or ''
                trace=traces[call['round']];state=FullState(**trace['public_state']);a=trace['locked_action'];action=Action(a['action'],a['price'])
                talk=extract_talk(raw);_,before=old_talk(talk,action,state,natural_v2=True);_,after=validate_talk(talk,action,state,natural_v2=True)
                if before!=trace['generator_problems']:raise ValueError('Frozen narrator replay mismatch')
                c=narrators[role];c['total']+=1;c['before_fallbacks']+=bool(before);c['after_fallbacks']+=bool(after)
                narrator_errors[role].update(after)
                if any(x in before for x in ('natural_v2_extra_amount','budget_amount')):
                    unsafe.append(dict(key=key,job_id=j['job_id'],before=before,after=after,blocked=bool(after)))
                if after:narrator_failures.append(dict(key=key,job_id=j['job_id'],model=role,problems=after))
    if reader_keys!=episode_reader_keys:raise ValueError('Reader request/episode coverage mismatch')
    reader_summary={}
    for role,versions in counts.items():
        reader_summary[role]={}
        for name,c in versions.items():
            reader_summary[role][name]=dict(c,pass_rate=c['passed']/c['total'],stance_usable_rate=c['stance_usable']/c['total'],errors=dict(errors[role][name]))
    for c in narrators.values():
        c['before_fallback_rate']=c['before_fallbacks']/c['total'];c['after_fallback_rate']=c['after_fallbacks']/c['total']
    complete=counts['buyer']['after']['total']==707 and counts['buyer30']['after']['total']==708 and all(c['total']==463 for c in narrators.values())
    reader_gate=all(v['after']['pass_rate']>=.95 and v['after']['stance_usable_rate']>=.99 for v in reader_summary.values())
    price_gate=bool(safety) and all(x['blocked'] for x in safety)
    monetary_gate=bool(unsafe) and all(x['blocked'] for x in unsafe)
    narrator_gate=narrators['buyer30']['after_fallback_rate']==0. and monetary_gate
    return dict(baseline_commit=PARSER_BASELINE,archive=str(DEV16_ARCHIVE),complete=complete,
        readers=reader_summary,narrators=narrators,narrator_errors=narrator_errors,
        reader_gate_pass=reader_gate,narrator_gate_pass=narrator_gate,
        price_safety=dict(gate_pass=price_gate,cases=len(safety),checks=safety),
        monetary_safety=dict(gate_pass=monetary_gate,cases=len(unsafe),checks=unsafe),
        remaining_reader_errors=reader_failures,remaining_narrator_errors=narrator_failures,
        unique_reader_requests=len(reader_keys),unique_narrator_requests=len(narrator_keys),
        gate_pass=bool(complete and reader_gate and narrator_gate and price_gate),
        limitation='Fixed raw-response replay only; new narrator prompt is not executed. No repaired-policy reward is inferred. No model calls or parameter fitting.')


def audit(destination,root=ARCHIVE):
    from .campaign import git_revision,plan,protect_archive
    protect_archive(destination);dest=Path(destination)
    config=json.loads((ROOT/'experiments/slm_harness/configs/ab_fusion.json').read_text());manifest,_=plan(config)
    baseline_config=json.loads(subprocess.check_output(['git','show',PARSER_BASELINE+':experiments/slm_harness/configs/ab_fusion.json'],cwd=ROOT))
    invariants=dict(core_unchanged=sha(ROOT/'experiments/slm_harness/core.py')==hashlib.sha256(subprocess.check_output(
        ['git','show',PARSER_BASELINE+':experiments/slm_harness/core.py'],cwd=ROOT)).hexdigest(),
        config_only_revision_changed={k:v for k,v in config.items() if k!='mechanism_revision'}=={k:v for k,v in baseline_config.items() if k!='mechanism_revision'},
        revision=config.get('mechanism_revision'))
    invariants['gate_pass']=invariants['core_unchanged'] and invariants['config_only_revision_changed'] and invariants['revision']=='review_20261206_parser_v3'
    config['git_commit']=manifest['git_commit'];reuse=[]
    for job in manifest['jobs']:
        if job['arm']=='a_cap':reuse.append(reuse_a_cap(job,config)['reuse'])
    result=dict(protocol=config['protocol'],git_commit=git_revision(),source_hashes=source_hashes(),gpu_calls=0,parser_v3_invariants=invariants,
        parser=proposal_replay(root),parser_dev16_supplement=proposal_replay(root,('dev16',)),probes=probe_replay(root),language=language_audit(root),
        trust_region_checks=trust_region_checks(),dev16_parser_replay=dev16_parser_replay(),
        dev16_archive_integrity=archive_unchanged(ROOT/'local_artifacts/ab_trust_region/parser_v3/dev16_archive_inventory.json'),
        canonical_reuse=dict(verified=len(reuse),duplicate_trajectories_checked=len(reuse),new_model_calls=0),
        archive_integrity=archive_unchanged(ROOT/'local_artifacts/ab_trust_region/archive_inventory.json'),
        matrix=dict(records=len(manifest['jobs']),reused=len(reuse),new=len(manifest['jobs'])-len(reuse)))
    result['mechanism_gate_pass']=result['parser']['gate_pass'] and result['probes']['gate_pass'] and result['trust_region_checks']['gate_pass'] and result['archive_integrity']['unchanged'] and result['dev16_archive_integrity']['unchanged'] and result['dev16_parser_replay']['gate_pass'] and result['parser_v3_invariants']['gate_pass']
    atomic_json(dest/'offline_audit.json',result);return result


def validate_offline_gate(path,revision):
    if not path:raise ValueError('Offline evidence required before live evaluation')
    result=json.loads(Path(path).read_text())
    if result.get('git_commit')!=revision or result.get('source_hashes')!=source_hashes():raise ValueError('Offline evidence source mismatch')
    if not result.get('mechanism_gate_pass'):raise ValueError('Offline mechanism gate failed; do not start model experiments')
    tests=result.get('tests',{})
    if not tests.get('passed') or tests.get('returncode')!=0:raise ValueError('Successful offline test evidence required')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='runs/slm_harness/ab_fusion_v2_20261206/offline');args=parser.parse_args()
    result=audit(args.out)
    print(json.dumps({k:result[k] for k in ('gpu_calls','matrix','canonical_reuse','mechanism_gate_pass')},indent=2))
