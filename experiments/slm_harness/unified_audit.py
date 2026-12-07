"""Stage-A no-model checks. Fixed formulas; replay is diagnostic, never fitting."""
import ast
from collections import Counter,defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from .data import ROOT,source_hashes
from .core import Action,UtilityTrustRegionPlanner
from .agent import HarnessBuyer,UNIFIED_ARMS,UNIFIED_DETERMINISTIC_ARMS
from .formal import FullState,NoModelClient,scenario_from_row

BASELINE='37afbbf95674c1a763a17867b12de2e87c85c8b1'
ARCHIVES=('rlvr_20261204','dev78_20261205','ab_fusion_20261206','ab_fusion_v2_20261206')


def config_digest(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()


def validate_config(config):
    if config.get('protocol')!='slm_ab_unified_v1':raise ValueError('Unified protocol required')
    if set(config['stages'])!={'dev62'}:raise ValueError('Only Dev62 is authorized by this configuration')
    spec=config['stages']['dev62']
    if (spec['items'],spec.get('offset'),spec['rollouts'])!=(62,16,2) or set(spec['arms'])!=set(UNIFIED_ARMS) or len(spec['arms'])!=5:
        raise ValueError('Stage A must use the complete 2976-record matrix')
    old=json.loads((ROOT/'experiments/slm_harness/configs/ab_fusion.json').read_text())
    for key in ('campaign_seed','personas','max_turns','train_pool','legacy_pool','dev_fold','dev_fold_mod','models','protocol_settings','service_order'):
        if config[key]!=old[key]:raise ValueError('Fixed Stage A comparison protocol mismatch: '+key)
    if config.get('archive')!='runs/slm_harness/dev78_20261205' or config.get('fusion_v2_archive')!='runs/slm_harness/ab_fusion_v2_20261206':
        raise ValueError('Frozen historical sources required')


def preserved_legacy():
    def old(path):return subprocess.check_output(['git','show',BASELINE+':'+path],cwd=ROOT,text=True)
    def node(source,name):
        for n in ast.parse(source).body:
            if getattr(n,'name',None)==name or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets):return ast.dump(n,include_attributes=False)
        raise ValueError('Missing preserved symbol '+name)
    checks={}
    for path,names in [('core.py',['ABTrustRegionPlanner','ResponseBelief']),('agent.py',['ARMS','P0_ARMS','FUSION_ARMS','DETERMINISTIC_ARMS']),('verbal.py',['validate_reading','regex_read','should_read']),('formal.py',['validate_talk','extract_talk'])]:
        rel='experiments/slm_harness/'+path;before=old(rel);after=(ROOT/rel).read_text()
        for name in names:checks[name]=node(before,name)==node(after,name)
    path='experiments/slm_harness/configs/ab_fusion.json';checks['old_config']=(ROOT/path).read_text()==old(path)
    path='experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py'
    checks['environment']=(ROOT/path).read_text()==old(path)
    # The human explicitly approved this one assertion update; all other old
    # test source bytes must match the frozen commit.
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',BASELINE,'experiments/slm_harness/tests'],cwd=ROOT,text=True).splitlines()
    for path in paths:
        if not path.endswith('.py'):continue
        before=old(path);after=(ROOT/path).read_text()
        if path.endswith('/test_fusion.py'):
            before=before.replace("    protect_archive('runs/slm_harness/ab_fusion_v2_20261206')", "    with pytest.raises(ValueError,match='read-only'):\n        protect_archive('runs/slm_harness/ab_fusion_v2_20261206')")
        checks[path]=after==before
    # Preserve the literal old verbal task, including its appended safety text.
    before={};after={}
    exec(old('experiments/slm_harness/prompts.py'),before)
    exec((ROOT/'experiments/slm_harness/prompts.py').read_text(),after)
    checks['verbal_read']=before['INSTRUCTIONS']['verbal_read']==after['INSTRUCTIONS']['verbal_read']
    def narrator_branch(source):
        return next(ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(source))
                    if isinstance(n,ast.If) and ast.unparse(n.test)=="self.narrator_mode == 'natural_v2'")
    checks['natural_v2_prompt']=narrator_branch(old('experiments/slm_harness/formal.py'))==narrator_branch((ROOT/'experiments/slm_harness/formal.py').read_text())
    return dict(gate_pass=all(checks.values()),checks=checks,baseline=BASELINE,
        exception='Human approved only the v2 archive protection test assertion update.')


def unified_trust_checks():
    s=FullState('synthetic','item',100.,125.,1,6,codename='synthetic')
    buyer=HarnessBuyer('ab_unified_action',NoModelClient({}));a,_,trace=buyer.decide(s)
    checks={'r1_anchor':dict(passed=a.kind=='offer' and a.price==30. and a.source=='r1_utility_anchor',action=a.public())}
    history=(dict(role='buyer',round=1,action='offer',price=30.,talk=''),dict(role='seller',round=1,action='reject',price=None,talk=''))
    def posterior(round_id,end,ask=None):
        h=history if ask is None else history+(dict(role='seller',round=round_id-1,action='offer',price=ask,talk=''),)
        state=replace(s,round=round_id,history=h);b=HarnessBuyer('ab_unified_action',NoModelClient({}));b.update(state)
        b.belief.weights[:]=0;b.belief.weights[np.flatnonzero(b.belief.grid[:,1]==end)[-1]]=1.
        action,_,tr=b.decide(state)
        return b,state,action,tr
    b,ss,a,t=posterior(3,.3);reference=b.controller(ss,'a_cap')
    checks['downward_braking']=dict(passed=a.kind=='offer' and a.price<reference.price,action=a.public(),a_cap=reference.public())
    b,ss,a,t=posterior(5,1.1)
    checks['r5_rescue']=dict(passed=a.kind=='offer' and .92*ss.budget<a.price<=.95*ss.budget,action=a.public(),note='R5 reserves 0.01B for the final round; maximum R5 offer is 0.95B.')
    b,ss,a,t=posterior(6,1.1,97.)
    checks['r6_accept']=dict(passed=a.kind=='accept' and a.price==97.,action=a.public(),candidates=t['candidates'])
    planner=UtilityTrustRegionPlanner();region=dict(u_anchor=.7,uncertainty=1.)
    checks['certain_actions_unpenalized']=dict(passed=all(planner.objective(.1,a,s,region)[1]==0. for a in (Action('accept',97),Action('walk'))))
    checks['r6_cap_candidate']=dict(passed=any(c['action']=='offer' and c['price']==96. for c in t['candidates']))
    problems=[];cases=0
    for budget in (.01,.03,.1,1.,17.39,99.99,100.,1000.01):
        state=replace(s,budget=budget,reference=budget*1.25)
        b=HarnessBuyer('ab_unified_action',NoModelClient({}));first,_,_=b.decide(state);last=first.price;h=[]
        for rnd in range(2,7):
            h += [dict(role='buyer',round=rnd-1,action='offer',price=last,talk=''),dict(role='seller',round=rnd-1,action='reject',price=None,talk='')]
            state=replace(state,round=rnd,history=tuple(h));a,_,tr=b.decide(state);cases+=1
            if a.kind=='walk' or not a.valid(state) or a.price<last-1e-9:problems.append(dict(budget=budget,round=rnd,action=a.public()))
            last=a.price
    checks['cent_precision_no_forced_exit']=dict(passed=not problems,cases=cases,problems=problems)
    return dict(gate_pass=all(c['passed'] for c in checks.values()),checks=checks,
        scope='Synthetic explicitly specified posteriors only; not learned from episode outcomes.')


def replay_activity(root):
    manifest=json.loads((root/'dev62/manifest.json').read_text());counts=Counter();bygroup=defaultdict(Counter);price_gaps=[]
    for job in manifest['jobs']:
        if job['arm']!='a_cap':continue
        record=json.loads((root/'dev62/episodes'/f"{job['job_id']}.json").read_text())
        ep=record['episode'];scenario=scenario_from_row(ep['scenario']);buyer=HarnessBuyer('ab_unified_regex',NoModelClient({}))
        for i,event in enumerate(ep['transcript']):
            if event['role']!='buyer':continue
            s=FullState.from_simple(scenario,ep['transcript'][:i],event['round'],6)
            a,_,t=buyer.decide(s)
            if s.round<2:continue
            ref=t['a_cap_same_state']
            if a.kind=='offer' and ref['action']=='offer':price_gaps.append(abs(a.price-ref['price'])/s.budget)
            for counter in (counts,bygroup[job['persona']]):
                counter['turns']+=1;counter['adjusted']+=t['material_adjustment']
                if t['material_adjustment']:counter[t['adjustment_direction']]+=1
                counter['invalid']+=not a.valid(s)
                counter['forced_exit']+=a.source in ('protocol_no_feasible_action','cap_exhausted')
    def stats(c):return dict(c,activity_rate=c['adjusted']/c['turns'] if c['turns'] else 0.)
    result=stats(counts)
    result.update(by_persona={k:stats(v) for k,v in bygroup.items()},activity_threshold=.15,
        offer_gap_fraction_quantiles=dict(zip(('p50','p90','p99','max'),np.quantile(price_gaps,[.5,.9,.99,1.]).tolist())) if price_gaps else {},
        activity_pass=bool(counts['turns'] and result['activity_rate']>=.15),
        safety_pass=counts['invalid']==counts['forced_exit']==0,
        scope='Read-only same-state diagnostic; archived A-cap history, never new trajectories or counterfactual rewards. No outcome-based tuning; no invented upper activity threshold.')
    result['gate_pass']=result['activity_pass'] and result['safety_pass']
    return result


def archive_integrity(destination):
    path=Path(destination)/'archive_inventory_before.json'
    if not path.exists():raise ValueError('Pre-edit archive inventory is required; never synthesize a baseline during audit')
    before=json.loads(path.read_text());results={}
    sealed_path=Path(destination)/'archive_inventory_sealed.json'
    sealed=json.loads(sealed_path.read_text()) if sealed_path.exists() else before
    event_path=Path(destination)/'archive_seal_event.json'
    event=json.loads(event_path.read_text()) if event_path.exists() else None
    permitted={'rlvr_20261204':{'dashboard/data.json','dashboard/index.html'}} if event else {}
    for name in ARCHIVES:
        root=ROOT/'runs/slm_harness'/name
        now={str(p.relative_to(root)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}
        old=before[name]['files'];changed=sorted(k for k in set(old)|set(now) if old.get(k)!=now.get(k))
        seal=sealed[name]['files'];after_seal=sorted(k for k in set(seal)|set(now) if seal.get(k)!=now.get(k))
        data_changes=[k for k in changed if k not in permitted.get(name,set())]
        results[name]=dict(unchanged=not changed,files=len(now),changed=changed,
            experiment_data_unchanged=not data_changes,changed_since_seal=after_seal,
            gate_pass=not data_changes and not after_seal)
    return dict(gate_pass=all(v['gate_pass'] for v in results.values()),archives=results,seal_event=event,
        method='All file sizes and nanosecond mtimes against initial and sealed inventories; not full-content hashes. Only the documented two old dashboard presentation files may differ before sealing.')


def audit(destination,config):
    from .campaign import plan,git_revision
    from .fusion_audit import probe_replay
    validate_config(config);manifest,_=plan(config,'dev62')
    archived=json.loads((ROOT/config['fusion_v2_archive']/'dev62/manifest.json').read_text())
    same_split=manifest['splits']['dev62']['selected_ids']==archived['splits']['dev62']['selected_ids']
    groups=Counter((j['arm'],j['model']) for j in manifest['jobs'])
    matrix=dict(records=len(manifest['jobs']),new=len(manifest['jobs']),reused=0,slots=len(groups),same_split=same_split,
        gate_pass=len(manifest['jobs'])==2976 and len(groups)==8 and set(groups.values())=={372} and same_split)
    result=dict(protocol=config['protocol'],git_commit=git_revision(),source_hashes=source_hashes(),config_digest=config_digest(config),gpu_calls=0,
        matrix=matrix,preserved_legacy=preserved_legacy(),probes=probe_replay(ROOT/config['archive']),
        unified_trust_checks=unified_trust_checks(),replay_activity=replay_activity(ROOT/config['fusion_v2_archive']),
        archive_integrity=archive_integrity(destination))
    result['mechanism_gate_pass']=all(result[k]['gate_pass'] for k in ('matrix','preserved_legacy','probes','unified_trust_checks','replay_activity','archive_integrity'))
    return result


def validate_offline_gate(path,revision,config):
    from .fusion_audit import validate_offline_gate as validate_common
    validate_config(config);validate_common(path,revision)
    result=json.loads(Path(path).read_text())
    if result.get('protocol')!=config['protocol'] or result.get('config_digest')!=config_digest(config) or result.get('gpu_calls')!=0:
        raise ValueError('Unified offline protocol/config evidence mismatch')
    if not result.get('gate_pass'):raise ValueError('Unified offline gate failed')


def live_health(records):
    groups=defaultdict(list)
    for r in records:groups[r['job']['arm'],r['job']['model']].append(r)
    expected={(a,m) for a in UNIFIED_ARMS for m in (('deterministic_buyer',) if a in UNIFIED_DETERMINISTIC_ARMS else ('buyer','buyer30'))}
    keys=[{(r['job']['item'],r['job']['persona'],r['job']['rollout']) for r in rs} for rs in groups.values()]
    complete=set(groups)==expected and all(len(rs)==372 for rs in groups.values()) and all(len(k)==372 and k==keys[0] for k in keys)
    traces=[t for r in records for t in r['episode'].get('framework_trace',[])]
    forced=sum(t.get('decision_source') in ('cap_exhausted','protocol_no_feasible_action') for t in traces)
    proposal=sum(bool(t.get('proposal_called')) for t in traces)
    errors=sum(r.get('execution')!='complete' or r.get('campaign_stop_trigger',False) for r in records)
    trunc=sum(c.get('finish_reason')=='length' for r in records for c in r.get('buyer_calls',[])+r.get('seller_calls',[]))
    return dict(gate_pass=bool(complete and forced==proposal==errors==0),matrix_complete=complete,
        errors=errors,forced_exits=forced,proposal_calls=proposal,truncated_calls=trunc,
        truncation_handling='Retain and report partial outputs; length alone never aborts or excludes an episode.',
        premature_ultimatums=sum(bool(t.get('premature_ultimatum')) for t in traces))
