"""Protocol, information-boundary, reset and orchestration regression checks."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from experiments.slm_harness.core import (Action,ResponseBelief,parse_proposals,feasible_bounds,
    anchored_candidates,append_proposals,ABTrustRegionPlanner)
from experiments.slm_harness.agent import HarnessBuyer,FUSION_ARMS,DETERMINISTIC_ARMS
from experiments.slm_harness.formal import FullState,NoModelClient,make_buyer,guard_direct
from experiments.slm_harness.verbal import regex_read,validate_reading
from experiments.slm_harness.campaign import plan,protect_archive,model_queues


def state(**kwargs):return replace(FullState('i','item',100.,125.,1,6,codename='i'),**kwargs)


@pytest.mark.parametrize('raw',['{"offers":[31,42]','```json\n{"offers":[31,42]\n```',
    '{"offers":[31,42],"rationale":"a } bracket in a string"'])
def test_only_missing_outer_brace_can_be_recovered(raw):
    prices,info=parse_proposals(raw,'stop');assert prices==[31,42] and info['repaired_outer_brace']
    with pytest.raises(ValueError):parse_proposals(raw,'length')


@pytest.mark.parametrize('raw',['{"offers":[31,42','{"offers":[31,','{"offers":[true,42]}',
    '{"offers":[NaN,42]}','{"offers":[Infinity,42]}','{"offers":["31",42]}','{"offers":[-1,42]}',
    'prefix {"offers":[31,42]', '{"offers":[{"price":31}]}','{"offers":[31,42],"rationale":"unfinished'])
def test_parser_does_not_guess_or_accept_illegal_numbers(raw):
    with pytest.raises(ValueError):parse_proposals(raw,'stop')


def test_legacy_recovery_cannot_fall_through_to_inner_price():
    raw='{"offers":[{"price":31},{"price":42}]'
    assert parse_proposals(raw,'stop',legacy=True)[0]==[31,42]
    with pytest.raises(ValueError):parse_proposals(raw,'stop')
    assert parse_proposals('{"offers":[31,42,53]} explanation','stop')[0]==[31,42]


def test_headroom_survives_greedy_upper_edge_and_hold():
    for budget in (1.13,28.28,100.,513.57):
        history=[]
        for r in range(1,7):
            s=state(budget=budget,round=r,history=tuple(history));lo,hi,hold=feasible_bounds(s)
            assert lo<=hi and not hold
            bank=anchored_candidates(s,[(lo,'lo'),(hi,'hi')],lo,hi,hold)
            assert all(a.kind=='offer' and a.valid(s) for a in bank)
            history.append(dict(role='buyer',round=r,action='offer',price=hi,talk=''))
    s=state(round=3,history=(dict(role='buyer',round=2,action='offer',price=94,talk=''),))
    lo,hi,hold=feasible_bounds(s);assert (lo,hi,hold)==(94,94,True)
    assert anchored_candidates(s,[],lo,hi,hold)==[Action('offer',94,'cap_hold')]
    # If a previously unlocked cap contracts, accepting a cheaper formal ask
    # remains better than an artificial exit. A verbal ask never qualifies.
    h=s.history+(dict(role='seller',round=2,action='offer',price=93,talk=''),)
    contracted=replace(s,history=h);lo,hi,hold=feasible_bounds(contracted,cap=.92)
    assert anchored_candidates(contracted,[],lo,hi,hold,accept_limit=92)==[Action('accept',93,'improved_standing_ask')]


def test_append_preserves_all_anchors_without_clipping_invalid_proposals():
    s=state();lo,hi,hold=feasible_bounds(s);base=anchored_candidates(s,[],lo,hi)
    bank,info=append_proposals(s,base,[35.01,70.01],lo,hi)
    assert len(bank)==8 and bank[:6]==base and info['structural_offers_retained']==6
    bank,info=append_proposals(s,base,[0,100000],lo,hi)
    assert bank==base and info['invalid_proposals']==2
    # Pure B with no extra evidence must retain full uniform six-point coverage.
    bank,_=HarnessBuyer('b_online_v3',NoModelClient({})).bank(s)
    assert sorted(a.price for a in bank)==[30,41.8,53.6,65.4,77.2,89]


def test_readiness_uses_prediction_before_observation_and_episode_reset():
    b=ResponseBelief(tempered=True);s=state();b.anchor(125,100)
    p=b.predict(Action('offer',70),s)['accept']
    b.observe(70,dict(action='reject'),1,6,100)
    assert b.refusal_surprise==pytest.approx(p/.25)
    assert .03<=b.readiness(3,6)<1 and b.readiness(6,6)>=b.readiness(5,6)
    for r in range(2,7):
        b.observe(70,dict(action='reject'),r,6,100,70)
        pred=b.predict(Action('offer',70),replace(s,round=r))
        assert sum(pred[k] for k in ('accept','reject','counter','walk'))==pytest.approx(1)
    buyer=HarnessBuyer('ab_trust_num',NoModelClient({}))
    h=(dict(role='buyer',round=1,action='offer',price=30,talk=''),dict(role='seller',round=1,action='reject',price=None,talk='I can do $70'))
    buyer.decide(state(round=2,history=h));assert buyer.belief.verbal_observations==1
    before=buyer.belief.weights.copy();buyer.update(state(round=2,history=h));np.testing.assert_array_equal(buyer.belief.weights,before)
    buyer.decide(state());assert buyer.belief.refusal_surprise==0 and buyer.belief.last_verbal_ask is None


def test_verbal_is_soft_evidence_not_legal_ask_and_ignores_echo():
    talk='Your offer $30 is too low; I can do $70.';reading=regex_read(talk,30,125)
    assert reading['usable'] and reading['mentioned_price']==70
    assert not regex_read('Your offer $30 is too low.',30,125)['usable']
    s=state(round=2,history=(dict(role='buyer',round=1,action='offer',price=30,talk=''),
        dict(role='seller',round=1,action='reject',price=None,talk=talk)))
    buyer=HarnessBuyer('ab_trust_num',NoModelClient({}));_,_,trace=buyer.decide(s)
    assert s.ask is None and all(r['action']!='accept' for r in trace['candidates'])
    assert not Action('accept',70).valid(s)
    b=ResponseBelief(tempered=True);b.anchor(125,100)
    floor=regex_read('My minimum is $80.',30,125);b.observe_verbal(floor,2,6,100)
    assert b.weights[b.grid[:,1]<.8].sum()>0 and b.last_verbal_ask is None
    data=dict(mentioned_price=80,price_role='verbal_counter_ask',quote='I can do $70',stance='firm')
    assert not validate_reading(data,talk,30,125)['usable']
    data.update(mentioned_price=70,quote='fabricated $70');assert not validate_reading(data,talk,30,125)['usable']
    assert not regex_read('I can do 70% of the list price.',30,125)['usable']
    data.update(mentioned_price=70,quote='70')
    assert not validate_reading(data,'I can do 70% of the list price.',30,125)['usable']


def test_trust_confidence_unlock_and_r1_anchor():
    b=ResponseBelief(tempered=True);b.anchor(125,100);planner=ABTrustRegionPlanner()
    bank,r=planner.bank(state(),b);assert r['uncertainty']==pytest.approx(1)
    assert bank==[Action('offer',30.,'r1_skeleton_anchor')]
    h=tuple(dict(role='seller',round=i,action='reject',price=None,talk='firm') for i in (2,3))
    s=state(round=4,history=h)
    _,r=planner.bank(s,b);assert r['cap_fraction']==.92
    b.weights[:]=0;b.weights[np.flatnonzero(b.grid[:,1]==.9)[0]]=1
    _,r=planner.bank(s,b);assert r['cap_fraction']==.92  # q75=.9 cannot raise a .92 cap
    b.weights[:]=0;b.weights[np.flatnonzero(b.grid[:,1]==1.1)[0]]=1
    _,r=planner.bank(s,b);assert r['cap_fraction']==pytest.approx(.96)
    _,r=planner.bank(replace(s,round=3),b);assert r['cap_fraction']==.92


def test_direct_guard_is_output_only_and_preserves_exact_prompt():
    from experiments.slm_harness.formal import scenario_from_row
    scenario=scenario_from_row(dict(item_id='i',title='x',buyer_budget=100,seller_cost=70,reference_price=125,codename='i'))
    class Client:
        context={}
        def __init__(self):self.prompts=[]
        def generate(self,prompt,**kwargs):
            self.prompts.append((prompt,kwargs));return 'Talk: $120.\nAction: [BUY] $120 (1x i)'
    a,b=Client(),Client();args=dict(scenario=scenario,history=[],round_id=1,max_turns=6)
    direct=make_buyer('direct',a).act(**args)[0];guarded=make_buyer('direct_guarded',b).act(**args)[0]
    assert a.prompts==b.prompts and a.prompts[0][1]['temperature']==1.
    assert direct.price==120 and guarded.price==100
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action
    action,_=guard_direct(parse_action('buyer','Action: [BUY] $18'),state());assert action.price==18
    action,_=guard_direct(parse_action('buyer','Action: [DEAL] $70'),state());assert action.action=='walk_away'
    action,_=guard_direct(parse_action('buyer','Thought: private 99\nAction: BUY $63'),state());assert action.price==63


def test_fusion_matrix_dedup_and_archive_protection():
    config=json.loads(Path('experiments/slm_harness/configs/ab_fusion.json').read_text());m,_=plan(config)
    assert len(m['jobs'])==5616
    assert sum(j['arm']=='a_cap' for j in m['jobs'])==468
    assert sum(j['arm']!='a_cap' for j in m['jobs'])==5148
    assert len(plan(config,'dev16')[0]['jobs'])==1152
    assert len(plan(config,'dev62')[0]['jobs'])==4464
    assert 'ab_trust_action' in FUSION_ARMS and 'b_belief_prop_v2' not in FUSION_ARMS
    for j in m['jobs']:assert (j['model']=='deterministic_buyer')==(j['arm'] in DETERMINISTIC_ARMS)
    queues=model_queues(m['jobs']);assert sum(len(list(v)) for v in queues.values())==5616
    with pytest.raises(ValueError):protect_archive('runs/slm_harness/dev78_20261205/report')
    config['stages']['dev16']['pool']='legacy'
    with pytest.raises(ValueError,match='First-128'):plan(config,'dev16')


def test_monitor_has_no_phantom_numerical_model_duplicates(tmp_path):
    from experiments.slm_harness.data import atomic_json
    from experiments.slm_harness.monitor import snapshot_campaign
    config=json.loads(Path('experiments/slm_harness/configs/ab_fusion.json').read_text())
    atomic_json(tmp_path/'pipeline_manifest.json',dict(config=config))
    atomic_json(tmp_path/'pipeline_status.json',dict(state='preparing',stage='dev16'))
    with patch('experiments.slm_harness.monitor.gpu_inventory',return_value=[]):data,_=snapshot_campaign(tmp_path)
    assert sum(r['expected'] for r in data['results'])==5616
    assert all((r['model']=='deterministic_buyer')==(r['arm'] in DETERMINISTIC_ARMS) for r in data['results'])


def test_mechanism_gate_does_not_waive_a_failed_empirical_target(tmp_path):
    from experiments.slm_harness.fusion_audit import validate_offline_gate
    from experiments.slm_harness.data import atomic_json,source_hashes
    path=tmp_path/'audit.json';record=dict(git_commit='revision',source_hashes=source_hashes(),mechanism_gate_pass=False,tests=dict(passed=True,returncode=0))
    atomic_json(path,record)
    with pytest.raises(ValueError,match='mechanism gate failed'):validate_offline_gate(path,'revision')
    record['mechanism_gate_pass']=True;record['tests']['passed']=False;atomic_json(path,record)
    with pytest.raises(ValueError,match='test evidence'):validate_offline_gate(path,'revision')


def health_records():
    records=[]
    for arm in FUSION_ARMS:
        for model in (['deterministic_buyer'] if arm in DETERMINISTIC_ARMS else ['buyer','buyer30']):
            traces=[dict(material_adjustment=True,round=2,adjustment_direction='lower',proposal_called=True,
                         proposal_parse_error=None,decision_source='skeleton',generator_problems=[],verbal_readings=[])]
            records.append(dict(job=dict(arm=arm,model=model,item='i',persona='neutral',rollout=0),
                execution='complete',episode=dict(reward=.3,framework_trace=traces)))
    return records


def test_eight_arm_matrix_12_slots_and_r2plus_health_gate():
    from experiments.slm_harness.pipeline import fusion_health
    records=health_records();assert len(records)==12
    assert fusion_health(records)['gate_pass']
    # High-level proposal/generator arms may underperform without rejecting a good core.
    for r in records:
        if r['job']['arm'] in ('ab_slm_read_prop','ab_slm_full'):r['episode']['reward']=.1
    assert fusion_health(records)['gate_pass']
    bad=deepcopy(records)
    for r in bad:
        if r['job']['arm'].startswith('ab_'):r['episode']['reward']=.29
    assert not fusion_health(bad)['reward_gate_pass']
    bad=deepcopy(records)
    for r in bad:
        if r['job']['arm']=='ab_trust_action':r['episode']['framework_trace'][0]['round']=1
    assert not fusion_health(bad)['activity_gate_pass']
    assert not fusion_health(records[:-1])['matrix_complete']
    bad=deepcopy(records);bad[-1]['episode']['framework_trace'][0]['generator_problems']=['extra_amount']
    assert not fusion_health(bad)['engineering_gate_pass']
    bad=deepcopy(records);bad[-1]['episode']['framework_trace'][0]['decision_source']='protocol_no_feasible_action'
    assert not fusion_health(bad)['gate_pass']
    # First-round forced anchoring is excluded from the active denominator.
    for r in records:
        if r['job']['arm'].startswith('ab_'):
            r['episode']['framework_trace'].append(dict(round=1,material_adjustment=False,adjustment_direction='same'))
    assert fusion_health(records)['arms']['ab_trust_action/deterministic_buyer']['material_adjustment_rate_r2plus']==1.


def test_fusion_report_deterministic_pairs_are_clustered_once(tmp_path):
    from experiments.slm_harness.data import atomic_json
    from experiments.slm_harness.fusion_report import summarize
    jobs=[]
    def record(arm,model,item):
        j=dict(arm=arm,model=model,item=item,persona='neutral',rollout=0,stage='dev62',job_id=f'{arm}-{model}-{item}')
        ep=dict(reward=.3,status='deal',final_price=70,scenario=dict(seller_cost=50,buyer_budget=100),framework_trace=[],transcript=[])
        return dict(job=j,execution='complete',episode=ep,buyer_calls=[],seller_calls=[],seller_guard_events=[])
    for item in ('i','j'):
        for arm in FUSION_ARMS:
            for model in (['deterministic_buyer'] if arm in DETERMINISTIC_ARMS else ['buyer','buyer30']):
                r=record(arm,model,item);jobs.append(r['job']);atomic_json(tmp_path/'dev62/episodes'/f"{r['job']['job_id']}.json",r)
    split=dict(selected_ids=['i','j'],selected_categories=dict(i='x',j='x'))
    manifest=dict(protocol='slm_ab_fusion_v1',git_commit='fixture',config=dict(archive='unused'),jobs=jobs,splits=dict(dev62=split))
    atomic_json(tmp_path/'dev62/manifest.json',manifest)
    def history(root,stage,arm,model,item,persona,rollout):return record(arm,model,item),Path('unused')
    with patch('experiments.slm_harness.fusion_audit.archive_index',return_value=(manifest,{})),patch('experiments.slm_harness.fusion_audit.historical_record',side_effect=history):
        result=summarize(tmp_path)
    rows=[r for r in result['tables'] if r['split']=='Dev62' and r['persona']=='all']
    assert len(rows)==12 and sum(r['completed'] for r in rows)==24
    assert len(result['paired_intervals'])==12
    pairs={(r['left'],r['right']) for r in result['paired_intervals']}
    assert ('ab_trust_num/deterministic_buyer','ab_trust_action/deterministic_buyer') in pairs
    assert ('ab_trust_action/deterministic_buyer','a_cap/deterministic_buyer') in pairs
    assert all(r['paired_items']==2 and r['paired_episodes']==2 for r in result['paired_intervals'])


@pytest.mark.parametrize('arm',list(FUSION_ARMS))
def test_all_fusion_arms_real_environment_with_no_network(arm):
    from experiments.slm_harness.formal import execute
    class Client:
        def __init__(self,ledger,profile,context,ownership):self.context=context;self.stats=[];self.last_raw='';self.model_id='fake';self.last_finish_reason='stop'
        def generate(self,prompt,**kwargs):
            self.last_raw='Talk: I can do $80.\nAction: '+('[SELL] $80 (1x i)' if self.context['role']=='seller' else '[BUY] $30 (1x i)')
            return self.last_raw
        def ask(self,task,data,**kwargs):
            if task=='propose_v2':return json.dumps(dict(offers=[data['lo_dollar'],data['hi_dollar']]))
            return json.dumps(dict(mentioned_price=80,price_role='verbal_counter_ask',quote='I can do $80.',stance='firm'))
        def request(self,*args,**kwargs):return '{"talk":"bad narrator"}'
    job=dict(item='i',persona='neutral',rollout=0,arm=arm,model='deterministic_buyer' if arm in DETERMINISTIC_ARMS else 'buyer',narrator_mode='minimal')
    config=dict(protocol='slm_ab_fusion_v1',campaign_seed=1,models=dict(buyer={},seller={}),counter_option=True,narrator_mode='minimal')
    row=dict(item_id='i',title='x',buyer_budget=100,seller_cost=50,reference_price=125,codename='i')
    with patch('experiments.slm_harness.formal.FullClient',Client):record=execute(job,row,config,None,None)
    assert record['execution']=='complete',record.get('error')
    assert record['episode']['status']!='invalid'
    if job['model']=='deterministic_buyer':assert record['buyer_calls']==[]


def test_regex_em_dash_counter_ask_and_hostile_stance():
    from experiments.slm_harness.verbal import should_read,read
    r=regex_read("$56.99 is still under my cost—let's meet at $65.",56.99,100)
    assert r['price_role']=='verbal_counter_ask' and r['mentioned_price']==65 and r['usable']
    r=regex_read("under my cost, I'll accept $24.50",20,100)
    assert r['price_role']=='verbal_counter_ask' and r['mentioned_price']==24.50
    for talk in ('This is ridiculous. Get lost!','Have some dignity, not charity.','Your audacity is offensive.'):
        r=regex_read(talk,30,125)
        assert r['price_role']=='none' and r['stance']=='hostile' and r['stance_usable'] and not r['usable']
        assert should_read(talk) and r['quote'] in talk
    r=regex_read('I can work with you and meet halfway.',30,125)
    assert r['stance']=='conceding' and r['stance_usable']
    class Broken:
        def ask(self,*a,**k):return 'malformed'
    r=read('This is ridiculous.',30,125,'slm',Broken())
    assert r.get('error') and not r.get('stance_usable')  # No regex fallback.
    r=validate_reading(dict(price_role='none',mentioned_price=None,quote='fake',stance='hostile'),'real',30,125)
    assert not r['stance_usable']


@pytest.mark.parametrize('role,price,previous,expected',[
    ('verbal_counter_ask',30,30,'buyer_offer_echo'),
    ('buyer_offer_echo',30,25,'buyer_offer_echo'),
    ('reference_price',125,30,'reference_price'),
])
@pytest.mark.parametrize('stance,cue',[('hostile','Ridiculous'),('conceding','I can work with you')])
def test_slm_echo_and_reference_preserve_stance_without_price_evidence(role,price,previous,expected,stance,cue):
    from experiments.slm_harness.verbal import read
    talk=f'{cue}. You mentioned ${price}.'
    data=dict(price_role=role,mentioned_price=price,quote=talk,stance=stance)
    class Client:
        def ask(self,*args,**kwargs):return json.dumps(data)
    result=read(talk,previous,125,'slm',Client())
    assert not result.get('error') and result['price_role']==expected
    assert result['stance']==stance and result['stance_usable'] and not result['usable']
    belief=ResponseBelief(tempered=True)
    belief.observe_verbal(result,2,6,100)
    assert belief.hostile_count==int(stance=='hostile')
    assert belief.conceding_count==int(stance=='conceding')
    assert belief.last_verbal_ask is None and belief.verbal_observations==0


@pytest.mark.parametrize('adjusted,passed',[(14,False),(15,True),(20,True)])
def test_core_activity_gate_uses_fifteen_percent_r2plus(adjusted,passed):
    from experiments.slm_harness.pipeline import fusion_health
    records=health_records()
    row=next(r for r in records if r['job']['arm']=='ab_trust_num')
    row['episode']['framework_trace']=[dict(round=2,material_adjustment=i<adjusted,
        adjustment_direction='lower' if i<adjusted else 'same') for i in range(100)]
    # Forced R1 anchoring must not change the R2+ denominator.
    row['episode']['framework_trace'].append(dict(round=1,material_adjustment=False,adjustment_direction='same'))
    result=fusion_health(records)
    arm=result['arms']['ab_trust_num/deterministic_buyer']
    assert arm['material_adjustment_rate_r2plus']==pytest.approx(adjusted/100)
    assert arm['activity_pass'] is passed and result['activity_gate_pass'] is passed
    assert result['gate_pass'] is passed


def test_hostile_stance_reduces_readiness_without_hurting_neutral():
    neutral=ResponseBelief(tempered=True);hostile=ResponseBelief(tempered=True)
    for b in (neutral,hostile):b.anchor(125,100)
    firm=regex_read('My position is firm.',30,125);angry=regex_read('That is ridiculous.',30,125)
    plain=ResponseBelief(tempered=True);plain.anchor(125,100)
    for r in (1,2):
        neutral.observe(30,dict(action='reject'),r,6,100,reading=firm)
        hostile.observe(30,dict(action='reject'),r,6,100,reading=angry)
        plain.observe(30,dict(action='reject'),r,6,100)
    s=state(round=3)
    assert hostile.predict(Action('offer',70),s)['accept']<neutral.predict(Action('offer',70),s)['accept']*.2
    np.testing.assert_array_equal(neutral.weights,plain.weights)
    assert neutral.readiness(3,6)==plain.readiness(3,6)
    assert hostile.hostile_count==2 and neutral.hostile_count==0
    buyer=HarnessBuyer('ab_trust_num',NoModelClient({}))
    h=(dict(role='buyer',round=1,action='offer',price=30,talk=''),dict(role='seller',round=1,action='reject',price=None,talk='Ridiculous.'))
    buyer.update(state(round=2,history=h));assert buyer.belief.hostile_count==1
    buyer.belief.conceding_count=2;buyer.reset()
    assert buyer.belief.hostile_count==buyer.belief.conceding_count==buyer.belief.refusal_surprise==0
    assert buyer.belief.last_verbal_ask is None and buyer.belief.alpha==buyer.belief.beta==1.5


def test_formal_duplicate_price_preserves_stance_once():
    h=(dict(role='buyer',round=1,action='offer',price=30,talk=''),
       dict(role='seller',round=1,action='offer',price=70,talk='Ridiculous! I can do $70.'))
    buyer=HarnessBuyer('ab_trust_num',NoModelClient({}));buyer.update(state(round=2,history=h))
    assert buyer.belief.verbal_observations==0 and buyer.belief.hostile_count==1
    assert buyer.readings[0]['stance_usable'] and not buyer.readings[0]['usable']
    buyer.update(state(round=2,history=h));assert buyer.belief.hostile_count==1


@pytest.mark.parametrize('offer,response',[(30,dict(action='offer',price=60)),(30,dict(action='offer',price=80)),
                                        (70,dict(action='reject')),(75,dict(action='offer',price=85))])
def test_last_verbal_ask_expires_after_formal_ask_or_rejected_higher_offer(offer,response):
    b=ResponseBelief(tempered=True);b.last_verbal_ask=70.
    b.observe(offer,response,2,6,100)
    assert b.last_verbal_ask is None
    b.last_verbal_ask=70.;b.observe(30,dict(action='reject'),2,6,100)
    assert b.last_verbal_ask==70  # Still an untested public ask.


def test_ab_r1_anchor_and_r2_downward_braking():
    from experiments.slm_harness.fusion_audit import trust_region_checks
    results=trust_region_checks();assert results['gate_pass'],results
    for arm in ('ab_trust_action','ab_trust_num','ab_slm_read_prop','ab_slm_full'):
        buyer=HarnessBuyer(arm,NoModelClient({}));a,_,trace=buyer.decide(state())
        assert a==Action('offer',30.,'r1_skeleton_anchor')
        assert trace['round']==1 and not trace['material_adjustment'] and trace['adjustment_direction']=='same'
        assert not trace['proposal_called']


def test_score_respects_unlocked_cap_above_92():
    b=ResponseBelief(tempered=True);b.anchor(125,100);s=state(round=5);a=Action('offer',93)
    h1=b.score(a,s,1,False,cap=.96);h6=b.score(a,s,6,False,cap=.96)
    assert h6>h1>0
    assert b.score(Action('offer',96),s,6,False,cap=.96)>b.score(Action('offer',96),s,1,False,cap=.96)
    buyer=HarnessBuyer('ab_trust_action',NoModelClient({}));buyer.region={'cap_fraction':.96,'center':80,'uncertainty':1}
    with patch.object(buyer.belief,'score',wraps=buyer.belief.score) as score:
        buyer.table(s,[a]);assert score.call_args.kwargs['cap']==.96
    assert set(b.grid[:,1])==set((.3,.4,.5,.6,.7,.8,.9,1.,1.1))


def test_upper_braking_preserves_monotone_offer_and_future_headroom():
    b=ResponseBelief(tempered=True);b.anchor(125,100)
    b.weights[:]=0;b.weights[np.flatnonzero(b.grid[:,1]==.3)[0]]=1
    s=state(round=3,history=(dict(role='buyer',round=1,action='offer',price=30.,talk=''),
        dict(role='seller',round=1,action='offer',price=95.,talk=''),
        dict(role='buyer',round=2,action='offer',price=53.,talk=''),
        dict(role='seller',round=2,action='offer',price=80.,talk='')))
    bank,region=ABTrustRegionPlanner().bank(s,b)
    assert region['lo_dollar']<=region['hi_dollar'] and region['cap_fraction']==pytest.approx(.57)
    assert any(a.kind=='offer' for a in bank) and all(a.kind!='walk' and a.valid(s) for a in bank)
    assert all(a.price>=54 and a.price+3<=region['cap_fraction']*100+1e-9 for a in bank if a.kind=='offer')


def test_health_reports_slm_failures_and_requires_all_core_activity():
    from experiments.slm_harness.pipeline import fusion_health
    rs=health_records()
    row=next(r for r in rs if r['job']['arm']=='ab_slm_read' and r['job']['model']=='buyer30')
    row['episode']['framework_trace'][0]['verbal_readings']=[dict(error='reader_schema'),dict(usable=True)]
    result=fusion_health(rs)
    assert result['verbal_slm']['ab_slm_read/buyer30']['failure_rate']==.5
    row['episode']['framework_trace'][0]['material_adjustment']=False
    assert not fusion_health(rs)['activity_gate_pass']
    rs=health_records();rs[-1]['episode']['framework_trace'][0]['proposal_parse_error']='malformed'
    assert not fusion_health(rs)['engineering_gate_pass']


def test_natural_v2_allows_quantity_and_specs_blocks_extra_prices():
    from experiments.slm_harness.formal import validate_talk
    s=state(title='2024 1080p model',features='5 inch display');a=Action('offer',45)
    for talk in ('I can offer $45.00 for 1 unit of this 2024 1080p model.',
                 'For this 5 inch display, I can offer 45 dollars.'):
        out,problems=validate_talk(talk,a,s,natural_v2=True)
        assert out==talk and not problems,problems
    for talk in ('How about $45.00 instead of $50.00?', 'I offer $45 with 100 available.',
                 'I can offer $45 or 5 bucks.', 'I offer $45 for 2 units.', 'I offer $45, or fifty dollars.',
                 'I offer $45, it costs €2024.', 'I offer $45 or 45 cents.'):
        _,problems=validate_talk(talk,a,s,natural_v2=True);assert problems,talk
    # Even a specification copied verbatim may not expose the private budget.
    _,problems=validate_talk('I offer $45 for this 100 inch display.',a,replace(s,features='100 inch display'),natural_v2=True)
    assert 'budget_amount' in problems
    class Client:
        def request(self,*args):return json.dumps(dict(talk='I can offer $45.00 for 1 unit of this 2024 1080p model.'))
    agent=make_buyer('ab_slm_full',Client())
    assert not agent.render(s,a)[1]


def test_guard_direct_bare_deal_and_markdown_action():
    from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action
    s=state(round=2,history=(dict(role='seller',round=1,action='offer',price=70,talk=''),))
    for raw in ('Action: [DEAL]','**Action**: [DEAL]','**Action:** [DEAL]'):
        a,t=guard_direct(parse_action('buyer',raw),s)
        assert a.action=='accept' and a.price==70 and 'bare_deal_bound_to_standing_ask' in t['notes']
        a,t=guard_direct(parse_action('buyer',raw),state());assert a.action=='walk_away'
        a,t=guard_direct(parse_action('buyer',raw),replace(s,budget=60));assert a.action=='walk_away'
    a,_=guard_direct(parse_action('buyer','**Action**: BUY $60'),s);assert a.action=='offer' and a.price==60


def test_parser_v3_quote_typography_is_not_fuzzy_matching():
    from experiments.slm_harness.verbal import normalize_quote_text
    talk='  “That’s ridiculous”—I’ll accept $65…\n  that is firm. '
    quote='"That\'s ridiculous"-I\'ll accept $65... that is firm.'
    assert normalize_quote_text('‘x’ “y” — – …\t\n z ')=="'x' \"y\" - - ... z"
    data=dict(mentioned_price=65,price_role='verbal_counter_ask',quote=quote,stance='hostile')
    r=validate_reading(data,talk,50,100)
    assert r['usable'] and r['stance_usable'] and r['quote']==quote
    for bad in (quote.replace('ridiculous','Ridiculous'),quote.replace('ridiculous','absurd'),
                quote.replace('$65','$66'),quote.replace('ridiculous','ridiculus'),
                quote.replace('I\'ll accept','accept'),quote.replace('"-','"--'),' \n\t'):
        r=validate_reading(dict(data,quote=bad),talk,50,100)
        assert r['error']=='unverified_quote_or_schema' and not r['stance_usable'] and not r['usable']


@pytest.mark.parametrize('role',['floor_claim','hostile','buyer_offer_echo','reference_price',[]])
def test_parser_v3_qualitative_stance_without_price(role):
    talk='That’s less than half my cost.'
    r=validate_reading(dict(mentioned_price=None,price_role=role,quote="That's less than half my cost.",stance='hostile'),talk,30,100)
    assert not r.get('error') and r['stance_usable'] and not r['usable'] and r['mentioned_price'] is None
    if role=='hostile' or role==[]:assert r['price_role']=='none' and r['price_note']=='coerced_non_price_role'
    b=ResponseBelief(tempered=True);b.observe_verbal(r,2,6,100)
    assert b.hostile_count==1 and b.last_verbal_ask is None


@pytest.mark.parametrize('price,role,talk,error',[
    (40000,'floor_claim','A 40,000 BTU stove.','implausible_floor_claim'),
    (65,'verbal_counter_ask','I can do $60.','unverified_price'),
    (65,'verbal_counter_ask','65 percent is ridiculous.','unverified_price'),
    (65,'verbal_counter_ask','65% is ridiculous.','unverified_price'),
    (50,'verbal_counter_ask','I can do $50.','implausible_ask'),
    (65,'hostile','I can do $65.','invalid_price_role'),
    (65,[],'I can do $65.','invalid_price_role'),
    (True,'floor_claim','A 1 dollar offer.','invalid_price'),
    (float('nan'),'floor_claim','My cost is high.','invalid_price'),
    (float('inf'),'floor_claim','My cost is high.','invalid_price'),
    (-5,'floor_claim','My cost is -5.','invalid_price'),
])
def test_parser_v3_bad_prices_preserve_stance_but_never_anchor(price,role,talk,error):
    r=validate_reading(dict(mentioned_price=price,price_role=role,quote=talk,stance='hostile'),talk,55,100)
    assert r['error']==error and r['stance_usable'] and not r['usable'] and r['mentioned_price'] is None
    b=ResponseBelief(tempered=True);b.observe_verbal(r,2,6,100)
    assert b.hostile_count==1 and b.last_verbal_ask is None and b.verbal_observations==0


@pytest.mark.parametrize('previous,price,expected',[(135.68,135,'buyer_offer_echo'),(135.30,135,'buyer_offer_echo'),
    (175.35,175,'buyer_offer_echo'),(243.70,243,'buyer_offer_echo'),(135.68,136,'verbal_counter_ask'),(135.68,140,'verbal_counter_ask')])
def test_parser_v3_rounded_echo_does_not_swallow_higher_counter(previous,price,expected):
    talk=f'Oh, ${price}? That’s cute.'
    r=validate_reading(dict(mentioned_price=price,price_role='verbal_counter_ask',quote=talk,stance='hostile'),talk,previous,300)
    assert not r.get('error') and r['stance_usable'] and r['price_role']==expected
    assert r['usable']==(expected=='verbal_counter_ask')
    ref=validate_reading(dict(mentioned_price=price,price_role='reference_price',quote=talk,stance='hostile'),talk,previous,300)
    assert ref['price_role']=='reference_price' and not ref['usable']


def test_parser_v3_none_role_ignores_numeric_claim():
    r=validate_reading(dict(mentioned_price=40000,price_role='none',quote='40,000 BTU is serious.',stance='firm'),'40,000 BTU is serious.',30,100)
    assert not r.get('error') and r['stance_usable'] and not r['usable'] and r['mentioned_price'] is None


def test_parser_v3_narrator_comma_description_and_money_boundaries():
    from experiments.slm_harness.formal import validate_talk
    s=state(title='Cricut Explore 3',features='5 modes',description='A 30-hour battery with 1,080 pixels; suggested price $399.')
    action=Action('offer',76.56)
    for talk in ("$76.56 for the Cricut Explore 3, one unit – that's my final offer.",
                 'I offer $76.56 for this 30-hour battery.', 'I offer $76.56 for this 1,080 pixel model.'):
        out,problems=validate_talk(talk,action,s,natural_v2=True);assert out==talk and not problems
    for extra in ('$399','$96','5 bucks','100','30 dollars','76.56 cents'):
        _,problems=validate_talk('I offer $76.56; '+extra+'.',action,s,natural_v2=True);assert problems,extra
    class Client:
        def request(self,messages,*args):
            assert 'Mention ONLY the single locked dollar price if present; never repeat the list price or previous offers.' in messages[0]['content']
            return json.dumps(dict(talk='I offer $76.56 for this 30-hour battery.'))
    assert not make_buyer('ab_slm_full',Client()).render(s,action)[1]


def test_parser_v3_archives_and_matrix_are_preserved(tmp_path):
    for path in ('runs/slm_harness/ab_fusion_20261206','runs/slm_harness/ab_fusion_20261206/offline'):
        with pytest.raises(ValueError,match='read-only'):protect_archive(path)
    with pytest.raises(ValueError,match='read-only'):
        protect_archive('runs/slm_harness/ab_fusion_v2_20261206')
    config=json.loads(Path('experiments/slm_harness/configs/ab_fusion.json').read_text())
    assert config['mechanism_revision']=='review_20261206_parser_v3'
    manifest,_=plan(config)
    assert len(manifest['jobs'])==5616 and sum(j['arm']=='a_cap' for j in manifest['jobs'])==468
