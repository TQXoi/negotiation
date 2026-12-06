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
    assert b.refusal_surprise==pytest.approx(p)
    assert .1<=b.readiness(3,6)<1 and b.readiness(6,6)>=b.readiness(5,6)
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


def test_trust_confidence_unlock_and_regularizer_not_exact_start_guarantee():
    b=ResponseBelief(tempered=True);b.anchor(125,100);planner=ABTrustRegionPlanner()
    bank,r=planner.bank(state(),b);assert r['uncertainty']==pytest.approx(1)
    assert any(a.price==30 for a in bank) and any(a.price>30 for a in bank)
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
    assert len(m['jobs'])==6084
    assert sum(j['arm']=='a_cap' for j in m['jobs'])==468
    for j in m['jobs']:assert (j['model']=='deterministic_buyer')==(j['arm'] in DETERMINISTIC_ARMS)
    queues=model_queues(m['jobs']);assert sum(len(list(v)) for v in queues.values())==6084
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
    assert sum(r['expected'] for r in data['results'])==6084
    assert all((r['model']=='deterministic_buyer')==(r['arm'] in DETERMINISTIC_ARMS) for r in data['results'])


def test_mechanism_gate_does_not_waive_a_failed_empirical_target(tmp_path):
    from experiments.slm_harness.fusion_audit import validate_offline_gate
    from experiments.slm_harness.data import atomic_json,source_hashes
    path=tmp_path/'audit.json';record=dict(git_commit='revision',source_hashes=source_hashes(),mechanism_gate_pass=False,tests=dict(passed=True,returncode=0))
    atomic_json(path,record)
    with pytest.raises(ValueError,match='mechanism gate failed'):validate_offline_gate(path,'revision')
    record['mechanism_gate_pass']=True;record['tests']['passed']=False;atomic_json(path,record)
    with pytest.raises(ValueError,match='test evidence'):validate_offline_gate(path,'revision')


def test_each_ab_arm_must_pass_dev16_not_only_pooled_mean():
    from experiments.slm_harness.pipeline import fusion_health
    records=[]
    for arm in FUSION_ARMS:
        for model in (['deterministic_buyer'] if arm in DETERMINISTIC_ARMS else ['buyer','buyer30']):
            traces=[dict(material_adjustment=True,proposal_called=True,proposal_parse_error=None,decision_source='skeleton')]
            records.append(dict(job=dict(arm=arm,model=model),episode=dict(reward=.3,framework_trace=traces)))
    assert fusion_health(records)['gate_pass']
    records[-1]['episode']['reward']=.29
    assert not fusion_health(records)['gate_pass']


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
    assert len(rows)==13 and sum(r['completed'] for r in rows)==26
    assert len(result['paired_intervals'])==13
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
