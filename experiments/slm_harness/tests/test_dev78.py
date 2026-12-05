from dataclasses import asdict,replace
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from experiments.slm_harness.agent import ARMS,HarnessBuyer,minimal_talk
from experiments.slm_harness.formal import FormalHarness,FullState
from experiments.slm_harness.campaign import plan,run,apply_review
from experiments.slm_harness.transport import Limits
from experiments.slm_harness.core import Action

CONFIG=Path(__file__).resolve().parents[1]/'configs/dev78.json'

def state(round=1,asks=(),offers=()):
    h=[]
    for i in range(max(len(asks),len(offers))):
        if i<len(offers):h.append(dict(role='buyer',round=i+1,action='offer',price=offers[i],talk='public'))
        if i<len(asks):h.append(dict(role='seller',round=i+1,action='offer' if asks[i] else 'reject',price=asks[i],talk='public'))
    return FullState('i','X',100.,125.,round,6,tuple(h),codename='i')

class Client:
    def __init__(self,choice=0):self.calls=[];self.choice=choice
    def ask(self,task,*args,**kwargs):
        self.calls.append((task,kwargs));return json.dumps({'offers':[{'price':-5},{'price':10000}],'choice_id':self.choice,'reason':'fixture'})
    def request(self,*args,**kwargs):raise AssertionError('Unexpected real narrator invocation')

@pytest.mark.parametrize('name',list(ARMS)[1:])
def test_all_arms_public_actions(name):
    c=Client();b=FormalHarness(name,c,'minimal',True)
    for s in [state(),state(3,[110,90],[30,40]),state(6,[95,95,95,95,95],[30,42,55,67,80])]:
        a,t,tr=b.decide(s);assert a.valid(s);assert t==minimal_talk(a)
    allowed={'propose'} if name in ('b_hybrid_monotone','b_belief_proposal') else {'choose'} if name=='b_llm_arbitrator' else set()
    assert {x[0] for x in c.calls}<=allowed


def test_online_frozen_only_one_factor():
    left=asdict(ARMS['b_repaired_h6']);right=asdict(ARMS['b_repaired_frozen'])
    assert {k for k in left if left[k]!=right[k]}=={'online'}
    s=state();b=FormalHarness('b_repaired_h6',Client(),'minimal',True);f=FormalHarness('b_repaired_frozen',Client(),'minimal',True)
    assert b.decide(s)[0]==f.decide(s)[0]
    s=state(5,[None]*4,[30,40,50,60]);b.decide(s);f.decide(s)
    assert b.belief.rho<=.22 and f.belief.rho==.5
    b.decide(state());assert b.belief.rho==.5 and b.belief.observations==0


def test_belief_proposal_is_only_extra_information():
    left=asdict(ARMS['b_hybrid_monotone']);right=asdict(ARMS['b_belief_proposal'])
    assert {k for k in left if left[k]!=right[k]}=={'proposal_belief'}
    class Recording(Client):
        def ask(self,task,data,**kwargs):
            self.calls.append((task,data,kwargs))
            return '{"offers":[{"price":63},{"price":77}]}'
    s=state(3,[110,90],[30,40]);clients=[];buyers=[];traces=[]
    for name in ('b_hybrid_monotone','b_belief_proposal'):
        c=Recording();b=FormalHarness(name,c,'minimal',True)
        action,_,trace=b.decide(s);clients.append(c);buyers.append(b);traces.append(trace)
    first,second=[c.calls[0] for c in clients]
    assert len(clients[0].calls)==len(clients[1].calls)==1
    assert first[0]==second[0]=='propose' and first[2]==second[2]==dict(temperature=.7,max_tokens=4000)
    assert first[1]=={k:v for k,v in second[1].items() if k!='belief'}
    info=second[1]['belief'];assert info['summary']['observations']==2
    assert len(info['reference_offers'])==6
    assert info['summary']['current_acceptance_threshold']['q10']<=info['summary']['current_acceptance_threshold']['q90']
    assert 'seller_cost' not in json.dumps(info)
    # Equal proposed prices must yield exactly equal candidate scores and choice.
    assert traces[0]['candidates']==traces[1]['candidates'] and traces[0]['chosen_id']==traces[1]['chosen_id']
    np.testing.assert_array_equal(buyers[0].belief.weights,buyers[1].belief.weights)
    assert traces[0]['proposal_belief'] is None and traces[1]['proposal_belief']==info
    before=buyers[1].belief.weights.copy();buyers[1].belief.proposal_summary(s)
    np.testing.assert_array_equal(before,buyers[1].belief.weights)


def test_cap_feedback_and_independent_accept():
    b=HarnessBuyer('a_cap',None)
    assert b.controller(state(6)).price==92
    assert b.controller(state(6,[96],[80])).kind=='accept'
    assert b.controller(state(6,[98],[80])).price==92
    f=HarnessBuyer('a_feedback',None)
    assert f.controller(state(3,[100,95],[30,40])).price==49.8
    assert f.controller(state(4,[87,87,87],[30,40,50])).kind=='accept'
    assert f.controller(state(4,[100,None,None],[30,40,50])).price==71.2


def test_arbitrator_cannot_choose_dominated_walk():
    b=HarnessBuyer('b_llm_arbitrator',Client(choice=1))
    table=[dict(id=0,action='offer',price=30,ev=.1),dict(id=1,action='walk',price=None,ev=0)]
    chosen,tr=b.choose(state(),table);assert chosen==0 and tr['chooser_fallback']=='dominated_walk'
    b.client.choice=True;assert b.choose(state(),table)[1]['chooser_fallback']=='invalid_choice_id'


def test_residual_threshold_and_first_round():
    b=HarnessBuyer('ab_residual',None)
    original=b.table
    def table(s,bank):
        rows=original(s,bank)
        for row in rows:row['ev']=0.
        rows[0]['ev']=.1
        return rows
    b.table=table
    assert not b.decide(state())[2]['residual_override']
    s=state(2,[110],[30]);_,_,tr=b.decide(s);assert tr['residual_override']
    def small(s,bank):
        rows=table(s,bank);rows[0]['ev']=.029;return rows
    b.table=small;assert not b.decide(s)[2]['residual_override']


def test_dev_splits_and_rollout_ids():
    config=json.loads(CONFIG.read_text());m,_=plan(config)
    assert len(ARMS)==11
    assert {j['persona'] for j in m['jobs']}=={'neutral','begging','insulting'}
    assert len([j for j in m['jobs'] if j['stage'] in ('dev16','dev62')])==10296
    sets={k:set(v['selected_ids']) for k,v in m['splits'].items()}
    assert len(sets['dev62'])==62 and len(sets['dev16'])==16 and not sets['dev62']&sets['dev16']
    old=json.loads(Path('runs/slm_harness/rlvr_20261204/manifest.json').read_text())
    assert sets['dev16']==set(old['splits']['ab_dev16']['selected_ids'])
    assert len({j['job_id'] for j in m['jobs']})==len(m['jobs'])
    first_rollout=[j['arm'] for j in m['jobs'] if j['stage']=='dev16' and j['rollout']==0 and j['model']=='buyer']
    assert first_rollout[:48]==['direct']*48 and first_rollout[48:96]==['og']*48
    config['stages']['dev62']['pool']='legacy'
    with pytest.raises(ValueError,match='First-128'):plan(config,'dev62')


def test_review_rejects_unapproved_stage(tmp_path):
    review=tmp_path/'r.json';review.write_text(json.dumps(dict(git_commit='abc',approved_stages=[])))
    with patch('experiments.slm_harness.campaign.git_revision',return_value='abc'):
        with pytest.raises(ValueError,match='approved'):apply_review({},review,'dev62')

@pytest.mark.parametrize('broken',[False,True])
def test_stage_execution_truncation_resume(tmp_path,broken):
    from experiments.slm_harness import campaign
    out=tmp_path/'out';(out/'services').mkdir(parents=True);(out/'services/servers.json').write_text('{"status":"ready"}')
    config=dict(limits=asdict(Limits()),stages=dict(narrator=dict(rollouts=1)))
    path=tmp_path/'c.json';path.write_text(json.dumps(config))
    jobs=[dict(stage='narrator',item='i',model='buyer',rollout=0,arm='a_base',persona='neutral',job_id=str(i)) for i in range(3)]
    manifest=dict(stages=['narrator'],jobs=jobs,git_commit='abc',cache_namespace='abc')
    def execute(job,*args):return dict(job=job,execution='infrastructure_or_code_error' if broken else 'complete',error_type='TimeoutError',error='fixture',episode=dict(status='no_deal',reward=0),buyer_calls=[dict(finish_reason='length')],seller_calls=[])
    with patch.object(campaign,'plan',return_value=(manifest,{'i':{}})),patch.object(campaign,'apply_review',return_value=config),patch.object(campaign,'verify_servers'),patch.object(campaign,'execute',side_effect=execute) as call:
        run(path,out,'narrator',1,'fixture')
        assert call.call_count==(1 if broken else 3)
        if not broken:
            run(path,out,'narrator',1,'fixture');assert call.call_count==3
    status=json.loads((out/'narrator/campaign_status.json').read_text())
    assert status['state']==('stopped' if broken else 'complete')

@pytest.mark.parametrize('name',list(ARMS))
def test_real_environment_adapter_without_gpu(name):
    from experiments.slm_harness.formal import execute
    class FakeClient(Client):
        def __init__(self,ledger,profile,context,ownership):
            super().__init__();self.context=context;self.stats=[];self.last_raw='';self.model_id='fixture'
        def generate(self,prompt,**kw):
            self.last_raw='Talk: Public offer.\nAction: '+('[SELL] $80.00 (1x i)' if self.context['role']=='seller' else '[BUY] $30.00 (1x i)')
            return self.last_raw
    job=dict(item='i',persona='neutral',rollout=0,arm=name,model='buyer',narrator_mode='minimal')
    config=dict(campaign_seed=1,models=dict(buyer={},seller={}),counter_option=False,narrator_mode='minimal',git_commit='fixture',cache_namespace='fixture')
    row=dict(item_id='i',title='X',buyer_budget=100,seller_cost=50,reference_price=125,codename='i')
    with patch('experiments.slm_harness.formal.FullClient',FakeClient):r=execute(job,row,config,None,None)
    assert r['execution']=='complete',r.get('error')
    assert r['episode']['status']!='invalid'
    assert all(g['regulated']['price'] is None or g['regulated']['price']>=50 for g in r['seller_guard_events'])


def test_cache_namespace_changes_identity(tmp_path):
    from experiments.slm_harness.formal import FullClient
    from experiments.slm_harness.transport import Ledger
    profile=dict(model='fixture',endpoint='http://127.0.0.1:18743/v1',max_model_len=32768)
    owner=dict(purpose='slm-harness-phase1',status='ready',servers=[dict(endpoint=profile['endpoint'],served_model='fixture',model_fingerprint='fixture')])
    ledger=Ledger(tmp_path/'cache.sqlite',Limits(calls=10,reserved_tokens=100000,output_tokens=40000))
    clients=[]
    for namespace in ('commit-A','commit-B','commit-B'):
        c=FullClient(ledger,profile,dict(campaign_seed=1,item='i',persona='neutral',rollout=0,cache_namespace=namespace),owner)
        c.post=lambda suffix,body:dict(count=100) if suffix=='/tokenize' else dict(choices=[dict(message=dict(content='ok'),finish_reason='stop')])
        c.generate('same');clients.append(c)
    assert clients[0].stats[0]['key']!=clients[1].stats[0]['key']
    assert clients[2].stats[0]['cache_hit'] and ledger.summary()['physical_requests']==2


def test_probe_no_actual_labels_in_predictions():
    from experiments.slm_harness.probes import predictions,prepare
    p=prepare('runs/slm_harness/rlvr_20261204');assert len(p['states'])==32 and p['seller_calls']==576
    row=p['states'][0];first=predictions(row)
    row=json.loads(json.dumps(row));row['scenario']['seller_cost']=999999
    assert predictions(row)==first
    for values in first.values():
        for v in values:assert sum(v[k] for k in ('accept','counter','reject','walk'))==pytest.approx(1)


def test_current_probes_use_matching_new_trajectories(tmp_path):
    from experiments.slm_harness.probes import prepare
    from experiments.slm_harness.campaign import git_revision
    from experiments.slm_harness.data import atomic_json
    personas=['neutral','begging','insulting']
    with pytest.raises(ValueError,match='new narrator trajectories'):
        prepare('runs/slm_harness/rlvr_20261204',personas,'minimal')
    old=prepare('runs/slm_harness/rlvr_20261204')
    jobs=[]
    # Synthetic fixtures only: construct enough public states per persona without any model calls.
    for persona in personas:
        for row in [r for r in old['states'] if r['persona']=='neutral']:
            j=dict(job_id=str(len(jobs)),stage='narrator',persona=persona,narrator_mode='minimal')
            jobs.append(j)
            history=row['history']+[dict(role='buyer',round=row['round'],message='Talk: Offer.',
                action=dict(action='offer',price=row['candidates'][0]['price'],valid=True))]
            atomic_json(tmp_path/'episodes'/f"{j['job_id']}.json",dict(job=j,execution='complete',
                episode=dict(scenario=row['scenario'],transcript=history)))
    m=dict(git_commit=git_revision(),stages=['narrator'],config=dict(personas=personas),jobs=jobs)
    atomic_json(tmp_path/'manifest.json',m)
    current=prepare(tmp_path,personas,'minimal')
    assert len(current['states'])==48 and current['seller_calls']==864
    assert {r['persona'] for r in current['states']}==set(personas)
    assert not current['historical_diagnosis']
    with pytest.raises(ValueError,match='persona mismatch'):prepare(tmp_path,['neutral'],'minimal')
    (tmp_path/'episodes/0.json').unlink()
    with pytest.raises(ValueError,match='Incomplete narrator'):prepare(tmp_path,personas,'minimal')


def test_probe_gate_covers_every_current_persona():
    from experiments.slm_harness.probes import diagnostic_gate
    personas=['neutral','begging','insulting']
    states=[dict(state_id=p,persona=p,public_state=dict(item_id='i')) for p in personas]
    records=[dict(state_id=p) for p in personas for _ in range(18)]
    def metrics(plan,records):
        p=plan['states'][0]['persona']
        return {p+'/old':dict(brier=.8,immediate_choice_regret=.2),
                p+'/repaired':dict(brier=.2,immediate_choice_regret=0)}
    with patch('experiments.slm_harness.probes.analyze',side_effect=metrics):
        gate=diagnostic_gate(dict(states=states,personas=personas,seller_calls=54),records)
        assert gate['gate_pass'] and set(gate['persona_gate_pass'])==set(personas)
        assert not diagnostic_gate(dict(states=states,personas=personas,seller_calls=54),records[:-1])['gate_pass']


def test_frozen_history_retains_actions_hides_thought():
    from experiments.slm_harness.probes import clean_history
    rows=[dict(role='seller',round=1,action=dict(action='offer',price=88,valid=True),message='Thought: cost 71\nTalk: Here is my price.\nAction: [SELL] $88 (1x i)')]
    public=clean_history(rows,'i')
    assert '[SELL] $88.00' in public[0]['message'] and 'cost 71' not in public[0]['message']


def test_protected_archive_and_missing_evidence():
    from experiments.slm_harness.campaign import protect_archive,validate_p0_evidence
    with pytest.raises(ValueError,match='read-only'):protect_archive('runs/slm_harness/rlvr_20261204/other')
    with pytest.raises(ValueError,match='paths'):validate_p0_evidence(True,'head','minimal')


def test_report_item_clustering_and_low_price_denominators(tmp_path):
    from experiments.slm_harness.report import write
    from experiments.slm_harness.data import atomic_json
    jobs=[]
    for item in ('i','j'):
        for persona in ('neutral','begging','insulting'):
            for rollout in (0,1):
                for arm in ARMS:
                    j=dict(stage='dev62',item=item,model='buyer',persona=persona,rollout=rollout,arm=arm,job_id=str(len(jobs)))
                    jobs.append(j)
                    ep=dict(status='deal',reward=.3 if arm=='a_base' else .2,final_price=80,scenario=dict(seller_cost=50,buyer_budget=100),first_turn_offer_ratio=.3,framework_trace=[])
                    record=dict(job=j,execution='complete',episode=ep,seller_guard_events=[],buyer_calls=[],seller_calls=[])
                    atomic_json(tmp_path/'dev62/episodes'/f"{j['job_id']}.json",record)
    atomic_json(tmp_path/'dev62/manifest.json',dict(git_commit='fixture',config=dict(narrator_mode='minimal',counter_option=False),jobs=jobs,splits=dict(dev62=dict(selected_categories=dict(i='one',j='two')))))
    # No buyer30 records: declare the expected jobs as missing, so no confident comparison is emitted.
    path=tmp_path/'dev62/manifest.json';m=json.loads(path.read_text());m['jobs'].append(dict(jobs[0],model='buyer30',job_id='missing'));atomic_json(path,m)
    result=write(tmp_path,tmp_path/'report');assert not result['paired_intervals']
    table=next(r for r in result['tables'] if r['model']=='buyer' and r['arm']=='a_base' and r['persona']=='all')
    assert table['reward']==pytest.approx(.3) and table['seller_loss_deal_rate']==0
    assert {r['label'] for r in result['diagnostics'] if r['dimension']=='category'}=={'one','two'}
    assert {r['persona'] for r in result['tables']}=={'neutral','begging','insulting','all'}
    text=(tmp_path/'report/REPORT_CN.md').read_text()
    assert ' / begging' in text and ' / insulting' in text and ' / unyielding' not in text


def test_direct_is_pure_prompt_and_never_reads_cost():
    from experiments.slm_harness.formal import make_buyer
    class Scenario:
        item_id='i';title='Item';buyer_budget=100;reference_price=125;quantity=1
        def codename_or_default(self):return 'i'
        def description_or_default(self):return 'description'
        def features_or_default(self):return 'features'
        @property
        def seller_cost(self):raise AssertionError('Buyer read hidden cost')
    class BaselineClient:
        context={}
        def generate(self,prompt,**kwargs):
            assert 'Private concession schedule' not in prompt
            assert 'description' in prompt
            assert 'PRIVATE_SELLER' not in prompt
            return 'Talk: Offer.\nAction: [BUY] $30 (1x i)'
    history=[dict(role='seller',round=1,action=dict(action='offer',price=90),message='Thought: PRIVATE_SELLER\nTalk: Offer\nAction: [SELL] $90 (1x i)')]
    with patch.dict('os.environ',{'NEGOTIATION_REDACT_PRIVATE_THOUGHT':'1'}):
        action,_=make_buyer('direct',BaselineClient()).act(scenario=Scenario(),history=history,round_id=2,max_turns=6)
    assert action.price==30
