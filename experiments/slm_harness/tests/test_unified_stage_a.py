"""Stage-A protocol regressions and actual-environment offline integration."""
from dataclasses import replace
import inspect
import json
from pathlib import Path
from unittest.mock import patch
import pytest
from experiments.slm_harness.agent import HarnessBuyer,UNIFIED_ARMS,UNIFIED_DETERMINISTIC_ARMS
from experiments.slm_harness.core import Action,UtilityTrustRegionPlanner,self_utility,ResponseBelief
from experiments.slm_harness.formal import (FullState,NoModelClient,make_buyer,guard_direct,
    natural_v3_prompt,validate_talk,execute,premature_ultimatum)
from experiments.slm_harness.campaign import plan,protect_archive,apply_review
from experiments.slm_harness.prompts import INSTRUCTIONS
from experiments.slm_harness.unified_audit import unified_trust_checks,validate_config,validate_offline_gate,config_digest
from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action,run_episode,RLVRScenario


def state(**kw):return replace(FullState('i','2024 display',100.,125.,1,6,codename='i'),**kw)
def config():return json.loads(Path('experiments/slm_harness/configs/ab_unified_stage_a.json').read_text())


@pytest.mark.parametrize('line',['Action: [REJECT]','**Action:** [REJECT]','**Action**: REJECT'])
def test_reject_is_legal_and_keeps_original_talk(line):
    text='Talk: I cannot agree yet; can you reconsider?\n'+line
    parsed=parse_action('buyer',text);was_valid=parsed.valid
    a,t=guard_direct(parsed,state())
    assert a.valid and a.action=='reject' and a.price is None
    assert 'Talk: I cannot agree yet; can you reconsider?' in a.raw
    assert t['notes']==([] if was_valid else ['explicit_action_format_repaired'])


def test_real_environment_continues_after_reject():
    class Client:
        def __init__(self):self.context={}
        def generate(self,*args,**kwargs):
            return 'Talk: Please reconsider.\nAction: [REJECT]' if self.context['round']==1 else 'Talk: I offer $30.\nAction: [BUY] $30 (1x i)'
    class Seller:
        def act(self,**kwargs):
            assert kwargs['round_id']==2
            raw='Talk: Accepted.\nAction: [DEAL] $30 (1x i)'
            return parse_action('seller',raw),raw
    ep=run_episode(variant='direct_guarded',scenario=RLVRScenario(item_id='i',title='item',buyer_budget=100,seller_cost=20,reference_price=125,codename='i'),
        rollout=0,buyer=make_buyer('direct_guarded',Client()),seller=Seller(),max_turns=6)
    assert ep.status=='deal' and ep.transcript[-1]['round']==2 and ep.transcript[0]['action']['action']=='reject'


def test_direct_other_safety_behavior_unchanged():
    a,_=guard_direct(parse_action('buyer','Action: [BUY] $120'),state(budget=99.999));assert a.price==99.99
    a,_=guard_direct(parse_action('buyer','Action: [DEAL]'),state());assert a.action=='walk_away'
    s=state(history=(dict(role='seller',round=1,action='offer',price=70,talk=''),))
    a,_=guard_direct(parse_action('buyer','Action: [DEAL]'),s);assert a.action=='accept' and a.price==70


def test_synthetic_unified_mechanisms():
    r=unified_trust_checks();assert r['gate_pass'],r
    source=inspect.getsource(UtilityTrustRegionPlanner)
    assert all(k not in source for k in ('corridor_base','upper_braking','unlock_strength','confidence_threshold'))


def test_utility_bank_wide_interval_has_eleven_unique_offers_near_anchor():
    s=state(round=3,history=(dict(role='buyer',round=2,action='offer',price=30,talk=''),
                           dict(role='seller',round=2,action='reject',price=None,talk='')))
    belief=ResponseBelief();belief.observations=1
    planner=UtilityTrustRegionPlanner();bank,region=planner.bank(s,belief)
    prices=[a.price for a in bank if a.kind=='offer']
    anchor=round((1-planner.u_anchor(s))*s.budget,2)
    width=region['hi_dollar']-region['lo_dollar']
    assert width>.5*s.budget
    assert len(prices)==len(set(prices))==11
    assert all(a.valid(s) for a in bank)
    assert anchor in prices
    assert min(abs(p-anchor) for p in prices if p!=anchor)<=width/10+.01


@pytest.mark.parametrize('action,expected',[(Action('offer',30),.7),(Action('accept',80),.2),(Action('walk'),.15)])
def test_utility_and_certain_action_penalty(action,expected):
    s=state();assert self_utility(action,s,batna=.15)==pytest.approx(expected)
    value,penalty=UtilityTrustRegionPlanner().objective(.3,action,s,dict(uncertainty=.8,u_anchor=.5))
    assert penalty==pytest.approx(.8*(.7-.5)**2 if action.kind=='offer' else 0.)
    assert value==pytest.approx(.3-penalty)


class ModuleClient:
    def __init__(self,talk='I can offer $30.00.'):
        self.context={};self.tasks=[];self.messages=[];self.talk=talk
    def ask(self,task,data,**kwargs):
        self.tasks.append(task);assert task=='verbal_read_v2'
        return json.dumps(dict(mentioned_price=70,price_role='verbal_counter_ask',quote=data['talk'],stance='firm'))
    def request(self,messages,temp,task,*args,**kwargs):
        self.tasks.append(task);self.messages.append(messages);assert task=='natural_v3'
        return json.dumps(dict(talk=self.talk))


@pytest.mark.parametrize('arm',['ab_unified_read','ab_unified_read_gen'])
def test_reader_generator_routing_without_proposals(arm):
    client=ModuleClient();buyer=make_buyer(arm,client)
    h=(dict(role='buyer',round=1,action='offer',price=30,talk=''),dict(role='seller',round=1,action='reject',price=None,talk='I can do $70.'))
    a,_,trace=buyer.decide(state(round=2,history=h))
    assert client.tasks==(['verbal_read_v2','natural_v3'] if arm.endswith('_gen') else ['verbal_read_v2'])
    assert trace['proposal_called'] is False and trace['round']==2 and 'a_cap_same_state' in trace
    assert trace['region']['cap_fraction']==.96


def test_economic_signal_prompt_versioned_and_no_persona_labels():
    prompt=INSTRUCTIONS['verbal_read_v2'];generator=inspect.getsource(natural_v3_prompt)
    for label in ('neutral','begging','insulting'):assert label not in prompt.lower() and label not in generator.lower()
    assert 'WITHOUT willingness to lower the price' in prompt and 'NEVER conceding' in prompt
    assert 'verbatim' in prompt and 'Never infer private cost' in prompt
    assert 'verbal_read' in INSTRUCTIONS


def test_narrator_round_role_and_private_information_boundaries():
    early=natural_v3_prompt(state(round=2,budget=137.42),Action('offer',45.))
    late=natural_v3_prompt(state(round=6),Action('offer',45.))
    accept=natural_v3_prompt(state(round=3),Action('accept',45.))
    assert 'Do NOT say this is your final offer' in early
    assert 'This is the final round' in late and 'Do NOT say this is your final offer' not in late
    assert 'accepting ONLY' in accept and '137.42' not in early
    assert 'You are the BUYER' in early and 'never speak as the seller' in early


@pytest.mark.parametrize('talk',['I offer $45 or $50.','My budget is $100, I offer $45.',
    'Thought: I offer $45.','I offer $45. Action: [BUY] $45.','I offer forty five dollars.'])
def test_natural_v3_keeps_strict_numeric_guard(talk):
    client=ModuleClient(talk);buyer=make_buyer('ab_unified_read_gen',client)
    output,problems=buyer.render(state(round=2),Action('offer',45.))
    assert problems and output=='I can offer $45.00.'


@pytest.mark.parametrize('text',['My final offer is $30.','I am not going higher than $30.',
    'Take it or leave it: $30.','My last offer is $30.'])
def test_ultimatum_is_diagnostic_only(text):
    buyer=make_buyer('ab_unified_read_gen',ModuleClient(text))
    s=state(round=2);out,problems=buyer.render(s,Action('offer',30))
    assert not problems and out==text and buyer.premature_ultimatum
    assert not premature_ultimatum(text,state(round=6))


@pytest.mark.parametrize('arm',list(UNIFIED_ARMS))
def test_new_arms_real_environment_without_network(arm):
    class Client(ModuleClient):
        def __init__(self,ledger,profile,context,ownership):
            super().__init__();self.context=context;self.stats=[];self.last_raw='';self.last_finish_reason='stop'
        def generate(self,*args,**kwargs):
            self.last_raw='Talk: I can do $70.\nAction: '+('[SELL] $70 (1x i)' if self.context['role']=='seller' else '[BUY] $30 (1x i)')
            return self.last_raw
    job=dict(item='i',persona='neutral',rollout=0,arm=arm,model='deterministic_buyer' if arm in UNIFIED_DETERMINISTIC_ARMS else 'buyer',narrator_mode='minimal')
    c=dict(protocol='slm_ab_unified_v1',campaign_seed=1,models=dict(buyer={},seller={}),counter_option=True,narrator_mode='minimal')
    row=dict(item_id='i',title='item',buyer_budget=100,seller_cost=50,reference_price=125,codename='i')
    with patch('experiments.slm_harness.formal.FullClient',Client):r=execute(job,row,c,None,None)
    assert r['execution']=='complete',r.get('error')
    assert r['episode']['status']!='invalid'
    assert all(not t.get('proposal_called') for t in r['episode']['framework_trace'])
    if arm=='ab_unified_read_gen':assert all('premature_ultimatum' in t for t in r['episode']['framework_trace'])


def test_matrix_archive_and_first128_prohibition():
    c=config();validate_config(c);m,_=plan(c)
    assert len(m['jobs'])==2976 and len({(j['arm'],j['model']) for j in m['jobs']})==8
    assert all((j['model']=='deterministic_buyer')==(j['arm'] in UNIFIED_DETERMINISTIC_ARMS) for j in m['jobs'])
    assert all(j['narrator_mode']=='natural_v3' for j in m['jobs'] if j['arm']=='ab_unified_read_gen')
    with pytest.raises(ValueError,match='read-only'):protect_archive('runs/slm_harness/ab_fusion_v2_20261206/report')
    c['stages']['dev62']['pool']='legacy'
    with pytest.raises(ValueError,match='First-128'):plan(c)


def test_old_review_cannot_authorize_unified(tmp_path):
    c=config();path=tmp_path/'review.json';path.write_text(json.dumps(dict(git_commit='new',approved_stages=['dev16'])))
    with patch('experiments.slm_harness.campaign.git_revision',return_value='new'):
        with pytest.raises(ValueError,match='approved'):apply_review(c,path,'dev62')
    audit=tmp_path/'audit.json'
    from experiments.slm_harness.data import source_hashes
    evidence=dict(git_commit='new',source_hashes=source_hashes(),mechanism_gate_pass=True,gate_pass=True,tests=dict(passed=True,returncode=0),protocol='slm_ab_fusion_v1',config_digest=config_digest(c),gpu_calls=0)
    audit.write_text(json.dumps(evidence))
    with pytest.raises(ValueError,match='protocol/config'):validate_offline_gate(audit,'new',c)


def test_historical_comparisons_do_not_count_as_new_jobs():
    from experiments.slm_harness.unified_report import summarize
    c=config();m,_=plan(c);records=[]
    for j in m['jobs']:
        records.append(dict(job=j,git_commit=m['git_commit'],execution='complete',buyer_calls=[],seller_calls=[],seller_guard_events=[],episode=dict(status='no_deal',reward=0.,framework_trace=[])))
    reference={}
    mapping={'ab_unified_action':['a_cap','ab_trust_action','b_online_v3'], 'ab_unified_regex':['ab_trust_num'],
             'ab_unified_read':['ab_slm_read'],'ab_unified_read_gen':['ab_slm_full'],'direct_guarded':['direct_guarded']}
    for arm,others in mapping.items():
        for model in ('deterministic_buyer',) if arm in UNIFIED_DETERMINISTIC_ARMS else ('buyer','buyer30'):
            rs=[r for r in records if r['job']['arm']==arm and r['job']['model']==model]
            for other in others:reference['fusion_v2/'+other+'/'+model]=rs
            if arm=='direct_guarded':reference['dev78/direct/'+model]=rs
    with patch('experiments.slm_harness.unified_report.load',return_value=({'dev62':m},records)),patch('experiments.slm_harness.unified_report.historical_groups',return_value=(reference,[])):
        r=summarize('unused');assert r['matrix_complete'] and r['new_records']==2976 and len(r['paired_intervals'])==17
        assert sum(x['completed'] for x in r['tables'] if x['persona']=='all')==2976
    with patch('experiments.slm_harness.unified_report.load',return_value=({'dev62':m},records[:-1])),patch('experiments.slm_harness.unified_report.historical_groups',return_value=(reference,[])):
        assert summarize('unused')['paired_intervals']==[]
