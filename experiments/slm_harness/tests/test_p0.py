from dataclasses import replace
import numpy as np
import pytest
from experiments.slm_harness.core import Action,ResponseBelief,structured_candidates,merge_proposals,offer_bounds
from experiments.slm_harness.formal import FullState,extract_talk,validate_talk


def state(**kw):return replace(FullState('i','item',100.,125.,1,6,codename='i'),**kw)

@pytest.mark.parametrize('raw',['Sentences: "I offer $30.00."','Sentence: I offer $30.00.','Talk: I offer $30.00.','{"talk":"I offer $30.00."}','I offer $30.00.','Thought: private\nTalk: I offer $30.00.\nAction: [BUY] $70','"I offer $30.00."\nAction: [BUY] $70'])
def test_narrator_formats(raw):
    talk,bad=validate_talk(extract_talk(raw),Action('offer',30),state());assert not bad;assert 'Thought' not in talk

@pytest.mark.parametrize('raw',['I offer $31.00.','I offer $30; my budget is $100.','I offer $30 and add $1.','I offer 30, or 45.','[REJECT] I offer $30.','I offer $30; add twenty dollars.','Sounds fair.','I offer $30 and add $2e2.','I offer $30 and add $unknown.'])
def test_action_lock(raw):
    talk,bad=validate_talk(extract_talk(raw),Action('offer',30),state());assert bad
    assert not validate_talk(talk,Action('offer',30),state())[1]


def test_rho_reset_frozen_and_normalization():
    b=ResponseBelief();b.anchor(125,100);f=ResponseBelief(online=False);f.anchor(125,100);initial=f.weights.copy()
    for r in range(1,5):
        for obj in (b,f):obj.observe(30,{'action':'reject'},r,6,100,30)
    assert b.rho<=.22;assert f.rho==.5;assert np.array_equal(f.weights,initial)
    fresh=ResponseBelief();assert fresh.rho==.5 and fresh.observations==0
    for obj in (b,f):
        p=obj.predict(Action('offer',60),state(round=5));assert abs(sum(p[k] for k in ('accept','counter','reject','walk'))-1)<1e-12
    assert np.isfinite(b.weights).all()


def test_patience_learns_nonwalk_and_anchor_once():
    b=ResponseBelief();b.anchor(125,100);before=b.summary()['patience_multiplier'];weights=b.weights.copy()
    b.anchor(20,100);assert np.array_equal(weights,b.weights)
    b.observe(30,{'action':'reject'},5,6,100,30)
    assert b.summary()['patience_multiplier']<before

@pytest.mark.parametrize('last,ask',[(None,None),(40,90),(93,94),(94,95),(91,91.50)])
def test_all_candidates_share_bounds(last,ask):
    h=[]
    if last is not None:h.append(dict(role='buyer',action='offer',price=last,round=1,talk=''))
    if ask is not None:h.append(dict(role='seller',action='offer',price=ask,round=1,talk=''))
    s=state(history=tuple(h),round=2 if h else 1);lo,hi=offer_bounds(s)
    for bank in (structured_candidates(s),merge_proposals(s,[{'price':-20},{'price':999}])[0]):
        assert len({x.key() for x in bank})==len(bank)
        assert all(x.valid(s) for x in bank)
        assert all(lo-1e-8<=x.price<=hi+1e-8 for x in bank if x.kind=='offer')


def test_planner_myopic_and_no_oracle_max():
    s=state();a=Action('offer',30);b=ResponseBelief();b.anchor(s.reference,s.budget)
    assert b.score(a,s,1,False)==pytest.approx(b.predict(a,s)['accept']*.7)
    assert 0<=b.score(a,s,6,False)<=b.score(a,s,6,True)<=1
    assert b.score(a,s,6,False)>b.score(a,s,1,False)
