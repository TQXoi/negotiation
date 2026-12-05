import json
from pathlib import Path
import sys

import numpy as np
import pytest
from framework import ap_iterative_20261109 as new
from framework import ap_research_20261103 as old

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    return old.core.SellerModel(json.loads((ROOT/'configs/wrapup_focus_20261102/artifacts/seller_model_heldout_basic.json').read_text()))


def history(prices, accept_rounds=()):
    out=[]
    for r,(x,s) in enumerate(prices):
        out += [dict(round=r,role='buyer',content=f'### BUYER_PRICE(${x:.2f}) ###'+(' MAKE_DEAL' if r in accept_rounds else '')),
                dict(round=r,role='seller',content=f'### SELLER_PRICE(${s:.2f}) ###')]
    return out


def base(*args,**kwargs):return dict(action='ACCEPT',price=float(args[7]),value=60.)


def test_public_equal_price_failures_lower_predicted_confirmation(model):
    h=history([(75,120),(120,130),(130,140)],(1,2))
    info=new.feedback(h,150)
    _,p=new.response_estimates(model,info,180,3)
    assert len(info['failed'])==2 and p==pytest.approx(model.p_equal/2)
    assert info['latest_failed_price']==130


def test_reconfirmation_keeps_failed_price_and_does_not_chase_raise(model):
    h=history([(75,120),(120,130)],(1,))
    d=new.decide(dict(id='repair',reconfirm=True),base,model,model.prior(),180,150,2,120,130,20,h)
    assert d['action']=='OFFER' and d['price']==120
    assert d['failed_confirmations']==1


def test_lower_counter_is_not_failed_confirmation_repair():
    info=new.feedback(history([(75,120),(120,110)],(1,)),150)
    assert not info['latest_failed']


def test_guard_rejects_early_expensive_acceptance_and_stays_in_budget(model):
    d=new.decide(dict(id='guard',guard_rounds=4),base,model,model.prior(),180,150,1,75,120,20,history([(75,120)]))
    assert d['guard_applied'] and d['action']=='OFFER'
    assert 0 <= d['price'] <= 150*(.5+.5/19)+.011


def test_guard_does_not_remove_affordable_ask_or_last_round(model):
    for t,ask in [(1,76),(19,120)]:
        d=new.decide(dict(id='guard',guard_rounds=4),base,model,model.prior(),180,150,t,75,ask,20,history([(75,ask)]))
        assert not d['guard_applied'] and d['price']<=150


def test_no_override_matches_parent_candidate_evaluation(model):
    bank=old.candidate_bank(180,150,17,90,120,20,True)
    values=old.evaluate_bank(model,model.prior(),180,150,17,120,bank)
    d=new.decide(dict(id='identity'),base,model,model.prior(),180,150,17,90,120,20,history([(75,120)]))
    assert d['value']==pytest.approx(float(max(values)))


def test_response_worlds_finite_at_last_round_and_price_above_budget(model):
    for t,ask in [(19,180),(18,120)]:
        bank=old.candidate_bank(180,150,t,90,ask,20,True)
        values=new.evaluate(model,model.prior(),180,150,t,ask,bank,new.feedback(history([(75,ask)]),150))
        assert values.shape==(len(bank[0]),) and np.isfinite(values).all()
        assert np.max(values)<=100+1e-8 and np.min(values)>=old.core.NO_DEAL-1e-8


def test_price_increases_remain_negative_concession_evidence(model):
    m=old.core.R_GRID*180
    info=new.feedback(history([(75,120),(80,135),(85,145)]),150)
    rate,_=new.response_estimates(model,info,180,8)
    assert np.mean(rate[m<90])<0


def test_freeze_refuses_changed_parameter_version(tmp_path,monkeypatch):
    sys.path.insert(0,str(ROOT/'tools'))
    import run_ap_iterative_20261109 as runner
    p=tmp_path/'config.json';runner.immutable(p,{'id':'a'})
    with pytest.raises(AssertionError):runner.immutable(p,{'id':'b'})


def test_feedback_does_not_depend_on_hidden_labels():
    h=history([(75,120),(80,110)])
    a=new.feedback(h,150)
    # Extra simulator labels must have no influence on public feedback parsing.
    for item in h:item['seller_min_price']=999999
    assert new.feedback(h,150)==a
