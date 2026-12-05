import json
from pathlib import Path
import numpy as np
import pytest
from framework import ap_llama_repair_20261110 as repair

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    return repair.core.SellerModel(json.loads((ROOT/'configs/wrapup_focus_20261102/artifacts/seller_model_heldout_basic.json').read_text()))


def history(prices):
    return [dict(round=t,role=role,content=f'### {role.upper()}_PRICE(${price:.2f}) ###')
            for t,pair in enumerate(prices) for role,price in zip(['buyer','seller'],pair)]


def test_protocol_feedback_does_not_require_make_deal():
    h=history([(75,120),(120,110),(110,100)])
    assert len(repair.public_failures(h))==2
    a,b=repair.failed_quote_shifts(h,180)
    assert a<0 and b==0


def test_quote_increase_and_decrease_have_signed_scenarios():
    for direction in [-1,1]:
        h=history([(75,120),(120,120+direction*10),(120+direction*10,120+direction*20)])
        shifts=repair.failed_quote_shifts(h,180)
        assert direction*np.mean(shifts)>0


def test_bargaining_counteroffers_do_not_trigger_anchor(model):
    h=history([(75,120),(80,110),(90,100)])
    assert not repair.public_failures(h)
    a,_=repair.anchored_posterior(model,180,h)
    b,_=repair.old.softened_posterior(model,180,h)
    np.testing.assert_allclose(a,b,rtol=0,atol=0)


def test_repeated_failed_confirmation_preserves_minimum_uncertainty(model):
    h=history([(75,120),(120,110),(110,100),(100,90),(90,80),(80,70),(70,60)])
    a,_=repair.anchored_posterior(model,180,h)
    b,_=repair.old.softened_posterior(model,180,h)
    grid=repair.core.R_GRID*180
    assert a[grid>80].sum()>b[grid>80].sum()
    assert a.sum()==pytest.approx(1.) and np.isfinite(a).all() and (a>=0).all()


def test_hidden_fields_and_seller_names_do_not_change_estimates(model):
    h=history([(75,120),(120,110),(110,100)])
    a,_=repair.anchored_posterior(model,180,h)
    shifts=repair.failed_quote_shifts(h,180)
    for item in h: item.update(seller_min_price=1e20,seller_model='arbitrary',outcome='success')
    b,_=repair.anchored_posterior(model,180,h)
    np.testing.assert_array_equal(a,b)
    assert shifts==repair.failed_quote_shifts(h,180)


def test_without_failed_matches_evaluator_equals_parent(model):
    h=history([(75,120),(80,110)])
    bank=repair.old.candidate_bank(180,150,17,80,110,20,True)
    info=repair.previous.feedback(h,150)
    a=repair.evaluate(model,model.prior(),180,150,17,110,bank,info,h)
    b=repair.previous.evaluate(model,model.prior(),180,150,17,110,bank,info)
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)


def test_failed_acceptance_moves_next_quote_and_changes_value(model):
    h=history([(75,120),(120,110),(110,100)])
    bank=repair.old.candidate_bank(180,150,18,110,100,20,True)
    info=repair.previous.feedback(h,150)
    a=repair.evaluate(model,model.prior(),180,150,18,100,bank,info,h)
    b=repair.previous.evaluate(model,model.prior(),180,150,18,100,bank,info)
    assert not np.allclose(a,b)
    assert np.isfinite(a).all() and a.max()<=100+1e-8 and a.min()>=repair.core.NO_DEAL-1e-8


@pytest.mark.parametrize('ask',[100,190])
def test_terminal_decision_has_legal_price_and_finite_value(model,ask):
    h=history([(75,120),(120,ask)])
    base=lambda *a,**kw: dict(action='OFFER',price=100.,value=0.)
    d=repair.decide(dict(id='combined',anchor_belief=True,failed_quote_transition=True),base,
                    model,model.prior(),180,150,19,120,ask,20,h)
    assert 0<=d['price']<=150 and np.isfinite(d['value'])
    if ask>150: assert d['action']=='OFFER'
