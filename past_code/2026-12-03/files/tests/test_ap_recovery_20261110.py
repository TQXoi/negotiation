import json
from pathlib import Path
import numpy as np
import pytest
from framework import ap_recovery_20261110 as new

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    return new.core.SellerModel(json.loads((ROOT/'configs/wrapup_focus_20261102/artifacts/seller_model_heldout_basic.json').read_text()))


def history():
    return [dict(round=t,role=role,content=f'### {role.upper()}_PRICE(${v:.2f}) ###'+(' MAKE_DEAL' if role=='buyer' and t else ''))
            for t,pair in enumerate([(75,120),(120,110),(110,100)]) for role,v in zip(['buyer','seller'],pair)]


def test_failures_reduce_probability_for_equal_and_nearby_offers(model):
    a=np.array([[100.]])
    for x in [100.,99.99,100.01]:
        p=new.acceptance(model,np.array([[x]]),a,np.array([[80.]]),3,180,history())
        assert 0<p.item()<model.p_agree(x,100,80,3)


def test_no_history_acceptance_matches_prior(model):
    x=np.array([[90.,100.,110.]])
    np.testing.assert_allclose(new.acceptance(model,x,100,80,3,180,[]),model.p_agree(x,100,80,3))


def test_counteroffer_failure_drift_is_continuous_at_exact_price():
    a=np.array([[100.]]);minimum=np.array([[80.]])
    equal=new.smooth_next_quote(a,a,minimum,.2,-.05,180)
    near=new.smooth_next_quote(a,a-.01,minimum,.2,-.05,180)
    assert abs(equal.item()-near.item())<.03
    assert equal.item()==pytest.approx(91.)


def test_extended_bank_contains_true_higher_offers_and_preserves_parent(model):
    post=model.prior();old=new.candidate_bank(180,150,3,110,100,20,history(),post,False)
    bank=new.candidate_bank(180,150,3,110,100,20,history(),post,True)
    n=len(old[0]);np.testing.assert_array_equal(bank[0][:n],old[0])
    assert bank[3][:n]==old[3]
    assert any(bank[0][i,0]>100 and not bank[1][i,0] and not bank[2][i] for i in range(n,len(bank[0])))
    assert np.max(bank[0][n:])<=150


def test_no_failure_no_new_candidates(model):
    bank=new.candidate_bank(180,150,3,80,100,20,[],model.prior(),True)
    assert not any(s.startswith('recovery') for s in bank[3])


def test_no_smooth_flag_reuses_parent_evaluator(model):
    h=history();bank=new.candidate_bank(180,150,18,110,100,20,h,model.prior(),False)
    info=new.parent.previous.feedback(h,150)
    a=new.evaluate(model,model.prior(),180,150,18,100,bank,info,h,False)
    b=new.parent.evaluate(model,model.prior(),180,150,18,100,bank,info,h)
    np.testing.assert_array_equal(a,b)


def test_scoring_and_last_round_prices_are_valid(model):
    h=history()
    for ask in [100,190]:
        d=new.decide(dict(id='all',smooth_response=True,recovery_bank=True),lambda *a:None,
                     model,model.prior(),180,150,19,110,ask,20,h)
        assert 0<=d['price']<=150 and np.isfinite(d['value'])
        assert new.core.NO_DEAL-1e-8<=d['value']<=100+1e-8


def test_private_metadata_does_not_affect_kernel(model):
    h=history();a=new.acceptance(model,100,100,80,3,180,h)
    for r in h:r.update(seller_min_price=99999,model_name='Llama',final_score=-999)
    np.testing.assert_array_equal(a,new.acceptance(model,100,100,80,3,180,h))
