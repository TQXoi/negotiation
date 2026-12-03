from types import SimpleNamespace as NS
from framework.marketplace.bpg_v0 import (
    SellerState, EvidenceRead, update_evidence, feasible_proposal, inquiry_gain, public_search_rows,
)
from magentic_marketplace.marketplace.actions.messaging import OrderProposal, OrderItem


def test_hidden_catalog_not_visible():
    b=NS(id='b', business=NS(name='name', description='public', rating=.8,
                           menu_features={'secret':999}, amenity_features={'hidden':True}, min_price_factor=.2))
    assert public_search_rows(NS(businesses=[b]))==[dict(id='b',name='name',description='public',rating=.8)]


def test_invented_evidence_and_other_requirements_rejected():
    s=SellerState('b','name','public',.8)
    read=EvidenceRead.model_validate(dict(evidence=[
        dict(requirement='parking',status='yes',quote='parking available'),
        dict(requirement='delivery',status='yes',quote='Delivery yes')]))
    update_evidence(s,read,['parking'],'Delivery yes')
    assert s.evidence=={}


def test_amenities_must_be_confirmed_and_price_consistent():
    s=SellerState('b','name','parking',.8)
    p=OrderProposal(id='p',items=[OrderItem(id='1',item_name='food',quantity=1,unit_price=10)],total_price=10)
    assert not feasible_proposal(p,s,['food'],['parking'],20)
    s.evidence['parking']=dict(status='yes',quote='parking yes')
    assert feasible_proposal(p,s,['food'],['parking'],20)
    assert not feasible_proposal(p.model_copy(update={'total_price':8}),s,['food'],['parking'],20)
    assert not feasible_proposal(p,s,['food'],['parking'],9)


def test_value_of_information_depends_on_incumbent_and_evidence():
    s=SellerState('b','name','food parking',.8)
    assert inquiry_gain(s,['food','parking'],10,0)>inquiry_gain(s,['food','parking'],10,18)
    s.evidence['parking']=dict(status='no',quote='no parking')
    assert inquiry_gain(s,['food','parking'],10,0)<0
