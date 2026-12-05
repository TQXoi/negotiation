import pytest
from pydantic import ValidationError
from framework.marketplace.schema_recovery_20261114 import NormalizedBusinessAction


def test_text_accepts_empty_unused_order_but_preserves_selected_message():
    raw=dict(action_type='text',text_message=dict(type='text',content='No outdoor seating.',to_customer_id='c'),
             order_proposal_message=dict(items=[]))
    r=NormalizedBusinessAction.model_validate(raw)
    assert r.order_proposal_message is None
    assert r.text_message.content=='No outdoor seating.'
    assert raw['order_proposal_message']=={'items':[]}  # Do not mutate raw evidence.


def test_empty_active_order_remains_invalid():
    with pytest.raises(ValidationError):
        NormalizedBusinessAction.model_validate(dict(action_type='order_proposal',text_message=None,
            order_proposal_message=dict(id='p',items=[],total_price=0,to_customer_id='c')))


def test_missing_active_payload_remains_invalid():
    with pytest.raises(ValidationError):
        NormalizedBusinessAction.model_validate(dict(action_type='text',text_message=None))


def test_order_preserves_price_and_items():
    p=dict(id='p',items=[dict(id='i',item_name='food',quantity=1,unit_price=12)],total_price=12,to_customer_id='c')
    r=NormalizedBusinessAction.model_validate(dict(action_type='order_proposal',order_proposal_message=p,
                                                   text_message={'invalid':'unused'}))
    assert r.order_proposal_message.total_price==12
    assert r.order_proposal_message.items[0].item_name=='food'
    assert r.text_message is None
