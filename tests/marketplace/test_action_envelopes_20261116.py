import pytest
from openai.lib._parsing._completions import type_to_response_format_param
from framework.marketplace.action_envelopes_20261116 import CustomerEnvelope, BusinessEnvelope


@pytest.mark.parametrize('messages', [None, {'text_messages':[], 'pay_messages':[]}])
def test_decoding_schema_rejects_empty_send(messages):
    data = dict(action_type='send_messages', reason='request proposal', messages=messages)
    schema = type_to_response_format_param(CustomerEnvelope)['json_schema']['schema']
    assert schema['$defs']['TextPayload']['properties']['text_messages']['minItems'] == 1
    assert schema['$defs']['PayPayload']['properties']['pay_messages']['minItems'] == 1
    with pytest.raises(ValueError):
        CustomerEnvelope.model_validate(data)


def test_valid_payment_preserves_exact_recipient_and_id():
    data = dict(action_type='send_messages', reason='accept', messages={
        'text_messages':[], 'pay_messages':[dict(to_business_id='s',proposal_message_id='p')]})
    wire = CustomerEnvelope.model_validate(data)
    action = wire.to_action()
    assert action.messages.pay_messages[0].model_dump() == wire.root.messages.pay_messages[0].model_dump()
    assert action.messages.pay_messages[0].proposal_message_id == 'p'
    assert action.messages.pay_messages[0].to_business_id == 's'


def test_seller_empty_order_rejected_but_text_unchanged():
    bad = dict(action_type='order_proposal', order_proposal_message=dict(
        to_customer_id='c', id='p', items=[], total_price=0))
    with pytest.raises(ValueError):
        BusinessEnvelope.model_validate(bad)
    good = dict(action_type='text',text_message=dict(to_customer_id='c',content='No parking'))
    wire = BusinessEnvelope.model_validate(good)
    assert wire.to_action().text_message.content == 'No parking'
    assert wire.to_action().order_proposal_message is None


def test_search_requires_query_and_positive_page():
    schema = type_to_response_format_param(CustomerEnvelope)['json_schema']['schema']
    assert schema['$defs']['SearchAction']['properties']['search_query']['minLength'] == 1
    with pytest.raises(ValueError):
        CustomerEnvelope.model_validate(dict(
            action_type='search_businesses',reason='search',search_query='',search_page=0))
