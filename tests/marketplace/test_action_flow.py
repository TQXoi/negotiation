import pytest
from magentic_marketplace.marketplace.shared.models import Customer
from magentic_marketplace.marketplace.llm.config import BaseLLMConfig
from magentic_marketplace.marketplace.actions.messaging import OrderProposal, OrderItem
from framework.marketplace.bpg_v0 import StructuredCustomer, SellerState


def agent(tmp_path):
    customer=Customer(id='c',name='Customer',request='food with parking',
                      menu_features={'food':10},amenity_features=['parking'])
    result=StructuredCustomer(customer,'http://127.0.0.1:1',
        llm_config=BaseLLMConfig(provider='openai',model='unused'),
        mode='bpg',trace_path=tmp_path/'trace.jsonl',max_steps=24)
    result.searched=True
    result.conversation_step=22
    return result


@pytest.mark.asyncio
async def test_pay_verified_option_not_cheaper_unverified(tmp_path):
    a=agent(tmp_path)
    for id,price,evidence in [('cheap',5,{}),('safe',9,{'parking':dict(status='yes',quote='Parking yes')})]:
        a.sellers[id]=SellerState(id,id,'public',.8,evidence=evidence)
        proposal=OrderProposal(id=id,items=[OrderItem(id='item',item_name='food',quantity=1,unit_price=price)],total_price=price)
        a.proposal_storage.add_proposal(proposal,id,'c')
    action=await a._generate_customer_action()
    assert action.action_type=='send_messages'
    assert action.messages.pay_messages[0].proposal_message_id=='safe'
    a.completed_transactions=['safe']
    assert (await a._generate_customer_action()).action_type=='end_transaction'


@pytest.mark.asyncio
async def test_no_verified_offer_does_not_spend(tmp_path):
    a=agent(tmp_path)
    a.sellers['bad']=SellerState('bad','Bad','parking',.8,
        evidence={'parking':dict(status='no',quote='No parking')})
    assert (await a._generate_customer_action()).action_type=='end_transaction'
