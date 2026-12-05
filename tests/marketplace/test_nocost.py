import pytest
from framework.marketplace.bpg_v0 import inquiry_gain as old_gain
from framework.marketplace.bpg_v1_nocost import StructuredCustomer, SellerState, inquiry_gain
from magentic_marketplace.marketplace.shared.models import Customer
from magentic_marketplace.marketplace.llm.config import BaseLLMConfig


def test_unknown_requirements_not_automatically_uneconomic():
    s=SellerState('s','Seller','Mexican restaurant',1.)
    req=['Enchiladas','Tres Leches','Carne Asada','Large Groups','Onsite Parking']
    assert old_gain(s,req,36.47,0)<0
    assert inquiry_gain(s,req,36.47,0)>0
    # No extra optimism beyond removal of the artificial query charge.
    assert inquiry_gain(s,req,36.47,0)-old_gain(s,req,36.47,0)==pytest.approx(.04*36.47)


@pytest.mark.asyncio
async def test_complex_request_gets_an_initial_inquiry(tmp_path):
    c=Customer(id='c',name='Customer',request='three items and two amenities',
        menu_features={'Enchiladas':13.49,'Tres Leches':6.99,'Carne Asada':15.99},
        amenity_features=['Large Groups','Onsite Parking'])
    a=StructuredCustomer(c,'http://127.0.0.1:1',mode='bpg_nocost',trace_path=tmp_path/'trace.jsonl',
        max_steps=24,llm_config=BaseLLMConfig(provider='openai',model='unused'))
    a.searched=True;a.conversation_step=2
    a.sellers={'s':SellerState('s','Seller','Mexican restaurant',1.)}
    action=await a._generate_customer_action()
    assert action.action_type=='send_messages'
    assert len(action.messages.text_messages)==1
    assert action.messages.pay_messages==[]
