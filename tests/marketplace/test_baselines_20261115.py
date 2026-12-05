import json
import pytest
from magentic_marketplace.marketplace.shared.models import Customer
from magentic_marketplace.marketplace.llm.config import BaseLLMConfig
from magentic_marketplace.marketplace.actions.messaging import OrderProposal, OrderItem
from framework.marketplace.baselines_20261115 import (
    BaselineCustomer, Continuation, ImaginedTurn, linear_cap, rollout_score,
)
from framework.marketplace.bpg_v1_nocost import SellerState


def make(tmp_path, mode):
    c = Customer(id='c', name='customer', request='food with parking',
                 menu_features={'food':10}, amenity_features=['parking'])
    a = BaselineCustomer(c, 'http://127.0.0.1:1', mode=mode,
        trace_path=tmp_path/'trace.jsonl', max_steps=24,
        llm_config=BaseLLMConfig(provider='openai', model='unused'))
    a.searched = True; a.conversation_step = 2; a._text_count = 0
    a.sellers = {s:SellerState(s, s, 'public description', .8) for s in ['s1', 's2']}
    return a


def test_schedule_uses_known_value_and_reaches_limit():
    assert linear_cap(20, 1) == 10
    assert linear_cap(20, 22) == 20
    assert linear_cap(20, 24) == 20


def test_catalogue_rejects_unverified_purchase_and_respects_budget(tmp_path):
    a = make(tmp_path, 'og_adapted')
    p = OrderProposal(id='p', items=[OrderItem(id='i', item_name='food', quantity=1, unit_price=8)], total_price=8)
    a.proposal_storage.add_proposal(p, 's1', 'c')
    assert not any(r['kind'] == 'buy' for r in a.catalogue())
    a.sellers['s1'].evidence['parking'] = dict(status='yes', quote='parking yes')
    assert any(r['kind'] == 'buy' for r in a.catalogue())
    a._text_count = 6
    assert not any(r['kind'] == 'ask' for r in a.catalogue())
    a.sellers['s1'].hidden_menu = {'private_cost': 3}
    assert 'private_cost' not in json.dumps(a.public_view(a.catalogue()))


def test_simulated_locked_payment_cannot_change():
    p = Continuation(trajectory=[ImaginedTurn(speaker='seller', text='confirm')],
        purchase_made=True, all_requirements_met=True, total_payment=8)
    assert rollout_score(p, 20, dict(kind='buy', price=8)) == 12
    with pytest.raises(ValueError):
        rollout_score(p, 20, dict(kind='buy', price=9))
    p.purchase_made = False
    with pytest.raises(ValueError):
        rollout_score(p, 20, dict(kind='ask'))


@pytest.mark.asyncio
async def test_os_simulations_do_not_send_messages_and_choose_best(tmp_path):
    a = make(tmp_path, 'os_adapted')
    calls = []
    async def generate(*, response_format, prompt, **kwargs):
        assert all(s.inquiries == 0 for s in a.sellers.values())
        calls.append(response_format.__name__)
        if response_format.__name__ == 'MarketplaceOSCandidate':
            sid = 's2' if len(calls) == 3 else 's1'
            return response_format(choice_id='ask:'+sid, strategy='compare', message='Please quote'), None
        locked = json.loads(prompt.split('LOCKED FIRST ACTION: ')[1])
        price = 5 if locked['locked']['seller_id'] == 's2' else 9
        return Continuation(trajectory=[ImaginedTurn(speaker='seller', text='Offer followed by purchase')],
            purchase_made=True, all_requirements_met=True, total_payment=price), None
    a.generate_struct = generate
    result = await a._generate_customer_action()
    assert len(calls) == 10
    assert result.messages.text_messages[0].to_business_id == 's2'
    assert a.sellers['s1'].inquiries == 0 and a.sellers['s2'].inquiries == 1
    assert not result.messages.pay_messages


@pytest.mark.asyncio
async def test_og_accepts_at_cap_without_narrator_repricing(tmp_path):
    a = make(tmp_path, 'og_adapted')
    a.sellers['s1'].evidence['parking'] = dict(status='yes', quote='parking yes')
    a.proposal_storage.add_proposal(OrderProposal(id='p',
        items=[OrderItem(id='i', item_name='food', quantity=1, unit_price=9)], total_price=9), 's1', 'c')
    result = await a._generate_customer_action()
    assert result.messages.pay_messages[0].proposal_message_id == 'p'
    assert not result.messages.text_messages
