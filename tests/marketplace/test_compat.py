from magentic_marketplace.marketplace.agents.proposal_storage import OrderProposalStorage
from magentic_marketplace.marketplace.actions.messaging import OrderProposal, OrderItem
from framework.marketplace.compat import install_unique_proposal_counter


def test_unique_ids_do_not_overwrite_prior_proposal():
    install_unique_proposal_counter()
    store=OrderProposalStorage()
    for price in [10,12]:
        id='b_c_'+str(store.customer_proposal_counts.get('c',0)+1)
        p=OrderProposal(id=id,items=[OrderItem(id='item',item_name='food',quantity=1,unit_price=price)],total_price=price)
        store.add_proposal(p,'b','c')
    assert list(store.proposals)==['b_c_1','b_c_2']
    assert store.proposals['b_c_1'].proposal.total_price==10
    assert store.proposals['b_c_2'].proposal.total_price==12
    store.add_proposal(p,'b','c')
    assert store.customer_proposal_counts['c']==2
