"""Narrow, shared upstream compatibility fixes, disclosed for all methods."""


def install_unique_proposal_counter():
    """Upstream reads this counter for IDs but never updates it when storing.

    Preserve original data and behavior except advancing the per-customer count
    on a new proposal. Re-adding the same proposal does not consume another ID.
    """
    from magentic_marketplace.marketplace.agents.proposal_storage import OrderProposalStorage
    if getattr(OrderProposalStorage, '_bpg_unique_counter', False):
        return
    original=OrderProposalStorage.add_proposal

    def add(self, proposal, business_id, customer_id):
        is_new=proposal.id not in self.proposals
        result=original(self, proposal, business_id, customer_id)
        if is_new:
            self.customer_proposal_counts[customer_id]=self.customer_proposal_counts.get(customer_id,0)+1
        return result

    OrderProposalStorage.add_proposal=add
    OrderProposalStorage._bpg_unique_counter=True
