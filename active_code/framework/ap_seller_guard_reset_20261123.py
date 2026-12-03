"""Per-negotiation reset for the 2026-11-22 seller guard (family extension of 2026-11-23).

framework/ap_seller_guard_20261122.py remembers the seller's last valid ask on
the seller object (`_guard_last_valid`) and uses it as the replacement when a
later ask is below the minimum. In every task run so far a seller negotiates
exactly once, so that memory never crossed negotiations.

only_multi_products/Task1 negotiates two products in a row with the SAME seller
object (env.reset(..., clear_history=False) re-initializes the seller for the
second product). Without a reset, a below-minimum ask for the running shoes
could be replaced by the last valid ask for the jacket. This module clears the
memory whenever the official environment (re)initializes a seller, i.e. at the
start of every negotiation. For single-negotiation tasks it changes nothing:
initialize runs once, before the seller's first reply.

The guard module itself is not edited (its hash is part of completed manifests).
"""


def install(sa):
    """sa: agenticpay.agents.seller_agent, inside the task's child process."""
    inner = sa.SellerAgent.initialize

    def initialize(self, *args, **kwargs):
        self._guard_last_valid = None
        return inner(self, *args, **kwargs)
    sa.SellerAgent.initialize = initialize
