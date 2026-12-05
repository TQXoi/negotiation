"""Posterior-temperature sweep for the belief DP.

Iteration 7 measured, in the redacted setting on dev64 (64 scenarios each):

    V14   temperature 1.0   reward 0.5443   dealMI 0.767   barg 0.7573   walk 25.0%
    V14t  temperature 0.5   reward 0.5878   dealMI 0.867   barg 0.7234   walk 17.2%

so widening the posterior traded 0.034 of bargained ratio for 0.100 of deal rate
and scored +0.0434 [-0.0566, +0.1512] net.  The direction matches the prediction
that the DP's weakness is belief mis-specification rather than the planning
objective -- a planner that prices exactly the risk its posterior describes is
only as good as that posterior, and the probe is occasionally confidently wrong.

These two variants bracket 0.5 so the trade-off can be located rather than
assumed: if 0.3 keeps improving the deal rate the posterior is still too narrow,
and if 0.7 is better than 0.5 the optimum is closer to ordinary Bayes.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

from Simple_Env.buyer.belief_search_buyer import BeliefDPBuyer


class _Tempered(BeliefDPBuyer):
    TEMPERATURE: float = 1.0

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if not os.environ.get("NEGOTIATION_SEARCH_JSON"):
            self.config = replace(self.config, temperature=self.TEMPERATURE)
        self.variant = self.variant_name


class BeliefDPT03Buyer(_Tempered):
    TEMPERATURE = 0.3
    variant_name = "universal_framework_v14t03_belief_dp"


class BeliefDPT07Buyer(_Tempered):
    TEMPERATURE = 0.7
    variant_name = "universal_framework_v14t07_belief_dp"
