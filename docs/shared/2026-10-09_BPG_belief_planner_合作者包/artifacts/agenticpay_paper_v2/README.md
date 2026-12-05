AgenticPay paper-version seller model v2 (2026-10-03).
Response dynamics (agreement, concession sizes, asks/agreements below the minimum) refitted with
tools/fit_agenticpay_seller_model.py on the v1 sources (native_14b_traced, bpg_v0_14b) plus the
2026-10-03 joint belief-planner runs (runs/agenticpay_paper/joint/*_rep*/traces), leave-one-scenario-group-out.
The prior over m/L is copied from agenticpay_paper_v1 (same held-out group): the joint runs repeat the same
56 tasks 8 times and would otherwise dominate the prior.
