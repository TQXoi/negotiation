# bpg_latest_clean — reading copy of the code the latest campaign actually ran

Created 2026-11-21. This is a **byte-identical copy** (see `SOURCES.sha256`) of the files
that `runs/ap_action_repair_20261120/` really executed, pulled out of the 48 framework
modules and 187 tools in the main tree. Nothing in the main tree was moved or edited.

**Do not launch campaigns from here.** It is not a runnable root: `framework/__init__.py`
imports the old universal engine (`engine.py`, `belief.py`, `planner.py`, …), which is not
copied because the latest AgenticPay chain never calls it. The frozen originals, whose
hashes are in the campaign manifest, stay at their original paths.

## Read in this order (about 1,100 lines of real logic)

| # | File | What it is |
|---|---|---|
| 1 | `framework/bpg/agenticpay_paper.py` | Official score formula (`official_buyer_score`), price parsing, `thread_pairs`, `R_GRID`, narrator prompt. Also the September fitted `SellerModel` / `posterior` / `plan`, which the latest arms do **not** use. |
| 2 | `framework/bpg/agenticpay_baselines.py` | `view` (what the buyer may see), `normalize` (cent projection, exact-ask accept), `render`. Also OG-adapted, OS-adapted, Direct. |
| 3 | `framework/ap_og_residual_20261111_r1.py` | `og_offer`, `action`, shared `narrate`. Every arm goes through these three. |
| 4 | `framework/ap_research_20261103.py` | `public_adapter`: per-seller routing. In sequential tasks it always picks the lowest ask, which in practice is always seller 1. |
| 5 | `framework/ap_refinement_20261104.py` | `confirmation`: the "repeat exactly this amount" sentence appended to every accept. |
| 6 | `framework/ap_belief_adaptive_20261111.py` | `belief`: 126 floors × 5 concession rates × 2 styles, plus agree counts. |
| 7 | `framework/ap_information_ablation_20261119.py` | `action_candidates` (og / slower / faster / protected_offer) and `evaluate_actions` (first action locked, OG afterwards). This is r1's evaluator. |
| 8 | `framework/ap_action_repair_20261120.py` | **Latest policy.** `choose` for `og`, `legacy`, `semantic` (r1), `response` (r2); `response_belief`, `response_candidates`, `response_values`; `install`. |
| 9 | `framework/ap_request_cache_20261111.py` | Full-request cache; makes repeated OG controls byte-identical. |
| 10 | `framework/ap_counterfactual_20261119.py` | Prefix replay + locked first action + OG continuation, for the fixed-state diagnostics. |

Imported but not on the decision path: `framework/ap_public_portfolio_20261110.py`
(only `infer`, used by the old residual arm) and `framework/bpg/agenticpay_joint.py`
(September joint multi-seller planner, unused since).

## Runner chain

`tools/run_ap_action_repair_20261120.py` (campaign controller: freeze, smoke, diagnostics,
development, conditional confirmation) → per batch
`tools/agenticpay_action_repair_repro_20261120.py` (19 lines: patches the child process to
install the cache and the versioned policy) → `tools/agenticpay_baseline_repro.py`
(seeds, usage audit) → `tools/agenticpay_paper_repro.py` (spawns one official task per
subprocess, patches the model API, writes traces).

The controller also imports a chain of older `run_ap_*` controllers for shared helpers;
only `run_ap_information_20261119.py` is copied here. `resume_*` are the two one-off
infrastructure repairs; `summarize_*` and `diagnose_*` are read-only analysis.

## One buyer turn, end to end

official env calls `BuyerAgent.respond` → `public_adapter` picks the seller thread →
`view` strips private fields → `choose(config, dialogue, budget, round, horizon)` returns
`{action, price, policy, candidates…}` → `narrate` has the LLM write ≤80 words at
temperature 0 and the code attaches `### BUYER_PRICE($x) ###` (+ `MAKE_DEAL` and the
confirmation sentence on accept) → appended to `decisions.jsonl`.

## analysis_20261121/

Read-only scripts behind the numbers in
`docs/shared/2026-11-21_BPG_codebase_analysis_and_proposal_EN.md`. They only read
`runs/ap_action_repair_20261120/development/`. Run from inside that folder:

- `load.py` — loads all 336 development episodes with their decision logs.
- `resp.py` — seller reaction to accept / above-ask / below-ask buyer moves, per arm.
- `show.py` — round-by-round trace, e.g. `python3 show.py unseen_seller,og,0,Task3`
  (seller, arm, seed index 0/1, task).

## Newer than this copy

The 2026-11-21 closure-control version was written after this copy was made and lives
only at its canonical paths: `framework/ap_closure_control_20261121.py`,
`tools/agenticpay_closure_control_repro_20261121.py`,
`tools/inventory_closure_triggers_20261121.py`,
`tests/test_ap_closure_control_20261121.py`. It reuses items 1–5 and 7 of the table
above (OG rule, narrator, adapter, confirmation) and none of the belief or evaluator code.
