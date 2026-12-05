# Third-party components and datasets

| Component | Upstream | License / note |
|---|---|---|
| NegotiationArena | https://github.com/vinid/negotiationarena | See `NegotiationArena/ATTRIBUTION.md` and upstream files. |
| AgenticPay | https://github.com/SafeRL-Lab/AgenticPay | MIT; cloned locally by the bootstrap script and not vendored here. |
| CaSiNo | https://github.com/kushalchawla/CaSiNo | Dataset and upstream materials are CC BY 4.0; attribution/license retained in `CaSiNo_Env/`. |

The adapters, belief models, planners, experiment harnesses, and research reports in
this repository are project additions. Upstream names do not imply endorsement.

## 2026-12-03 curated source distribution

`active_code/external_upstreams/AgenticPay` and `active_code/external_upstreams/magentic-marketplace` contain selected tracked source files from the exact upstream commits recorded in `docs/code_guide/upstreams.json`. Both upstreams use the MIT License; each copy retains its original LICENSE. No model credentials, raw traces, or model weights are included. Magentic Marketplace upstream: https://github.com/microsoft/multi-agent-marketplace .

ANL, ANL agents (including RUFL), NegMAS, and AgoraBench are referenced by exact revisions and fetched separately. This distribution includes our own ANL adapter under `ANL_Env/`, not the full official dependency trees. AgoraBench's inspected checkout did not include a license file, so its source is not redistributed here. See the fixed revision manifest and Chinese reading guide for retrieval and scope.
