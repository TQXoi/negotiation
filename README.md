# BPG Negotiation Research Code

Belief–Planner–Generator 谈判研究：各环境实现、baseline、当前 BPG 版本与实验入口。

**首次接手先读 [完整交接报告 report.pdf](report.pdf) 或 [Markdown 正文](docs/reviewer/REPORT_CN.md)。** 报告覆盖研究 story、各环境、历史和当前实验、待测方案以及 reviewer 工作流。细读代码再看 [中文代码阅读与修改指南](docs/code_guide/README_CN.md)。

- [SimpleEnv 的 Z3 / F3 / L3 分别怎么实现](docs/code_guide/SIMPLEENV_CN.md)
- [AgenticPay、Arena、CaSiNo、ANL、Marketplace、Agora 对照地图](docs/code_guide/ENVIRONMENTS_CN.md)
- [运行、修改、依赖与离线验证](docs/code_guide/DEVELOPMENT_CN.md)
- [目录整理、归档和恢复说明](docs/code_guide/ARCHIVE_CN.md)
- [完整背景与实验报告（Markdown）](docs/reports/2026-11-30_bpg_complete_report/BPG谈判框架_背景方法实验与研究问题_CN.md)
- [完整图文报告（PDF）](docs/reports/2026-11-30_bpg_complete_report/BPG谈判框架_完整图文报告_CN.pdf)

`Simple_Env/`、`AgenticPay_Env/`、`CaSiNo_Env/`、`NegotiationArena/`、`ANL_Env/` 保持原 import 路径；共用组件在 `framework/`，当前实验入口在 `tools/`，离线测试在 `tests/`。历史冗余源码已归档到 Git 标签 `archive/dev16-rlvr-20261204` 并从工作区移除；运行结果、数据与权重保留原路径。

当前 SLM Harness 主线在 `experiments/slm_harness/`，分支 `feat/ab-trust-region`。旧 Dev78 十一臂已完成；12月6日审阅后的新 AB-TrustRegion 八臂已通过离线复验，尚未开始整局实验，等待审阅放行。先读 [新设计与审核计划](docs/slm_harness/ab_trust_region/PLAN_CN.md) 和 [新版离线报告](docs/reports/2026-12-06_ab_trust_region_dev78/REPORT_CN.md)。根 `report.pdf` 保留 `8890c7f` 的背景交接快照，具体新实现以本次修订为准。

本地主 Git 根目录为 `/work5/qixint/negotiation_final`；`active_code/` 是旧生成的发布副本，当前审查应针对外层主仓库。远端配置本身不保证 GitHub 已包含最新研究分支。Git 不包含模型权重、账号、全部数据或原始调用日志；固定上游源码/依赖和缺失实验数据的范围详见指南。

本次 2026-12-03 整理不改变研究结论、不新增模型实验。Z3 仍使用强模型 prior 与手工 concession；ANL 不包含自然语言 G；Agora 正式实验尚未完成。不要把所有环境统称为同一个已验证的模型。
