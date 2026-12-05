# BPG Negotiation Research Code

Belief–Planner–Generator 谈判研究：各环境实现、baseline、当前 BPG 版本与实验入口。

**从 [中文代码阅读与修改指南](docs/code_guide/README_CN.md) 开始。**

- [SimpleEnv 的 Z3 / F3 / L3 分别怎么实现](docs/code_guide/SIMPLEENV_CN.md)
- [AgenticPay、Arena、CaSiNo、ANL、Marketplace、Agora 对照地图](docs/code_guide/ENVIRONMENTS_CN.md)
- [运行、修改、依赖与离线验证](docs/code_guide/DEVELOPMENT_CN.md)
- [目录整理、归档和恢复说明](docs/code_guide/ARCHIVE_CN.md)
- [完整背景与实验报告（Markdown）](docs/reports/2026-11-30_bpg_complete_report/BPG谈判框架_背景方法实验与研究问题_CN.md)
- [完整图文报告（PDF）](docs/reports/2026-11-30_bpg_complete_report/BPG谈判框架_完整图文报告_CN.pdf)

`Simple_Env/`、`AgenticPay_Env/`、`CaSiNo_Env/`、`NegotiationArena/`、`ANL_Env/` 保持原 import 路径；共用组件在 `framework/`，当前实验入口在 `tools/`，离线测试在 `tests/`。历史冗余源码已归档到 Git 标签 `archive/dev16-rlvr-20261204` 并从工作区移除；运行结果、数据与权重保留原路径。

当前 SLM Harness 重构入口：[代码与审核指南](docs/slm_harness/REVIEW_CN.md)。新实验尚未启动。

本地 `active_code/` 是由这些源目录生成的发布副本。若你已位于 GitHub 下载的 `active_code/` 内，这里就是可直接修改的源码根目录；不用寻找另一个同名子目录。发布副本不包含本地历史归档、模型权重、账号或原始调用日志。固定上游源码/依赖和缺失实验数据的范围详见指南。

本次 2026-12-03 整理不改变研究结论、不新增模型实验。Z3 仍使用强模型 prior 与手工 concession；ANL 不包含自然语言 G；Agora 正式实验尚未完成。不要把所有环境统称为同一个已验证的模型。
