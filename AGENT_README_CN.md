# 后续 agent 交接

先读根目录 [外部审查交接报告 PDF](report.pdf) 和 [可检索 Markdown](docs/reviewer/REPORT_CN.md)。它们从背景到当前代码、结果与门禁说明整个项目；更细的历史环境实现见 [总指南](docs/code_guide/README_CN.md)。

主 Git 仓库为 `/work5/qixint/negotiation_final`，当前分支 `feat/ab-trust-region`。交接报告的代码快照为 `8890c7f`。旧 Dev78 十一臂已完成（归档标签 `archive/dev78-20261206`）；新 AB-TrustRegion 八臂只有代码与离线检查，尚无新整局结果，接受率校准门禁仍失败。未来审查以实际 HEAD、diff、manifest 和批准的阶段为准，PDF 不是自动运行许可。

当前主线读 `experiments/slm_harness/` 和 `docs/slm_harness/ab_trust_region/PLAN_CN.md`。根目录 pytest 默认不覆盖 Harness，须显式运行 `python -m pytest experiments/slm_harness/tests -q`。交接汇总与可重建图文的来源见 [docs/reviewer](docs/reviewer/README_CN.md)。

开发时改外层源目录，`active_code/` 是生成副本；不要同时改两份。当前入口清单为 `tools/maintenance/active_seeds.json`，保留依赖原因见 `docs/code_guide/curation_plan.json`。不要自动执行旧批量 launcher 或假定本机端口属于本项目。前沿模型原 smoke 的 24 次总预算不能通过重置 ledger 继续使用。当前机制开关 pilot 不等于已完成严格的 −B/−P/−G 模块消融。
