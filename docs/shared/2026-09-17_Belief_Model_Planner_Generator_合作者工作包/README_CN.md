# Belief Model–Planner–Generator 合作者工作包

本目录把方法报告、关键源码、训练和评估入口、测试以及审计证据放在一起。

推荐阅读顺序：

1. REPORT_CN.md：完整方法与实验报告。
2. CODE_MAP_CN.md：按 Belief Model、Planner、Generator 阅读代码。
3. snapshot/framework/：共享核心。
4. snapshot 下四个 benchmark 目录：环境适配。
5. snapshot/Simple_Env/tools/ 与 snapshot/experiments/：训练入口。
6. snapshot/tests/ 与 snapshot/Simple_Env/tests/：关键行为测试。
7. snapshot/docs/：结果和 claim 边界。

SOURCE_MANIFEST.tsv 记录源路径、职责、大小和 SHA256。WORKTREE_STATE.txt
记录构建时 commit 与工作区状态。本目录是阅读快照，后续修改仍应在主源码中完成。

工作包不包含 credentials、模型权重、原始 model calls、完整 trajectories 或 checkpoints，
也不是独立安装包；实际运行仍应使用主仓库和 benchmark 依赖环境。
