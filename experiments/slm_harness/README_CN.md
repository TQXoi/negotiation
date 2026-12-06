> 当前待审阅版本：`feat/ab-trust-region`。新的八方案、13 个模型/数值槽位及代码阅读指南见 [AB-TrustRegion 计划](../../docs/slm_harness/ab_trust_region/PLAN_CN.md)，离线结果见 [审阅报告](../../docs/reports/2026-12-06_ab_trust_region_dev78/REPORT_CN.md)。旧 Dev78 十一方案冻结在 `archive/dev78-20261206`；下文历史阶段说明不构成新实验授权。新入口 `python -m experiments.slm_harness.pipeline --stage offline`，新配置 `configs/ab_fusion.json`。当前接受率门禁未通过，尚未启动新对局。

# SLM Harness：P0 与 Dev62/78 代码入口

当前状态：**用户已授权加入 B-belief-proposal 并完整测试十一种方案。实时进度见新跑场 pipeline_status.json；最后再根据轨迹选择架构。**

完整需求原文：[P0_DEV78_TASK.md](../../docs/slm_harness/P0_DEV78_TASK.md)。实现细节、边界选择和审核入口：[REVIEW_CN.md](../../docs/slm_harness/REVIEW_CN.md)。Dev16 精确源码保存在 Git 标签 `archive/dev16-rlvr-20261204`；旧配置和旧方法通过 Git 恢复，不复制出日期版 Python 文件。

当前卖方为 **neutral / begging / insulting**，不包含 unyielding；各方案、两种买方模型均在同样三种性格下配对评估。Narrator 与 Planner 各 288 局。旧性格结果保留为历史记录。

探针默认从 `OUT/narrator` 读取当前提交、已完整完成的真实轨迹，仅选择审核确定的话术模式，每种性格按早/中/晚 6/5/5 取 16 状态。当前无轨迹时，离线命令仅显示待准备状态与 864 次调用计划；不复用或重标旧 unyielding 轨迹。每种性格的 Brier 与即时 regret 改善区间均单独报告，不预设其 counter/reject 大小顺序。样本不足、执行/完整性错误时暂停；预测改善不显著不排除主评测。

## 阅读顺序

1. `core.py`：PublicState / Action → offer_bounds / structured_candidates → ResponseBelief.observe / score。
2. `agent.py`：十一臂 ARMS 与三个 P0 对照 → controller → bank / table / choose → decide。
3. `formal.py`：完整公开输入 FullState → Narrator 提取与动作锁 → FormalHarness / Direct adapter → AuditedSeller / execute。
4. `campaign.py`：Git / 审核与 P0 门禁 → plan → 单阶段 run 与断点续跑。
5. `probes.py`：冻结公开状态选取、从 Git 读取旧模型、三种性格共 48 状态、864 次独立卖方响应、配对诊断。
6. `report.py`：Dev62 主表、Dev78 汇总、成本带/类别、商品聚类区间、Markdown/PDF。

`data.py` 管理既定数据切分和 manifest；`transport.py` 管理请求缓存、预算与服务所有权；`serve.py` 仅启动专属空闲 GPU 服务；`monitor.py` 保留实时指标与每小时报告功能。`casino.py` 是独立的多议题历史适配器，不参与本轮十一臂矩阵。

## 无模型调用的命令

在仓库根目录执行，推荐 Python：`/work5/qixint/miniconda3/envs/research/bin/python`。

```bash
python -m pytest -q experiments/slm_harness/tests
python -m experiments.slm_harness.narrator_replay --out /tmp/narrator_replay.json
python -m experiments.slm_harness.probes
python -m experiments.slm_harness --stage narrator
python -m experiments.slm_harness --stage planner
python -m experiments.slm_harness --stage dev16 --rollouts 2
python -m experiments.slm_harness --stage dev62 --rollouts 2
```

最后两条仅打印计划：2,112 + 8,184 = 10,296 局。没有 `--execute` 就不启动实验。`--rollouts 1` 执行首轮；首轮全部完成、完整性核查通过后，`--rollouts 2` 只补跑第二轮。manifest 始终包含两轮完整任务，不因续跑改变。

## 审核之后的运行方式（本次不执行）

审核决定保存为 Git 忽略的 `local_artifacts/dev78_review.json`，模板见 `docs/slm_harness/review.example.json`。它绑定 `git rev-parse HEAD` 和允许启动的阶段。最初只批准 `narrator`；根据结果锁定唯一 Narrator 后批准 `planner` / `probes`；P0 数据完整后再执行 `dev16` / `dev62`。目前尚未选定话术模式和 counter_option。

```bash
# 先由人工检查当时 GPU 占用；X,Y,Z 是三张专属空闲卡，不是固定编号。
python -m experiments.slm_harness.serve --stage narrator --gpus X,Y,Z --review local_artifacts/dev78_review.json --execute
# 服务 ready 后，在另一终端执行同一阶段。
python -m experiments.slm_harness --stage narrator --review local_artifacts/dev78_review.json --execute
# 后续探针单独显式执行。
python -m experiments.slm_harness.probes --review local_artifacts/dev78_review.json --execute
# 开发扩测先执行第 1 个 rollout，审核后才执行 --rollouts 2。
python -m experiments.slm_harness --stage dev62 --rollouts 1 --review local_artifacts/dev78_review.json --execute
```

输出根目录为 `runs/slm_harness/dev78_20261205/`，各阶段有独立子目录与不可变 manifest；请求缓存包含 Git 提交及协议配置命名空间。全局 `STOP` 或阶段内 `STOP` 会停止继续提交新任务。响应输出触顶仍保留并评分，不因此停止；基础设施失败、成本不变量破坏仍停止。

服务在 campaign 结束时默认释放；只有明确留下 `KEEP_SERVICES` 才复用本项目服务。探针命令不自动终止共享专属服务，完成后由服务终端正常 Ctrl-C 释放。每次启动都会检查 GPU 空闲、PID 所有权、启动时间与模型指纹，绝不接入他人 9B。

监控单一阶段：

```bash
python -m experiments.slm_harness.monitor --out runs/slm_harness/dev78_20261205/dev62 --watch
```

完成后生成报告：

```bash
PYTHONPATH=/tmp/bpg_pdf_deps_20261203 python -m experiments.slm_harness.report --pdf
```

报告运行环境需 numpy、matplotlib、markdown-it-py、WeasyPrint、PyMuPDF 及中文字体。没有实验记录时直接报错，不生成伪结果。历史报告仍是此前 Dev16 的真实结果，不被重构覆盖。

## 已授权的连续执行入口

```bash
python -m experiments.slm_harness.pipeline --gpus 4,0,2 --execute
```

GPU 编号仅为本次空闲检查后的选择，启动时再次核验：4=9B 买方、0=30B 卖方、2=30B 买方。十一臂包含新增 `b_belief_proposal`；其与 `b_hybrid_monotone` 只差提议输入的 belief 信息。脚本将当前 clean HEAD 与用户授权落盘，执行 P0 后按预先声明的开发集规则选择共享 Narrator / counter_option，再完成所有主臂两次 rollout，最终选择留给结果和轨迹审阅。详细规则见 REVIEW_CN.md 最后一节。

全局观测：`runs/slm_harness/dev78_20261205/dashboard/index.html` 或 loopback `http://127.0.0.1:18746`。主日志为 `pipeline.log`，状态为 `pipeline_status.json`，停止下一轮任务可创建根目录 `STOP` 文件。旧 `rlvr_20261204` 不写入。
