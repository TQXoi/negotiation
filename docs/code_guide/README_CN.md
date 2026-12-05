# BPG 代码阅读与修改指南

整理日期：2026-12-03。本指南以本机已存在的实现、最新实验入口及其依赖为准，不把研究计划当成已经完成的功能。

## 1. 先建立正确的项目地图

BPG 是 **Belief → Planner → Generator**：从公开谈判历史推断对方的隐藏状态，评价下一步行动，再把确定的行动写成自然语言。环境负责轮次、合法性、成交判定与奖励。对方真实成本/效用可用于评估或明确标注的监督训练，但不能进入普通买家的在线决策。

本项目没有一个能原样运行所有环境的统一 BPG 类。不同环境的动作空间、奖励和交互协议不同，因此有不同适配器。尤其不要把 SimpleEnv 的 Z3 当作 AgenticPay 的 `uniform_online`，也不要把 ANL 的结构化出价误称为测试了自然语言 Generator。

阅读顺序建议：

1. 本页了解目录与边界。
2. [SimpleEnv：Z3、F3、L3](SIMPLEENV_CN.md)，从最清晰的单商品价格谈判开始。
3. [其他环境与 baseline 对照](ENVIRONMENTS_CN.md)，区分真实环境、适配器、对照与评估。
4. [运行、修改与复现](DEVELOPMENT_CN.md)，按照目标定位文件。
5. [归档与恢复](ARCHIVE_CN.md)，了解哪些旧代码已离开主目录。

完整研究背景、实验结果和研究问题见 [图文报告](../reports/2026-11-30_bpg_complete_report/BPG谈判框架_背景方法实验与研究问题_CN.md) 和 [PDF](../reports/2026-11-30_bpg_complete_report/BPG谈判框架_完整图文报告_CN.pdf)。报告的证据截止时间与代码整理日期不同；这次整理没有重跑实验或产生新的性能结论。

## 2. 当前目录职责

```text
negotiation_final/                 # 本地开发源目录
├── Simple_Env/                    # 单商品价格谈判；buyer/environment/seller
├── AgenticPay_Env/                # 本地早期 AP 适配层，仍有依赖与诊断价值
├── CaSiNo_Env/                    # 三议题物品分配；自己的 B/P/G
├── NegotiationArena/
│   ├── negotiationarena/         # Arena 环境本体
│   └── arena_integration/        # 本项目 buyer、OS、重复博弈适配
├── ANL_Env/belief_planner_anl/    # 从原外部目录收回的本项目 ANL 适配器
├── framework/
│   ├── bpg/                      # SimpleEnv Z/F/L 家族、Arena 共享数值组件
│   ├── ap_*                      # 官方 AP runner 使用的 belief/planning/协议补丁
│   ├── anl_*                     # ANL center 决策扩展
│   ├── marketplace/              # 市场任务决策与动作 schema 适配
│   └── belief.py/planner.py/...   # 仍有调用者的早期共用内核
├── experiments/                  # 模型客户端、SimpleEnv 原始协议/评分、AP 兼容层
├── tools/                        # 当前实验入口、拟合/分析脚本及其传递依赖
│   └── maintenance/             # 清单生成、归档恢复、发布包生成、固定上游拉取
├── tests/                        # 当前入口相关离线测试及其依赖
├── assets/priors/                # 只含 item_id/budget/q10/q50/q90 的 prior 导出
├── docs/code_guide/              # 本指南、版本清单、来源和验证结果
├── docs/reports/                 # 全景报告和配图
├── checkpoints/                 # 原有拟合产物，整理时未搬动
├── runs/                        # 原有实验结果，整理时未搬动
├── past_code/2026-12-03/         # 移出的代码 + SHA-256 清单 + 修改前快照
└── active_code/                  # 从源目录生成的 GitHub 发布副本，勿双向编辑
```

GitHub 的 `active_code/` 本身就是一个独立源码根目录，内部保留上述 Python import 路径。它不是依赖本机原仓库的符号链接集合。复制到任意路径后，应先 `cd active_code` 再操作。**本机修改外层源码，再重新生成发布副本；只有拿到发布副本的读者直接修改副本即可。**

不把所有文件改成新的包名，是为了保留大量研究代码中的相对资源路径与跨文件引用。此次主要整理是入口收敛、依赖保留、过时代码归档与清晰导航，并非算法重写。

## 3. 环境、方法和证据状态

| 环境 | 当前重点 | 环境源码在哪里 | 重要边界 |
|---|---|---|---|
| SimpleEnv | Z3 `bpgCZ3`、F3 `bpgCF3`；L3 reader/cal 作为监督参考 | `Simple_Env/environment/` + `experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py` | Z3 无目标对话拟合，但仍使用强模型 cost prior 与手工控制器 |
| AgenticPay | `uniform_online`、OG/OS 等；官方卖家与更难卖家条件分开 | 固定提交 `AgenticPay` 上游 + 本项目 runner | 最新官方实验不从 `AgenticPay_Env/buyer/variants.py` 一处进入 |
| NegotiationArena | refit BPG、transfer、OS、OS+our model、direct | `NegotiationArena/negotiationarena/` | 重复 R 与独立 S 两种记忆设置，成本隐藏协议与原论文原始设置不同 |
| CaSiNo | math belief + candidate planner + LLM chooser | `CaSiNo_Env/` | 物品分配任务，不能套用 SimpleEnv 的价格收益 |
| ANL2025 | static/shrink/calibrated belief + continuation planner | 固定 ANL/NegMAS 上游；`ANL_Env/` 是我们自己的 agent | 多协议 center 效用；没有自然语言 G；RUFL 有明确兼容层 |
| Magentic Marketplace | `bpg_nocost`、OG/OS adapted、official/fixed controls | 固定 Marketplace 上游；`framework/marketplace/` 是我们的方法 | 搜索/询问/提案/支付任务；当前证据不可当作完整优势结论 |
| AgoraBench | `og_ab`、`og`、`bpg` 适配器 | 外部固定提交，未转发上游源码 | 适配器已写，正式结果未完成；转移的规划目标仍需核对 |

## 4. 哪些文件算“当前”

`tools/maintenance/active_seeds.json` 列出人工选择的入口、环境包、baseline 与测试。`curation_plan.json` 逐文件记录 SHA-256 和 `retained_by`：显式保留，或者被哪个入口依赖。扫描包括相对 import、包初始化、内嵌 CHILD Python 与脚本文件名引用。

这是保守静态分析，不是证明所有保留代码都在每次运行中执行。部分 `ap_*`、`universal_framework.py`、`continuous_solver/` 与通用内核仍被当前适配器或兼容测试引用，故未按日期删除。某个保留文件内部也可能包含旧类：只要与当前类共处同一个文件，本次不为“变短”而修改算法定义。

旧的 `bpg_latest_clean` 是 11 月 20 日阅读快照，既不覆盖后续 Z3/F3，也不独立可运行，已作为历史代码归档。不要继续把它当最新实现。

## 5. 来源和发布范围

- 我们的源码保留原文件名；导出的 `SOURCE_MANIFEST.json` 标记来源、大小与 SHA-256。
- 发布包包含核心小型拟合产物、纯数值 cost prior、生成器 prompt 和现有 CaSiNo 数据及 CC BY 4.0 归属说明；不包含模型权重、完整 runs、账号登录态、Claude 对话或调用日志。
- AgenticPay 与 Marketplace 的固定 MIT 上游源码以独立目录随包提供，保留 LICENSE。ANL/NegMAS/RUFL 与 Agora 通过 [固定提交清单](upstreams.json) 获取；特别是 Agora 原目录未提供许可证，发布包只含我们的适配器和引用。
- [DEVELOPMENT_CN.md](DEVELOPMENT_CN.md) 明确缺失的训练轨迹、SimpleEnv 原始数据和额外版本产物；“源码提取完成”不等于每项历史实验无需数据即可一键复现。
