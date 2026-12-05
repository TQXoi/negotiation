# 各环境实现、baseline 与 BPG

返回 [总指南](README_CN.md)。下面的路径均相对于源码根目录；最新方法不按文件日期机械排序。

## AgenticPay：先分清两个入口

**最新官方实验链**：

```text
tools/agenticpay_information_repro_20261119.py
  → tools/agenticpay_baseline_repro.py
  → tools/agenticpay_paper_repro.py 的 CHILD 子进程
  → 固定 AgenticPay 上游的 agenticpay/examples/*/Task*.py
  → install(config) 在子进程内装入我们的买家策略
```

官方环境负责多买家、多卖家、多产品任务与成交记账；runner 负责模型 endpoint、任务筛选、trace、结果汇总和受控替换。`agenticpay_paper_repro.py` 中 CHILD 是一段 Python 字符串，不能只搜索普通 import 就判断依赖。

本包的 MIT 上游源码位于 `external_upstreams/AgenticPay/`：先读 `agenticpay/examples/` 的具体 Task，再读 `agenticpay/envs/` 对应环境和 `agenticpay/agents/`。它与 `AgenticPay_Env/` 不是同一个目录。后者是本项目早期本地包装，连接 `experiments/run_agenticpay_single28_framework.py` 等兼容层，保留用于理解原始基线和诊断，不能据此推断最新 uniform_online 实验全部流程。

| 部分 | 当前阅读入口 |
|---|---|
| B | `framework/ap_belief_adaptive_20261111.py::belief`，隐藏参数网格与公开历史 likelihood |
| P | `framework/ap_information_ablation_20261119.py::choose/candidate_rows/action_candidates/evaluate_actions` |
| OG schedule/narrator | `framework/ap_og_residual_20261111_r1.py` |
| 最新信息干预 | `tools/agenticpay_information_repro_20261119.py`；配置由 `AP_ADAPTIVE_CONFIG` 提供 |
| 请求缓存 | `framework/ap_request_cache_20261111.py`；路径 `AP_RESPONSE_CACHE` |
| baseline 集合 | `framework/bpg/agenticpay_baselines.py` 的 `MODES` 与 `install` |
| AP 早期共享 BPG | `framework/bpg/agenticpay_paper.py`、`agenticpay_joint.py` |
| 协议接入/确认 | `framework/ap_research_20261103.py`、`ap_refinement_20261104.py` |
| 动作语义诊断 | `framework/ap_action_repair_20261120.py` 与对应 runner，单独标识修订条件 |
| 更难卖家 | `framework/ap_simpleenv_seller_20261124.py`、`tools/agenticpay_simpleenv_seller_repro_20261124.py` |
| 整批配置/汇总 | `tools/run_ap_information_20261119.py`、`summarize_ap_information_20261119.py` |

`uniform_online` 的配置是 `kind='adaptive', update=True, bank='shared', module='information'`。它不需要调用强模型取得每商品 cost prior，但仍有建模假设和规划规则。修改 B 应从 `belief()` 下手；修改 action bank 或 continuation objective 应从 information 模块下手；改话术应在 narrator/adapter 中改，不要让 G 暗中改成交动作。

baseline 中 native、OG、OS 及其他模式应以 `MODES` 为准。OG 与 BPG 共用 narrator 时，差异才更容易归于决策；OS 的调用次数较高，需单独计数。官方卖家、semantic/action repair、guard、SimpleEnv-style seller 是不同实验条件，不应混合为同一排名。

## NegotiationArena：环境与我们添加的记忆/策略

环境本体：`NegotiationArena/negotiationarena/`，重点是 `alternating_game.py`、`agents.py`、`game_objects/` 和 parser。项目适配层在 `arena_integration/`。

入口 `tools/arena_repeated_compare.py`：

| arm | 实现 |
|---|---|
| `direct` | `repeated_agents.py::RepeatedLanguageAgent` |
| `os` | `paper_aligned_opponent_simulation.py::PaperAlignedOpponentSimulationAgent` |
| `os_bpg` | `bpg_arena.py::ArenaOSOurModel`，OS 候选交给我们的数值模型评价 |
| `bpg` | `bpg_arena.py::ArenaBPGBuyer`，Arena refit 产物 |
| `bpg_transfer` | 同一类，直接采用 SimpleEnv 产物作迁移对照 |

`R` 让同一对手跨局保留公共交互记忆，`S` 每局重建；检查 `make_players/prepare`。游戏类是 `repeated_games.py::PaperRepeatedBuySellGame`。规划仍复用 `framework/bpg` 的 grid belief、seller model、DecisionPlanner，环境 adapter 负责价格与动作格式、记忆范围和统计。

`checkpoints/bpg/arena_refit_v1/` 对应 refit；`tools/arena_refit_cv.py`、`arena_to_canonical.py` 等用于转换和拟合。此任务将卖家成本设为私有并变化；并非把原论文公开双方效用的默认 buyer/seller game 原样跑一遍。不要把 `os_bpg` 与 `bpg` 合并成一个方法。

## CaSiNo：三类物品分配

从 `CaSiNo_Env/eval.py` → `buyer/factory.py` → `environment/` 阅读。baseline 是 `direct_prompt` 和 `astra_style_belief_planner`；项目方法为 `belief_usable_planner`、`belief_usable_llm_chooser`。注意旧 alias `full_framework` 在这里指向 ASTRA-style 类，并不代表 SimpleEnv 最新 BPG。

当前结构位于 `CaSiNo_Env/buyer/belief_usable_planner/`：

- `belief_model.py::MathPartnerBeliefModel`：各 issue 的对方偏好信念。
- `planner.py::RatioCandidatePlanner`：生成/评价分配方案候选。
- `llm_chooser.py::LLMFinalChooser`：从可行候选中选择，不能任意创造非法分配。
- `generator.py::FinalDialogueGenerator`：候选方案到最终对话。
- `buyer.py`：组装两个项目方法及其共享接口。

修改预算/价格网格对这里没有意义；要改的是 issue utility、物品数量、候选分配与双方 acceptance。保留 CaSiNo 数据 CC BY 4.0 许可证和归属。该环境当前代码是独立路线，不能把已有小规模诊断当作跨环境统一模型训练成功。

## ANL2025：结构化多协议，不包含自然语言 G

`ANL_Env/belief_planner_anl/anl2025/` 是我们自己的原始 adapter，已从外部工作目录收回：`belief.py`、`planner.py`、`agent.py`、`runner.py`。`anl2024/` 是配套历史版本，当前实验主线看 2025。

上游官方环境、NegMAS 及 baseline 来源分别由 `docs/code_guide/upstreams.json` 固定提交。配置 `BPG_ANL_ROOT` 指向含 `official/` 的目录。`tools/anl2025_revalidate_20261104.py::setup` 加载环境与隔离的 RUFL 包；`anl2025_rufl_compat_20261104.py` 为 RUFL 增加公开 deadline 和自身 outcome space 的兼容处理，没有引入对方私有效用。

最新扩展：`framework/anl_refinement_20261104.py` → `anl_continuation_20261104.py` → `anl_fitted_20261104.py`。其中 `CalibratedBelief`、`FittedPlanner` 与 `fitted_center()` 是读取静态/收缩/校准信念及策略选择的关键。

入口 `tools/run_anl_fitted_20261104.py` 的 `jobs/worker` 区分 train、dev、tune、test；arm 包含 static/shrink/calibrated、default/tuned、`boulware2025`、`rufl2025`。校准与 tuned 版本需要其运行目录中的 `acceptance_model.json`、`planner_selection.json`，不会凭空生成。这些历史运行产物没有混入核心发布 checkpoint。对手还有 linear/conceder，别把作为 edge 对手的策略和作为 center 对照的方法混淆。

## Magentic Marketplace：查询、交流、提案和支付

上游 MIT 源码在 `external_upstreams/magentic-marketplace/packages/magentic-marketplace/src/magentic_marketplace/`，先读 `marketplace/protocol/`、`agents/customer/` 和动作模型。项目代码在 `framework/marketplace/`。

- `bpg_v0.py`：早期结构化 customer。
- `bpg_v1_nocost.py`：当前重点的 no-cost 版本，避免虚构/引入私有卖家成本。
- `baselines_20261115.py`：`og_adapted`、`os_adapted`。
- `action_envelopes_20261116.py`、`schema_recovery_20261114.py`：动作 schema 兼容。
- `raw_transport_20261114.py`：请求/响应传输。
- `tools/marketplace/run_baselines_20261116.py`：官方 customer/business 协议 + 受控顺序调度；不是论文完整异步复现。

市场不是任意改商品价格的单商品议价游戏。效用涉及需求满足和支付，动作还包括 search/check_messages 等。改 planner 时要保持真实可行动作与支付约束。该环境依赖单独的较新 OpenAI/Pydantic SDK，不能假定与早期 SimpleEnv 环境相同。

## AgoraBench：适配器准备完成，结果尚未完成

`tools/run_agorabench_bpg_20261124.py` 通过 `BPG_AGORA_ROOT` 加载固定 upstream。上游源码不随本包转发；取回方法见固定提交清单。

- `og_ab`：上游自身 OG 指令/让步轨迹。
- `og`：我们的 OG schedule + 同一 narrator。
- `bpg`：AP `uniform_online` 决策适配到 `[BUY]/[DEAL]` 格式。

原始任务奖励和成本有效成交过滤后的 valid-only 指标是两个统计口径；adapter 会分别记录。AP planner 的优化目标没有自动变成 Agora 原生目标，因此仍需检查目标一致性。现阶段仅能说“适配和离线检查存在”，不能说“已验证显著优于上游”。
