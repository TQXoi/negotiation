# SimpleEnv：按 Z3、F3、L3 分开读

返回 [总指南](README_CN.md)。版本名称是研究记录中的含义，不是同一模型的三个 checkpoint 名字。

## 1. 一局的调用链

```mermaid
flowchart TD
  E[tools/simple_baselines_eval_20261126.py 注册方法] --> V[Simple_Env/eval.py 调度]
  V --> S[environment + seller + 统一成交评分]
  V --> A[buyer adapter: act]
  A --> B[公开历史 → Belief]
  B --> P[Planner 或 concession controller]
  P --> G[确定价格/动作 → Generator]
  G --> S
  S --> A
```

首先读 `Simple_Env/environment/`，再读 `experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py`：实际卖家行为约束、动作解析、成交与得分分散在两层，不能只看 buyer。`experiments/model_clients.py` 负责模型连接和缓存。

买家适配器把场景与历史转换成 `framework/bpg/dialogue.py::Episode` 与 `framework/bpg/planner.py::NegotiationState`。B/P 使用的对象要去掉 seller truth；评估对象则仍可保留 truth 计算诊断。收到新的 seller counter 后，standing offer 应跨轮正确保留。修改历史解析时要同时检查双方轮次、自己的上一报价与卖家的最后有效 counter。

## 2. Z3：不拟合目标对话，但仍有 prior 与手工策略

方法名 **`bpgCZ3`**。入口 `Simple_Env/buyer/bpg_concession_20261124.py` 的 Z3 buyer；核心文件：

| 部分 | 文件与阅读重点 |
|---|---|
| prior | `buyer/bpg_threshold_20261123.py::ANON_PRIOR` → `framework/bpg/ladder_20261123.py::LLMQuantilePrior` |
| B 的结构 | `threshold_seller_20261123.py::ThetaGrid/ThresholdBelief`，从公开 accept/reject/counter 推断预期价格曲线 |
| v3 B | `walk_hazard_v3_20261125.py::WalkAwareBeliefV3/BeliefFactoryV3`，附加退出风险模型 |
| 参数与工厂 | `concession_v3_20261125.py::Z3_PARAMS/z3_belief_factory`，使用手设 `HANDSET_V3`，不加载 F3 拟合参数 |
| P | `concession_controller_20261124.py::ConcessionAgent.decide` |
| G | `generator.py::LLMGenerator` 和 `generator_prompts/`；把计划写成话术，价格与动作仍由计划约束 |

P 并非简单“最大化某个 LLM 打分”。按顺序读 `opening`、`skeleton`、`action_signal`、`language_signal`、`walk_signal`、`combine`、`bounds`、`early_accept` 和 `decide`。报价由起始锚点、让步轨迹、动作反馈、语言信号、退出风险与合法边界共同决定。这个事实正是需要对 prior 和策略结构做消融的原因。

Z3 的“flat”主要指特定曲线参数的起始分布；它不意味着所有决策通路都完全没有先验。cost quantiles 会影响 opening、风险特征等路径。`assets/priors/cost_quantiles.jsonl` 是既有强模型询问结果的数值导出，**不是重新查询模型得到的新 prior**。环境变量 `BPG_COST_PRIOR` 可以替换路径。

## 3. F3：同一控制器家族，公开对话拟合

方法名 **`bpgCF3`**。在同一 adapter 文件中单独的 F3 类，通过 `concession_v3_20261125.py::f3_belief_factory` 读取：

```text
checkpoints/bpg/concession_F3_20261125/
  fit.json                 # threshold 参数、controller 参数与拟合元数据
  theta_logprior.npy        # 拟合的曲线参数 prior
  walk_hazard_v3.json       # 拟合的退出风险模型
```

训练链看 `tools/fit_public_20261124.py`、`fit_walk_v3_20261125.py`、`fit_public_v3_20261125.py` 与 `framework/bpg/public_fit_20261124.py`。按训练 item 划分公开对话，再拟合曲线分布和风险、在对应模拟器上选控制器。要检查训练/测试 item 去重、训练日志路径以及是否剔除 seller 私有标签。

F3 仍共享 cost prior 和规则化的 concession 结构；“用公开数据拟合”不等于“没有手工策略”。F、F2、Z、Z2 在同一 adapter 中保留为对照版本，Z3/F3 的入口及参数有明确独立名称，避免复制一套相似算法后逐渐分叉。

## 4. L3：监督卖家响应模型的参考路线

当前主要 reader 参考名 **`bpgF_dt_reader`**；另有 `bpgF_dt_rc_full`、`bpgF_dt_cal`、`bpgF_dt_reader_cal` 用于区分 reader/calibration。这里 variant 中的 `F` 是旧命名，**不是上面的 F3**。

读取路线：

1. `Simple_Env/buyer/bpg_buyer.py::BPG_VARIANTS/_components/BPGBuyer.act`：variant 如何映射 artifacts、reader、calibration 与 counter option。
2. `framework/bpg/agent.py::BPGComponents.load/BPGAgent.decide`：组装组件、更新 belief、调用规划和生成。
3. `seller_model.py::SellerResponseModel`：以隐藏成本标签等训练卖家响应模型。这是 L3 监督性的来源，不代表在线 agent 能看真实成本。
4. `belief.py::GridBelief`：cost posterior 和更新；`evidence.py` 处理语言证据。
5. `planner.py::DecisionPlanner`：候选行动与 continuation value；`default_utility` 和 `enforce` 分别管目标与合法性。
6. `generator.py`：自然语言实现、价格一致性检查和 fallback。

reader/cal 系列默认产物在 `checkpoints/bpg/simple_first128_v2b_rc/`，其中有 seller model、scenario cost prior、reader、belief calibration、offer support 等。`tools/bpg_reader_calibration_fit.py` 与 reader/cal run/analyze 脚本解释训练及评估流程。

发布包提供这些小型拟合产物与哈希；pickle 型产物应只加载可信来源，且依赖 numpy/scikit-learn 版本。训练轨迹未随包发布，因此仅有产物不等于能从头重新拟合所有实验。

## 5. Baseline 对照位置

| 运行名 | 实现 | 修改点/边界 |
|---|---|---|
| `direct_prompt`、`cot_prompt`、`belief_prompt` | 同名 buyer + `base.py` | 提示词驱动对照 |
| `og_narrator_v2` | `classical_baselines.py` | OG schedule 决策 + LLM narrator |
| `boulware_llm_v2` | 同上 | 时间相关让步曲线；保持相同 narrator 条件 |
| `zs_bayes_v2` | 同上 | Bayesian 议价对照，不等于我们的 BPG |
| `opponent_simulation` | `opponent_simulation.py` | 生成候选与模拟/评价对手；注意调用预算 |
| `astra_price` | `astra_price.py` | 在价格任务上的 ASTRA 适配，非原论文所有设置的完整复现 |
| `icl_aif`、`procot` | `prompt_method_baselines_20261126.py` | 提示方法适配；由最新 wrapper 注册 |
| `rlvr_paper_untrained_novalidator` | `rlvr_paper_baseline.py` | 未训练 RLVR 提示/协议对照，不能写成训练后 RLVR |

`factory.py` 只负责选择类。阈值、concession、prompt-method 家族需要 `simple_baselines_eval_20261126.py` 注册。直接调用 `Simple_Env.eval` 不会自动获得所有新方法。

## 6. 消融和前沿模型代码是什么状态

`framework/bpg/component_ablation_20261128.py`、对应 buyer、`tools/simple_component_eval_20261128.py` 是 prior/动作反馈/更新/策略等机制开关的 pilot。它们**不自动等价于完整 −B、−P、−G 实验**。无动作反馈或冻结更新后分数上升，不能单独证明整个 B 无用：其他通路仍可能传递成本 prior、价格历史或语言信息。

新的整模块消融要先定义接口：−B 必须切断所有 B 信息通路；−P 的替代决策必须使用匹配可见信息与预算；−G 应固定计划，只替换话术实现。共同维护合法性、候选空间、协议修复、种子和模型调用额度，分别记录交易效用、成交率和失败原因。报告中的改进设计仍是研究计划，不把它标成已经实现的 runner。

`framework/bpg/frontier_smoke_20261128.py` 与 `tools/run_frontier_smoke_20261128.py` 是短上下文、显式 ledger 计数的前沿模型 smoke。它不是已有大规模强模型 benchmark；已有订阅额度上限是总计 24 次，不能复制代码后重置 ledger 便继续跑。此次代码整理没有发起任何模型调用，也没有占用他人的 Qwen 服务。
