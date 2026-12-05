# BPG 实现细节：状态、预测、搜索、训练、环境适配与 baseline

核对日期：2026-11-10。本文解释实际代码，不把设计目标当成已经实现的能力。配套主报告：[导师汇报与实验结论](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_Wrapup_导师汇报更新_CN.md)。本说明不更新正在运行队列的成绩，也不修改任何冻结实验代码。

## 1. 先区分四件事

1. **Belief 是关于当前对手未知量的判断。** 在 SimpleEnv 中主要是卖方底价的概率分布；在 ANL 中是偏好频率、接受门槛和接受概率。它不是所有环境通用的同一个向量。
2. **Response model 是“如果采取某动作，对手可能如何反应”的函数。** 底价分布与反应函数不是一回事。同样的底价，对手仍可能接受、还价、退出；同样的 belief，换一个反应函数也会改变决策。
3. **主版本 planner 是代码实现的候选搜索和期望收益计算。** 它通常没有神经网络权重，也不是通过 RL 训练出来的。它调用的响应模型、报价搜索边界、开发阶段选出的规则有数据成本。
4. **Generator 是执行已选价格/动作的语言接口。** 它仍可能通过措辞影响卖方，因此锁定价格不能保证不同方法的全部语言效应相同。

统一的是下面的决策过程，而不是一套完全相同的参数：

```text
公开对话 + 自己的预算/效用 + 环境协议
                    ↓
更新当前对手状态 belief
                    ↓
生成可执行候选策略 → 响应模型预测结果 → 按本环境目标评分
                    ↓
选择当前动作 → 检查动作合法性 → 生成话术/提交结构化动作
                    ↓
收到真实反馈，下轮重新规划
```

训练中读取模拟器隐藏成本作为监督标签、测试时对多个假设成本求期望、oracle 消融直接读取测试成本，是三种不同操作。正式 BPG 使用第二种；部分离线拟合使用第一种；第三种只能作为标记清楚的诊断上界。

## 2. SimpleEnv / AmazonHistoryPrice：belief 具体保存什么

AmazonHistoryPrice 是商品数据来源；SimpleEnv 是本地谈判运行协议。二者不是两套独立环境。项目中 first-128、random-128 和后来小规模验证使用过不同划分，不能把所有表当成同一测试集。

### 2.1 未知量与内存中的真实字段

记买方预算为 B，卖方隐藏底价为 C，设 r=C/B。`seller_model.py` 中 `GRID=np.linspace(0.05,1.20,116)`：每个网格点是假设底价占预算的比例。

`GridBelief` 主要保存：

| 字段 | 意义 |
|---|---|
| `log_base[116]` | 先验及累计行动、语言、reader 等证据的对数权重 |
| `counter_slot[116]` | 单独存放的还价证据；`latest` 模式中被最新一次还价替换 |
| `seller_model` | 已拟合的行动概率与还价分布 |
| `language_model` | 语言标签到似然的映射表 |
| `config` | 各证据权重、采用哪些语言字段、还价如何累计 |
| `ledger` | 每次更新来源、更新前后均值与分位数的诊断记录 |

实际后验为 `softmax(log_base + counter_slot)`。`mean`、`sd`、`q10/q50/q90`、`entropy`、`p_zopa=P(C≤B)` 都由这 116 个概率计算，**不是另外训练的六七个独立人格参数**。当前没有统一维护“诚实度、情绪、长期声誉、完整效用函数”的主模型。

代码：[GridBelief](/work5/qixint/negotiation_final/framework/bpg/belief.py:105)、[汇总统计](/work5/qixint/negotiation_final/framework/bpg/belief.py:44)。

### 2.2 初始先验如何产生

`ScenarioCostPrior.mean(reference_price, category)` 读取离线系数，对 `log(list_price)`、可选二次项和类别指示变量做线性预测，再作线性重校准及范围截断，得到 r 的均值。不同 artifact 可以关闭类别或二次项。交叉验证残差提供标准差；`gaussian_prior(mean, sd)` 将高斯形状离散到上述网格并归一化，标准差有下限。

因此它包含了“这类商品的成本通常如何分布”的训练信息。正式测试没有直接读取该商品的真实 C，但不能称没有商品先验。

代码：[ScenarioCostPrior](/work5/qixint/negotiation_final/framework/reservation_belief.py:105)、[gaussian_prior](/work5/qixint/negotiation_final/framework/bpg/belief.py:24)。

### 2.3 每次回复如何更新

可将更新理解为：

```text
后验 ∝ 先验
       × 行动似然 ^ action_temperature
       × 还价似然 ^ counter_temperature
       × 语言似然 ^ language_temperature
       × reader 额外因子
```

但 `latest` 模式只保留最近的还价因子，并非把所有相似还价反复相乘。实现位于 `GridBelief.observe()`；数值不合法、会把整个分布压成零的因子被跳过并写入 ledger。工程上这是带降权和相关性处理的近似贝叶斯更新，不应声称各通道条件独立或后验严格精确。

**行动似然。** `SellerResponseModel.action_probs(ctx, r)` 为每个假设 r 输出接受、还价、拒绝、退出的概率。训练器为 StandardScaler 加多分类 LogisticRegression，正则参数默认 C=1。基础特征包括报价与假设成本的差、其变换、时间进度、是否末轮、自己的让步幅度、是否存在卖方还价、双方价差；部分版本增加阶段交互项。报价高于和低于假设成本时使用不同分类器。受 SimpleEnv 协议限制，低于成本分支不允许接受；不能无检查地将这个约束搬到不受管制的卖家。

**还价似然。** `_CounterTable` 使用历史 `(真实成本比率, 卖方还价比率)`，对成本维度用高斯核平滑，对还价分箱并加平滑计数。默认带宽 0.04、平滑量 0.2；第一次、第二次、第三次及以后还价分别建表。它不是在每轮重新训练一个大模型。

**语言似然。** LLM 先提取 `offer_assessment`（below_cost/too_low/close/acceptable/not_mentioned）、`firmness`（final/firm/flexible/neutral）、`stated_floor` 和支持原句 `quote`。然后用训练集的统计表估计“若真实底价为 r，出现这个标签的可能性”。其中 quote 主要用于解释，不能把卖方自报底价直接当真值。

代码：[SellerResponseModel.fit](/work5/qixint/negotiation_final/framework/bpg/seller_model.py:172)、[语言提取及统计映射](/work5/qixint/negotiation_final/framework/bpg/evidence.py)。

### 2.4 `reader` 与 `校准` 分别是什么

这里有两个容易混淆的“读文本”模块：上面的 LLM 负责抽语言标签；`+reader` 主实现是 **TF-IDF 文本特征 + 四个数值特征 + 逻辑回归**，不是再让 LLM 随口给一个底价。四个数值特征是轮数、我方报价/预算、是否被拒绝或退出、卖方报价/预算；v2 对数字文本作掩码。

reader 输出 q=P(我方报价≥卖方底价 | 当前回复及公开数值)。设 x=我方报价/B、b 为训练基率、τ 为 reader 权重：

```text
若 r ≤ x：额外 log 权重 = τ × log(q / b)
若 r > x：额外 log 权重 = τ × log((1-q) / (1-b))
```

例如 reader 认为卖方的回复很像“其实价格已覆盖成本，只是在抬价”，它增加 C≤当前报价这一部分的概率；它没有直接告诉 planner 必须报多少钱。

`+cal` 在这些证据合并之后控制可信度：

```text
log p_cal(r) = log p_prior(r)
               + β_k [log p_updated(r) - log p_prior(r)] + 归一化常数
```

β=0 是回到先验，β=1 保留全部更新，0<β<1 是降低证据强度。这是对整条分布作温度调整，不是简单给均值加一个偏移。代码允许按已经观察的卖方消息数 k 使用不同 β。

训练目标也要区分：`bpg_belief_replay.cross_fit_config()` 在训练商品的两折交叉拟合上按 **log score** 选行动/还价/语言权重；`bpg_reader_calibration_fit.fit_betas()` 及 reader 的 τ 在留出商品上按 **CRPS** 选择。CRPS 衡量整条预测分布与真实成本的位置是否相符，不能等同于收益最大化。概率更准也可能不改变最终动作。

代码：[AboveCostProbe](/work5/qixint/negotiation_final/framework/reservation_belief.py:141)、[reader_factor](/work5/qixint/negotiation_final/framework/bpg/agent.py:163)、[校准拟合](/work5/qixint/negotiation_final/tools/bpg_reader_calibration_fit.py:195)。

## 3. SimpleEnv：planner 如何提出并选择 action

### 3.1 搜索的是让步计划，不只是当前一句话

`DecisionPlanner.schedules(state)` 枚举未来 K 轮的报价序列：

```text
x[k] = x_start + (x_end - x_start) × (k/(K-1))^g
```

价格先除以 B；K=1 单独处理。默认当前报价步长为 0.01B、末轮报价步长为 0.025B，形状 g∈{0.5,1,2,3}，另有不让步的常值路径。g<1 前期让步快，g>1 将让步推迟到后期。候选经过范围限制、历史报价约束、去重；默认 floor 为 0.15B，若加载 `offer_support.json`，还会使用训练日志中第 k 次报价的第 5 百分位数作为支持范围下限。这个边界是数据相关的，不是卖方底价。

因此候选数随局面而变，可以是数千条；不能简单写成“与 OS 相同的 N=5，只换了 belief”。`LLMPlanner` 另有实现，但主表里的 DT planner 指代码搜索，不是 LLMPlanner，也不等于所有代码都使用精确动态规划。

### 3.2 每条路径如何评分

`value_of_schedules(paths, post, state)` 在每个假设 r 下逐轮计算：

```text
本轮期望贡献 = 到本轮尚未结束的概率 × 本轮接受概率 × 成交效用
仍继续的概率 = 原存活概率 × (1 - 接受概率 - 退出概率 - 其他已成交分支)
路径总价值 = 各轮贡献之和 + 最终未成交分支价值
最终评分 = 对所有 r 按当前 posterior 加权平均
```

Simple 主 planner 的效用函数为 `clip((1-x)/max(abs(1-r), 0.001), -1, 1)`，其中 x=成交价/B。默认 outside option 为 0。`counter_option=True` 的版本还加入“卖方给出不高于下一次计划报价的还价时，提前接受”的价值；不带该选项的基础版本将这种机会近似得更粗。

`plan()` 在三类决策之间比较：最佳报价路径的第一步；立即接受当前可支付的卖方报价；退出。若立即接受的期望价值不低于最佳路径，则接受；否则执行最优路径第一步，下一轮收到真实回复后重新规划。

这不是在脑内完整生成每条自然语言对话，也不是精确求解所有未来观察引起的 belief 分支。主实现对未来反馈、措辞和报价演化有简化，不能称已求解一般 POMDP。

代码：[候选与评分](/work5/qixint/negotiation_final/framework/bpg/planner.py:291)、[动作选择](/work5/qixint/negotiation_final/framework/bpg/planner.py:357)。

### 3.3 Generator 如何保证执行

`BPGAgent.act()` 依次调用 belief、planner、`enforce()`、generator。Generator 收到锁定的动作、价格及 talking points；`LLMGenerator` 检查话术中的价格、预算泄露等问题，必要时回退到模板。环境需要的 Action 标签由适配层输出。

因此主张应是“价格决策与表达分开，可审计”，而不是“所有谈判行为都由数值 planner 完全控制”。卖方仍能受语言表述影响，而当前数值响应模型没有精确建模任意话术的效果。

代码：[完整调用顺序](/work5/qixint/negotiation_final/framework/bpg/agent.py:176)、[Generator](/work5/qixint/negotiation_final/framework/bpg/generator.py)。

## 4. 所谓训练，具体训练了什么

| 环节 | 训练或选择方式 | 测试时是否更新权重 |
|---|---|---|
| Simple 成本先验 | 历史商品与成本标签拟合回归、估计残差 | 否 |
| Simple 行动模型 | 真实历史反应 + 训练成本标签，多分类逻辑回归 | 否 |
| Simple 还价/语言似然 | 核平滑、分箱统计、平滑计数 | 否 |
| Simple reader | 文本分类，标签是训练报价是否覆盖成本 | 否 |
| Simple 证据温度/校准 | 商品级交叉拟合或留出集上选 log score/CRPS | 否 |
| DT planner | 手工规定搜索形式；日志决定支持范围；实验决定版本 | 运行搜索，无梯度训练 |
| AgenticPay 基础反应模型 | 源卖方历史轨迹统计拟合 | 否；新动态版用本局反馈修正预测 |
| ANL fitted | 公开接受/还价标签拟合逻辑回归；四组合 planner 参数搜索 | 测试权重冻结，公开偏好计数继续更新 |
| Simple planner-RL / mono-RL | LoRA 策略梯度；前者还有 DT 蒸馏起点 | 推理时冻结 LoRA |

Simple 拟合脚本先排除测试商品，按商品而非逐条回复分折；同一个商品的多条日志不应一部分进训练、一部分冒充独立测试。历史报告使用过不同 artifact 和数据划分，不能用一个训练样本数覆盖全部版本。特别是 RL 对照相关 BPG 使用约 7500 局历史数据，这不是所有后续模块的累计训练预算。

免离线拟合版本确实存在：`bpg_online.py` 让 LLM 只根据单局公开历史输出 12 档成本概率、3 个时间点×5 个报价成本差×4 类响应的表，以及 6 档还价概率，再接代码 planner。`bpg_online_search.py` 又尝试直接预测路径结果。后者改变了表示与评估方式，不能当成只更换参数来源的纯消融。它们没有加载任务拟合 artifact，但仍有手工设计和 LLM 预训练知识。当前实验没有证明其胜过强 OG。

代码：[离线拟合](/work5/qixint/negotiation_final/tools/bpg_belief_replay.py)、[单局在线预测](/work5/qixint/negotiation_final/framework/bpg_online.py)、[在线路径变体](/work5/qixint/negotiation_final/framework/bpg_online_search.py)。

## 5. AgenticPay：什么复用了，什么重新实现了

### 5.1 版本与交易语义

当前研究针对论文时期提交 `1a347cf` 的价格谈判协议，planner 以 20 轮为期限；不是后来所有 AgenticPay 任务形态的统一实现。成交依赖买卖双方价格在配置容差内一致，当前容差为 0。说“接受”或报价高于卖方报价不自动完成交易；`MAKE_DEAL` 话术也不是环境唯一的成交判据。

因此 adapter 必须维护卖方线程、解析价格标签、明确确认相同价格。这个执行接口差别足以影响成绩，比较时需要同时控制。

### 5.2 Belief 与响应模型

这里以挂牌价 L 为归一化尺度：r=m/L，m 为卖方隐藏最低价。网格为 `linspace(0.15,1.40,126)`，不是 Simple 的 C/B 网格。

| 量 | 具体用途 |
|---|---|
| `prior_edges/prior_density` | 训练成本/挂牌价分布，产生当前线程的成本先验 |
| `p_equal` | 我方报到当前卖方报价时，对方重复该价格的概率 |
| `p_above` | 我方报价高于对方报价时，重复我方价格的概率 |
| `p_below[3]` | 我方报价低于对方报价时的同价概率，按早/中/后期分桶 |
| `p_below_min` | 假设报价低于卖方最低价时的响应概率 |
| `delta_density[3,*]` | 卖方让步幅度的分箱密度，用于 posterior 更新 |
| `delta_mean[3]` | 规划时预测下一次卖方报价的平均让步系数 |
| `ask_violation` | 卖方报价低于自身最低价的模型概率，避免绝对硬排除 |

上述大部分是冻结的响应模型参数；每个线程在线变化的是成本 posterior 与公开历史。原始 `posterior()` 同时利用报价是否与假设底价相容、是否同价成交、实际让步幅度。主 `v1_probe` 继承 `softened_posterior()`：先验取拟合分布与均匀分布各一半，再对整次证据更新做 0.5 温度收缩。不能把 v1 的后验描述成未经修正的原始后验。

关键差别：**AgenticPay 这条主线没有直接使用 Simple 的 TF-IDF reader 和语言标签似然。** 自然语言主要进入 generator、协议确认和公开对话；数值 belief 主要吃价格与响应序列。

代码：[基础模型和 posterior](/work5/qixint/negotiation_final/framework/bpg/agenticpay_paper.py:112)、[先验与证据收缩](/work5/qixint/negotiation_final/framework/ap_research_20261103.py:55)。

### 5.3 候选从哪里来

改进版候选库由 `candidate_bank()` 生成：

- 原始路径：决定继续谈 j 轮（至多 8），之后跟随卖方报价；当前价枚举 21 个位置、末价枚举 6 个位置、让步形状为 0.5/1/2。很短的路径减少重复。
- 反应式路径：开价比例 0.35/0.5/0.65，终价比例 0.8/1.0，形状 0.5/1/2/4，共 24 种全程路径；卖方报价不高于该轮计划价时接受。
- 已有自己报价时增加保持原价路径。

其中明确包括 OG 的“预算 50% 开始、线性让步到预算”路径。**包含 OG 路径不等于实际表现一定至少和 OG 一样好：评分器可能错误地排除它。** 而且 BPG 下轮会重新规划，不保证整局执行初始选定路径。

冻结主版本 `v1_probe` 另规定：还没有对方报价且自己没报过价时，先报 0.5B。它是开发阶段选出的开局规则，不是该轮通过 posterior 最优化计算出来的报价。它通常绕过之前的开局回归选价，但仍使用后续拟合响应模型。`v2_conditional` / `v3_probe_conditional` 是另存的条件接受概率尝试，不应混入 v1 的定义。

代码：[候选库](/work5/qixint/negotiation_final/framework/ap_research_20261103.py:64)、[v1_probe 与条件模型变体](/work5/qixint/negotiation_final/framework/ap_refinement_20261104.py)。

### 5.4 怎么预测未来、怎么评分

给定候选报价 x、当前卖方报价 a、假设底价 m，基础未来报价为：

```text
a_next = a - delta_mean[轮次桶] × max(a - max(x,m), 0)
```

接受概率由 `p_agree()` 计算；存活概率逐轮相乘，成交分支按官方 BuyerScore 计分，末轮未成交加失败分数，然后对 m 的 posterior 求平均。合法成交的建模分数为：

```text
0.99^max(t-1,0) × [45 + 55 × clip((B-p)/(B-m), 0, 1)]
```

并要求 m≤p≤B；非法或未成交分支为 `-15 × (1-0.99^19)`。t 的传入以代码轮次约定为准。测试评分器知道真值 m，planner 只对假设 m 积分。模型内部采用固定均值让步，低估非平稳、语言依赖和突然反悔，是现实的误差来源。

### 5.5 多卖家是否做了全局最优规划

每个线程可以有各自的历史与 posterior。当前 public adapter 的线程选择主要依赖可见报价/挂牌价；不是对所有卖方、商品、预算分配和竞争买方一起做完整联合优化。多商品可以作为组合价格进入决策，但没有实现一般的逐商品分配、互补效用和库存组合优化。

因此现有实验能支持“在多卖方、多商品协议中可运行并取得某些收益”，不能直接支持“已解决一般多边市场最优决策”。不同 seller 的 posterior 不同，也不等于已经充分利用 seller 间相关性或竞争关系。

### 5.6 AgenticPay 的训练数据和留出

`fit_agenticpay_seller_model.py` 使用原生 Qwen14B 历史卖方轨迹，读取训练轨迹的隐藏 minimum 来拟合先验、让步和条件概率。概率采用平滑计数，例如 `(成功数+0.5)/(总数+1)`；让步使用分桶统计。基础两批数据合计 1164 个有效卖方响应、151 个轨迹中的卖方实例；它不是所有后续变体的总预算。

产物按 basic/s1…s10 场景组留出，Task1–4 共用 basic 留出组。源模型上拟合后可冻结迁移到 Llama；但经历多轮 Llama 开发后，Llama 就不再是严格没有看过的最终盲测对手。没有在 Llama 上重新离线回归，与没有利用 Llama 结果改设计，必须分开披露。

代码：[拟合和分组](/work5/qixint/negotiation_final/tools/fit_agenticpay_seller_model.py)。

## 6. 最新流水线究竟修改了哪一层

这些版本保留独立源码、结果和配置，不能统一叫“新版 BPG”后选最高分。

| 版本 | 修改位置 | 实际操作 |
|---|---|---|
| `v1_probe` | 开局、候选、协议 | 半预算开局，扩展候选，精确价格确认，沿用 softened belief |
| `r1_dynamics` | 响应评估器 | 用最近公开价格变化更新让步估计、用同价确认结果修正接受概率；以两个未来让步情景评分 |
| `anchor_belief` | belief | 同价确认失败后，将当前 posterior 与首次失败前 posterior 混合，n 次失败的旧锚权重为 n/(n+2) |
| `quote_transition` | 响应评估器 | 同价确认失败后，允许下一卖方报价上升或下降；用近期公开变化的分位数形成情景 |
| `combined_repair` | 前两项组合 | 同时保留 posterior 不确定性和失败后的报价变化 |
| `smooth_response` | 响应评估器 | 将附近价格的失败反馈平滑共享，避免差几分钱就重新获得乐观接受概率 |
| `recovery_bank` | 候选生成 | 增加失败报价和 posterior 分位数形成的恢复报价；允许合法报价高于当前 ask，而不一律转换成接受 |
| `smooth_recovery` | 评估器及候选 | 结合上述两项；与其他研究臂共用 anchored belief |

`r1_dynamics` 检查最近 4 条公开价格转移、排除用于单独确认建模的同价尝试，并加入 2 个先验伪观测，另按近期确认记录修正同价概率；这叫本局在线修正，不是对 Llama 重新训练大模型。`smooth_response` 检查最近 6 条公开响应，对“我方报价减当时卖方报价”的差值使用三角距离核，带宽为 0.10L，并加入 2 个先验伪观测。因此共享的是相近相对价差的反馈，不是简单把所有相近绝对报价混在一起。这些常数是设计/开发选择，不是自动学出来的。新版本仍继承原离线模型，不能称为完全免训练。

对应代码：[动态评估](/work5/qixint/negotiation_final/framework/ap_iterative_20261109.py)、[锚定与报价转移](/work5/qixint/negotiation_final/framework/ap_llama_repair_20261110.py)、[平滑与恢复候选](/work5/qixint/negotiation_final/framework/ap_recovery_20261110.py)。收益是否成立以完整冻结确认结果为准；机制上看似合理不能代替收益检验。

## 7. Arena：哪些是真正迁移，哪些是重新拟合

`bpg_arena.py` 将 Arena 的 PROPOSAL/ACCEPT/REJECT 转成 Simple 使用的结构化对话，并复用 `GridBelief` 和 `DecisionPlanner`。当前买方价值 63，最多 4 次买方提议，价格使用整数 ZUP；`LIST_PRICE=63/0.8` 是先验接口代理值，不是 Amazon 商品的真实挂牌价。

`ArenaDT` 将目标改成 `(63-p)/63`，结果表通常用实际剩余效用 `63-p` 报告；它不使用 Simple 的成本归一化分母。因此两个环境的 reward 不能直接比大小。

必须区分两个 variant：`bpgF_dt` 直接加载 Simple artifact；`bpgA_dt` 使用 Arena 训练卖方重新拟合的 artifact。后者不能描述为“完全无适配零样本迁移”。R 设置把之前各局公开历史的证据纳入 belief；S 设置每局重置。OS 的 20 次对话 setting 指 **同一序列 20 局谈判**，不是每局 20 轮。

Arena 的 `our_belief()` 直接构造 GridBelief 并合并行动/还价/语言证据，没有原样调用 Simple `BPGAgent.belief()` 的 `+reader/+cal` 包装。因此不能把 Simple 的 reader+校准提升当成 Arena 已验证机制。

代码：[Arena adapter](/work5/qixint/negotiation_final/NegotiationArena/arena_integration/bpg_arena.py:178)。

## 8. ANL2025：不是价格后验的直接复制

ANL 是结构化、多议题、多个谈判线程的环境，中心方最终效用可依赖多个交易的组合。它没有这条研究线中的自然语言 generator；提交的是议题取值组成的 outcome。ANL 能检验结构化预测和组合规划，不能单独证明语言理解泛化。

### 8.1 原始与静态 belief

每个对手 `EdgePreferenceBelief` 维护：各议题取值的 `value_counts`；51 档接受门槛的 `threshold_weights`；报价数、反馈数、证据记录。各取值计数从 1 开始；对手报价中的取值增加 `1+0.5(1-t)` 权重。偏好分数是各议题频率归一化后的平均值，隐含“对手常提的取值更喜欢、议题近似等权”的假设，不是真实效用识别。

给定推测偏好 s、门槛 θ、时间 t、让步指数 e：

```text
aspiration = θ + (1-θ)(1-t^e)
P(accept | θ,e) = sigmoid((s-aspiration)/0.06)
```

再对 θ 的权重和 e∈{0.25,0.5,1,2,5} 平均。对手提出的报价及明确接受/拒绝会更新门槛权重。`static` 模式保留初始计数和均匀门槛，不在线学偏好；此时很多 outcome 获得相同接受概率，planner 仍可按自身效用和时间规则作合理决策。

这解释了静态 belief 为什么不等于“没有策略”，也解释了弱在线预测为何可能比静态更差：错误地区分 outcome，会把本来不错的自身效用排序改坏。

`ShrunkPreferenceBelief` 将在线偏好缩回 0.5：`s_shrink=0.5+n/(n+5)*(s_raw-0.5)`，n 为有效观察量。这是明确的保守启发式，不是已经校准的真实对手效用后验。

### 8.2 拟合版到底训练什么

`CalibratedBelief` 用逻辑回归直接预测接受概率，八个特征为：常数、t、t²、偏好分数 s、s×t、log(1+报价数)/4、是否与对手最近报价相同、是否见过对手报价。

标签只取接受我方报价，或明确提出反报价；超时和没有观察到的拒绝不作为拟合标签。训练不访问隐藏对手效用。优化为带 L2=1、截距不惩罚的二元交叉熵，L-BFGS-B 最多 500 步。测试时回归系数冻结，公开偏好计数仍更新。此时门槛 posterior 不再是接受概率的直接计算来源；不能把两种模型混画成同一个公式。

训练采集 32 局，校准开发 16 局，planner 参数搜索 96 局，策略开发 56 局，最终测试 252 局。训练对手 Boulware/Linear，Conceder 不参与本轮拟合和选择，但此前已被项目观察。接受正例只有 36/2652，因此低 Brier 可能主要来自大量拒绝，不能直接宣传预测精度很高。

### 8.3 候选、组合价值和 planner 调参

候选为当前线程的离散合法 outcomes，不是价格等距网格。评分：

```text
P(接受 outcome) × 成交后整组谈判的继续价值
+ (1-P(接受 outcome)) × 当前不成交后的继续价值
```

原始版本用有限 beam 近似未来组合；新 `AdaptiveContinuationPlanner` 对较小状态空间做接受/拒绝分支的 Bellman 递推，明确保留不交易选项。联合状态估算超过 200000 时回退到原 beam。未来线程接受概率固定在一个代表性时间点计算，不是在每个未来分支中完整学习 belief。

另外设自身效用门槛，避免因为预测对手容易接受就提出损害自身组合收益的交易。拟合研究所有受控臂都关掉不一致的信息增益项；仍有原规划代码的小幅同分偏好项。

所谓“训练 planner”在此只是在四个预声明组合中选择：未来评估时间 0.6/0.8 × 让步指数 1/2。不是端到端训练网络。选择依据训练搜索收益，测试前固定；最终静态和拟合版都选回默认参数。

代码：[原 belief](/work5/qixint/negotiation_final/supplementary/ANL_2024_2025/anl2025/belief.py)、[拟合版](/work5/qixint/negotiation_final/framework/anl_fitted_20261104.py)、[组合递推](/work5/qixint/negotiation_final/framework/anl_continuation_20261104.py)、[训练协议](/work5/qixint/negotiation_final/tools/run_anl_fitted_20261104.py)。

## 9. Baseline 如何实现，是否 SOTA

| Baseline | 本地实际实现 | 用途与限制 |
|---|---|---|
| Native / Direct | 给 LLM 私有预算及公开对话，直接产生动作和话术 | 原生 prompt 与 `direct_safe` 不同；后者有格式/预算处理，不能混成同一个 baseline |
| OS / OS-adapted | 生成多个独立策略候选，分别模拟后续对话，按预测效用选最好；重复谈判设置可带过去对话 | 强相关推理时搜索对照；本地协议适配，不是原论文所有模型和绝对数值的精确复现 |
| OG / OG-adapted | 确定性报价函数决定数值，LLM narrator 写话术；AgenticPay 当前用 0.5B→B 线性路径，能按计划价接受对方报价 | 2024 年方法，在本地仍很强；不是当前所有谈判 benchmark 的统一 SOTA |
| BoN-eval | 候选生成后让 LLM 直接打分，不模拟完整对话 | 隔离完整 rollout 的价值；代码存在不代表所有主矩阵都跑过 |
| Linear / Boulware / Conceder | 时间驱动让步；AgenticPay 分别用指数 1/4/0.5 | 策略形状检查；没有学习对手模型 |
| Fixed-cap / Meet-ask | 固定预算比例上限，或在预算内匹配卖方报价 | 简单策略检查，不承担强方法或 SOTA 对比的角色 |
| Zeng–Sycara 风格 Bayes / ASTRA 等 | 本地传统策略适配，见 classical_baselines | 辅助对照，不等于逐字复现原始系统全部细节；不同实验的覆盖不同 |
| ANL Boulware2025 | ANL 环境内的时间让步基线 | 与 AgenticPay 的同名幂函数策略不是同一代理 |
| ANL RUFL2025 | 本地兼容 wrapper，适配公开元数据接口 | 应写 RUFL compatibility implementation；本地胜过它不等于赢得官方竞赛 |

**OS 的差别在哪里？** 我们的 AgenticPay OS 常用 N=5；候选和各自后续模拟分别调用 LLM，再选预测 BuyerScore 最高者。存在结构化 JSON、非法输出重试、协议校验等适配，v3/v4 的使用应随结果表披露。OS 没有我们的显式成本概率网格，但其基于历史的对手模拟本身就是一种隐式预测，不能写成“OS 没有 belief”。相同种子和模型也不自动意味着 token、延迟、离线数据预算相同。

**OG 的差别在哪里？** AgenticPay 公平 OG 使用共享的公开上下文和 narrator/确认流程，动作数值由报价函数决定。最强对照不应是早期存在话术解析问题的 OG。BPG 比它多了成本分布、响应评估、候选选择，但这些模块只有预测正确、选择正确时才会带来收益。

原论文来源：OS 为 [Scaling Inference-Time Computation via Opponent Simulation: Enabling Online Strategic Adaptation in Repeated Negotiation](https://arxiv.org/abs/2602.19309)；OG 为 [Measuring Bargaining Abilities of LLMs: A Benchmark and A Buyer-Enhancement Method](https://aclanthology.org/2024.findings-acl.213/)。前者研究重复谈判中的推理时模拟与适应，后者提出确定性 offer generator 辅助 LLM。

不能把这张矩阵称为覆盖截至 2026 年全部 SOTA。例如 [MERIT Feedback Elicits Better Bargaining in LLM Negotiators](https://aclanthology.org/2026.acl-long.1155/) 还研究了效用反馈、prompting/finetuning 与 AgoraBench；它的协议和目标不同，当前没有作为本地主矩阵中的已跑方法。是否新增要根据论文主张决定，不能用“论文较新”替代同环境公平比较。

代码：[AgenticPay baseline](/work5/qixint/negotiation_final/framework/bpg/agenticpay_baselines.py)、[Simple OS](/work5/qixint/negotiation_final/Simple_Env/buyer/opponent_simulation.py)、[Arena OS 适配](/work5/qixint/negotiation_final/NegotiationArena/arena_integration/paper_aligned_opponent_simulation.py)、[Simple 传统策略](/work5/qixint/negotiation_final/Simple_Env/buyer/classical_baselines.py)。

## 10. RL baseline 有，但需要准确限定

**项目做过 SimpleEnv 的 RL 对照；AgenticPay 当前 Direct/OS/OG/BPG 主矩阵没有完整训练的 RL 方法；也没有完成 RLVR 原论文的同预算、同协议、充分收敛复现。**

本地两条路线：

- 单体 RL：Qwen3-30B-A3B-Instruct-2507 直接产生 Thought/Talk/Action，训练注意力层 LoRA。
- BPG planner RL：先用 DT 的决策作 512 局蒸馏起点，再训练 LLM 输出 action/price；belief 与 generator 固定。这不是主 DT planner 的训练方式。

实际 trainer 是组内归一化优势的加权策略梯度。每条输出 y 的损失：

```text
L = - A × mean_token(log πθ(y_token | prompt, prefix))
```

优势由同商品多个 rollout 的奖励归一化得到，并按该局决策数分摊。LoRA rank=16、实际比较学习率 1e-5、有效 batch=16、每轮一个 epoch、KL=0。代码没有 PPO importance ratio 或 clipping；一个 epoch 含多次 minibatch 更新，因此不能把它不加限定地称为标准 GRPO 的完整复现。更准确是“group-relative policy-gradient / GRPO-like 小预算实现”。

| 路线 | 新增交互阶段 | 本地 first-128×4 reward |
|---|---|---:|
| 未训练原生买方 | 无该阶段 RL | −0.001 |
| 单体 RL it9 | 9×512 = 4608 局 RL | 0.210 |
| BPG DT | 无 planner RL；已有离线预测拟合 | 0.565 |
| BPG planner RL it8 | 512 局蒸馏 + 8×512 局 RL，共 4608 | 0.611 |

最后两行不能理解成只有 4608 局总数据：BPG 还利用约 7500 局历史拟合数据。两条学习路线的新增阶段总交互相同，**纯 RL 局数也不完全相同**，更不是总数据、总计算公平。单体尚未收敛；planner RL 后续重跑的增益不稳定。因此这里只能说明有限预算实现的行为差异，不能声称战胜充分训练 RLVR 或证明总样本效率优势。

原 RLVR 论文 [Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](https://arxiv.org/html/2604.09855v1) 采用 GRPO、每轮 64 商品×8 rollout、学习率 3e-5、KL=0，进行约 60 轮训练。论文成绩是外部报告值，不应与本地结果放在一起当成公平排名。

代码：[损失实现](/work5/qixint/negotiation_final/tools/train_lora_pg.py)、[单体循环](/work5/qixint/negotiation_final/tools/rlvr_mono_rl_loop.py)、[planner RL](/work5/qixint/negotiation_final/framework/bpg/rl_planner.py)、[历史结果及成本](/work5/qixint/negotiation_final/docs/simple/2026-09-30_同预算单体RL对照结果_CN.md)。历史报告中“同样多的 RL 对局”应按本节上述更精确的预算分解理解。

## 11. 报告里的机制、结果和统计分别意味着什么

主报告第 1–4 节是研究问题、框架和主张；本说明第 2–10 节补足其算法定义。第 5–12 节的环境结果应对应具体代码版本、artifact、任务与种子；第 13–16 节是论文组织与证据索引，不是额外算法模块。

对 OS 的机制实验在 `os_mechanism_20261101.py` 中控制候选/评估器接口：先固定 OS 候选及后续策略，只替换评估器；再固定 BPG 评估器，替换候选生成。报告中“换评估器 −0.825、换结构化候选 +1.742”对应的是该受控 Arena 协议，不是所有环境共同的贡献分解，也不能称百分之几的收益来自 belief。

实际收益由环境执行选中动作后获得，不能拿模型自己预测的价值当实验 reward。相同历史下的离线重评分能定位模型偏差，但不是完整的因果反事实：不同动作和话术会引起不同后续历史。

AgenticPay 主确认采用同任务配对，先对每任务的 3 seeds 平均，再按任务统计；另将 Task1–4 合为场景簇作敏感性检查。Arena 的 20 局序列按序列聚类。重复 seed 不是新增独立场景；不能把全部对话回合当独立样本提高显著性。探索性 bootstrap 区间、精确 sign-flip 检验、Holm 多重校正各有用途，应按报告预设检验解释。

## 12. 面向导师的准确表述

可以说：我们把谈判拆成可检查的对手预测、结构化候选规划和语言执行；在 Simple/Arena 中复用相当部分代码，在 AgenticPay 中按交易协议重写响应与评分，在 ANL 中改成偏好预测与组合继续价值；本地证据更直接支持候选覆盖及可执行规划的价值。

不能说：所有环境用完全一样的 belief；没有训练数据；精确求解一般多卖方 POMDP；概率模型在所有场景单独有效；全面战胜 OG；预算公平地胜过充分训练 RLVR；已经覆盖全部当前 SOTA。

若要继续缩短论文的方法定义，最合适的通用接口是：`update(public_history) → predictive_state`、`generate_candidates(state)`、`predict(candidate, predictive_state)`、`score(prediction, own_utility)`、`execute(action)`。将各环境的状态表示、训练标签、动作空间和效用列成明确实例，才能使“框架可迁移”的主张既具体又可验证。
