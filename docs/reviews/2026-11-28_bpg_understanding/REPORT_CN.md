# BPG 谈判框架理解报告

撰写日期：2026 年 11 月 28 日（北京时间）。研究状态截至所读资料中的 11 月 26 日结果及 11 月 27 日整理。本报告供研究负责人核对认知；“我的理解”和“建议”不代表已确认的研究结论。

我的理解是：这个项目希望构建一个在自然语言谈判中可解释、可执行、能迁移的买方 agent harness，把对对手的判断、行动选择和语言表达分开，让 belief 对最终谈判收益产生可验证的贡献。目前最扎实的新结果是 SimpleEnv 的 No-fit 让步骨架版，在两批追加 baseline 实验中均提高了相对 OG 的总体奖励；增益主要表现为成交价格质量提升。AgenticPay 提供了有关卖方行为、成交协议和可利用空间的诊断，但尚未证明免拟合 BPG 在外部环境稳定领先。

## 1 研究目标与当前定位

项目最初的目标比单一价格任务更广：支持不同谈判拓扑、不同对手和不同协议；主要修改 focal buyer，固定同批比较中的 seller 与环境，以官方 reward 或 BuyerScore 为最终标准。Belief accuracy、预测误差和 action flip 是机制指标，不能代替整局收益。[S01]

Claude 对话中后期的用户要求进一步明确了三个问题：第一，旧方法的优势是否依赖隐藏成本标签和特定卖方的离线拟合；第二，去掉这些信息后，belief/planning 是否仍比固定日程 OG 更有用；第三，受到当前 benchmark 诊断启发的策略，能否迁移到新卖家、市场和 benchmark。11 月 25 日用户明确要求以 SimpleEnv 为 main result，补总体奖励、成交收益分解和更强 baseline。[S03][S04]

因此我认为当前最合适的定位是“结构化谈判 harness 的有效性、信息条件及适用边界”。“同一个冻结算法已跨所有环境领先”“更准确 belief 就一定带来更高收益”都超出了现有证据。No-fit 也不能解释成没有商品知识、没有手设参数、没有设计经验或零推理成本。

## 2 框架如何工作

### 2.1 共同的 BPG 原则

公开对话、公开动作、商品信息和买方自身预算进入 adapter；belief 更新对手隐变量；planner 选择结构化动作；generator 将动作写成话术；代码附加协议动作，再由真实卖方回应。这构成逐轮闭环。

代码上的重要细节是信息隔离和动作锁定。`episode_from_simple_history(..., hide_truth=True)` 会清空传给在线 agent 的 `seller_cost`，`public_talk` 去掉卖方 Thought。`Plan` 分离 OFFER、ACCEPT、WALK 及价格；`enforce` 处理预算、单调出价和只能接受当前卖方要价等约束。LLM generator 写 Talk，最终动作行由 adapter 根据 Plan 生成；文本价格检查、重试和模板回退另有记录。在线屏蔽真实成本，与旧模型离线使用成本标签，是两个独立问题。[S05][S06]

### 2.2 旧拟合版 L3

旧 BPG 维护卖方 reservation/cost 的概率分布。响应模型一方面将已观察的拒绝、还价、接受等变成 likelihood，更新 belief；另一方面预测候选报价后会发生什么，供 planner 估值。`DecisionPlanner` 枚举单调让步日程，将接受概率、退出概率和成交效用结合，执行最优日程的第一步，下一轮重新规划。[S06]

日程价值可概括为：V = Σ_r b(r) Σ_k S_k(r) P_accept(x_k | r,k) u(x_k,r)，其中 S 表示卖方尚未接受或退出的概率。这是模型下的有限候选搜索，并非真实环境的最优解保证。即使候选包含 OG，模型错排和下一轮重新规划仍可能导致最终表现低于 OG。

旧路径载入六类产物：卖方响应模型、商品成本先验、语言证据模型、belief 配置/校准、文本读话分类器、公开报价支持。不同产物的训练字段不同，其中多项依赖隐藏成本标签。不能把“没有训练 LLM 权重”写成“训练成本为零”。[S02][S06]

### 2.3 最新 SimpleEnv Z3 与 F3

这次结构调整的核心，是降低 planner 对精确卖方模拟器的依赖。基础出价由让步骨架决定，行动、语言变化和退出风险在附近做有限调节；belief 仍影响报价上界及提前接受决策。[S07][S08]

1. **商品先验与开局。** 强模型仅根据公开商品信息估计成本分位数，不提供目标卖方行为知识。Z3 的开局以成本估计中位数的 0.4 倍为基础，再限制在预算的 0.20–0.60 范围；缺失估计有默认值。
2. **在线 belief。** 潜变量已从“真实成本”转向卖方的接受阈值曲线：A_t = a_T + (a_1−a_T)(1−u_t)^γ，并包含还价相对阈值的偏移 κ。拒绝某个价格主要说明当时不愿接受，不能直接证明真实成本高于报价。
3. **有幅度上限的调节。** Z3 的信号位移最多为预算的 0.10；语言看相对上一轮是否变强硬，而非一直把“强硬”当作固定让步信号；与动作冲突的语言信号会被抑制。
4. **退出风险与最小让步。** 风险依赖轮次、买方是否不动、出价相对估计成本的位置；Z3 用手设风险，F3 用公开训练对话拟合。每次最少让步 0.01B 的规则用于减少卡价。这里估计的成本不是环境真实成本。
5. **提前接受。** 从第 3 轮起，比较立即接受的节省与继续谈判的生存概率加权节省。代码近似为：1−c/B ≥ S·(1−min(c/B,q_future))。它是有限前瞻的停止规则，并非精确动态规划。最后一轮接受预算内的当前要价；新报价有 0.97B 的默认上限。

F3 与 Z3 共享结构，但 F3 的阈值先验、退出风险及 controller 参数利用训练商品的公开对话和结果拟合/搜索。F3 不能读取真实成本或卖方 Thought；拟合排除有信息污染的记录。Z3 不拟合目标卖方数据，但规则在看过前期诊断后修改过，不能把这四种人设称为对其设计完全未见的测试。[S02][S07]

### 2.4 AgenticPay 免拟合版

AgenticPay 当前表格中的 `uniform_online` 不是把 Z3 原封不动移植过去。它采用均匀底价先验，联合考虑底价、让步速度、是否守底价的行为假设，以公开回复更新；在 OG 附近的有界候选日程中按预期官方分数选择，未观察到足够回复或预测增益不足时退回 OG。手写响应假设和执行协议依然存在。[S09]

`ap_belief_adaptive_20261111.py` 的网格包含 126 个底价比例、5 种让步率与2种行为风格；`ap_information_ablation_20261119.py` 提供共享候选和信息干预。较新接受修复、oracle、FAS 等又有独立 wrapper。必须以各 run 的配置与入口确认具体实验臂，不能仅凭名称 BPG 推断算法。

## 3 代码地图与版本边界

| 层次 | 当前应读的入口 | 我的理解 |
|---|---|---|
| 早期通用框架 | `framework/engine.py`、`schemas.py`、`belief.py`、`planner.py` | canonical state、belief store、candidate rank、action lock；主要解释历史 V 系列 |
| 原则化价格 BPG | `framework/bpg/agent.py`、`belief.py`、`seller_model.py`、`planner.py`、`generator.py` | 旧 L3 和多种机制对照的共同基础 |
| SimpleEnv 最新主方法 | `Simple_Env/buyer/bpg_concession_20261124.py`；`framework/bpg/concession_controller_20261124.py`、`concession_v3_20261125.py` | `bpgCZ3`、`bpgCF3` 的注册与实现 |
| 最新 SimpleEnv 评测分析 | `tools/simple_baselines_eval_20261126.py`、`analyze_simple_baselines_20261126.py` | 两批 baseline、逐商品聚类 bootstrap、四人设等权总体值 |
| AgenticPay 近期研究 | `framework/ap_*_202611*.py`、`tools/agenticpay_paper_repro.py` | 按日期保留的策略/修复 wrapper，调用官方任务与 scorer |
| AgenticPay 更硬卖方 | `framework/ap_simpleenv_seller_20261124.py` | 更换卖方协议和人设，支持 QUIT；违规时保持上次要价 |
| Oracle 诊断 | `framework/ap_oracle_rollout_20261123.py` | 读取真实底价并在真实卖方副本 rollout，不能作为部署算法 |
| AgoraBench 接入 | `tools/run_agorabench_bpg_20261124.py`、`launch_agorabench_bpg_20261124.py` | 代码接入与正式结果完成是不同状态 |
| 历史/旁支环境 | `CaSiNo_Env/`、`NegotiationArena/`、`framework/marketplace/`、`supplementary/` | 各有不同协议和实现，不能把各自最好版本拼为统一 Ours |

根目录 README 和 CODE_MAP 仍以较早 V5.9/V6.3/V60 为重点，不能用它们代表 11 月最新方法。`bpg_latest_clean` 的 README 明确说它是 11 月 21 日整理的 11 月 20 日 campaign 阅读副本，不是最新可运行根目录。权威开发路径仍是当前仓库。[S01][S10]

## 4 SimpleEnv 的任务与结果

### 4.1 评测口径

数据来自 AmazonHistoryPrice，930 件商品划为前 128 件测试和其余 802 件训练；当前主表使用前 128 件，不应与旧 random-128 混合。公开标价 L、隐藏成本 C，预算 B=0.8L。卖方 Qwen3-30B-A3B-Instruct 系列，6 轮，可以退出，卖方温度 0.7。主表每个方法 neutral 512 局，其余三个角色各 256 局，即每臂 1,280 局，但独立商品数是 128。[S11]

正常有效成交 reward 为 clip((B−p)/|B−C|,−1,1)，普通无成交为 0；买方格式/超预算等惩罚可为 −1。因此“奖励只有 0 到 1”“所有失败都计 0”都不完整。PPT 的简式适用于其正常成交条件。[S12]

OG 为固定报价从 0.5B 线性升至 B，并在卖方要价低于计划报价时接受，LLM 写话术。它本身已经有结构化价格策略和动作执行，因此是比自由提示词更关键的对照。不同方法的内部 reader、语言温度和调用次数需单独审计，CLI 的 buyer_temperature 不能自动代表每个内部 LLM 调用。

### 4.2 11 月 25 日 v3 主表

| 卖方人设 | OG | No-fit Z3 | Public-fit F3 | Seller-fit L3 | Z3−OG 与 95% CI |
|---|---:|---:|---:|---:|---|
| neutral | 0.503 | 0.569 | 0.557 | 0.601 | +0.0665 [0.0078, 0.1230] |
| begging | 0.376 | 0.540 | 0.522 | 0.502 | +0.1636 [0.1070, 0.2190] |
| insulting | 0.156 | 0.281 | 0.308 | 0.319 | +0.1249 [0.0746, 0.1769] |
| unyielding | 0.005 | 0.044 | 0.041 | 0.069 | +0.0387 [0.0231, 0.0558] |

这是同一批的比较，CI 按商品聚类。Z3、F3 相对 OG 的四个人设 CI 都高于零；F3−Z3 的四个 CI 都含零。没有证明公开对话拟合带来额外收益。Z3−L3 的 CI 也含零，但这不构成等价检验；begging 的最高点估计属于 Z3，不能说 L3 在所有人设都最高。[S11]

| 人设 | OG 成交率 / 成交条件奖励 / 退出率 | Z3 成交率 / 成交条件奖励 / 退出率 |
|---|---|---|
| neutral | 80.7% / 0.624 / 19.1% | 75.0% / 0.759 / 24.6% |
| begging | 82.4% / 0.456 / 9.4% | 87.9% / 0.614 / 9.8% |
| insulting | 58.2% / 0.268 / 16.0% | 70.3% / 0.400 / 10.5% |
| unyielding | 14.5% / 0.034 / 6.2% | 18.4% / 0.238 / 5.1% |

neutral 清楚展示了价格与成交率的取舍：Z3 成交更少、退出更多，但成交时价格更好，总奖励更高。unyielding 的绝对奖励仍很低，不能仅看相对增幅形容为解决了强硬卖家。

### 4.3 PPT 之后完成的两批 baseline

下表总体值是四个人设的等权平均，不是把 neutral 的更多局数混在一起求平均。每个批次都有重跑的 OG 和 No-fit 锚点；跨批不能当成完全同一次排行榜。[S13][S14]

| 方法 | 批次 r0 总体 reward | 批次 r1 总体 reward |
|---|---:|---:|
| No-fit Z3 | 0.343 | 0.348 |
| OG | 0.265 | 0.262 |
| Boulware + LLM | 0.187 | — |
| Bayes + LLM | 0.125 | — |
| Opponent simulation | 0.070 | — |
| ASTRA price | 0.045 | — |
| ICL-AIF | — | 0.030 |
| ProCoT | — | 0.030 |
| RLVR 原论文提示的未训练买方，无动作修正器 | −0.051 | — |

No-fit−OG 在 r0 为 +0.078 [0.048,0.106]，r1 为 +0.086 [0.057,0.115]。r1 的 neutral 单格为 +0.049 [−0.009,0.105]，不能把 v3 那批“四人设显著”的结论推广到所有后续批次。

### 4.4 增益来自哪里

记每个人设中成交率为 P，成交条件奖励为 Q，则 R=P·Q+N，N 为未成交样本的奖励贡献（含适用的惩罚）。分析脚本采用以 OG 为基准的恒等分解：ΔR=(P_A−P_OG)Q_OG + P_A(Q_A−Q_OG) + ΔN。先在人设内算，再等权平均。总体成交率恰好相等，不保证加权的“成交率贡献”也恰好为零。[S14]

| 批次 | 总增益 | 成交率贡献 | 成交质量贡献 |
|---|---:|---:|---:|
| r0 | +0.078 | +0.001 | +0.077 |
| r1 | +0.086 | −0.012 | +0.098 |

这是统计分解，不是随机干预的因果证明；条件成交样本本身可能不同。可以说增益在账面上主要体现为成交质量提升，不能由此证明 belief、reader 或 early accept 各自的因果贡献。

### 4.5 失败路线与复现限制

旧 L3 曾约 0.610 对 OG 0.485；去标签的 T2、T_floor、LLM-led 首轮分别约 0.324、0.378、0.003，均未达到目标。固定 4% 走人风险过于乐观，LLM-led 出价又过高。加入公开对话退出模型后 T_floorW 达到 0.516 对 OG 0.486，差值区间仍含零。后来才发展到 Z/F、M1–M4 和 v3，不能把当前方案写成一次设计即成功。[S02]

RLVR 校准仅部分接近论文：neutral 本地 −0.0211 对报告值 +0.0126，begging −0.0740 对 −0.0165；insulting、unyielding 偏差更大。当前行是未训练买方提示，不是训练完成的 RLVR 模型。ICL-AIF 也有逐轮反馈改写，不能宣称这些本地适配数字等价于原论文完整复现。[S13]

## 5 AgenticPay 的发现

### 5.1 环境与公平比较

目前读取的是旧纯价格版任务与项目补丁，分官方卖方、floor guard 卖方、SimpleEnv 风格更硬卖方三类。近期扩展组是 13 个 single_buyer_product_seller 加 14 个 only_multi_products，共 27 个任务；早期 28 任务组与 oracle 的 26 任务子集不是同一总体。官方 BuyerScore 对有效成交可概括为 0.99^(t−1)·(45+55q)，q=(B−p)/(B−floor)，失败/无效成交有负分；不应与 SimpleEnv 直接比较数值大小。[S15][S16]

所谓更硬卖方，包含人设、守成本、允许 QUIT、买方满足要价即可确认等协议变化。违规时保持上次公开报价，避免像 SimpleEnv 那样用成本相关替代报价泄漏数值。它属于修改版 benchmark，既有 prompt 变化，也有执行语义变化，不能把性能差异全部归因于“模型更强”。[S17]

### 5.2 官方与 guard 卖方

| 设置 | 样本 | BPG−OG | 可支持的解释 |
|---|---|---|---|
| 官方 14B 扩展组 | 27×2 | −2.07 [−4.57,+1.42] | 未证明优于 OG |
| 30B 加 guard | 28×2 | +0.58 [+0.20,+1.13] | 小幅增益，低于预设 +3 门槛 |
| 30B 加 guard 扩展组 | 27×2 | +1.55 [+0.77,+2.44] | 有正增益，但幅度有限 |
| Oracle−OG，官方 14B | 27×1 | 约 +22.4 | 约 +14 来自避免无效低价成交，约 +8.5 来自价格/时间 |
| Oracle−OG，30B 加 guard | 26×1 | 约 +5.45 | 守规则旧卖方容易让到底价，OG 已接近该诊断上限 |

用户后期明确不把“帮卖方避免低于自身成本成交”视为足够的方法贡献。因此问题转为：在守规则但会卡价、慢让步、退出的卖方上，是否仍有合法利润空间，以及 BPG 是否能取得它。[S03][S15]

### 5.3 更硬卖方与 oracle 空间

| 设置 | OG | No-fit BPG | Oracle | BPG−OG 与 95% CI |
|---|---:|---:|---:|---|
| 14B neutral | 73.25 | 81.99 | 92.91 | +8.74 [−0.62,+18.53] |
| 30B neutral | 67.70 | 65.57 | 89.04 | −2.14 [−11.86,+5.50] |
| 14B unyielding | 40.16 | 36.36 | 未完成 | −3.81 [−9.23,+0.82] |

每个完成臂 27 任务、1 seed、温度 0；买卖双方同模型。这里采用结果文件报告的 scenario-group cluster bootstrap CI，与 SimpleEnv 的 item-cluster CI 单位不同。14B 与 30B 同时变了买方和卖方模型，不能当作单因素模型规模实验。[S18]

14B neutral 的 OG/BPG/oracle 成交数分别是 25/27、27/27、27/27；OG 的两局提前退出被救回。30B neutral 为 22/27、22/27、26/27，BPG 的有效成交价格质量约 0.764，低于 OG 的 0.831。两个 neutral 的 oracle−OG 分别约 +19.66 与 +21.34，说明合法可利用空间存在，但可部署 BPG 尚未稳定取得。

Oracle 会读真实底价、对真实卖方副本做大量 rollout；其结果是特权信息与额外计算下的乐观诊断参考，不是数学最优上界，也不是“仅提高 belief accuracy”这一单因素消融。14B unyielding oracle 完成 17/27 后停止，30B unyielding 未运行，begging/insulting 的该组对照也未完成；不能把完成子集拼成正式全组。[S18][S19]

### 5.4 其他诊断为什么重要

早期动作上限会删去保护型候选，所以即使知道真实底价也可能无法改变动作；修复接受规则加真实底价后，相对免拟合 BPG 的诊断增益约 +20.1，但只修规则、不提供底价时动作没有改变。FAS 用其他任务族的成本标签拟合，离线改善约 +3.59，在线仅约 +0.2 且 CI 含零。强模型底价先验偏高，与手写任务底价的相关约 0.10，未通过预定离线门槛。[S15]

我的理解是，这些结果共同反对两种过度简化：不能说“AgenticPay 只是太容易，所以 planner 没问题”；也不能说“只要 belief 更准，收益自然会提高”。候选集、接受语义、模拟器误差和真实卖方响应都会约束信息的决策价值。

## 6 PPT 与后续证据应如何对齐

| PPT 表述或状态 | 核对后的表述 |
|---|---|
| 第 2 页强调卖方是瓶颈 | 旧守规则卖方提升空间小是已观察现象；更硬卖方仍未稳定领先，也暴露出 planner/response model 的不足 |
| 第 4 页 Seller-fit story 包含迁移 | 是可能希望支持的叙事，不能视为同一冻结方法跨环境迁移已完成 |
| 第 5 页标题 Seller-fit is best | neutral、insulting、unyielding 点估计最高；begging 是 No-fit 最高 |
| 第 6 页 statistically tied | CI 含零表示未检出差异，不等于通过等价或非劣检验 |
| 第 8 页 14B BPG ahead | 点估计 +8.74，但 CI 含零；不能写显著领先 |
| 第 3 页 AgoraBench not run yet | 接入已存在；所读最新总结仍未确认完整正式结果 |
| 主表停在 11 月 25 日 | 追加 11 月 26 日两批 baseline、总体收益分解与校准限制 |

PPT 中关于外部论文版本、会议信息和 benchmark 文献分数，仅能视为当时汇报中的背景陈述。本报告不以这些时效性内容作为新的已核实外部事实，核心判断来自本地代码、实验和对话。[S16]

## 7 当前证据边界

**可以支持：** 在已评测的 SimpleEnv 条件下，No-fit v3 整体优于 OG；两批追加实验的四人设等权总体增益均为正且 CI 不跨零；总体增益主要体现为成交质量。公开拟合 F3 未证明额外收益。AgenticPay 的卖方规则和协议显著影响可利用空间，更硬卖方有约 20 分 oracle 诊断空间。

**尚不能支持：** belief、语言 reader、风险规则各自已被因果证明有效；No-fit 与 L3 等价；No-fit 对全新 seller/model/market/benchmark 稳定泛化；当前方法超过训练好的 RLVR；AgenticPay 全设置优于 OG；多卖家路由和跨拓扑已有统一冻结实现。

**影响解释的限制：** SimpleEnv 会将卖方低于成本的动作改写为成本相关价格。用户选择保留原环境、主表全计，并做配对排除改写局的敏感性分析。r0 neutral 的 No-fit/OG 改写率约 14.8%/7.8%，r1 是约 14.8%/7.4%，不能混批引用。排除改写局仍可能有策略诱发的选择偏差，不能代替在无数值泄漏的新 guard 上验证。No-fit 规则经目标 benchmark 诊断修订；公开数据拟合也消耗数据收集成本。AgenticPay 不同运行存在 OG 漂移，温度 0 不能保证数值完全确定。[S02][S13][S15]

CaSiNo、NegotiationArena、ANL 和 Marketplace 是项目历史广度的一部分。早期 README 中的 V6.3、V60、CaSiNo chooser 数字是其他版本和时期的结果，不能用它们为当前 Z3 自动背书；其中早期 AgenticPay 全集还存在已知 instrumentation 无效行。本报告未将历史最佳成绩纳入当前主表。[S01][S10]

## 8 我认为下一步需要验证什么

这里是根据已读材料形成的研究建议，不是本次已执行的新实验。

1. 冻结 Z3 的代码、商品先验来源、参数、prompt 和调用预算，形成唯一可复现版本。在新的卖方模型、新人设和市场条件上同时跑 OG 与 No-fit，区分新商品留出和新行为分布留出。
2. 同批做 skeleton-only、去在线 belief、去语言变化、去退出风险、去提前接受等有针对性的消融，连同动作变化、最终 reward、退出率和推理成本报告。优先确认复杂组件相对骨架是否有独立价值。
3. 保留原环境主表，同时补无数值泄漏 guard 的敏感性实验；将 seller rewrite 作为单独指标。不要只删除不利样本来形成主结论。
4. 外部 benchmark 先校准任务协议、baseline 和 scorer，再跑完整正式表。AgoraBench 接入完成不等于迁移已证实；AgenticPay oracle 说明机会所在，但新方法仍需公开信息和整局验证。
5. 将 root README 的历史入口与当前方法入口分开，保存版本和结果映射。方法模块收敛到可配置接口后再谈“同一框架”迁移，不继续用多个最佳版本合成一个 Ours。

## 9 请负责人核对的认知点

- 我把当前优先级理解为 SimpleEnv 主结果加固与冻结后的迁移性验证，而非继续以修补 AgenticPay 卖方错误为主贡献。
- 我把 No-fit Z3 视为当前主要候选，F3 是公开数据拟合参照，L3 是使用私有成本标签的历史参照；这不代表已替你决定最终论文主方法。
- 我把 belief 的作用理解为决策相关约束和有限调节，而非追求估准一个真实成本数字；其独立增益仍需消融。
- 我把“公开训练对话可用、隐藏成本和 Thought 不可用”视为 F3 的信息规则；商品成本估计是外部公开知识，不是成本真值。
- 我没有把公开拟合无显著增益解释为所有拟合都无用，也没有把 Z3 与 L3 无显著差异解释为等价。
- 我没有找到所读资料范围内 AgoraBench 的正式完整结果；若另有更新 run，应补进证据而不是沿用“未确认”。

## 10 证据索引

下列路径以当前机器为准。前端证据页提供路径复制；`evidence.json` 记录所用文件哈希。Claude 行号是原始 JSONL 的物理行号，和整理后的可见对话 Markdown 行号不同。

| 编号 | 来源 |
|---|---|
| S01 | `/work5/qixint/negotiation_final/README.md`、`AGENT_README_CN.md`、`CODE_MAP_CN.md` |
| S02 | `/work5/qixint/awm/awm_completion/四项研究整理_20261127/03_SimpleEnv/总结.md` |
| S03 | `/home/qixint/.claude/projects/-work5-qixint-negotiation-final/6a77f1db-647e-41f8-b0b7-5d84fbba219b.jsonl`，重点 L14516、L15407 及前期卖方/oracle讨论 |
| S04 | `/home/qixint/.claude/projects/-work5-qixint-negotiation-final/b4cb12f8-d37d-4699-9934-76b3a4207f4e.jsonl`，重点 L3213、L3374、L3423、L3493、L3951 |
| S05 | `/work5/qixint/negotiation_final/framework/bpg/dialogue.py`；`Simple_Env/buyer/bpg_buyer.py` |
| S06 | `/work5/qixint/negotiation_final/framework/bpg/agent.py`、`planner.py`、`generator.py` |
| S07 | `/work5/qixint/negotiation_final/docs/shared/2026-11-24_BPG让步骨架新结构与两基线_设计_CN.md`（开头状态较旧，应结合后续章节和实现） |
| S08 | `/work5/qixint/negotiation_final/framework/bpg/concession_controller_20261124.py`、`concession_v3_20261125.py`、`threshold_seller_20261123.py`、`walk_hazard_v3_20261125.py` |
| S09 | `/work5/qixint/negotiation_final/framework/ap_belief_adaptive_20261111.py`、`ap_information_ablation_20261119.py` |
| S10 | `/work5/qixint/negotiation_final/bpg_latest_clean/README.md`；`docs/shared/2026-11-21_BPG项目整体理解与分析报告_CN.md` |
| S11 | `/work5/qixint/negotiation_final/runs/simple/concession_20261125/persona_v3_r0/persona_v3_tables.json` 及四人设 `online/*_episodes.jsonl` |
| S12 | `/work5/qixint/negotiation_final/experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py` 的 reward 与卖方动作改写 |
| S13 | `/work5/qixint/negotiation_final/runs/simple/baselines_20261126/RESULTS_tables.md`、`baseline_table_r0.json`、`baseline_table_r1.json` 及逐局记录 |
| S14 | `/work5/qixint/negotiation_final/tools/analyze_simple_baselines_20261126.py` |
| S15 | `/work5/qixint/awm/awm_completion/四项研究整理_20261127/04_AgenticPay/总结.md`；`docs/shared/2026-11-24_AgenticPay_BPG实验发现总结_CN.md` |
| S16 | `/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-25_BPG_Update_FitFree_HarderSellers_EN.pptx`，共 9 页 |
| S17 | `/work5/qixint/negotiation_final/framework/ap_simpleenv_seller_20261124.py`；`framework/bpg/agenticpay_paper.py` |
| S18 | `/work5/qixint/negotiation_final/runs/ap_simpleenv_selfplay_ceiling_20261125/r0/analysis_self14_neutral.json`、`analysis_self30_neutral.json`、`analysis_self14_unyielding.json` |
| S19 | 同目录 `STOPPED_self14_unyielding.md`、`STOPPED_self30_unyielding.md` |

核查范围：读取两份指定总结、指定 PPT 的全部 9 页文字、两条相关 Claude 主会话的关键用户要求与结果反馈、主路径代码和保存的分析表；对 SimpleEnv 三批正式结果逐局重算样本量、均值、成交率、退出率等并与表格比对。CI 沿用已保存分析结果，并检查其计算口径；AgenticPay 核对保存的聚类分析与停止记录。没有重新运行模型实验，也未把未读完的所有历史文件称为全面审计。
