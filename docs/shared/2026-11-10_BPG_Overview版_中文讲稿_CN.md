# 核心结果与实现讨论：英文 PPT 中文讲稿

对应：[26页英文PPT](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Core_Results_and_Method_Overview_EN.pptx)、[PDF预览](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Core_Results_and_Method_Overview_EN.pdf)。正文24页，附录2页。实验沿用2026-11-10 20:01冻结快照，并恢复既有多baseline结果，不新增或重选实验。

**会议路线：**第1–3页先介绍架构overview和baseline；第4–12页约12分钟，按SimpleEnv、Arena、AgenticPay、ANL介绍环境和核心多组结果；第13–22页约15分钟逐步解释实际算法；第23–24页约5分钟讨论story。第25–26页只在被问到RL或扩环境时打开。讲稿中的“讨论点”供主持讨论，不要求逐句读出。

**Overview：**第2页参考提供的三模块图，展开belief、候选覆盖/响应预测/收益选择、受约束语言执行，并画出离线响应模型的两种用途与真实反馈闭环。[单页可编辑PPT](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Architecture_Overview_EN.pptx)、[SVG矢量图](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Architecture_Overview_EN.svg)、[PNG图片](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Architecture_Overview_EN.png)。它替换了后半段重复的五步总览，整套仍为26页；所有实验数字与上一版保持一致。

**这次修订：**Simple恢复5组经典策略与4组OS实验；Arena恢复5组同协议矩阵，另保留跨卖方确认；AgenticPay保留4方法主矩阵和Llama三方法对照；ANL恢复Boulware、RUFL及静态/收缩/拟合版本。外部baseline与本方法消融明确分开。各环境首次出现均说明角色、信息、协议、样本和指标；不同实验批次不拼成单一排行榜。

**删减内容：**主讲不再逐轮展示开发排行榜、三轮修正全表、历史111/56任务、成本专题和ANL所有消融。结果与负结果仍保留在[完整中文报告](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG完整报告_文献与最新结果版_CN.md)及[40页详细版](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Wrapup_Literature_Updated_EN.pptx)，不会因为缩短PPT而删除证据。

**开场：**“这次想先用几页结果说明我们已经证明什么，然后把一次决策拆开，和您讨论哪些具体实现值得写成论文贡献。重点不是展示实验数量。”

## 第 1 页：BPG: evidence first, implementation next

**建议讲法**

先用一页讲清BPG和主要baseline分别怎么选动作，再按环境说明规则并展示多组结果。后面沿一次决策讲清每一步的输入、公式和训练来源，再讨论story。一句话结论是：部分本地对照有系统收益，候选覆盖有受控证据，但AgenticPay没有稳定超过公平OG。我们不会把三模块架构本身说成首创。

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)

## 第 2 页：Understand -> decide -> express

**建议讲法**

这张图可以用一分半讲完。我们的核心问题是：怎样让对对手的预测真正改变买方的决策，而不只是产生一段对手分析？

先看左边。belief维护卖方底价的概率分布，从历史先验开始，结合实际行动、报价和语言更新；保留多种可能性，不把一个点估计当成事实。小柱图只是示意，不是实验数据。

中间是这次story的重点，刻意画得更宽。第一步覆盖策略空间：显式构造不同开价、终价和让步形状的路径，而不只是采样几句回复。第二步预测后果：对每条路径和各个成本假设，预测接受、还价或退出。第三步比较决策价值：按belief加权的预期收益排序，成交概率和谈崩风险进入评分，再与立即接受或退出比较。这里风险并不表示我们另学了一个风险惩罚项。

右边是执行。先锁定报价和动作，再生成自然语言，并检查预算、价格和成交协议。只执行当前一步，观察真实卖方回复后再更新、再规划。我们没有假设语言完全不影响结果，也没有精确展开所有未来对话和belief分支。

下方响应模型服务两个方向：对belief，它解释“在某种成本下为何看到这个回复”；对planner，它预测“如果我报这个价格，对方会怎样反应”。模型参数来自历史轨迹的离线拟合，在线变化的是当前对手belief。Simple和AgenticPay使用不同响应参数化；这张图描述价格谈判核心，不代表ANL也有自然语言generator，更不代表所有卖方线程都做联合最优规划。

最后收束story：我们希望论证显式候选、后果评估和受约束执行如何把预测转化为收益。已有控制实验更支持候选覆盖的价值；响应模型失配时，好计划也可能被错误排序。因此这张图讲可检验的决策机制，不宣称三个方框本身是首创，也不宣称belief已在所有环境带来收益。

**讨论点：**哪些候选、后续策略和评分设计构成可检验的贡献？如何区分候选覆盖和预测准确性的作用？

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 3 页：Before the results: how BPG and the baselines choose actions

**建议讲法**

先把名字讲清楚。BPG从公开历史更新卖方底价概率，用响应模型给报价路径评分，再锁定动作交给语言模型表达。不是先生成很多话术再选一句。Direct是LLM直接作一次决策。OS让LLM提出多个候选、模拟每个候选之后的对话并选收益最高者。OG由代码规定让步日程和接受阈值，LLM主要负责表达。BPG使用离线拟合模型和在线belief更新；OS主要做在线模拟，预算尚未完全匹配。环境里额外的Boulware、Bayes和RUFL会在出现时说明。OS+BPG以及static/transfer/refit是混合或消融，不是独立外部算法。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S03: Simple 经典 baseline 修复与结果](/work5/qixint/negotiation_final/docs/shared/2026-10-11_经典baseline补充_结果_CN.md)；[E01: Arena 五组同协议比较](/work5/qixint/negotiation_final/docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_结果_CN.md)

## 第 4 页：SimpleEnv: compare against several price-setting strategies

**建议讲法**

这是基于商品历史价格的单买单卖、单商品自然语言谈判。双方知道自己的预算或成本，买方看不到测试卖方真实成本，每局最多6轮；同样使用Qwen3-30B-A3B。本页是修复解析后的128商品乘4次rollout，每方法512局。OG按线性日程让步；Boulware把让步放到后期；ZS用报价更新成本belief再按规则出价。ASTRA这一行明确是加BPG belief的价格适配探索，不是原始ASTRA论文成绩。BPG+reader得分0.610，相对OG提升0.124，区间[0.084,0.164]；成交率几乎相同，但成交价更低。这一批没有同协议Direct和OS，因此不把下一页分数混进本表。原ASTRA价格版0.080来自另一批，仍保留在报告。

**依据：**[S03: Simple 经典 baseline 修复与结果](/work5/qixint/negotiation_final/docs/shared/2026-10-11_经典baseline补充_结果_CN.md)

## 第 5 页：SimpleEnv: restore the full OS and hybrid comparison

**建议讲法**

这是Simple的另一项实验，32商品，每件20局，4方法，分别做保留历史R与每局重置S，共5120局。20是局数，不是单局轮数。Direct、OS、OS换BPG对手模块、完整BPG均列出，读者才能看到系统提升和中间变体。BPG在R为0.554，S为0.590，对应OS0.153与0.144；只替换对手模块没有收益。两列是同一实验的两种交互条件，但和上一页的商品子集、版本不同，不得把0.610拿来直接减这里OS。混合行也不是严格posterior-only消融，后面会看控制更细的机制实验。

**依据：**[S04: Simple OS 20局与重复博弈](/work5/qixint/negotiation_final/docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md)

## 第 6 页：Arena: Direct, OS, a hybrid, and two BPG variants

**建议讲法**

Arena这里同样是单买单卖，不是多卖方市场。卖家先开价，买方估值固定63，卖方成本21到57且设为私有；每局10回合，每方最多4次提议，成交收益为63减价格，未成交为0。同一32卖方成本乘20局，在R/S分别测5组，共6400局；双方Qwen3-30B-A3B。Direct是strategic brainstorming单次采样，OS是5候选模拟。混合行用BPG推演整条后续路径，因此不只是更换belief。两版BPG分别直接加载Simple产物与使用512局训练对话在Arena重拟合。重拟合版R/S均胜OS；迁移版S低于OS，说明适配很重要。注意这一批卖方常在语言中透露成本，隐变量推断难度有限。后页的卖方变化是独立确认，不能混表。

**依据：**[E01: Arena 五组同协议比较](/work5/qixint/negotiation_final/docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_结果_CN.md)；[E02: Arena 私有成本协议与实现](/work5/qixint/negotiation_final/docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_设计_CN.md)

## 第 7 页：Arena: gains depend on the seller and interaction setting

**建议讲法**

Arena不是所有条件都胜。重复设置中三个30B卖家行为条件有显著优势，4B这一行没有；独立局设置的四类卖家都没有显著优势。统计单位是完整谈判序列，而不是把序列中的每一局当作独立样本。原研究有3800局，但本页只保留最重要的卖家异质性结论。这支持条件性的系统有效性，不支持对所有卖家通胜，也不等于精确对上OS原论文所有分数。

**依据：**[S07: Arena OS 复现与跨卖方复核](/work5/qixint/negotiation_final/docs/shared/2026-10-31_OS复现与跨卖家对比_复核报告_CN.md)

## 第 8 页：The clearest mechanism evidence is candidate coverage

**建议讲法**

这页是最接近story核心的实验。固定OS候选和后续策略，只换成BPG评估器，真实收益变化为负0.825，没有改善证据。固定BPG评估器，只把OS候选换成结构化网格候选，收益增加1.742，Holm p约0.0469。60个固定状态、668条真实卖方分支提供了受控证据。但不能说我们已精确算出belief或planner贡献百分比；候选数量与计算预算的影响尚未完全排除。后半部分要解释的就是这些候选到底是什么。

**讨论点：**我们的增量是候选表示、候选数量，还是后续策略覆盖？需要什么最小控制来区分？

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)

## 第 9 页：AgenticPay: four methods under three model settings

**建议讲法**

AgenticPay包含多买方多卖方多商品任务，但本页主协议固定一买多卖的14任务，每方法3seeds；最多20轮，使用官方BuyerScore，精确价格与成交确认必须一致。这张图是原冻结主表，三个买卖方组合，每格42局。BPG对Direct收益较大，对OS均值也高，但公平OG仍很强。考虑11个场景簇后，两个30B设置的OS比较保留显著，Q14校正p为0.0703。三组对OG均未显著，因此不能只盯30B买方那根更高柱子。OS使用的v3和v4格式适配不同，30B是MoE；完整协议细节在报告。本页保留这些最影响结论的限制，不再加整页统计表。

**依据：**[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S21: 11场景簇统计敏感性](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/scenario_cluster_sensitivity.json)；[S22: 收益、成交、轮次、token 成本表](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/descriptive_summary.json)

## 第 10 页：AgenticPay: the Llama seller exposes a transfer limitation

**建议讲法**

仍是一买多卖14任务乘3seeds，买方Qwen14B，卖方改成Llama-3.1-8B。原冻结BPG没有在Llama上拟合，OS补测也已经完成。这里三方法均使用匹配任务种子与成交确认：OS28.064，BPG42.314，公平OG55.641。BPG比OS高14.25，但场景区间[-10.94,33.23]跨零，不能说稳定泛化优势。这组没有完整匹配Direct，不拿早期Direct批次凑四列。随后最新432局优化属于另一个预定种子研究，其平滑版对父版在Llama和Qwen均未确认改善；不是拿后期最佳模型替换本表。多商品同协议的BPG78.382与OG78.753接近，完整表保留在报告，不是新的胜利证据。

**依据：**[S11: Llama 冻结 BPG 与 OS 匹配对照](/work5/qixint/negotiation_final/runs/llama_os_control_20261107/status.json)；[S10: AgenticPay 逐版本开发、确认与迁移](/work5/qixint/negotiation_final/runs/ap_refinement_20261104/paired_analysis.json)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)

## 第 11 页：ANL2025: external agents and internal prediction variants

**建议讲法**

ANL是中心代理和多个边缘对手谈结构化多议题合同，目标是多笔交易的组合效用，不调用自然语言generator。这里只测试center角色，关闭对手效用共享，不是官方完整比赛。本页统一使用最终12新场景乘3对手组合，每方法36局；对手组合由Boulware、Linear、Conceder三类策略构成。外部baseline是Boulware2025与RUFL兼容版；后三行是相同v2规划核心的静态、未训练收缩和拟合预测，属于我们自己的消融。拟合版0.7810明显高于RUFL0.6839，但没有超过Boulware0.7818；相对收缩版只有0.00454，区间跨零。拟合模型并不必然提高决策收益。7方法完整结果保留报告，重复参数版合并展示。

**依据：**[S13: ANL2025 外部迁移与兼容层复核](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md)；[S16: ANL 拟合与最终测试比较](/work5/qixint/negotiation_final/runs/anl_fitted_20261104/test_comparison.json)

## 第 12 页：One failure explains why we need to inspect the implementation

**建议讲法**

用一个真实例子从结果转到实现。预算150，双方开价75，卖方回120。BPG接受120，OG继续让步到90成交。关键是BPG当时已经有2723条候选，包含OG日程，所以这里不是根本没有好动作，而是评估器把继续谈判的价值估低。立即接受预测71.82，最好新增反应路径62.07。这是可追溯案例，不是全局因果结论。接下来请沿这个问题看代码：belief怎么形成、候选怎么来、哪个函数把一个好计划排到了后面？

**讨论点：**应优化预测模型、候选空间，还是让评分对模型失配更稳健？

**依据：**[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 13 页：Step 1: represent uncertainty about the seller floor

**建议讲法**

Simple的belief不是一段模糊的性格描述。设卖方底价C、买方预算B，用r=C/B表示未知底价，在0.05到1.20上设116个网格点。每个点的概率表示这个底价假设目前有多可信。log_base保存先验和累计证据，counter_slot保存还价项，softmax后得到后验。均值、分位数、熵都由该分布算出。初始先验由历史商品信息和真实训练成本拟合回归，再用残差标准差形成离散高斯。因此不读取测试底价，但确实用过离线成本标签。

**讨论点：**底价是否足够描述当前对手？哪些行为差异应进入响应模型，而不是再塞进 belief？

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)

## 第 14 页：Step 2: turn the observed reply into evidence

**建议讲法**

每条回复可以有几种证据。行动是接受、还价、拒绝或退出；数值是卖方报价；语言由LLM抽取价格评价、坚定程度、自报底价等标签。拟合模型回答：如果真实成本是某个r，看到这条行动、还价或语言标签的可能性多大？按这些似然更新每个r的权重。latest模式只保留最近还价因子，防止相关的重复报价不断把posterior压得过尖；不合法因子会跳过并记录。它是带温度和相关性处理的近似Bayes，不能说严格独立或精确识别对手。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)

## 第 15 页：Step 3: reader and calibration control the strength of evidence

**建议讲法**

reader与前面的LLM抽标签不是同一个模块。它是TF-IDF文本加四个数值特征的逻辑回归，预测我方报价是否已经覆盖卖方底价。若输出q较大，就提高C小于当前报价的假设权重；按训练基率修正，避免重复引入先验。它不直接输出应该报多少钱。校准再控制posterior离开prior的程度。beta=0回到先验，beta=1保留全部证据，中间值降低证据影响。证据权重用训练交叉拟合，reader和校准用留出商品CRPS选择；不是在测试集按利润挑beta。尤其要说清楚：这是Simple的reader/cal变体，不是AgenticPay主版本已经使用的模块。

**讨论点：**更好的校准是否改变候选排序？应同时报告预测误差、动作改变和收益。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)

## 第 16 页：Step 4: predict the response to a hypothetical action

**建议讲法**

planner要比较没做过的动作，因此需要反事实响应函数。Simple将当前报价、假设成本、时间、自己的让步和双方价差等作为特征，调用标准化后的多分类逻辑回归，输出接受、还价、拒绝或退出概率。还价分布来自平滑统计。对每个假设成本都计算一遍，再由当前belief加权。这样同样的belief，换响应模型，也会换动作排序。AgenticPay则用阶段概率表和平均让步模型，公式如右边；不能假装各环境都使用Simple分类器。均值模型压缩了语言和非平稳行为，这正是OG案例和Llama修正想检查的地方。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[N03: 历史轨迹机制诊断](/work5/qixint/negotiation_final/runs/ap_llama_repair_20261110/historical_diagnosis.json)

## 第 17 页：Step 5: enumerate a structured candidate bank

**建议讲法**

候选不是让LLM随便写N句话。Simple枚举开价、终价和让步形状：xk=xstart+(xend-xstart)乘归一化时间的g次方。开价默认步长0.01B，终价步长0.025B，g取0.5、1、2、3，再加保持原价。范围和历史报价限制后去重，offer_support可用训练日志的第5百分位数约束支持范围。候选数随状态变化，可能数千，并不是与OS一样只有5个。AgenticPay候选另实现：最多8轮的部分路径加跟随报价，以及24条反应式全程路径。它含OG线性路径；v1开局半预算是开发选定规则，不是该轮搜索结果。

**讨论点：**需要比较同样数量的结构化候选和LLM候选，才能区分表示与覆盖数量。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 18 页：Step 6: score each plan under the belief

**建议讲法**

对每条路径，先固定一个假设成本r，逐轮计算尚未结束的概率、本轮成交概率以及成交效用；退出和未成交用相应outside value。把所有轮次贡献加起来，再对r按posterior平均。Simple的效用用价格和成本归一化，AgenticPay用官方BuyerScore目标，Arena则用买方剩余效用；分数不能跨环境直接比较。关键近似是：这不是完整生成每条自然语言对话，也没有精确展开所有未来观察引起的belief分支。因此它不是一般POMDP的精确求解。搜索再广，如果响应函数持续低估某类路径，仍会选错。

**讨论点：**是否需要把模型不确定性或保守评分作为实际算法差异？现有试验尚未证明修复有效。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 19 页：Step 7: choose an action, execute it, and replan

**建议讲法**

评分之后不是直接执行整条路径。planner比较最佳路径第一步、立即接受当前可支付卖方报价、退出。如果接受价值不低于路径，就接受，否则报价或退出。随后enforce检查预算等合法性，generator拿锁定价格、动作和谈话要点生成语言；检查失败可回退模板。AgenticPay还要精确价格一致及成交确认，不能把文本说接受就等同成交。下一轮得到新回复重新规划，因此候选库含OG路径也不保证实际整局走OG。锁定数字不消除话术影响，当前模型也没有精确模拟任意说法的后果。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 20 页：What is trained, and what is only searched?

**建议讲法**

这页回答是否需要提前训练。主DT planner是代码枚举和评分，没有梯度训练权重。离线训练的是成本先验、响应模型、还价/语言统计、reader；校准和参数在训练或开发中选。Simple训练标签可以用历史真实成本，测试不能读当前成本。商品级分折避免同一商品多条回复泄漏。AP基础拟合有1164响应样本，不能说完全training-free。“训练planner”在一些实验只是选择搜索边界或四组ANL参数，不是端到端RL；另存的planner-RL才是学习策略。这些成本必须和OS的在线计算区别披露。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S06: 单体 RL 对照及预算限制](/work5/qixint/negotiation_final/docs/simple/2026-09-30_同预算单体RL对照结果_CN.md)

## 第 21 页：What is shared across environments, and what is adapted?

**建议讲法**

统一的不是一组完全相同参数，而是可检查的预测、候选、评分和执行流程。Arena复用Simple的GridBelief和DecisionPlanner，但动作和效用变了，而且要区分直接加载Simple产物和Arena重新拟合两版。AgenticPay是126点成本网格、阶段响应表和线程协议，没有原样用Simple reader；当前主要逐线程规划，不是所有卖方与商品的联合最优分配。ANL用频率偏好和接受模型、结构化outcome和组合效用，没有自然语言generator。这样的差异支持带adapter的迁移研究，不能声称一个冻结通用策略解决所有环境。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S13: ANL2025 外部迁移与兼容层复核](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md)

## 第 22 页：Why can two best-of-N planners behave differently?

**建议讲法**

best-of-N只是最后选最优的外壳。OS由LLM提出候选，再用模拟对手滚动对话。BPG枚举数值日程，用拟合响应和成本belief算期望效用；候选空间、未来策略、评分器与资源都不同。OG则不用拟合对手模型，按预算一半到全预算的让步轨迹加阈值接受。它很容易覆盖一个有效慢让步策略，也没有BPG评分失配的同样风险。已有控制实验支持候选覆盖，但不能把全部系统差值归因于belief。接下来应匹配候选和后续策略换评估器，固定评估器换生成方式，并同时控制数量与预算。

**讨论点：**论文究竟强调候选家族、响应建模，还是两者在固定预算下的组合？

**依据：**[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)；[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[L10: OS, ICML 2026](https://proceedings.mlr.press/v306/liu26ef.html)；[L11: OG-Narrator, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.213/)

## 第 23 页：Locate the contribution against the closest prior work

**建议讲法**

文献不再逐篇占很多页，只保留会改变贡献判断的几条。ASTRA和GLEE已有模型、求解器和语言分工；BOND、Preference Estimation和BEDA已有概率belief与决策连接；TERMS已有预测和控制区分。因此框架方框和准确belief未必高收益都不能单独说首次。我们需要展示具体候选与后续策略的增量、固定条件下的收益证据、以及响应失配的可重复边界。实验上优先补忠实ASTRA和作者ICL-MF。现有AP ASTRA-like不等于原算法；是否值得做CaSiNo取决于我们保留多议题主张的程度。

**依据：**[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L02: BOND, arXiv 2026](https://arxiv.org/abs/2605.04507)；[L05: TERMS-Bench, arXiv 2026](https://arxiv.org/abs/2605.13909)；[L06: GLEE hybrid solver, arXiv 2026](https://arxiv.org/abs/2610.37397)；[L07: MERIT / ICL-MF, ACL 2026](https://aclanthology.org/2026.acl-long.1155/)

## 第 24 页：Story to discuss: from candidate plans to realized utility

**建议讲法**

建议story这样收束：自然语言谈判的关键不是输出一个听起来合理的对手分析，而是把可行策略放入候选、准确比较其后果并执行。我们给出一套具体实现，已有部分系统收益和候选覆盖证据；跨卖家、协议和强OG比较揭示响应假设的适用范围。这是候选定位，不是已经证明新意足够。请老师决定三点：第一是否把具体搜索机制作为核心而不要求belief普遍显著；第二最小补测是否是忠实ASTRA、ICL-MF及候选预算控制；第三是否收窄多卖家联合优化和优于RL等现有证据不足的主张。不要再以追逐某个seed上战胜OG作为无限迭代目标。

**讨论点：**哪一个可检验的机制足以构成主贡献？哪些补测会改变投稿判断，哪些只是增加实验数量？

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L07: MERIT / ICL-MF, ACL 2026](https://aclanthology.org/2026.acl-long.1155/)

## 第 25 页：If asked: what about reinforcement-learning baselines?

**建议讲法**

项目有Simple单体RL和planner-RL探索，但不是完整同预算RLVR复现。训练器是group-relative policy-gradient加LoRA，不含标准PPO重要性比率clipping，训练日程也不同。BPG另用了历史拟合数据，不能只比新增rollout。若论文说优于训练或更省数据，必须补充分训练的同预算代表；否则清楚限定为结构化决策研究，不必训练PPDPP、DPDP、DMNA、SPIRAL全部方法。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S06: 单体 RL 对照及预算限制](/work5/qixint/negotiation_final/docs/simple/2026-09-30_同预算单体RL对照结果_CN.md)；[L08: RLVR negotiation, arXiv 2026](https://arxiv.org/abs/2604.09855)

## 第 26 页：If asked: where should the next external test be?

**建议讲法**

先完成关键对照再扩环境。CaSiNo适合忠实ASTRA或BOND，但不是多卖家；TERMS适合预测控制诊断，但本次未确认可运行源码；MagenticMarketplace是真多商家选择，需要调度与搜索适配；ANL已有接口，可比较对应强代理。完整69项文献表和全部历史结果在中文报告，不需要在会议中逐页展示。CANO说明并发采购与价格上限已有人研究，不能把多线程环境当成我们的联合规划贡献。

**依据：**[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L05: TERMS-Bench, arXiv 2026](https://arxiv.org/abs/2605.13909)；[L09: CANO, arXiv 2026](https://arxiv.org/abs/2610.06017)；[L12: Magentic Marketplace, arXiv 2025](https://arxiv.org/abs/2510.25779)
