# 核心结果与实现讨论：英文 PPT 中文讲稿

对应：[16页英文PPT](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Core_Results_Short_Story_EN.pptx)、[PDF预览](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Core_Results_Short_Story_EN.pdf)。正文16页，详细实现另见原26页版与完整报告。实验沿用2026-11-10 20:01冻结快照，并恢复既有多baseline结果，不新增或重选实验。

**会议路线：**第1页开场；第2页架构overview，第3–4页介绍baseline和OG；第5–13页讲环境与核心结果；第14–16页用3页收束设计、迁移和论文贡献。Story本身共4页（第2、14、15、16页），另有2页baseline说明。删除逐步函数与参数展开，完整细节保留在报告和上一版材料中。

**OG 专页：**第4页区分已确认的SimpleEnv收益、特定设置的在线token节省、尚未显著的30B买方均值优势，并说明OG不需要任务专用离线拟合。

**改进版覆盖范围：**旧版有111任务全集与旧联合版56多卖方研究；v1_probe与动态版的主要确认是14个一买多卖任务、14个多商品多卖方任务，各3seeds，并非111或56全覆盖。后续Llama修正主要在14个一买多卖任务上对Qwen/Llama两类卖方确认。冻结v1另有30B买方与30B卖方扩展；后续修正未完整重跑这些模型设置。重复seed不是新增任务。

**这次修订：**Simple恢复5组经典策略与4组OS实验；Arena恢复5组同协议矩阵，另保留跨卖方确认；AgenticPay保留4方法主矩阵和Llama三方法对照；ANL恢复Boulware、RUFL及静态/收缩/拟合版本。外部baseline与本方法消融明确分开。各环境首次出现均说明角色、信息、协议、样本和指标；不同实验批次不拼成单一排行榜。

**删减内容：**主讲不再逐轮展示开发排行榜、三轮修正全表、历史111/56任务、成本专题和ANL所有消融。结果与负结果仍保留在[完整中文报告](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG完整报告_文献与最新结果版_CN.md)及[40页详细版](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Wrapup_Literature_Updated_EN.pptx)，不会因为缩短PPT而删除证据。

**开场：**“这次想先用几页结果说明我们已经证明什么，然后把一次决策拆开，和您讨论哪些具体实现值得写成论文贡献。重点不是展示实验数量。”

## 第 1 页：BPG: evidence first, implementation next

**建议讲法**

先用一页讲清BPG和主要baseline分别怎么选动作，再按环境说明规则并展示多组结果。最后用三页概括核心设计、迁移范围和贡献定位，不逐项讲函数与参数。一句话结论是：部分本地对照有系统收益，候选覆盖有受控证据，但AgenticPay没有稳定超过公平OG。我们不会把三模块架构本身说成首创。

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

## 第 4 页：OG: a strong fixed schedule; where BPG adds value

**建议讲法**

OG的价格由代码决定：从半预算线性增加到全预算。若当前卖方报价低于计划价格，接受卖方报价，否则继续报价。随后LLM表达，代码锁定价格；公平OG还与BPG共享公开上下文和成交确认。它不需要BPG的任务专用离线响应拟合。BPG的区别是根据历史和对手预测，在多种报价路径、立即接受与退出之间选择。已确认的具体优势：Simple修复解析后的同批比较0.610对0.485，提升0.124，区间不跨零。Qwen14B的多卖方与多商品两组合计，BPG在线买方tokens比公平OG少61.3%，但没有计算离线成本。30B买方对14B卖方的均值81.67对73.69，差约8分，但不显著。因此我们能讲收益或在线成本在特定设置的优势，不能讲在AgenticPay稳定胜过OG。OG简单、免拟合，也正是必须认真比较它的原因。

**依据：**[S03: Simple 经典 baseline 修复与结果](/work5/qixint/negotiation_final/docs/shared/2026-10-11_经典baseline补充_结果_CN.md)；[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S10: AgenticPay 逐版本开发、确认与迁移](/work5/qixint/negotiation_final/runs/ap_refinement_20261104/paired_analysis.json)；[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)

## 第 5 页：SimpleEnv: compare against several price-setting strategies

**建议讲法**

这是基于商品历史价格的单买单卖、单商品自然语言谈判。双方知道自己的预算或成本，买方看不到测试卖方真实成本，每局最多6轮；同样使用Qwen3-30B-A3B。本页是修复解析后的128商品乘4次rollout，每方法512局。OG按线性日程让步；Boulware把让步放到后期；ZS用报价更新成本belief再按规则出价。ASTRA这一行明确是加BPG belief的价格适配探索，不是原始ASTRA论文成绩。BPG+reader得分0.610，相对OG提升0.124，区间[0.084,0.164]；成交率几乎相同，但成交价更低。这一批没有同协议Direct和OS，因此不把下一页分数混进本表。原ASTRA价格版0.080来自另一批，仍保留在报告。

**依据：**[S03: Simple 经典 baseline 修复与结果](/work5/qixint/negotiation_final/docs/shared/2026-10-11_经典baseline补充_结果_CN.md)

## 第 6 页：SimpleEnv: restore the full OS and hybrid comparison

**建议讲法**

这是Simple的另一项实验，32商品，每件20局，4方法，分别做保留历史R与每局重置S，共5120局。20是局数，不是单局轮数。Direct、OS、OS换BPG对手模块、完整BPG均列出，读者才能看到系统提升和中间变体。BPG在R为0.554，S为0.590，对应OS0.153与0.144；只替换对手模块没有收益。两列是同一实验的两种交互条件，但和上一页的商品子集、版本不同，不得把0.610拿来直接减这里OS。混合行也不是严格posterior-only消融，后面会看控制更细的机制实验。

**依据：**[S04: Simple OS 20局与重复博弈](/work5/qixint/negotiation_final/docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md)

## 第 7 页：Arena: Direct, OS, a hybrid, and two BPG variants

**建议讲法**

Arena这里同样是单买单卖，不是多卖方市场。卖家先开价，买方估值固定63，卖方成本21到57且设为私有；每局10回合，每方最多4次提议，成交收益为63减价格，未成交为0。同一32卖方成本乘20局，在R/S分别测5组，共6400局；双方Qwen3-30B-A3B。Direct是strategic brainstorming单次采样，OS是5候选模拟。混合行用BPG推演整条后续路径，因此不只是更换belief。两版BPG分别直接加载Simple产物与使用512局训练对话在Arena重拟合。重拟合版R/S均胜OS；迁移版S低于OS，说明适配很重要。注意这一批卖方常在语言中透露成本，隐变量推断难度有限。后页的卖方变化是独立确认，不能混表。

**依据：**[E01: Arena 五组同协议比较](/work5/qixint/negotiation_final/docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_结果_CN.md)；[E02: Arena 私有成本协议与实现](/work5/qixint/negotiation_final/docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_设计_CN.md)

## 第 8 页：Arena: gains depend on the seller and interaction setting

**建议讲法**

Arena不是所有条件都胜。重复设置中三个30B卖家行为条件有显著优势，4B这一行没有；独立局设置的四类卖家都没有显著优势。统计单位是完整谈判序列，而不是把序列中的每一局当作独立样本。原研究有3800局，但本页只保留最重要的卖家异质性结论。这支持条件性的系统有效性，不支持对所有卖家通胜，也不等于精确对上OS原论文所有分数。

**依据：**[S07: Arena OS 复现与跨卖方复核](/work5/qixint/negotiation_final/docs/shared/2026-10-31_OS复现与跨卖家对比_复核报告_CN.md)

## 第 9 页：The clearest mechanism evidence is candidate coverage

**建议讲法**

这页是最接近story核心的实验。固定OS候选和后续策略，只换成BPG评估器，真实收益变化为负0.825，没有改善证据。固定BPG评估器，只把OS候选换成结构化网格候选，收益增加1.742，Holm p约0.0469。60个固定状态、668条真实卖方分支提供了受控证据。但不能说我们已精确算出belief或planner贡献百分比；候选数量与计算预算的影响尚未完全排除。后半部分要解释的就是这些候选到底是什么。

**讨论点：**我们的增量是候选表示、候选数量，还是后续策略覆盖？需要什么最小控制来区分？

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)

## 第 10 页：AgenticPay: four methods under three model settings

**建议讲法**

AgenticPay包含多买方多卖方多商品任务，但本页主协议固定一买多卖的14任务，每方法3seeds；最多20轮，使用官方BuyerScore，精确价格与成交确认必须一致。这张图是原冻结主表，三个买卖方组合，每格42局。BPG对Direct收益较大，对OS均值也高，但公平OG仍很强。考虑11个场景簇后，两个30B设置的OS比较保留显著，Q14校正p为0.0703。三组对OG均未显著，因此不能只盯30B买方那根更高柱子。OS使用的v3和v4格式适配不同，30B是MoE；完整协议细节在报告。本页保留这些最影响结论的限制，不再加整页统计表。

**依据：**[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S21: 11场景簇统计敏感性](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/scenario_cluster_sensitivity.json)；[S22: 收益、成交、轮次、token 成本表](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/descriptive_summary.json)

## 第 11 页：AgenticPay: the Llama seller exposes a transfer limitation

**建议讲法**

仍是一买多卖14任务乘3seeds，买方Qwen14B，卖方改成Llama-3.1-8B。原冻结BPG没有在Llama上拟合，OS补测也已经完成。这里三方法均使用匹配任务种子与成交确认：OS28.064，BPG42.314，公平OG55.641。BPG比OS高14.25，但场景区间[-10.94,33.23]跨零，不能说稳定泛化优势。这组没有完整匹配Direct，不拿早期Direct批次凑四列。随后最新432局优化属于另一个预定种子研究，其平滑版对父版在Llama和Qwen均未确认改善；不是拿后期最佳模型替换本表。多商品同协议的BPG78.382与OG78.753接近，完整表保留在报告，不是新的胜利证据。

**依据：**[S11: Llama 冻结 BPG 与 OS 匹配对照](/work5/qixint/negotiation_final/runs/llama_os_control_20261107/status.json)；[S10: AgenticPay 逐版本开发、确认与迁移](/work5/qixint/negotiation_final/runs/ap_refinement_20261104/paired_analysis.json)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)

## 第 12 页：ANL2025: external agents and internal prediction variants

**建议讲法**

ANL是中心代理和多个边缘对手谈结构化多议题合同，目标是多笔交易的组合效用，不调用自然语言generator。这里只测试center角色，关闭对手效用共享，不是官方完整比赛。本页统一使用最终12新场景乘3对手组合，每方法36局；对手组合由Boulware、Linear、Conceder三类策略构成。外部baseline是Boulware2025与RUFL兼容版；后三行是相同v2规划核心的静态、未训练收缩和拟合预测，属于我们自己的消融。拟合版0.7810明显高于RUFL0.6839，但没有超过Boulware0.7818；相对收缩版只有0.00454，区间跨零。拟合模型并不必然提高决策收益。7方法完整结果保留报告，重复参数版合并展示。

**依据：**[S13: ANL2025 外部迁移与兼容层复核](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md)；[S16: ANL 拟合与最终测试比较](/work5/qixint/negotiation_final/runs/anl_fitted_20261104/test_comparison.json)

## 第 13 页：One failure explains why we need to inspect the implementation

**建议讲法**

用一个真实例子从结果转到实现。预算150，双方开价75，卖方回120。BPG接受120，OG继续让步到90成交。关键是BPG当时已经有2723条候选，包含OG日程，所以这里不是根本没有好动作，而是评估器把继续谈判的价值估低。立即接受预测71.82，最好新增反应路径62.07。这是可追溯案例，不是全局因果结论。接下来请沿这个问题看代码：belief怎么形成、候选怎么来、哪个函数把一个好计划排到了后面？

**讨论点：**应优化预测模型、候选空间，还是让评分对模型失配更稳健？

**依据：**[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 14 页：The design: make predictions change a concrete decision

**建议讲法**

这页只讲三个设计，不讲网格数量和分类器公式。第一，保留对卖方底价的多种可能；第二，把可执行报价与后续让步路径明确放入候选；第三，用预测收益比较这些路径以及立即接受和退出，只执行当前一步。主要故事不是更准确的belief必然有用，而是预测要通过候选和评分改变动作。已有控制实验更支持候选覆盖的价值；如果响应模型失配，候选中有好策略仍可能被排错。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 15 页：Transfer the decision process; disclose data and adapters

**建议讲法**

统一的是预测、候选、评分、执行的流程，并不是每个环境都用完全相同的模型和参数。Simple与Arena复用主要规划代码；AgenticPay适配线程、价格确认和评分；ANL是结构化合同，不包含语言生成。AgenticPay主版本的基础模型来自Qwen14B原生与早期BPG轨迹，共1164个响应样本，按场景组留出，训练使用历史底价标签，测试不能读当前底价。候选族和部分规则是人工设计、开发选择；主规划器不做端到端RL，买方LLM也未微调。这样介绍可以同时讲复用和成本：不能说完全免训练，也不能用旧版111任务覆盖替新版背书。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S18: 旧111任务论文版 AgenticPay](/work5/qixint/negotiation_final/docs/agenticpay/2026-09-29_论文版本对齐_BPG_Qwen3-14B结果_CN.md)；[S19: 旧56任务联合belief研究](/work5/qixint/negotiation_final/docs/shared/2026-10-03_AgenticPay联合belief-planner_结果_CN.md)

## 第 16 页：The paper story: useful search, with measured limits

**建议讲法**

建议用三句话收束。我们显式构造报价和后续策略，把对手预测接到可执行选择上；Simple和Arena有系统收益与候选覆盖证据；AgenticPay和ANL揭示强规则基线与模型失配的边界。三个模块本身已有ASTRA等先例，贡献需要落在具体策略搜索和可复查机制，而不是方框图。当前也没有证明AgenticPay稳定超过公平OG。请老师决定：是否接受这个较窄的定位，以及哪项匹配对照最可能改变论文判断。具体文献、训练公式、所有修正版留在完整报告，会议不再逐页展开。

**讨论点：**能否以具体候选搜索机制为主贡献？优先补哪个对照，能真正改变论文结论？

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L07: MERIT / ICL-MF, ACL 2026](https://aclanthology.org/2026.acl-long.1155/)
