# 英文 PPT 逐页中文讲稿：文献与最新结果版

对应：[英文PPT](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Wrapup_Literature_Updated_EN.pptx)、[英文PDF预览](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Wrapup_Literature_Updated_EN.pdf)、[完整中文报告](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG完整报告_文献与最新结果版_CN.md)。

材料快照：2026-11-10 20:01（北京时间）。共40页；主讲到第29页，后面为备用证据与实现/文献附录。

**20分钟路线：**第1、2、4、5、6、7、8、11、12、14、15、18、28、29页。第1–8页约6分钟建立问题、框架及新意边界；第11、12、14、15、18页约7分钟讲系统、机制与失败例子；第28页约3分钟讲最新完成结果；第29页约4分钟决定论文定位与必要实验。其他结果页供追问，勿逐页堆数字。

**开场建议：**“今天希望确认论文究竟讲什么。我们有部分系统收益和候选机制证据，但最新修正没有稳定胜过OG。文献核查也发现很接近的框架，所以我会先说明已有工作，再解释我们的实验证据及缺口。”

**三个表达边界：**数字属于同一表内冻结批次；不把均值领先说成稳定胜出；不把建议实验说成已经完成。第二部分技术问题可跳到第34–37页。

## 第 1 页：BPG Negotiation: Wrapup

**建议讲法：**

今天的重点是收尾后的证据究竟支持什么。我们保留belief、planner、generator三模块，但将主要贡献收窄到结构化搜索和可执行规划。各环境的负结果与公平性限制都会一起展示。Llama OS已完成。最新432局修正也已完成，仍未证明稳定胜过OG。文献更新要求重新审视贡献。

**依据：**[S01: 架构、训练来源与历史结果总览](/work5/qixint/negotiation_final/docs/shared/2026-11-05_BPG_Wrapup_导师汇报版_CN.md)；[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)

## 第 2 页：One-minute summary

**建议讲法：**

先给结论。系统对Direct和部分OS有明确收益；固定评估器的机制实验支持结构化候选覆盖。AgenticPay没有稳定超过公平OG，Llama和ANL都有局限。我们不再把belief必须在每个环境显著作为论文前提。 这些是本地证据，不是统一SOTA。文献显示框架组合已有先例，我们需要确认具体算法和实验增量。

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S21: 11场景簇统计敏感性](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/scenario_cluster_sensitivity.json)

## 第 3 页：The task changes across environments

**建议讲法：**

四类环境的分数不能横向比较。Simple和Arena主要是单卖方谈判，AgenticPay有多卖方多商品，ANL是结构化多对手组合效用而不是自然语言。我们共享方法结构，但并不是一套完全不变的代码。

**依据：**[S01: 架构、训练来源与历史结果总览](/work5/qixint/negotiation_final/docs/shared/2026-11-05_BPG_Wrapup_导师汇报版_CN.md)；[S13: ANL2025 外部迁移与兼容层复核](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md)；[S18: 旧111任务论文版 AgenticPay](/work5/qixint/negotiation_final/docs/agenticpay/2026-09-29_论文版本对齐_BPG_Qwen3-14B结果_CN.md)

## 第 4 页：One buyer, three responsibilities

**建议讲法：**

用三个简单问题解释架构：对方可能怎么回应，我应该采取什么动作，我该怎样表达。离线响应模型是独立训练产物；在线只用公开历史更新判断。价格和接受动作由代码锁定。多卖方环境仍需要线程、商品和成交协议适配。 底价分布描述当前对手，response model描述给定动作会怎样回应。两者不是同一件事。这个模块划分不是新意本身。

**依据：**[S01: 架构、训练来源与历史结果总览](/work5/qixint/negotiation_final/docs/shared/2026-11-05_BPG_Wrapup_导师汇报版_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 5 页：OS and OG are substantive baselines

**建议讲法：**

OS本身也是生成候选、模拟未来、选择最好，所以best-of-N不是创新点。OG则用规则决定价格、LLM负责表达，是直接挑战我们贡献的强基线。本地OG还拿到了相同上下文和成交确认适配。BPG与OS的训练资源并不完全相同。

**依据：**[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)；[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)

## 第 6 页：Structured negotiation already has strong precedents

**建议讲法：**

先把新意边界说明白。OG已经把价格和话术分开，ASTRA把对手理解和工具报价优化结合，GLEE更直接使用贝叶斯对手模型、数值求解器和LLM话术。所以不能说我们第一次提出这三个模块。这里不是承认项目没有价值，而是把需要证明的差异具体化：搜索了哪些策略、用什么响应模型评分、怎样保证合法执行、在什么条件下产生收益。OS已确认是ICML2026正式论文，ASTRA为EMNLP2025；GLEE按预印本介绍，不抬高发表状态。

**依据：**[L10: OS, ICML 2026](https://proceedings.mlr.press/v306/liu26ef.html)；[L11: OG-Narrator, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.213/)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L06: GLEE hybrid solver, arXiv 2026](https://arxiv.org/abs/2610.37397)

## 第 7 页：Belief quality and decision quality are already distinct questions

**建议讲法：**

BOND维护概率偏好并蒸馏，但主要结果来自离线对话重放，不能直接与我们的在线利润比较。它还发现改动学生显式posterior很少改变动作。TERMS通过oracle posterior和真实类型干预检验预测与控制，发现准确belief不一定带来收益。Preference Estimation已有语言证据概率融合，BEDA已有belief约束战略动作。因此我们的增量不能只说更显式或更可解释，而应展示闭环中哪种候选和评估组合改变了行为及收益。

**依据：**[L02: BOND, arXiv 2026](https://arxiv.org/abs/2605.04507)；[L03: Preference Estimation, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1398.pdf)；[L04: BEDA, AAMAS 2026 extended abstract](https://www.ifaamas.org/Proceedings/aamas2026/pdfs/ZJJG5330.pdf)；[L05: TERMS-Bench, arXiv 2026](https://arxiv.org/abs/2605.13909)

## 第 8 页：A defensible research question is more specific

**建议讲法：**

建议用这个问题组织后半段：候选覆盖、后续策略、评估器和执行约束分别起什么作用？当前最直接证据来自Arena固定因素实验，但数量和计算预算尚未完全排除。Simple与Arena有系统收益，AgenticPay有强OG边界，ANL说明复杂模型不自动占优。这些结果可以组成机制研究；是否足以成为目标会议贡献，仍要看更强对照后的差异。要避免把负结果重新命名成贡献，也避免把文献共同的问题写成我们的首次发现。

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L05: TERMS-Bench, arXiv 2026](https://arxiv.org/abs/2605.13909)

## 第 9 页：Add decisive controls, not every published method

**建议讲法：**

新增方法建议控制在两类。第一是忠实ASTRA：Simple已有价格适配，但多议题LP会退化；AgenticPay的同名实现明确是轻量近似，所以不能当原版已经比过。第二是作者ICL-MF提示，让模型自己按效用推理，检验复杂模块是否超过一个好的prompt。BOND和TERMS必须讨论，但不是都要硬塞进AgenticPay。若论文说比训练更好，完整同预算RLVR就必须补；若不保留该主张，可如实报告小预算RL探索，不必重训所有RL论文。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L07: MERIT / ICL-MF, ACL 2026](https://aclanthology.org/2026.acl-long.1155/)；[L08: RLVR negotiation, arXiv 2026](https://arxiv.org/abs/2604.09855)

## 第 10 页：Evidence is organized by question

**建议讲法：**

这里区分系统有效、机制、迁移和边界，不把不同批次凑成一个排行榜。当前504局AgenticPay主表含420新增和84复用；各行有开发和复用样本，不能简单加总为独立样本量。

**依据：**[S04: Simple OS 20局与重复博弈](/work5/qixint/negotiation_final/docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md)；[S07: Arena OS 复现与跨卖方复核](/work5/qixint/negotiation_final/docs/shared/2026-10-31_OS复现与跨卖家对比_复核报告_CN.md)；[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S16: ANL 拟合与最终测试比较](/work5/qixint/negotiation_final/runs/anl_fitted_20261104/test_comparison.json)

## 第 11 页：SimpleEnv: gains beyond direct prompting

**建议讲法：**

Simple的本地实验是比较强的系统证据。基础BPG相对native有很大提升；另一个修复解析后的OG对照中，reader版0.610对OG0.485，两者成交率接近，因此不是单纯多成交。注意这些是不同批次，不将其当同一表中的完全等预算消融。

**依据：**[S03: Simple 经典 baseline 修复与结果](/work5/qixint/negotiation_final/docs/shared/2026-10-11_经典baseline补充_结果_CN.md)；[S06: 单体 RL 对照及预算限制](/work5/qixint/negotiation_final/docs/simple/2026-09-30_同预算单体RL对照结果_CN.md)

## 第 12 页：OS: twenty games, not twenty turns

**建议讲法：**

这里的20是20次谈判局。R跨局保留历史，S每局重置。完整BPG明显超过OS，但仅把BPG对手模块接到OS并没有提升，因此不能把全部差值归给belief。两个方法还存在离线数据与结构变化，不能声称完全同训练预算。

**依据：**[S04: Simple OS 20局与重复博弈](/work5/qixint/negotiation_final/docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md)

## 第 13 页：Arena: seller behavior changes the result

**建议讲法：**

Arena完成3800局。表里是保留历史的R设置，统计单位是十条完整序列，而非所有单局。三个30B卖方行为条件有优势，4B条件没有；独立局S的四个条件均未显著。我们复现了部分OS现象，但没有对上原论文全部绝对数字。

**依据：**[S07: Arena OS 复现与跨卖方复核](/work5/qixint/negotiation_final/docs/shared/2026-10-31_OS复现与跨卖家对比_复核报告_CN.md)

## 第 14 页：Candidate coverage has the clearest mechanism evidence

**建议讲法：**

控制实验把候选和评估器分开，后续策略与话术保持一致，再用真实卖方重放。换评估器并不更好；固定评估器换结构化候选有收益。这是我们把贡献落在结构化搜索的最直接依据。区间未多重校正，主结论按Holm检验。 还不能排除候选数量和计算预算的影响，也不能把一次局部干预外推为全部环境的贡献分解。

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)

## 第 15 页：AgenticPay: original frozen comparisons

**建议讲法：**

这是当前最重要的外部主表，每格42局。BPG对Direct明显更好，相对OS也有较大均值优势，但OG很强。30B是MoE。OS在30B买方采用v4格式约束，在另两组为v3，要在论文表注中公开区分。均值图的不确定性在下一页。

**依据：**[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S21: 11场景簇统计敏感性](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/scenario_cluster_sensitivity.json)；[S22: 收益、成交、轮次、token 成本表](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/descriptive_summary.json)

## 第 16 页：Related tasks make uncertainty more important

**建议讲法：**

原定统计按14任务，后来注意Task1到4是同一夹克场景，补做11场景聚类。两个30B设置的OS比较仍显著，Q14校正p到0.070。因此不能写所有设置都稳健显著。这个敏感性分析没有改变均值，也没有替换数据。

**依据：**[S09: AgenticPay 最终原定配对统计](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/paired_analysis.json)；[S21: 11场景簇统计敏感性](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/scenario_cluster_sensitivity.json)

## 第 17 页：Why a simple OG policy can be hard to beat

**建议讲法：**

OG不是直接prompt。它由代码从半预算开始线性让步；卖方价低于计划价就精确接受。语言模型只负责表达，还共享上下文和确认适配。这种慢让步能利用愿意继续降价的卖方，因此我们不能把复杂度本身当作优势。

**依据：**[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 18 页：A good candidate can still be ranked too low

**建议讲法：**

两边先报价75，卖方同样回120。BPG直接接受，OG继续慢让步最后90成交。当时BPG有2723个候选，其中也有OG日程，所以这个例子不是没生成好策略，而是模型低估了继续谈判。它只是可核查轨迹，不是全部任务上的因果归因。

**依据：**[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 19 页：The frozen improvement helps, but does not beat fair OG

**建议讲法：**

我们保留了所有中间版本。条件模型和组合版在开发中没有达到更好结果，最后选的是一次半预算探测。冻结后主多卖方有改善，但多商品区间跨零；对公平OG没有稳定优势。不拿最好的开发seed充当最终结果。

**依据：**[S10: AgenticPay 逐版本开发、确认与迁移](/work5/qixint/negotiation_final/runs/ap_refinement_20261104/paired_analysis.json)

## 第 20 页：Llama transfer remains a difficult boundary

**建议讲法：**

Llama没有参与拟合，但此前已经看过模型输出，所以不是首次盲测。完整BPG和OG确认集分别为42.314和55.641，BPG的token也更多。匹配OS已完成；以下为完整42局结果，不能混入后续调参批次。OS v4 complete: score 28.064; paired analysis is available.

**依据：**[S10: AgenticPay 逐版本开发、确认与迁移](/work5/qixint/negotiation_final/runs/ap_refinement_20261104/paired_analysis.json)；[S11: Llama 冻结 BPG 与 OS 匹配对照](/work5/qixint/negotiation_final/runs/llama_os_control_20261107/status.json)

## 第 21 页：Lower online token use is a qualified result

**建议讲法：**

成本口径仅为买方输入加输出token，不是总成本。两个Q14确认集减少61.26%，但是BPG更早结束谈判也是调用减少的原因。离线训练成本另算，而且Llama上没有这个优势。不要把同等均值当作统计等效。

**依据：**[S10: AgenticPay 逐版本开发、确认与迁移](/work5/qixint/negotiation_final/runs/ap_refinement_20261104/paired_analysis.json)；[S22: 收益、成交、轮次、token 成本表](/work5/qixint/negotiation_final/runs/wrapup_final_20261107/descriptive_summary.json)

## 第 22 页：Training-free inference is not the current winning story

**建议讲法：**

我们不微调基础买方LLM，但主方法使用拟合模型。AgenticPay基础产物有1164响应样本和隐藏底价训练标签，测试不能读隐藏底价。Simple免拟合小实验不如OG，AgenticPay单局学习三seed也未取得优势，因此不能写training-free。

**依据：**[S01: 架构、训练来源与历史结果总览](/work5/qixint/negotiation_final/docs/shared/2026-11-05_BPG_Wrapup_导师汇报版_CN.md)；[S05: Simple 无离线拟合策略筛选](/work5/qixint/negotiation_final/docs/shared/2026-11-02_无离线拟合策略筛选_实时报告_CN.md)；[S12: 单局学习三种子验证](/work5/qixint/negotiation_final/docs/shared/2026-11-03_BPG单局学习_三seed配对分析_CN.md)

## 第 23 页：ANL: better safeguards, limited generalization

**建议讲法：**

ANL没有自然语言，是另一个结构化多对手协议。静态belief比较强，一部分原因是连续更新会错误降低接受目标。允许停止交易能解决一个目标数量例子的过度购买，但组合DP在独立确认集没有胜过静态。不要把诊断例子的1.0当泛化结果。

**依据：**[S14: ANL belief guard 研究](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL_belief诊断与改进_持续更新_CN.md)；[S15: ANL 停止交易与组合规划](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL组合规划与停止交易_持续更新_CN.md)

## 第 24 页：ANL: fitting was tested, and the gain is small

**建议讲法：**

452局研究已经完整做完：训练公开响应逻辑回归，再用训练集选planner参数，独立测试。所有受控版本共用规划核心。拟合只比未训练收缩模型高0.00454且区间跨零，和Boulware几乎同均值。样本正例少，低Brier不能说明预测已经好。

**依据：**[S16: ANL 拟合与最终测试比较](/work5/qixint/negotiation_final/runs/anl_fitted_20261104/test_comparison.json)；[S17: ANL 同参数重复性复核](/work5/qixint/negotiation_final/docs/shared/2026-11-05_ANL同参数重复性复核_CN.md)

## 第 25 页：Dynamic prediction: improvements did not generalize reliably

**建议讲法：**

这张表保留原动态版的三种子结果。Qwen两组相对v1均值提高约4分，Llama下降。多商品比OG均值高3.93，但区间跨零。684局包括开发和smoke，不能当成独立测试场景。我们不跨批次拼接最好值。这一轮提示可能存在响应模型失配，但还不能凭平均退步定位因果。

**依据：**[N01: 11月9日动态预测三种子结果](/work5/qixint/negotiation_final/runs/ap_iterative_20261109/final_analysis.json)

## 第 26 页：Anchoring the belief did not establish a repair gain

**建议讲法：**

这轮组合修正解决了两个已定位的假设问题：失败接受后的报价漂移，以及过分相信卖方低报价。确认结果Llama只比动态父版高0.84，仍比OG低8.35；Qwen略低于动态父版。六个确认区间都跨零。代码中的失配可以确认，修复是否提高收益仍必须以真实交互检验。后面最新流水线继续固定belief，只调整评分和候选。

**依据：**[N02: 11月10日修正三种子结果](/work5/qixint/negotiation_final/runs/ap_llama_repair_20261110/final_analysis.json)；[N03: 历史轨迹机制诊断](/work5/qixint/negotiation_final/runs/ap_llama_repair_20261110/historical_diagnosis.json)

## 第 27 页：Why the response model can mis-rank a useful plan

**建议讲法：**

Llama在精确接受后经常再改价，而旧模拟失败分支保持价格不变。这是有代码和轨迹支持的失配。但471次是包含同局重复尝试的动作，不是471个独立案例。同历史重放614次只有93次动作或价格改变，语言变化也会导致后续轨迹不同。因此不能说全部损失都由belief引起。它支持继续拆开候选与评估器检验，不支持先宣布修复有效。

**依据：**[N03: 历史轨迹机制诊断](/work5/qixint/negotiation_final/runs/ap_llama_repair_20261110/historical_diagnosis.json)；[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)

## 第 28 页：Latest pipeline: no confirmed gain from the selected evaluator

**建议讲法：**

这页替换旧PPT的正在运行页。432局全部完成并通过审计。固定anchored belief，只改平滑评估器、恢复候选或二者。开发中平滑版61.72略高于OG61.62，因而选定并冻结；三种子确认中两类卖方都低于父版。Llama正收益成交父版24、平滑20、OG28，均为42局。Qwen虽比OG均值高2.28，但区间很宽，不能称稳定优势。四项对比区间跨零；不以确认集重选版本，不替换主版。

**依据：**[N04: 新恢复候选实验协议](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/manifest.json)；[N05: 新恢复候选运行快照](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/status.json)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)；[N07: Recovery development selection](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/development_selection.json)

## 第 29 页：Agree on the claim before expanding the benchmark suite

**建议讲法：**

这里希望老师决定的是论文贡献，而不是再开多少实验。三模块和 belief 与决策分离已有先例；我们最有希望的证据是具体候选搜索及受控机制，但仍需更强结构化对照和预算控制。建议优先忠实 ASTRA 与作者版 ICL-MF。只有保留优于训练方法的主张时才需要完整 RLVR。最新432局没有成功，不替换原冻结主版本。请老师确认是否以机制和边界为主线，以及停止继续调参的标准。

**依据：**[S08: 固定候选／评估器机制实验](/work5/qixint/negotiation_final/docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md)；[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L07: MERIT / ICL-MF, ACL 2026](https://aclanthology.org/2026.acl-long.1155/)

## 第 30 页：Historical AgenticPay results are not the final cohort

**建议讲法：**

旧111任务给出很强的系统收益，但full与frozen差异不显著；56任务联合版本也没有总体优势。它们与最终14任务三seed版本不同，不能混成同条件排行榜。多买方旧实验替换了全部买方，也不是目标买方竞争优势。

**依据：**[S18: 旧111任务论文版 AgenticPay](/work5/qixint/negotiation_final/docs/agenticpay/2026-09-29_论文版本对齐_BPG_Qwen3-14B结果_CN.md)；[S19: 旧56任务联合belief研究](/work5/qixint/negotiation_final/docs/shared/2026-10-03_AgenticPay联合belief-planner_结果_CN.md)

## 第 31 页：Online-only variants have useful negative evidence

**建议讲法：**

Simple的免离线拟合探索中online达到0.240，比Direct好，但低于OG0.495。AgenticPay三seed单局学习相对原context和OG也没有优势。两个新增seed是在看到开发负结果后补的，必须注明追加验证，不称预注册确认。

**依据：**[S05: Simple 无离线拟合策略筛选](/work5/qixint/negotiation_final/docs/shared/2026-11-02_无离线拟合策略筛选_实时报告_CN.md)；[S12: 单局学习三种子验证](/work5/qixint/negotiation_final/docs/shared/2026-11-03_BPG单局学习_三seed配对分析_CN.md)

## 第 32 页：ANL training protocol and reproducibility checks

**建议讲法：**

训练阶段与测试明确分开。32局采集加16校准开发、96参数搜索、56策略开发、252最终测试共452。Conceder未参与这次训练但以前见过。静态同参数一次异常的12次复核一致，原异常保留不解释为调参效果。

**依据：**[S16: ANL 拟合与最终测试比较](/work5/qixint/negotiation_final/runs/anl_fitted_20261104/test_comparison.json)；[S17: ANL 同参数重复性复核](/work5/qixint/negotiation_final/docs/shared/2026-11-05_ANL同参数重复性复核_CN.md)

## 第 33 页：Traceable artifacts, not an aggregate leaderboard

**建议讲法：**

所有正式结果可回到manifest、逐任务JSON、原始调用、成本和源码快照。PPT采用可编辑图表和表格，每页备注有证据路径。旧失败样本和负版本保留。所有已列队列均有完成快照，不要为得到更高分重复运行已完成批次。新增建议未开跑。

**依据：**[N06: Recovery pipeline final paired analysis](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/final_analysis.json)；[N07: Recovery development selection](/work5/qixint/negotiation_final/runs/ap_recovery_20261110/development_selection.json)；[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)

## 第 34 页：What the belief actually stores

**建议讲法：**

Simple将卖方底价除以买方预算，离散成116个假设。内存中存对数权重和最近还价证据，均值、分位数、熵都是这条分布的统计量，不是另训的人格参数。回复的行动、数字和语言标签经过响应模型转成似然，reader再提供是否已高于底价的证据。最新还价槽避免重复计算近似同一信息。response model是在历史数据拟合的，测试时只更新当前分布。详细函数和代码行链接在中文报告第二部分。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)

## 第 35 页：The planner searches plans; fitting is a separate operation

**建议讲法：**

planner一般没有神经网络权重，也不是主版本中通过RL学出来的。代码枚举当前报价和后续让步日程，响应模型预测接受、还价或退出，再把成交概率与收益相乘求期望。只执行首步，收到回复后重新规划。增加OG日程不保证会选OG：案例里已经有该候选，却被评分低估。需要训练的是成本先验、响应分类器、还价分布及部分reader；校准和规则参数在训练或开发数据上选择。单次更新belief与离线拟合不是同一件事。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S02: OG 实现、固定轨迹与候选估值诊断](/work5/qixint/negotiation_final/docs/shared/2026-11-05_补测进展与OG机制解释_CN.md)

## 第 36 页：Shared decision structure does not mean identical implementations

**建议讲法：**

这是回答泛用性的关键。Simple是底价网格和响应拟合，Arena复用了主要价格规划核心但要映射其动作协议；AgenticPay有自己的126点底价网格和交易确认，多线程并不等于全市场联合最优。ANL是有限结构化结果、组合效用和接受估计，没有自然语言generator。共享的是可检查的决策过程与部分代码，不是一个完全不变的策略。这些差异不否定适配研究，但决定我们应使用transfer with adapters，而不是universal frozen policy。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S13: ANL2025 外部迁移与兼容层复核](/work5/qixint/negotiation_final/docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md)

## 第 37 页：The existing RL runs are exploratory, not a full RLVR comparison

**建议讲法：**

我们确实有RL探索，不是完全没做；但它不是原RLVR的完整复现。已有LoRA和group-relative policy gradient设置的训练预算及优化细节不同，BPG还用了额外历史拟合数据。不能用这些小预算结果说RL不行。PPDPP、DPDP和DMNA也说明学习planner已有成熟路线，但本轮不需要全训。若要比较训练路线，优先在最匹配的Simple协议做一个充分训练的RLVR代表，统一模型、训练商品、卖家、总交互预算和checkpoint选择，再评估真正留出的对手。

**依据：**[I01: Implementation and baseline audit](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)；[S06: 单体 RL 对照及预算限制](/work5/qixint/negotiation_final/docs/simple/2026-09-30_同预算单体RL对照结果_CN.md)；[L08: RLVR negotiation, arXiv 2026](https://arxiv.org/abs/2604.09855)

## 第 38 页：Choose a benchmark for the missing scientific question

**建议讲法：**

新benchmark不是越多越好。当前AP先补公平矩阵；ANL已经接入，要与对应赛道强代理比。CaSiNo最适合忠实ASTRA或BOND，但不是多卖家。TERMS适合分离预测和控制，源码状态尚未确认；MagenticMarketplace才是真正多商家选择，但需要搜索和调度adapter。E-CommerceBench把采购混入一年经营，短期不建议整套跑。CANO已研究并发采购与价格上限，所以不能把多seller任务中的逐线程报价说成新的联合规划。

**依据：**[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L05: TERMS-Bench, arXiv 2026](https://arxiv.org/abs/2605.13909)；[L09: CANO, arXiv 2026](https://arxiv.org/abs/2610.06017)；[L12: Magentic Marketplace, arXiv 2025](https://arxiv.org/abs/2510.25779)

## 第 39 页：Selected primary references (1/2)

**建议讲法：**

这一页用于会后查阅。标题、会议状态和链接已核对；预印本按预印本记录。部分OpenReview页面有访问验证，因此采用正式会议或作者页面交叉核验。完整清单区分正文核查与摘要筛选，公开代码入口不等于本地已跑通。

**依据：**[L01: ASTRA, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.821/)；[L02: BOND, arXiv 2026](https://arxiv.org/abs/2605.04507)；[L03: Preference Estimation, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1398.pdf)；[L04: BEDA, AAMAS 2026 extended abstract](https://www.ifaamas.org/Proceedings/aamas2026/pdfs/ZJJG5330.pdf)；[L05: TERMS-Bench, arXiv 2026](https://arxiv.org/abs/2605.13909)；[L06: GLEE hybrid solver, arXiv 2026](https://arxiv.org/abs/2610.37397)

## 第 40 页：Selected primary references (2/2)

**建议讲法：**

这一页用于会后查阅。标题、会议状态和链接已核对；预印本按预印本记录。部分OpenReview页面有访问验证，因此采用正式会议或作者页面交叉核验。完整清单区分正文核查与摘要筛选，公开代码入口不等于本地已跑通。

**依据：**[L07: MERIT / ICL-MF, ACL 2026](https://aclanthology.org/2026.acl-long.1155/)；[L08: RLVR negotiation, arXiv 2026](https://arxiv.org/abs/2604.09855)；[L09: CANO, arXiv 2026](https://arxiv.org/abs/2610.06017)；[L10: OS, ICML 2026](https://proceedings.mlr.press/v306/liu26ef.html)；[L11: OG-Narrator, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.213/)；[L12: Magentic Marketplace, arXiv 2025](https://arxiv.org/abs/2510.25779)
