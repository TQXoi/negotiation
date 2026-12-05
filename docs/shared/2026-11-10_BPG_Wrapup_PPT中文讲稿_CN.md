# 英文 PPT 对应中文讲稿

**新版讲稿：**[文献更新版逐页讲稿与20分钟路线](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_Wrapup_文献更新版_中文讲稿_CN.md)。本文件对应较早的29页PPT，保留供历史对照。

结果快照：2026-11-10 11:45（北京时间）。

## 第 1 页：BPG Negotiation: Wrapup

今天的重点是收尾后的证据究竟支持什么。我们保留belief、planner、generator三模块，但将主要贡献收窄到结构化搜索和可执行规划。各环境的负结果与公平性限制都会一起展示。Llama OS已完成。两轮追加修正未证明稳定超过OG，新增页将展示全部结论。

证据：S01, S09

## 第 2 页：One-minute summary

先给结论。系统对Direct和部分OS有明确收益；固定评估器的机制实验支持结构化候选覆盖。AgenticPay没有稳定超过公平OG，Llama和ANL都有局限。我们不再把belief必须在每个环境显著作为论文前提。

证据：S08, S09, S21

## 第 3 页：The task changes across environments

四类环境的分数不能横向比较。Simple和Arena主要是单卖方谈判，AgenticPay有多卖方多商品，ANL是结构化多对手组合效用而不是自然语言。我们共享方法结构，但并不是一套完全不变的代码。

证据：S01, S13, S18

## 第 4 页：One buyer, three responsibilities

用三个简单问题解释架构：对方可能怎么回应，我应该采取什么动作，我该怎样表达。离线响应模型是独立训练产物；在线只用公开历史更新判断。价格和接受动作由代码锁定。多卖方环境仍需要线程、商品和成交协议适配。

证据：S01, S02

## 第 5 页：OS and OG are substantive baselines

OS本身也是生成候选、模拟未来、选择最好，所以best-of-N不是创新点。OG则用规则决定价格、LLM负责表达，是直接挑战我们贡献的强基线。本地OG还拿到了相同上下文和成交确认适配。BPG与OS的训练资源并不完全相同。

证据：S02, S08

## 第 6 页：Evidence is organized by question

这里区分系统有效、机制、迁移和边界，不把不同批次凑成一个排行榜。当前504局AgenticPay主表含420新增和84复用；各行有开发和复用样本，不能简单加总为独立样本量。

证据：S04, S07, S08, S09, S16

## 第 7 页：SimpleEnv: gains beyond direct prompting

Simple的本地实验是比较强的系统证据。基础BPG相对native有很大提升；另一个修复解析后的OG对照中，reader版0.610对OG0.485，两者成交率接近，因此不是单纯多成交。注意这些是不同批次，不将其当同一表中的完全等预算消融。

证据：S03, S06

## 第 8 页：OS: twenty games, not twenty turns

这里的20是20次谈判局。R跨局保留历史，S每局重置。完整BPG明显超过OS，但仅把BPG对手模块接到OS并没有提升，因此不能把全部差值归给belief。两个方法还存在离线数据与结构变化，不能声称完全同训练预算。

证据：S04

## 第 9 页：Arena: seller behavior changes the result

Arena完成3800局。表里是保留历史的R设置，统计单位是十条完整序列，而非所有单局。三个30B卖方行为条件有优势，4B条件没有；独立局S的四个条件均未显著。我们复现了部分OS现象，但没有对上原论文全部绝对数字。

证据：S07

## 第 10 页：Candidate coverage has the clearest mechanism evidence

控制实验把候选和评估器分开，后续策略与话术保持一致，再用真实卖方重放。换评估器并不更好；固定评估器换结构化候选有收益。这是我们把贡献落在结构化搜索的最直接依据。区间未多重校正，主结论按Holm检验。

证据：S08

## 第 11 页：AgenticPay: original frozen comparisons

这是当前最重要的外部主表，每格42局。BPG对Direct明显更好，相对OS也有较大均值优势，但OG很强。30B是MoE。OS在30B买方采用v4格式约束，在另两组为v3，要在论文表注中公开区分。均值图的不确定性在下一页。

证据：S09, S21, S22

## 第 12 页：Related tasks make uncertainty more important

原定统计按14任务，后来注意Task1到4是同一夹克场景，补做11场景聚类。两个30B设置的OS比较仍显著，Q14校正p到0.070。因此不能写所有设置都稳健显著。这个敏感性分析没有改变均值，也没有替换数据。

证据：S09, S21

## 第 13 页：Why a simple OG policy can be hard to beat

OG不是直接prompt。它由代码从半预算开始线性让步；卖方价低于计划价就精确接受。语言模型只负责表达，还共享上下文和确认适配。这种慢让步能利用愿意继续降价的卖方，因此我们不能把复杂度本身当作优势。

证据：S02

## 第 14 页：A good candidate can still be ranked too low

两边先报价75，卖方同样回120。BPG直接接受，OG继续慢让步最后90成交。当时BPG有2723个候选，其中也有OG日程，所以这个例子不是没生成好策略，而是模型低估了继续谈判。它只是可核查轨迹，不是全部任务上的因果归因。

证据：S02

## 第 15 页：The frozen improvement helps, but does not beat fair OG

我们保留了所有中间版本。条件模型和组合版在开发中没有达到更好结果，最后选的是一次半预算探测。冻结后主多卖方有改善，但多商品区间跨零；对公平OG没有稳定优势。不拿最好的开发seed充当最终结果。

证据：S10

## 第 16 页：Llama transfer remains a difficult boundary

Llama没有参与拟合，但此前已经看过模型输出，所以不是首次盲测。完整BPG和OG确认集分别为42.314和55.641，BPG的token也更多。OS对照的状态动态读取快照，未完成前不拿部分均值与完整三种子并排。OS v4 complete: score 28.064; paired analysis is available.

证据：S10, S11

## 第 17 页：Lower online token use is a qualified result

成本口径仅为买方输入加输出token，不是总成本。两个Q14确认集减少61.26%，但是BPG更早结束谈判也是调用减少的原因。离线训练成本另算，而且Llama上没有这个优势。不要把同等均值当作统计等效。

证据：S10, S22

## 第 18 页：Training-free inference is not the current winning story

我们不微调基础买方LLM，但主方法使用拟合模型。AgenticPay基础产物有1164响应样本和隐藏底价训练标签，测试不能读隐藏底价。Simple免拟合小实验不如OG，AgenticPay单局学习三seed也未取得优势，因此不能写training-free。

证据：S01, S05, S12

## 第 19 页：ANL: better safeguards, limited generalization

ANL没有自然语言，是另一个结构化多对手协议。静态belief比较强，一部分原因是连续更新会错误降低接受目标。允许停止交易能解决一个目标数量例子的过度购买，但组合DP在独立确认集没有胜过静态。不要把诊断例子的1.0当泛化结果。

证据：S14, S15

## 第 20 页：ANL: fitting was tested, and the gain is small

452局研究已经完整做完：训练公开响应逻辑回归，再用训练集选planner参数，独立测试。所有受控版本共用规划核心。拟合只比未训练收缩模型高0.00454且区间跨零，和Boulware几乎同均值。样本正例少，低Brier不能说明预测已经好。

证据：S16, S17

## 第 21 页：Nov 9: dynamic prediction did not establish a win

这一轮684局包括开发、确认、补充和smoke，不能当成684个独立任务。动态版在Qwen两组相对旧版均值提高约4分，但Llama下降。所有主对比区间跨零，不能宣称多商品已经稳定胜过OG。表内使用同一批种子配对，不能跨表取最优值。

证据：N01

## 第 22 页：Nov 10: the repair adds little over its dynamic parent

最新516局均完成。表是冻结后的三种子结果。组合修正版在Llama仅比动态父版高0.84分，仍比OG低8.35分。正收益成交父版22、组合23、OG28，均为42局。Qwen比动态父版下降0.89。全部区间跨零。单改响应和单改belief在开发中也未胜出，不能只展示组合的最好开发点。

证据：N02

## 第 23 页：A model mismatch is real; its reward impact is not isolated

旧动态模型降低接受概率，却在失败分支保持报价不变；Llama却不断改价。旧belief还可能过分相信低报价。结构性失配可以从代码和轨迹确认，但不能把小幅退步全归因于它：同历史614次比较仅93次动作或价格不同，而且相同seed并不保证语言轨迹相同。只改belief不一定改变最终行动。

证据：N03, N02

## 第 24 页：Next pipeline: separate evaluator and candidate changes

新实验已经启动，尚无完整确认结果。三个研究版本固定相同belief、生成器及协议，只改评估器、候选或二者。12局smoke、168局开发、252局确认，上限432。只在开发中选版本，之后三种子确认对照父版和OG。不修改卖方，不读测试底价，不把新seed叫新任务盲测。

证据：N04, N05

## 第 25 页：The paper story should match the strongest evidence

主张保持克制：结构化候选的受控证据较强，AgenticPay尚未稳定超过公平OG。Llama OS已完成；两轮修正均没有证明稳定提升。新流水线正在检查候选和评估器，不能提前写成功。请导师确认论文范围、强基线差距与停止继续开发的判断标准。

证据：S08, N01, N02, N04

## 第 26 页：Historical AgenticPay results are not the final cohort

旧111任务给出很强的系统收益，但full与frozen差异不显著；56任务联合版本也没有总体优势。它们与最终14任务三seed版本不同，不能混成同条件排行榜。多买方旧实验替换了全部买方，也不是目标买方竞争优势。

证据：S18, S19

## 第 27 页：Online-only variants have useful negative evidence

Simple的免离线拟合探索中online达到0.240，比Direct好，但低于OG0.495。AgenticPay三seed单局学习相对原context和OG也没有优势。两个新增seed是在看到开发负结果后补的，必须注明追加验证，不称预注册确认。

证据：S05, S12

## 第 28 页：ANL training protocol and reproducibility checks

训练阶段与测试明确分开。32局采集加16校准开发、96参数搜索、56策略开发、252最终测试共452。Conceder未参与这次训练但以前见过。静态同参数一次异常的12次复核一致，原异常保留不解释为调参效果。

证据：S16, S17

## 第 29 页：Traceable artifacts, not an aggregate leaderboard

所有正式结果可回到manifest、逐任务JSON、原始调用、成本和源码快照。PPT采用可编辑图表和表格，每页备注有证据路径。旧失败样本和负版本保留。查看实时Llama报告，不要为得到更高分重复运行已完成批次。

证据：S09, S11, S21, S22
