# Belief Model–Planner–Generator 工作报告

**用途：** 供项目合作者理解当前方法、讨论 belief model 的下一步优化，并统一后续代码与实验口径。  
**编制时间：** 2026-09-17 04:27 UTC。AgenticPay 运行状态冻结于 2026-09-17 04:25 UTC；其余结果采用仓库中已经审计的报告。  
**核心判断：** 项目的方法主体应收束为 `Belief Model → Planner → Generator`。环境 adapter、合同 parser、合法动作生成、路由和 validator 是使这条主线能够在不同 benchmark 上执行的必要接口，但不应被混写成核心算法。

### 如何使用本文中的代码路径

本文中的路径均以仓库根目录 `negotiation_final/` 为起点。合作者工作包内保留了相同目录结构，因此在路径前加 `snapshot/` 即可找到随报告冻结的源码。例如：

- 主仓库：`framework/belief.py`
- 工作包快照：`snapshot/framework/belief.py`

正文在相应方法旁标出关键文件及类/函数入口。类和函数名比行号稳定，建议在 IDE 中按 symbol 搜索。工作包的完整文件职责、原始路径、大小和 SHA256 见 `SOURCE_MANIFEST.tsv`；推荐阅读顺序见 `CODE_MAP_CN.md`。

## 给合作者的摘要

我们希望解决的不是“如何写一个更复杂的谈判 prompt”，而是下面这个决策问题：

> 给定己方目标、公开对话和不完全可识别的对手信息，怎样形成带不确定性的对手 belief；怎样把 belief 转化为对具体候选行动的响应预测；怎样在收益、风险、信息价值和截止时间之间选择行动；最后怎样保证语言模型只表达已经选定的行动，而不在生成阶段偷偷改变策略。

框架因此分为三层：

1. **Belief Model** 将公开 evidence 更新为关于对手偏好、reservation、当前 aspiration、响应策略和行为变化的结构化分布。
2. **Planner** 在环境提供的合法候选集合上预测 `accept/counter/reject/quit`，计算候选价值并选择 `offer/probe/accept/continue/quit`。
3. **Generator** 将选定的结构化动作写成自然语言和环境协议动作；价格、条款、对象和 action type 被锁定，生成器不能重新决策。

当前结果说明这条路线有价值，但也暴露了核心缺口。Simple 上完整系统取得了最干净的收益提升；CaSiNo 上结构化候选和受限 chooser 提高了 focal score；AgenticPay 上复杂合同和多 seller 执行取得强阶段结果；NegotiationArena 证明 preference belief 确实能够因果改变行动，同时也证明 continuous learned belief 并不稳定优于 frozen/shuffled belief。

因此下一阶段最需要共同讨论的不是再增加环境专用版本，而是把 belief 部分收束为统一、可训练、可校准的候选响应模型：

\[
P(y\mid a,h,b),\qquad y\in\{\text{accept},\text{counter},\text{reject},\text{quit}\},
\]

并检验这类预测是否真正改变 candidate rank、action 和官方 reward。

---

# 第一部分：Belief Model–Planner–Generator 总体框架

## 1.1 研究问题

自然语言谈判中的困难不只是生成得是否流畅。真正影响收益的是：

- 对手的真实偏好、底线和响应策略不可直接观察；
- 对手的话可能是事实、策略性表述、礼貌话术或错误行为；
- 一个 belief 即使预测更准确，也不一定改变最优行动；
- 一个 planner 即使选择正确，generator 也可能在语言化时改错价格、条款或接受对象；
- 不同 benchmark 的动作空间差异很大：单价格、资源分配、多议题合同、多 seller、多 buyer 和 repeated games 不能共享同一种字符串输出。

我们的核心假设是：跨环境可共享的不是具体报价模板，而是下面的决策闭环：

```mermaid
flowchart LR
    A[Public dialogue and own objective] --> B[Evidence extraction]
    B --> C[Factorized belief with uncertainty]
    C --> D[Legal candidate actions]
    D --> E[Candidate-level response prediction]
    E --> F[Utility risk information and deadline scoring]
    F --> G[Selected structured action]
    G --> H[Locked language generation]
    H --> I[Protocol validation and execution]
    I --> A
```

环境变化主要发生在 `Public state → Legal candidates` 和 `Structured action → Protocol action` 两端；中间的 belief、response prediction 和 decision objective 才是希望统一的算法主体。

## 1.2 一轮决策的完整流程

共享执行入口位于 `framework/engine.py`。一轮决策可写为：

```text
1. adapter 将环境状态转成 CanonicalState 和 NegotiationObservation
2. belief store 按 session × counterparty 读取上一轮 belief
3. 去重并提取本轮新增 evidence
4. structured updater 处理正式 offer/accept/reject/counter/quit
5. semantic updater 提取文本 evidence，但只能小幅或经验证后更新
6. 得到用于本轮决策的 belief b_t
7. adapter 枚举合法候选 A_t
8. planner 对每个 a ∈ A_t 预测响应并计算分数
9. 选择得分最高且通过安全边界的结构化动作 a_t*
10. generator 只负责把 a_t* 写成自然语言/JSON/合同
11. validator 检查 action lock、IR、合同完整性和协议一致性
12. 保存 evidence → belief → candidates → scores → action 的完整 trace
```

**实现参考：**

| 流程 | 主仓库路径 | 关键入口 |
|---|---|---|
| canonical state、belief、candidate、decision | `framework/schemas.py` | `CanonicalState`、`OpponentBelief`、`CandidateAction`、`FrameworkDecision` |
| 公开 evidence 与字段验证 | `framework/events.py` | `VerifiedNegotiationEvent`、`extract_verified_event()` |
| belief store 与更新器 | `framework/belief.py` | `BeliefStore`、`StructuredBeliefUpdater.update()` |
| planner 排序 | `framework/planner.py` | `BeliefUsablePlanner.rank()` |
| update → rank → render → validate | `framework/engine.py` | `UniversalNegotiationEngine.decide()` |
| 环境侧生成与验证协议 | `framework/engine.py` | `EnvironmentAdapter.render_locked()`、`validate_locked()` |

对应的抽象接口为：

\[
b_t = \operatorname{Update}(b_{t-1}, e_t),
\]

\[
\hat p_t(y\mid a)=\operatorname{PredictResponse}(a,b_t,h_t),
\]

\[
a_t^*=\arg\max_{a\in\mathcal A_t^{\text{legal}}}Q(a;b_t,h_t),
\]

\[
m_t=\operatorname{GenerateLocked}(a_t^*,b_t,h_t).
\]

## 1.3 Belief Model 的职责

Belief model 的输入只能是部署时可见的信息：公开协议动作、公开报价、对话文本、轮次、对手身份和历史公开交互。隐藏 seller utility、benchmark evaluator truth 和未来结果只能用于离线训练或 oracle 诊断，不能进入在线特征。

Belief model 输出的不是自由文本画像，而是可供 planner 计算的结构化状态：

- `preference / reservation`：对手偏好和长期可行边界；
- `aspiration / readiness`：对手当前想争取的目标，与真实底线分离；
- `response policy`：在不同候选下接受、counter、拒绝、退出的倾向；
- `uncertainty / reliability`：哪些结论有多少证据支持；
- `identity / regime`：证据属于哪个对手，以及对手策略是否发生变化；
- `provenance`：每次更新来自哪条公开 evidence。

Belief model 不直接决定报价，也不负责写谈判话术。它的最终作用应体现为对每个候选动作的响应预测。

**实现参考：** schema 在 `framework/schemas.py` 的 `PreferenceBelief`、`ResponsePolicyBelief` 和 `OpponentBelief`；共享更新器族在 `framework/belief.py`，主线包括 `StructuredBeliefUpdater`、`LatentProfileMixtureBeliefUpdater`、`StrategicReadinessMixtureBeliefUpdater` 和 `VerifiedSemanticBeliefUpdater`。

## 1.4 Planner 的职责

Planner 接收三类输入：

1. 己方目标和当前协议状态；
2. belief model 输出；
3. adapter 提供的合法候选动作。

一个候选 `CandidateAction` 至少包括：

- action type：offer、accept、reject、ask、quit；
- 完整结构化 offer；
- 己方 utility；
- 对手价值的单调 proxy；
- adapter 的基础接受率 prior；
- information gain；
- feasibility/IR margin；
- 候选来源和审计 metadata。

Planner 的目标可概括为：

\[
Q(a)=
\mathbb E[R_{\text{self}}\mid a,b]
-\lambda_r\operatorname{Risk}(a,b)
-\lambda_t\operatorname{TimeoutRisk}(a)
+\lambda_{IG}\operatorname{DecisionRelevantIG}(a,b).
\]

这里的 `R_self` 必须是部署时合法可得的己方 utility 或与官方指标一致的 proxy。Planner 不允许读取隐藏对手 utility。belief 的作用不是在 prompt 中增加一段分析，而是改变：

- 哪个候选更可能成交；
- 哪个候选落在已正式拒绝的行为区域；
- 当前应该 probe 还是 exploit；
- 继续谈判是否优于接受现有报价；
- 对手改变策略后是否应降低旧 posterior 的权重；
- 学习型 residual 是否有足够证据覆盖基础 planner。

**实现参考：** 基础候选评分和响应预测位于 `framework/planner.py` 的 `BeliefUsablePlanner._score()`、`_acceptance_probability()` 和 `_quit_probability()`；行为 frontier 位于同文件的 `BehavioralFrontierPlanner`；学习型覆盖位于 `framework/trainable_planner.py` 和 `framework/conservative_awr_planner.py`。

## 1.5 Generator 的职责

Generator 是策略的语言实现层。它可以决定礼貌程度、解释方式和自然表达，但不能改变：

- action type；
- 对手或 seller identity；
- 价格、数量、allocation；
- 合同字段及其取值；
- ACCEPT 所对应的公开报价；
- planner 已选择的 candidate ID。

执行顺序是“先选动作，再生成文本”，不是让 LLM 同时思考、选择并自由输出。生成后还要经过 `validate_locked`：如果文本或 JSON 偏离结构化动作，系统覆盖或拒绝该输出，并把修复记录进 trace。

这种设计的意义是把策略质量与语言质量分开：如果 reward 下降，我们能判断问题来自 belief、candidate coverage、planner rank，还是 generator/protocol error。

**实现参考：** 共享框架通过 `framework/engine.py::UniversalNegotiationEngine.decide()` 调用 adapter 的 `render_locked()` 和 `validate_locked()`。具体实现可分别查看 `Simple_Env/buyer/universal_framework.py::SimpleEnvAdapter`、`AgenticPay_Env/buyer/universal_framework.py::AgenticPayAdapter`，以及 `CaSiNo_Env/buyer/belief_usable_planner/generator.py::FinalDialogueGenerator`。

## 1.6 Adapter 和 Validator 的边界

为了避免当前代码继续膨胀，建议明确下面的责任划分。

| 组件 | 应负责 | 不应负责 |
|---|---|---|
| 核心 belief | evidence、posterior、reliability、change point、response prediction | 环境专用合同字段和任务编号规则 |
| 核心 planner | 通用候选特征、风险、信息价值、accept/continue、fallback | 为单个 benchmark 手写最优报价模板 |
| 核心 generator | 忠实表达 locked action | 重新选择价格、条款或 seller |
| adapter | 解析状态、计算己方 utility、枚举合法动作、协议映射 | 通过隐藏 heuristic 暗中完成主策略 |
| validator | IR、合同完整性、路由、action lock、协议合法性 | 使用对手私有 utility 替 planner 决策 |

Simple 的价格格式、CaSiNo 的 allocation 枚举、AgenticPay 的合同 schema 和 NegotiationArena 的资源 bundle 都属于 adapter。它们是跨环境运行所必需的，但论文算法应尽量用相同的 `BeliefState`、`ResponsePrediction`、`CandidateFeature` 和 planner objective。

**实现参考：** adapter protocol 定义在 `framework/engine.py::EnvironmentAdapter`；四个环境的主要落点依次是 `Simple_Env/buyer/universal_framework.py`、`CaSiNo_Env/buyer/belief_usable_planner/`、`AgenticPay_Env/buyer/universal_framework.py` 和 `NegotiationArena/arena_integration/decision_calibrated_agent.py`。

## 1.7 当前学习组件的位置

当前主力 LLM 仍然冻结，以 prompting 完成语义提取和语言生成。系统不是纯 prompt，因为已经包含：

- 程序化 posterior 与候选规划；
- Planner V2 小型 candidate-Q MLP；
- conservative offline AWR residual；
- AgenticPay 的小型 issue-role/settlement gate；
- response/belief calibration 参数。

其中 AWR 学习的是候选相对基础动作的 advantage，不更新 Qwen 参数。完整 LoRA SFT 流水线已有代码，但当前没有进入主结果的 LLM SFT checkpoint；DPO/PPO/GRPO 也没有正式结果。因此现阶段准确的表述是：

> 核心 LLM 是 frozen prompted model；belief/planner 周围已经有小型监督学习和 offline RL，但尚未完成端到端 LLM policy training。

**实现参考：** candidate-Q 在 `framework/trainable_planner.py`，AWR 在 `framework/conservative_awr_planner.py`；训练入口分别是 `Simple_Env/tools/train_decision_boundary_planner_v2.py` 和 `Simple_Env/tools/train_cross_environment_awr_planner.py`。belief calibration 位于 `Simple_Env/tools/train_verified_belief_calibrator.py`；LoRA 数据与训练入口位于 `Simple_Env/tools/build_sft_dataset.py`、`Simple_Env/tools/train_lora_sft.py`；AgenticPay 两个 gate 位于 `experiments/train_agenticpay_issue_role_gate.py` 和 `experiments/train_agenticpay_settlement_eligibility_gate.py`。

## 1.8 我们希望最终冻结的方法定义

为了让“通用框架”成为可信主张，建议下一版冻结如下最小接口：

```text
EvidenceAtom
  source / actor / counterparty / turn / verified fields / semantic span

BeliefState
  preference θ / aspiration z / response policy φ / reliability / regime

ResponsePrediction(candidate)
  P(accept), P(counter), P(reject), P(quit), uncertainty

CandidateValue
  expected self reward / downside / timeout / information gain

Decision
  selected candidate / fallback / score breakdown / gate reason
```

环境 adapter 只能实现状态解析、合法候选、己方 utility 和协议渲染。若 CaSiNo、AgenticPay 或 NegotiationArena 仍使用独立的 belief/planner 公式，则论文应诚实称为“共享架构和设计原则”，而不能称为“同一个冻结 policy”。

---

# 第二部分：Belief Model 的维护、预测与行动使用

这一部分是下一阶段最值得与合作者讨论和重构的部分。

## 2.1 当前 belief 的因子分解

共享 `OpponentBelief` 当前包含三层变量。

### 长期偏好与可行性

`PreferenceBelief` 维护：

- `reservation_ratio_low/mean/high`：对手长期 reservation 区间；
- `issue_option_scores`：不同 issue option 的相对偏好证据；
- `issue_directions`：连续 issue 对对手更高/更低是否有利；
- `reliability`：当前偏好 belief 的可信程度。

### 当前响应策略

`ResponsePolicyBelief` 维护：

- 五个 compatibility bin 的 `accept_alpha/accept_beta`；
- `counter_rate/quit_rate/patience`；
- 已正式拒绝的 `rejected_compatibility_max`；
- 连续拒绝次数；
- 对手公开 ask 的范围和 concession EMA；
- `aspiration_ratio_low/mean/high`；
- `aspiration_reliability`。

### 状态、时效性和证据

`OpponentBelief` 还维护：

- `evidence_count/direct_response_count/semantic_evidence_count`；
- latent profile posterior 和 entropy；
- `regime_change_probability`；
- old/new regime mixture；
- 最近的 evidence provenance 列表。

这里最重要的建模选择是：**reservation 与 aspiration 必须分开。** 对手拒绝一个对其有利的报价，可能因为当前 aspiration 很高，并不能直接说明真实底线也很高。早期版本把策略性拒绝过多地解释为 reservation，已经出现明显反例。

**实现参考：** 数据字段定义在 `framework/schemas.py::PreferenceBelief`、`ResponsePolicyBelief` 和 `OpponentBelief`；reservation–aspiration 联合建模位于 `framework/belief.py::ReservationAspirationMixtureBeliefUpdater`，当前 Simple 主线使用 `StrategicReadinessMixtureBeliefUpdater`。

## 2.2 Belief 的身份和生命周期

共享 store 使用：

\[
(\text{session id},\text{counterparty id})
\]

作为 belief key，并用：

\[
(\text{session id},\text{counterparty id},\text{observation id})
\]

去重 evidence。这保证同一观察不会重复更新，也使多 seller 状态彼此隔离。

对于 repeated opponent，adapter 可以使用稳定 opponent/item identity 作为 session namespace，同时给每个 episode 的 observation 加新 namespace。目标是同时满足：

- 跨 episode 保存对同一对手的长期 belief；
- 不把新 episode 的第一轮误判成已经处理过的旧 observation；
- opponent switch 时能够触发 change-point，而不是无条件继承旧 posterior。

**实现参考：** `framework/belief.py::BeliefStore.get()` 按 session/counterparty 建立状态，`BeliefStore.unseen()` 负责 observation 去重，`BroadPriorBeliefStore` 用于 frozen/broad-prior 干预。AgenticPay 的 seller 选择和 seller-specific state 接入位于 `AgenticPay_Env/buyer/universal_framework.py::UniversalAgenticPayBuyerAgent._select_seller()` 与 `respond()`。

## 2.3 Evidence 的来源与可信顺序

当前证据应按可识别性分层，而不是把所有文本当成同等信息。

| Evidence | 示例 | 当前处理原则 |
|---|---|---|
| 对 locked action 的正式响应 | accept/reject/counter/quit | 最强；可更新响应统计和行为 frontier |
| 对手正式公开 offer | 价格、allocation、完整合同 | 中强；说明当前 ask/选择，但不等于真实底线 |
| 行为佐证的明确语义 | 文本区间与正式响应区间重叠 | 小幅更新 |
| 未验证语义 claim | “低于成本”“最终报价” | 记录 provenance，不能直接作为真值 |
| 礼貌、理由和角色话术 | “为了合作”“我很为难” | 弱证据或 abstain |
| 对手私有 utility/evaluator truth | benchmark 隐藏参数 | 只用于 oracle/训练标签，部署时禁止使用 |

`framework/events.py` 会删除 private scratchpad，只保留公开 Talk/Action，并标记 `formal_response`、`tested_offer_observed`、`counter_offer_observed` 和 `claim_truth_used_as_label=False`。

**实现参考：** `framework/events.py::public_talk_and_action()` 清理公开文本，`extract_verified_event()` 构造带 provenance 的 `VerifiedNegotiationEvent`；实际更新由 `framework/belief.py::StructuredBeliefUpdater.update()` 消费。

## 2.4 正式响应如何更新 belief

每个候选动作先映射到：

\[
x=\texttt{opponent\_value\_proxy}\in[0,1],
\]

其中更大的 $x$ 表示候选通常对对手更有利。这个量不要求等于真实 utility，但要求在 adapter 内尽量保持单调。

### Accept/reject 的 Beta 统计

区间 $[0,1]$ 被划分成五个 compatibility bins。每个 bin 初始为：

\[
\alpha_i=1,\qquad\beta_i=1.
\]

当对手接受我们在 $x$ 上测试的报价：

\[
\alpha_{bin(x)}\leftarrow\alpha_{bin(x)}+1.
\]

当对手 reject/counter：

\[
\beta_{bin(x)}\leftarrow\beta_{bin(x)}+1.
\]

同时更新：

- 最低已接受 compatibility；
- 最高已拒绝 compatibility；
- 连续拒绝次数；
- reservation 区间的软边界；
- counter/quit/patience 的行为统计。

### Opponent offer 的处理

对手的 ask 被视为当前战略目标的 evidence，而不是 reservation 的直接披露。代码只把它作为 reservation 上界和软中心：

\[
r_{high}\leftarrow\min(r_{high},x_{ask}),
\]

\[
r_{mean}\leftarrow0.85r_{mean}+0.15\max(r_{low},0.82x_{ask}).
\]

这仍是启发式更新，但比“对手报多少就相信底线是多少”保守。

**实现参考：** 正式 accept/reject/counter、Beta bin、公开 ask 和边界修复集中在 `framework/belief.py::StructuredBeliefUpdater._update_one()`、`_prior_acceptance_probability()` 与 `_repair_bounds()`；更保守的 censored 更新在 `CensoredBehaviorBeliefUpdater` 和 `CensoredReservationAspirationBeliefUpdater`。

## 2.5 Reliability 如何维护

初始 belief 较宽且低可靠：preference reliability 约 0.10，response-policy reliability 约 0.15。正式证据增加后：

\[
r_{pref}=\min\left(0.90,0.15+0.65(1-e^{-N_{e}/6})\right),
\]

\[
r_{policy}=\min\left(0.92,0.10+0.78(1-e^{-N_{direct}/4})\right).
\]

其中 $N_e$ 是结构化 evidence 数，$N_{direct}$ 是针对具体候选的正式响应数。这个设计使 reliability 随证据增加而饱和，文本数量不能轻易把 confidence 推到 1。

对于 latent profile posterior，系统还使用 entropy：

\[
C=1-\frac{H(b)}{H_{max}},
\]

\[
r=0.10+0.82(1-e^{-N_{direct}/3})(0.35+0.65C).
\]

只有直接 evidence 增多且 posterior 集中时，reliability 才明显上升。

需要注意：这些 reliability 目前主要是手工设计的 trust coefficient，还不是经过频率校准的“正确概率”。`evidence_strength` 虽然被记录，但尚未完整进入统一更新公式。这是下一版应解决的问题。

**实现参考：** evidence count 与基础 reliability 更新位于 `framework/belief.py::StructuredBeliefUpdater._update_one()`；latent posterior、entropy 和投影后的 reliability 位于 `LatentProfileMixtureBeliefUpdater._bayes_update()`、`_project_moments()`；离线校准载入入口为 `StrategicReadinessMixtureBeliefUpdater.from_calibration_json()`。

## 2.6 Semantic evidence 如何限幅

LLM 可以从文本中提出 reservation interval、issue direction、patience 和 quit risk，但它只能提交 evidence proposal，不能直接写 posterior。

普通 semantic update 的最大 gate 为：

\[
g_s=\min(0.22,0.05+0.035N_{direct}).
\]

如果 LLM 给某条 signal 自报 confidence $c$，实际局部权重为：

\[
g_{local}=g_s c.
\]

更严格的 verified semantic update 要求：

1. 至少已有两次正式响应；
2. LLM 提取区间与结构化 posterior 区间重叠；
3. 矛盾时拒绝更新；
4. 通过后 gate 最高仍为 0.10。

所以“这是我的最终报价”最多作为弱 evidence；只有与正式行为相互佐证后，才小幅改变用于 planner 的 belief。

**实现参考：** 普通语义更新在 `framework/belief.py::SemanticBeliefUpdater.update()` 和 `_merge()`；中心化、verified 与 shadow 三种控制分别由 `CenteredSemanticBeliefUpdater`、`VerifiedSemanticBeliefUpdater`、`ShadowSemanticBeliefUpdater` 实现。

## 2.7 对手策略变化如何处理

系统比较预测响应与实际响应，得到 surprise。高 surprise 会提高：

\[
P(\text{regime change}).
\]

当 change probability 达到 0.60 时，不清空历史，而是降低旧 belief 可靠性：

\[
r_{pref}\leftarrow0.65r_{pref},\qquad
r_{policy}\leftarrow0.55r_{policy}.
\]

同时维护 old/new regime mixture。这一机制的目标是让系统在 opponent switch 后重新探索，而不是继续高置信地执行旧策略。

**实现参考：** surprise 与 change probability 更新位于 `framework/belief.py::StructuredBeliefUpdater._update_change_point()`；old/new mixture 字段定义在 `framework/schemas.py::OpponentBelief`。

## 2.8 Belief 到候选响应预测

当前主要预测对象是：

\[
P(y\mid a,h,b),\quad
y\in\{accept,counter,reject,quit\}.
\]

### 通用基础预测

给定候选 compatibility $x$ 和 reservation mean $r$：

\[
p_{struct}=\sigma(9(x-r)).
\]

对应 bin 的经验接受率为：

\[
p_{emp}=\frac{\alpha}{\alpha+\beta}.
\]

使用 response-policy reliability 融合：

\[
p_{factorized}=r_{policy}p_{emp}+(1-r_{policy})p_{struct}.
\]

再用 preference/policy 平均可靠性与 adapter prior 融合：

\[
g=\frac{r_{pref}+r_{policy}}{2},
\]

\[
p_{accept}=g p_{factorized}+(1-g)p_{base}.
\]

这套基础形式用于共享 `BeliefUsablePlanner` 以及 AgenticPay 若干 terminal-safe planner。

### Simple V5.9/V6.3 的行为单调预测

Simple 当前主线采用更保守的单调行为统计。对候选所在 bin $k$：

\[
A(x)=\sum_{i\le k}(\alpha_i-1),
\]

\[
R(x)=\sum_{i\ge k}(\beta_i-1),
\]

\[
p_{mono}=\frac{1+A(x)}{2+A(x)+R(x)}.
\]

正式响应 gate 为：

\[
g_d=1-e^{-0.42N_{direct}},
\]

\[
p_{behavior}=(1-g_d)p_{base}+g_dp_{mono}.
\]

reservation 区间再提供 feasibility：

\[
p_{feasible}=\operatorname{clip}\left(\frac{x-r_{low}}{r_{high}-r_{low}}\right),
\]

\[
M_{feasible}=1-r_{pref}+r_{pref}\left(0.2+0.8p_{feasible}\right),
\]

\[
p_{accept}\leftarrow p_{behavior}M_{feasible}.
\]

如果候选仍落在已正式拒绝的区域，还要乘以 frontier discount。这样系统不会把“更可能接受”和“真实 utility 可行”混成同一个变量。

### Quit prediction

当前退出概率近似为：

\[
p_{quit}=q(0.45+0.55t)
+(1-patience)t\cdot0.35
+(1-x)t\cdot0.25,
\]

其中 $q$ 是基础 quit rate，$t$ 是谈判进度。候选对对手越差、对手越不耐心、越接近 deadline，退出预测越高。

**实现参考：** 通用接受和退出预测位于 `framework/planner.py::BeliefUsablePlanner._acceptance_probability()`、`_quit_probability()`；Simple 的单调行为预测与拒绝 frontier 位于同文件的 `BehavioralBeliefUsablePlanner`、`BehavioralFrontierPlanner` 和 `AspirationAwareFrontierPlanner`。

## 2.9 响应预测如何转成实际 action

每个候选的基础得分为：

\[
Score(a)=Exploitation(a)+Continuation(a)+Information(a)-Risk(a).
\]

主要项为：

\[
Exploitation(a)\approx p_{accept}(a)U_{self}(a),
\]

\[
Information(a)\propto
(1-t)
\left(1-\frac{r_{pref}+r_{policy}}{2}\right)
IG(a),
\]

\[
Risk(a)\supset
\lambda_qp_{quit}
+\lambda_u\,Uncertainty\times NegativeFeasibility
+\text{rejection/deadline penalties}.
\]

因此低 confidence 不只意味着“少相信 belief”，还会在早期提高 probe 的价值；临近 deadline 时，信息价值衰减，terminal-safe planner 更偏向接受公开且满足 IR 的报价。

### 一个数值例子

假设候选报价的 $x=0.70$，adapter prior 为 0.35；已经观察到三次正式响应，单调经验接受率为 0.60：

\[
g_d=1-e^{-0.42\times3}\approx0.716,
\]

\[
p_{behavior}\approx0.284\times0.35+0.716\times0.60=0.529.
\]

若 reservation interval 为 $[0.55,0.80]$，则 $p_{feasible}=0.60$。当 $r_{pref}=0.60$：

\[
M_{feasible}=0.4+0.6(0.2+0.8\times0.6)=0.808,
\]

\[
p_{accept}\approx0.529\times0.808=0.427.
\]

Planner 随后比较：

- 该报价的己方收益乘以 0.427；
- 对手退出风险；
- 若被拒绝，下一轮还有多少 option value；
- 更便宜 probe 是否能显著缩小 posterior；
- 接受当前对手报价是否已经比继续谈判更好。

最终 action 来自这些候选之间的比较，而不是直接从 belief mean 生成一个价格。

**实现参考：** 通用分数分解位于 `framework/planner.py::BeliefUsablePlanner._score()`；deadline、lookahead、terminal-safe 和 option-aware 逻辑依次位于 `DeadlineAwareBeliefUsablePlanner`、`LookaheadBeliefUsablePlanner`、`TerminalSafeLookaheadPlanner`、`DominanceAndOptionPlanner`。

## 2.10 AWR confidence 与 belief confidence 的区别

Belief confidence 回答“我们是否相信对手模型”；AWR confidence 回答“学习动作是否比基础动作更好”。两者不能混写。

AWR ensemble 对候选相对基础动作的 advantage 给出均值和标准差：

\[
LCB(a)=\mu_{\Delta}(a)-\lambda\sigma_{\Delta}(a)-Penalty_{OOD}(a).
\]

只有当 LCB 超过 action-specific threshold 时才允许覆盖基础 planner。没有直接 evidence、状态 OOD、accept/continue 边界风险过高时，系统回退到基础动作。

因此完整决策是：

```text
belief reliability 控制 response prediction
→ base planner 得到候选排序
→ AWR LCB 判断是否允许 learned residual 覆盖
→ validator 检查是否可合法执行
```

**实现参考：** `framework/conservative_awr_planner.py::ConservativeAWRCheckpoint.predict()` 返回 ensemble 预测与离散度，`ConservativeAWRPlanner._passes_safe_improvement_gate()` 实现 LCB/OOD/coverage 覆盖判断，`rank()` 在失败时保留基础 planner 排序。

## 2.11 现有 evidence 能证明什么

### Simple

V5.9 的小规模 trajectory audit 中，strategic-readiness factorization 将 MAE 从 0.245 降到 0.212，coverage 从 0.50 提高到 0.83；但 frozen prior MAE 为 0.188，仍优于 learned。一个明确反例中，真实 reservation ratio 为 0.317，连续战略拒绝却把 posterior mean 推到 0.883。这说明 reservation/aspiration 分解方向正确，但当前 likelihood 和 confidence 更新仍会过度解释拒绝。

在线正式结果证明完整 V5.9/V6.3 系统有效，但不能单独证明 continuous belief 更准或更有用；V6.3 相对 V5.9 的增量 CI 仍跨 0。

### CaSiNo

两次 official-100 运行中，belief top-1 issue accuracy 约 0.40/0.38，而 P1 score 提升明显。这更支持“候选结构、受限 chooser 和 action lock 有用”，不足以证明当前 issue posterior 是收益主因。

### AgenticPay

V60 的大幅阶段性提升混合了 per-seller state、完整合同、routing、settlement 和 validator。早期 AWR V13 在 all28 上低于 Direct/CoT，说明 offline response/advantage surrogate 可以在真实在线交互中失败。当前 AgenticPay 还缺少固定 candidate/renderer 下的 belief component swap，不能把 V60 提升主要归因于 belief。

### NegotiationArena

这是 belief usefulness 证据最完整的环境：

- oracle belief 在 buyer/seller 上有明显 reward headroom；
- preference intervention 会造成 same-state action flip；
- Resource-first 中 V8 高于 shuffled 的点估计为 +4.245；
- policy-only uniform/shuffled 的 action flip 近 0，说明当前 response-policy belief 尚未真正进入决策；
- frozen/shuffled 在若干 setting 不弱于 continuous learned belief；
- reliability gate 限制了 unsupported posterior drift，但 V8 仍不是四个角色的收益最优版本。

因此目前最可靠的科学结论是：**preference belief 可以被 planner 因果使用，但 learned continuous belief 尚未被证明普遍优于静态或冻结 belief。**

**证据路径：** Simple 指标与审计见 `docs/simple/PRIMARY_METRICS.md` 和 `Simple_Env/scripts/analyze_universal_framework_runs.py`；CaSiNo 结果见 `docs/casino/2026-08-03_11_casino_belief_usable_planner_cn.md`；AgenticPay 阶段记录与正式矩阵见 `docs/agenticpay/AGENTICPAY_ALL_ATTEMPTS_RESULTS_PROBLEMS_AND_TRAJECTORY_GUIDE_CN.md`、`runs/agenticpay/formal_seeded_20260915/live_report.md`；NegotiationArena 机制矩阵见 `docs/negotiationarena/V8_CONFIRMATORY_ANALYSIS.md`。

## 2.12 当前 belief model 的主要问题

1. **Reliability 尚未真正校准。** 目前主要由 evidence count、entropy 和固定系数决定，不等价于频率正确率。
2. **响应预测仍是启发式拼接。** adapter prior、Beta bins、reservation sigmoid 和 frontier discount 没有通过统一训练目标联合估计。
3. **Preference、aspiration、response policy 仍会相互归因错误。** 特别是战略拒绝容易把 reservation 推高。
4. **Semantic confidence 缺少外部校准。** LLM 自报 confidence 虽被限幅，但不代表可验证概率。
5. **Decision-level confidence 不充分。** 当前多数 gate 看单一 reliability；更合理的是检查 posterior 下最佳行动排序是否稳定。
6. **环境实现不一致。** Simple/AgenticPay 使用共享 belief，CaSiNo 使用 issue-logit heuristic，NegotiationArena 使用独立 particle posterior。
7. **训练标签不足。** 终局 reward 回灌到早期动作会产生 credit smear；未执行候选需要可靠的 counterfactual label。

## 2.13 建议与合作者重点讨论的优化方案

### 讨论一：统一 prediction target

建议把 belief model 的直接输出统一为候选条件响应分布：

\[
P(accept,counter,reject,quit\mid a,h,e).
\]

Preference、reservation 和 policy posterior 可以保留作可解释 latent state，但 planner 最终消费统一的 candidate response API。训练和评价优先使用 NLL、Brier、ECE、coverage，而不是模糊的 `flexibility_delta`。

### 讨论二：学习 evidence-channel reliability

每条 `EvidenceAtom` 应带：

```text
source type
verified protocol fields
public text span
speaker / counterparty
candidate being tested
turn / time
endogenous or exogenous
future consistency label
```

用 future accept/reject/counter consistency 学习 evidence reliability，而不是只按条数增长。正式 response、对手主动 offer、semantic claim 应拥有不同的可学习 trust curve。

### 讨论三：从 scalar gate 改为 decision-level gate

对于 posterior samples $b^{(1)},\ldots,b^{(K)}$，检查最优候选是否稳定：

\[
P\left(a=\arg\max_{a'}Q(a';b^{(k)})\right).
\]

只有当某个候选在足够多 posterior samples 下保持最优，或其相对基础动作的收益下界为正时，才让 belief 改变动作。否则回退到 frozen/base planner。这比“reliability 大于 0.6 就相信”更符合最终决策目标。

### 讨论四：分离三类 latent variable

建议明确：

- \(\theta\)：长期偏好/reservation；
- \(z_t\)：当前 aspiration/readiness；
- \(\phi\)：接受、counter、退出等响应策略。

更新时强制不同 evidence 主要作用于不同变量：对手公开 ask 主要更新 $z_t$，正式响应更新 $\phi$ 并弱更新 $\theta$，跨局稳定行为才逐渐收缩 $\theta$。

### 讨论五：训练顺序

建议按以下顺序推进：

1. 冻结候选集合和 validator；
2. 用 verified accept/reject/counter/quit 训练小型 calibrated response head；
3. 做 no/static/learned/oracle response predictor component swap；
4. 只有 prediction 和 action flip 有方向性后，再训练 residual candidate ranker；
5. 最后才考虑 planner LoRA/DPO 和 generator SFT。

### 讨论六：必须同时报告的因果链

每个 belief 实验都应保存并汇报：

```text
evidence source
→ posterior / reliability change
→ candidate response prediction change
→ rank or action flip
→ agreement / timeout / invalid change
→ official reward change
```

如果 belief accuracy 改善却没有 action flip，说明 planner 没有使用它；如果有 action flip 但 reward 下降，说明 belief 或 planner objective 错；如果结构化动作正确但执行错误，问题属于 generator/adapter。

---

# 第三部分：核心框架在不同 Benchmark 上的适配与结果

## 3.1 总体说明

四个主 benchmark 共享相同研究问题，但当前接入深度不同。

| Benchmark | 动作空间 | 核心框架接入程度 | 主要适配 |
|---|---|---|---|
| Simple/AmazonHistoryPrice | 单价格 offer/accept/quit | 高 | 价格归一化、历史价格、预算和 seller offer |
| CaSiNo | 三 issue 整数 allocation | 中低 | allocation 枚举、P2 issue posterior、candidate-ID chooser |
| AgenticPay | 多商品、多议题、多 seller、多 buyer 合同 | 中高 | 合同 schema、seller routing、IR/settlement validator |
| NegotiationArena | repeated price/resource games | 中低 | particle belief、角色/先后手、跨 episode memory |

目前可以说共享了 `belief → candidates → selected action → locked execution` 的架构原则；还不能说四个环境已经运行完全相同的 belief updater、response predictor 和 planner 参数。

## 3.2 Simple / AmazonHistoryPrice

### 环境适配

Simple adapter 将单商品谈判映射为：

- `own_value_scale = buyer budget`；
- `opponent_value_proxy = offer / budget`；
- 合法候选为预算、历史报价、seller ask 和 belief frontier 之间的价格点；
- accept 只对应对手当前公开报价；
- generator 输出环境要求的价格/action 格式；
- adapter 的候选构造检查价格、预算和单调让步，validator 检查 action consistency。

当前主方法是：

```text
StrategicReadinessMixtureBeliefUpdater
→ BehavioralFrontierPlanner
→ optional Conservative AWR residual
→ locked price generation
```

**代码路径：**

| 职责 | 路径与入口 |
|---|---|
| 状态转换、候选、locked render/validate | `Simple_Env/buyer/universal_framework.py::SimpleEnvAdapter` |
| V5.9 / V6.3 组装 | `Simple_Env/buyer/universal_framework.py::UniversalFrameworkV59Buyer`、`UniversalFrameworkV63ConservativeAWRBuyer` |
| variant 注册 | `Simple_Env/buyer/factory.py` |
| 环境评测入口 | `Simple_Env/eval.py` |
| 轨迹与 calibration/action-flip 分析 | `Simple_Env/scripts/analyze_universal_framework_runs.py` |
| 关键行为测试 | `tests/test_universal_framework.py`、`Simple_Env/tests/test_identifiable_framework.py`、`Simple_Env/tests/test_conservative_awr_planner.py` |
| 正式结果证据 | `docs/simple/PRIMARY_METRICS.md` |

### 结果

128 个冻结场景、每场景 3 rollouts：

| Variant | Mean buyer reward |
|---|---:|
| Direct | 0.0961 |
| CoT | 0.4065 |
| Historical full | 0.4464 |
| V5.9 | 0.4981 |
| V6.3 conservative AWR | **0.5130** |

V6.3 相对 CoT 为 `+0.1066 [0.0581, 0.1560]`，相对 full 为 `+0.0666 [0.0203, 0.1118]`。V6.3 相对 V5.9 为 `+0.0149 [-0.0296, 0.0589]`，所以完整系统的性能结果成立，但 AWR 独立增量尚未证实。

### 对核心框架的意义

Simple 证明了候选级规划、行为 frontier、terminal-safe accept/continue 和保守覆盖能够稳定提高收益；它还没有证明当前 continuous belief 比 frozen prior 更好。下一步应在固定候选/renderer 下比较 static、learned、wrong、shuffled、oracle response predictor。

## 3.3 CaSiNo

### 环境适配

CaSiNo 有 Food、Water、Firewood 三类资源。当前实现：

1. 为 P2 每个 issue 维护 high-priority logit；
2. 根据文本中 self-reference 和 P2 保留资源数量更新 logits；
3. softmax 得到 issue-priority posterior；
4. 枚举全部合法 allocation；
5. 分别生成 aggressive、self-leaning、balanced、cooperative、high-accept 候选；
6. 计算 estimated partner utility、accept probability、walkaway risk 和 information gain；
7. deterministic 或 LLM chooser 只能选择 candidate ID；
8. generator 必须保持 allocation 不变。

当前接受率使用手工 logistic：

\[
\operatorname{logit}p_{accept}=
-1.10+4.25U_{opp}+0.70F+0.45t-1.35D-0.95S,
\]

其中 $F$ 是 flexibility，$S$ 是 stubbornness，$D$ 是双方效用不平衡。

**代码路径：**

| 职责 | 路径与入口 |
|---|---|
| issue posterior 与候选打分 | `CaSiNo_Env/buyer/belief_usable_planner/belief_model.py::MathPartnerBeliefModel` |
| allocation 候选生成和 deterministic 选择 | `CaSiNo_Env/buyer/belief_usable_planner/planner.py::RatioCandidatePlanner` |
| 受限 candidate-ID 选择 | `CaSiNo_Env/buyer/belief_usable_planner/llm_chooser.py::LLMFinalChooser` |
| locked allocation 语言化 | `CaSiNo_Env/buyer/belief_usable_planner/generator.py::FinalDialogueGenerator` |
| pipeline 组装 | `CaSiNo_Env/buyer/belief_usable_planner/buyer.py::BeliefUsablePlannerBuyer`、`BeliefUsableLLMChooserBuyer` |
| 环境评测与结果 | `CaSiNo_Env/eval.py`、`docs/casino/2026-08-03_11_casino_belief_usable_planner_cn.md` |

### 结果

| 运行 | Direct P1 / agreement | Historical full P1 | LLM chooser P1 / agreement | Belief top-1 |
|---|---:|---:|---:|---:|
| 2026-07-29 | 18.73 / 0.99 | 21.62 | **22.30 / 0.95** | 0.40 |
| 2026-08-03 | 17.40 / 0.94 | 21.66 | **22.17 / 0.95** | 0.38 |

### 对核心框架的意义

结果支持“合法候选前沿 + belief-conditioned scoring + 受限 chooser + action lock”，但尚不支持“高准确度 continuous belief 带来收益”。下一步应把 CaSiNo 的手工 belief/scorer 替换成共享 `ResponsePrediction` API，并完成 official-100 × 3+ rollouts 和 component swap。

## 3.4 AgenticPay

### 环境适配

AgenticPay 的复杂性主要来自执行层：

- 多价格、连续条款、离散条款和数量；
- 同时存在多个 seller，需要 per-seller state；
- 合同必须包含正确 seller、商品、数量和全部 required issues；
- seller 的自然语言可能缺少可执行合同；
- 多 buyer setting 中 focal buyer 是否被选中与全局 aggregate 不同；
- deadline、拒绝、stagnation 和历史公开合同都会影响 settlement。

V55–V60 的主要适配包括：

- seller-specific belief/state 和 selected-seller routing；
- canonical complete contract renderer；
- action lock、issue binding 和 buyer IR validator；
- public contract latch；
- deadline-aware settlement；
- rejection-aware term freezing 和最小 buyer-cost repair；
- 当前 counter 变差时重放历史上仍公开可行的合同；
- 对缺失公开合同的 seller edge 做一次有界 retry；
- 只根据公开合同的 buyer utility 路由，不读取 seller-private utility。

这些机制大多属于 adapter/validator/settlement integration。它们证明框架可以落地到复杂 topology，但不能直接当作 belief algorithm 的独立证据。

**代码路径：**

| 职责 | 路径与入口 |
|---|---|
| 合同候选、buyer utility、settlement、locked validation | `AgenticPay_Env/buyer/universal_framework.py::AgenticPayAdapter` |
| per-seller state、seller routing、框架调用 | `AgenticPay_Env/buyer/universal_framework.py::UniversalAgenticPayBuyerAgent` |
| public issue-role classifier | `AgenticPay_Env/buyer/issue_classifier.py::PublicIssueClassifier`、`OntologicalIssueClassifier` |
| variant 注册 | `AgenticPay_Env/buyer/variants.py` |
| all-task/focal runner 与 resume key | `AgenticPay_Env/environment/all_tasks.py::run_all_tasks()`、`_record_key()`、`_completed_keys()` |
| focal buyer 原生指标 | `AgenticPay_Env/environment/all_tasks.py::_focal_buyer_metrics()` |
| 正式矩阵调度与后处理 | `scripts/run_agenticpay_paired_20260915.sh`、`scripts/postprocess_agenticpay_formal_20260915.sh` |
| 唯一有效行/error 审计 | `tools/audit_agenticpay_formal.py` |
| paired 分析与 live report | `tools/analyze_agenticpay_formal_matrix.py`、`tools/report_agenticpay_formal_matrix.py` |
| 审计测试 | `tests/test_agenticpay_runner_instrumentation.py`、`tests/test_agenticpay_formal_audit.py` |
| 当前聚合证据 | `runs/agenticpay/formal_seeded_20260915/live_report.md` |

### 历史三-seed子集

`only_multi_seller` 29 tasks × 3 seeds：

| Variant | BuyerScore |
|---|---:|
| Direct | 22.6749 |
| CoT | 16.8316 |
| Historical full | 17.0819 |
| V60 | **30.7184** |

V60 相对 CoT/full 的 CI 为正；相对 Direct 的差值为 `+8.0436 [-1.3824, 17.2570]`，仍跨 0。

### 当前正式矩阵

截至 2026-09-17 04:25 UTC：

- seed 20260915：family-29、all-116、all-231、focal-116 全部闭合；
- seed 20260916：family-29 和 all-116 闭合，all-231 正在运行；
- seed 20260917：尚未开始；
- 修复边界之后新增 API error、adapter/runner error 和 unresolved error 均为 0；
- 历史 40 条 instrumentation error 只保留审计，不进入 reward 分母。

两个已闭合 seed 的 all-116 描述性汇总：

| Variant | Valid n | Official BuyerScore | Agreement |
|---|---:|---:|---:|
| Direct | 232 | 27.374 | 0.871 |
| CoT | 232 | 27.787 | 0.871 |
| full | 232 | 29.271 | 0.879 |
| V60 | **232** | **41.867** | **0.957** |

seed 20260915 的 all-231：

| Variant | n | Task-level BuyerScore | Agreement |
|---|---:|---:|---:|
| Direct | 231 | 24.768 | 0.848 |
| CoT | 231 | 25.646 | 0.857 |
| full | 231 | 26.795 | 0.918 |
| V60 | **231** | **40.654** | **0.961** |

该 seed 中 V60 相对 Direct、CoT、full 的 task-cluster bootstrap 区间均为正，但仍是单 seed all-231。`only_multi_products` 有 4 个有效格使用原生 per-product BuyerScore 的 task macro fallback，已显式记录。V60 在多数复杂 topology 上较强，但在 `single_buyer_product_seller` 上为 29.038，低于 Direct 34.964 和 full 35.903，是明确负迁移点。

seed 20260915 focal-only multi-buyer：

| Variant | Aggregate BuyerScore | Buyer 1 native reward | Buyer 1 selected |
|---|---:|---:|---:|
| repo native | 25.517 | 43.936 | 0.500 |
| Direct | 24.916 | 20.732 | 0.388 |
| CoT | 24.159 | 33.956 | 0.448 |
| full | 25.573 | 29.062 | 0.405 |
| V60 | **30.590** | 41.487 | 0.405 |

这里不构造 focal BuyerScore；只报告官方 aggregate、Buyer 1 native reward 和被选中率。

### 对核心框架的意义

AgenticPay 证明了 action-locked structured negotiation 必须配合 per-counterparty state、完整合同和 terminal safety。它尚未分离 belief、planner 和 validator 的收益贡献。正式三 seed 完成后，应在同一 candidates/renderer/validator 下进行 no/static/learned/oracle belief component swap。

## 3.5 NegotiationArena

### 环境适配

NegotiationArena 包含 repeated buyer–seller 和 resource exchange。当前专用实现使用 particle posterior：

- \(\theta\)：reservation 或资源偏好；
- \(\phi\)：rationality、acceptance bias、counter propensity；
- 对每个候选、每个 particle 预测接受概率和 focal utility；
- 高 entropy 时用 posterior mean 与 adverse-tail response 混合；
- V8 根据 direct response、opponent offer 和 semantic evidence 计算 trust；
- learned posterior 漂移缺少证据支持时，拉回 episode anchor；
- generator 只表达 locked price/bundle/action。

V8 对 preference trust 的支持量近似为：

\[
1-\exp[-(0.85N_{direct}+0.10N_{offer}+0.05N_{semantic})],
\]

response-policy trust 主要依赖 direct response：

\[
1-\exp(-0.70N_{direct}).
\]

这套 reliability gate 是当前最接近下一版统一 belief gate 的实现，但尚未迁入共享 `framework/`。

**代码路径：**

| 职责 | 路径与入口 |
|---|---|
| V2–V8 agent 主实现 | `NegotiationArena/arena_integration/decision_calibrated_agent.py` |
| factorized preference/policy posterior | 同文件 `FactorizedPreferencePolicyBeliefPlannerAgent` |
| V8 evidence-channel reliability gate | 同文件 `ReliabilityGatedFactorizedBeliefPlannerAgent._evidence_channel_counts()`、`_reliability_weights()`、`_set_decision_belief()` |
| candidate response、风险与 locked action | 同文件 `_response_distribution()`、`_risk_gate()`、`_choose()`、`_realize_locked_action()` |
| repeated opponent/episode protocol | `NegotiationArena/arena_integration/repeated_agents.py`、`NegotiationArena/arena_integration/repeated_games.py` |
| Opponent Simulation 对照 | `NegotiationArena/arena_integration/paper_aligned_opponent_simulation.py` |
| 四 setting runner | `NegotiationArena/arena_integration/run_opponent_simulation_setting.py` |
| 结果与机制证据 | `docs/negotiationarena/NEGOTIATIONARENA_FINAL_REPORT_CN.md`、`docs/negotiationarena/V8_CONFIRMATORY_ANALYSIS.md` |

### 历史同批次性能

| Setting | Direct | Opponent Simulation | 我们历史 best | 相对 OS |
|---|---:|---:|---:|---:|
| Buyer | 7.77 | 12.76 | V3.3 13.11 | +0.35 |
| Seller | 18.08 | 19.13 | V3.3 16.95 | -2.18 |
| Resource first | 12.34 | 40.57 | V5 18.45 | -22.12 |
| Resource second | 9.75 | 11.88 | V3.3 22.47 | +10.59 |

这些行使用不同历史版本，不能拼成统一 Ours。Resource-first 暴露了当前 belief-to-action 方法在无本局 evidence 的 opening 场景中的明显弱点；Opponent Simulation 用多次 rollout 搜索 opening，因此优势很大。

### V8 机制证据

| Setting | V8 | Frozen | Shuffled | Oracle | 主要观察 |
|---|---:|---:|---:|---:|---|
| Buyer | 7.240 | 7.490 | 7.940 | 12.710 | oracle headroom 明显，learned 未胜 frozen/shuffled |
| Seller | 11.120 | 13.750 | 11.560 | 17.330 | continuous learned 明显不足 |
| Resource first | 22.265 | 22.500 | 18.020 | 22.445 | belief 内容有 point evidence，但 frozen 仍略高 |
| Resource second | 21.675 | 25.125 | 25.665 | 25.655 | learned 不胜 frozen/shuffled |

Preference intervention 会显著改变 action；policy-only intervention 的 action flip 接近 0。V8 的价值主要是 factorized belief、reliability gate 和因果审计协议，而不是四 setting payoff 最优。

### 对核心框架的意义

NegotiationArena 提供了最重要的负结果和机制证据：belief 必须在同一公开状态下能够改变 action，且正确方向的 action flip 才能转化为 reward。下一步应把 V8 的 evidence-channel trust、posterior sampling 和 rank stability 移植到共享框架，再以一个冻结方法重跑四个 setting。

## 3.6 跨环境结果应该怎样解读

| 环境 | 当前最可靠的贡献 | 尚不能归因的部分 |
|---|---|---|
| Simple | 结构化候选、行为 frontier、terminal safety、保守 fallback 有效 | continuous belief 和 AWR 的独立增量 |
| CaSiNo | allocation frontier、受限 chooser、action lock 有效 | issue posterior accuracy 是主要收益来源 |
| AgenticPay | 多 seller 状态、完整合同、settlement/validator 显著改善执行 | belief model 是 V60 提升主因 |
| NegotiationArena | preference belief 能因果改变 action；oracle 有 headroom | continuous learned belief 跨角色稳定增益 |

因此当前项目的中心叙事应是：

> 我们构建一个可审计的 Belief Model–Planner–Generator 闭环，使不确定的对手信息只能通过候选级响应预测和受约束规划影响行动，并用 action lock 保证决策可执行；跨 benchmark 的实验既显示收益，也揭示 belief 不可识别和错误归因的边界。

不应把主张写成“一个 learned belief model 已在所有环境通胜”。

跨环境 claim 的证据边界和对应文件集中维护在 `docs/shared/CLAIMS_LEDGER_CN.md`；在论文或汇报中更新数值时，应先核对该 ledger，再回到各环境的原始聚合报告。

---

# 后续联合工作建议

虽然本报告的主体按三部分组织，但为了便于合作者直接开展工作，这里给出建议的讨论和实现顺序。

## 4.1 先冻结核心规范

共同确定：

1. `EvidenceAtom` schema；
2. \(\theta,z_t,\phi\) 的最小 factorization；
3. `ResponsePrediction` 输出及 calibration 指标；
4. 统一 candidate feature；
5. decision-level abstention/fallback；
6. adapter 可以和不可以做什么。

建议直接以 `framework/schemas.py`、`framework/events.py` 和 `framework/engine.py::EnvironmentAdapter` 为接口评审起点；冻结后再让各环境 adapter 迁移，而不是先继续增加版本类。

## 4.2 再训练 response predictor

优先使用真实、可验证标签：

- 当前候选是否被 accept；
- 是否 counter/reject/quit；
- counter 与当前候选的距离；
- 下一公开合同改变了哪些 issue；
- 剩余轮次和最终是否 timeout。

按 task family、seller/profile 和 contract template 分组切分，避免同一隐含策略泄漏到 train/test。先训练小型 logistic/MLP/ensemble 并做 calibration；只有它稳定优于 adapter prior，才考虑 LoRA SFT。

现有可复用入口包括 `Simple_Env/tools/train_verified_belief_calibrator.py`、`Simple_Env/tools/train_decision_boundary_planner_v2.py`、`Simple_Env/tools/train_cross_environment_awr_planner.py`，以及 `framework/trainable_planner.py`、`framework/conservative_awr_planner.py`。训练数据的 SFT 转换入口为 `Simple_Env/tools/build_sft_dataset.py`。

## 4.3 做统一 component swap

在每个环境固定：

```text
same legal candidates
same self utility
same generator
same validator
```

只替换：

```text
no belief
static/frozen belief
current heuristic belief
trained response predictor
shuffled/wrong belief
oracle belief
```

同时记录 prediction、rank、action flip 和 official reward。这是判断 belief 是否值得继续优化的关键实验。

## 4.4 完成当前正式矩阵

AgenticPay 继续完成 seed 20260916 的 all-231/focal 和 seed 20260917 全阶段，生成三 seed paired task-cluster CI。CaSiNo 补 3+ rollouts；Simple 增加独立 split/第二 seller；NegotiationArena 冻结一个 Ours 重跑四 setting。

## 4.5 最终希望回答的问题

与合作者的下一轮讨论应围绕四个可证伪问题：

1. 哪些公开 evidence 足以识别 preference、aspiration 或 response policy？
2. candidate-conditional response predictor 能否在 held-out opponent/topology 上校准？
3. prediction 的改善是否稳定改变正确的 action，而不是只改善 loss？
4. 同一个 planner/gate 能否在不同动作空间中提高或至少安全保持官方 reward？

只要这四个问题有清楚答案，项目就能从当前较杂乱的多版本工程，收束为一个明确的方法论文。

## 代码与证据总索引

### 核心方法

| 内容 | 主仓库路径 | 工作包路径 |
|---|---|---|
| schema | `framework/schemas.py` | `snapshot/framework/schemas.py` |
| public evidence/provenance | `framework/events.py` | `snapshot/framework/events.py` |
| belief store 与全部更新器 | `framework/belief.py` | `snapshot/framework/belief.py` |
| response prediction 与 planner | `framework/planner.py` | `snapshot/framework/planner.py` |
| 统一执行链 | `framework/engine.py` | `snapshot/framework/engine.py` |
| supervised candidate-Q | `framework/trainable_planner.py` | `snapshot/framework/trainable_planner.py` |
| conservative AWR | `framework/conservative_awr_planner.py` | `snapshot/framework/conservative_awr_planner.py` |

### Benchmark 实现

| Benchmark | 主入口 | 评测/证据入口 |
|---|---|---|
| Simple | `Simple_Env/buyer/universal_framework.py` | `Simple_Env/eval.py`、`docs/simple/PRIMARY_METRICS.md` |
| CaSiNo | `CaSiNo_Env/buyer/belief_usable_planner/` | `CaSiNo_Env/eval.py`、`docs/casino/2026-08-03_11_casino_belief_usable_planner_cn.md` |
| AgenticPay | `AgenticPay_Env/buyer/universal_framework.py` | `AgenticPay_Env/environment/all_tasks.py`、`runs/agenticpay/formal_seeded_20260915/live_report.md` |
| NegotiationArena | `NegotiationArena/arena_integration/decision_calibrated_agent.py` | `NegotiationArena/arena_integration/run_opponent_simulation_setting.py`、`docs/negotiationarena/V8_CONFIRMATORY_ANALYSIS.md` |

### 训练、审计与测试

| 内容 | 路径 |
|---|---|
| Planner V2 | `Simple_Env/tools/train_decision_boundary_planner_v2.py` |
| conservative offline AWR | `Simple_Env/tools/train_cross_environment_awr_planner.py` |
| verified belief calibration | `Simple_Env/tools/train_verified_belief_calibrator.py` |
| LoRA SFT 数据与训练 | `Simple_Env/tools/build_sft_dataset.py`、`Simple_Env/tools/train_lora_sft.py` |
| AgenticPay gate training | `experiments/train_agenticpay_issue_role_gate.py`、`experiments/train_agenticpay_settlement_eligibility_gate.py` |
| AgenticPay 正式审计 | `tools/audit_agenticpay_formal.py`、`tools/analyze_agenticpay_formal_matrix.py`、`tools/report_agenticpay_formal_matrix.py` |
| 共享核心测试 | `tests/test_universal_framework.py`、`Simple_Env/tests/test_identifiable_framework.py` |
| AWR / trainable planner 测试 | `Simple_Env/tests/test_conservative_awr_planner.py`、`Simple_Env/tests/test_trainable_planner_v2.py` |
| AgenticPay runner/audit 测试 | `tests/test_agenticpay_runner_instrumentation.py`、`tests/test_agenticpay_formal_audit.py` |

完整快照清单见工作包根目录的 `SOURCE_MANIFEST.tsv`。如果主仓库代码继续变化，应运行 `tools/build_bmg_collaborator_bundle.py` 重新冻结报告、源码快照、文件哈希与压缩包，避免报告引用的实现和实际分享版本不一致。
