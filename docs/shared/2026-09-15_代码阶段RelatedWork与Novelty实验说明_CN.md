# 通用自然语言谈判框架：代码阶段、Related Work、Novelty 与实验设计

**核查日期：2026-09-15。** 本文同时核查当前代码、仓库结果台账和论文原文。它是研究判断与可执行实验设计，不是新实验结果。论文链接指向作者论文、ACL Anthology 或 benchmark 原始页面；OpenReview 的部分页面在本次检索中触发浏览器验证，因此 GENEGO/HAR/EvoTac 的细节仅在可访问原始材料与仓库旧调研交叉支持的范围内使用。投稿/接收状态可能变化，最终论文写作时应再次核对。

## 一、我们实际处于什么阶段

**阶段判断：跨环境执行骨架已可用，跨环境算法与 belief 因果贡献尚未闭合；整体处在“方法收束与确认性实验前”的研究原型阶段。** 当前 Git HEAD 为 `42905bc`。使用仓库指定的 research Python 和 `PYTHONPATH` 跑 `tests Simple_Env/tests NegotiationArena/tests AgenticPay_Env/tests`，结果为 **181 passed**；这说明现有接口与回归行为基本稳定，但不等于四环境同一算法或 reward 主张已验证。

### 1.1 实际代码链与“通用”的边界

| 模块 | 当前代码事实 | 科学上的解释 |
|---|---|---|
| 共享对象与 engine | `framework/schemas.py` 定义 canonical state/offer/observation、factorized preference/response belief、candidate/decision；`framework/engine.py` 实现 update → intervention → candidate rank → selection validation → locked render → rendered validation | 已有跨环境**协议与执行 interface**；`validate_selection` 仍是 adapter 可选扩展，核心没有强制一个统一的安全边界 |
| Belief | `framework/belief.py` 有结构化、censored、mixture、semantic updater，`events.py` 把 formal response 与公开文本 claim 分离，store 按 session/counterparty 取状态 | evidence provenance/per-seller state 是真实现；可靠性字段与 mixture posterior 尚不能自动称为频率校准的 `P(response | action, history)` |
| Planner | `framework/planner.py` 的基础 score 用 normalized own utility、adapter 给出的 `opponent_value_proxy`/`base_acceptance`、p_accept/p_quit、信息 bonus 与 terminal 风险；历史派生 planner 很多 | planner 确实在 candidate rank 中读 belief；但候选响应只明确建模 accept/quit，counter/reject 的条件分布及后续 contingency 不完整；`information_gain` 多由 adapter 预填，未证明是决策相关 VOI |
| Simple | `SimpleEnvAdapter` 接共享 engine；V5.9 用 `BehavioralFrontierPlanner` + `StrategicReadinessMixtureBeliefUpdater`；V6.3 在其上接 `ConservativeAWRPlanner` checkpoint | 当前最干净的收益证据；AWR 独立增量未显著，checkpoint 是复现依赖 |
| CaSiNo | `MathPartnerBeliefModel`、`RatioCandidatePlanner`、`LLMFinalChooser`、`FinalDialogueGenerator` 构成独立链；chooser 只选已有候选 ID | 最佳 chooser 与 shared engine **尚未接通**；接受概率为启发式 logit，最终决策由 LLM 可改变，故不能以其 P1 增益证明共享 planner；generator 对 allocation 加锁，但选中 offer 时若解析出 accept，`type` 仍可能保留 accept，应加协议回归检查 |
| AgenticPay | `AgenticPayAdapter` 接 engine、合同候选、选前 validator、锁定 `<contract>`/price render；V60 在 runner 中映射为 V37 的继承行为，另打开 deadline settlement、public offer recovery、bounded missing-contract retry 等 flag | 复杂 topology/协议能力是真贡献；V60 的增益可能主要来自 seller routing、terminal gate、contract repair，而非动态 belief。当前 adapter 单文件体积大、候选生成与选择 override 携带大量策略，需拆分并测贡献 |
| NegotiationArena | V8 `ReliabilityGatedFactorizedBeliefPlannerAgent` 继承独立 V1–V7 粒子 posterior、CVaR regret/reciprocity/action-flip 逻辑；没有从 `framework` import | 机制实验最丰富，却是**平行实现**；V8 四角色 reward 和 frozen/shuffled controls 目前不支持“动态 belief 通胜” |
| Packaging/runner | `pyproject.toml` 排除 NegotiationArena package，测试需手工 `PYTHONPATH`；AgenticPay `all_tasks.py` 能记录 focal buyer 与错误行并 resume | 发布前必须修 packaging；runner error 与策略 timeout 需分开，修复后的全集还没有干净的 V60 paired 结果 |

更严格地说，当前“universal”可主张的是 **canonical interface + action locking + 环境 adapter 模式**，不能直接主张 **相同冻结 belief posterior、相同候选级评分、相同 safety gate、相同策略参数在四 benchmark 中获胜**。特别是 `CandidateAction` 中的 `base_acceptance`、`opponent_value_proxy` 和 `information_gain` 都由 adapter 给出；若 adapter 为每环境写入高度特化的策略，再让 shared planner 排序，算法通用性会被高估。下一版应限制 adapter 的语义责任并审计每个字段的来源。

### 1.2 当前结果能写到哪里

仓库 `docs/shared/CLAIMS_LEDGER_CN.md` 给出了正确边界：Simple V6.3 在 128×3 的 buyer reward 0.5130，高于 CoT 0.4065 和 full 0.4464；V6.3 对 V5.9 的 +0.0149 CI 跨 0。CaSiNo official 100 的 P1 点估计 22.17–22.30、较 Direct 高约 3.6–4.8，但只有单 rollout 且 agreement 略低。AgenticPay V60 only_multi_seller 29×3 的 BuyerScore 30.7184，较 CoT/full 的 paired CI 为正；对 Direct 的 CI [-1.3824, 17.2570] 跨 0。旧 all-116/all-231 的 25 个 adapter instrumentation errors 与旧 focal multi-buyer endpoint failures 是无效实验行，修复后全集未闭合。NegotiationArena 的旧 best-per-setting 只在 buyer/resource-second 局部超越 Opponent Simulation；V8 的 frozen/shuffled 在若干角色不弱于 V8，必须视为动态 belief 独立价值的反证或未定证据。

## 二、Related Work 如何限定我们的 novelty

### 2.1 最直接的 prior art

| 工作与原文 | 已覆盖的思想 | 我们能够提出的差异及必须补的证据 |
|---|---|---|
| [Decoupling Strategy and Generation in Negotiation Dialogues](https://aclanthology.org/D18-1256/)（He et al., EMNLP 2018）与 [OG-Narrator/AmazonHistoryPrice](https://aclanthology.org/2024.findings-acl.213/)（Xia et al., Findings ACL 2024） | 前者已有结构化 dialogue act 与语言生成解耦；后者已有 deterministic offer generator + LLM narrator | **不能**把 planner/generator 分离或“价格锁定”单独写成 novelty。我们需证明多 issue/multi-seller 合同中的 belief-conditioned 选择、安全拒绝和跨环境同一 decision rule 超出这类 modular generator；Simple 主表加入 OG-Narrator 或准确复现其规则版，比较同 seller/profile/turns 的 reward、deal、成本 |
| [Scaling Inference-Time Computation via Opponent Simulation](https://arxiv.org/html/2602.19309v2)（Liu et al., 2026） | 已有 auxiliary opponent model 从 repeated episodes 学 time-averaged policy，BoN 生成候选并对每候选模拟未来轨迹择优；N=5 是主要设置 | **不能**声称首次 belief→planning。可能差异是单次谈判局内证据、显式候选响应/可靠性、较低 inference cost 和复杂合同 topology；在 NegotiationArena 四 focal setting 做直接对比，并画 reward–calls/tokens/latency 前沿。仓库 `paper_aligned_opponent_simulation.py` 是作者 prompt/协议的**重实现**，其每条未来轨迹用一次序列化调用，并非作者完整官方 runner，正文须清楚标注 |
| [Preference Estimation via Opponent Modeling in Multi-Agent Negotiation](https://arxiv.org/html/2604.15687v1)（Konishi et al., Findings ACL 2026）与 [Opponent Modeling in Negotiation Dialogues by Related Data Adaptation](https://aclanthology.org/2022.findings-naacl.50/)（Chawla et al., Findings NAACL 2022） | 已覆盖自然语言线索→偏好推断；前者把文本/offer likelihood 融入 Bayesian preference posterior，后者从部分 CaSiNo 类对话识别对手 issue 优先级 | **不能**把“语言 evidence + Bayesian preference”作为主要算法新意。我们要比较 prior/posterior preference accuracy、语言证据可靠性和最终行动价值；把论文估计器或其清楚标记的重实现放到**同一 planner 与候选集**中做 component swap，判断更准偏好是否真的带来 reward |
| [Counterparty Modeling is Not Strategy](https://arxiv.org/html/2605.16575v1)（Cosentino et al., 2026） | 控制多属性谈判发现 agent 能较早理解对手偏好，却未稳定换回自身高价值属性；单纯让 prompt 写 concession-for-reciprocity 也没改善最终效率 | 这篇论文几乎直接定义了我们的诊断问题。差异不能只是重述“accuracy ≠ reward”，要实现**数值互惠 ledger、候选响应与多轮 contingency**，并在其多属性协议或等价公开复建环境验证 own utility、joint/Pareto、anchor sensitivity 和 uncompensated concession 均改善 |
| [TERMS-Bench](https://arxiv.org/abs/2605.13909)（Zhang et al., 2026） | 环境端知道潜在 type/policy/payoff，对 agent 隐藏，对 evaluator 可见；已系统测 belief calibration、cue use、surplus、合规和 oracle gap | 不能声称首次把 belief accuracy、收益与合规分开评估。它是一个更干净的**诊断 benchmark**：建议作为额外机制层检验新旧对手、错误 cue、不可成交局与 oracle regret；我们的差异是跨多 issue/multi-seller 可执行合同的方法，而非新的 bilateral price 诊断指标 |

### 2.2 其他与我们重叠的方向

[K-Level Reasoning](https://aclanthology.org/2025.naacl-long.370/) 已用递归结构形成 higher-order beliefs，故高阶对手推理不是新点；如果加入 K-level，需作为同调用预算 prompt baseline。[EPO](https://aclanthology.org/2025.acl-long.747/) 已用多轮 RL、自博弈和 process reward 训练可插拔策略模块，因此“训练 planner”也不是单独的新点。 [Steering Language Models with Game-Theoretic Solvers](https://arxiv.org/abs/2402.01704) 与 [Game-theoretic LLM](https://arxiv.org/abs/2411.05990) 已覆盖 LLM + 求解/博弈 workflow；我们的新问题是自然语言中隐藏效用、错信念和可执行协议，而非“首次加入 game theory”。

仓库旧调研还列出 MIND、GENEGO、HAR、EvoTac、The Language of Bargaining。可从 [MIND 原文](https://arxiv.org/abs/2603.21696) 支持“语言中的 willingness 推断→Push/Compromise/Yield”，因此 hidden-intent inference 已非空白，但其旅行规划 voting 与我们的 buyer reward 不能直接比较。[HAR 的原始 OpenReview PDF](https://openreview.net/pdf?id=91bXwfHP0Y) 在本次访问时受验证阻挡；仓库已有报告描述其持久 agenda/可替换 tactic 与 StrategicBench，适合作**长程 belief-free planner 概念基线**，须等任务/evaluator/代码可获得后再谈数值复现。[GENEGO 原始 OpenReview 页面](https://openreview.net/forum?id=OUXeGofhKR) 同样受验证阻挡；旧报告称其使用 pairwise preference + Bradley–Terry，现阶段只能规划一个清楚标记的 **GENEGO-style** component baseline，不能声称精确复现或引用其未独立核查的数值。EvoTac 是跨实例 terminal outcome heuristics，不是同局内 belief 直接基线。 [The Language of Bargaining](https://arxiv.org/abs/2601.04387) 表明语言/文化变化是泛化风险，可在第二阶段做 multilingual stress test，但不是当前最短发表路径。

对 benchmark 本身，[CaSiNo 原文](https://aclanthology.org/2021.naacl-main.254/) 支持自然语言三 issue 分配，[NegotiationArena 原文](https://arxiv.org/abs/2402.05863) 提供 buy–sell/resource/ultimatum 任务，[AgenticPay 原文](https://arxiv.org/abs/2602.06008) 与[官方仓库](https://github.com/SafeRL-Lab/AgenticPay) 提供多市场 topology；比较需注明本仓库 expanded task suite（all-116/all-231）与论文原配置/任务数不是同一结果表。

## 三、可 defend 的 novelty：必须从“组件存在”升级为“可验证方法”

**建议论文问题：在不完全可识别的自然语言谈判中，如何让 opponent belief 在合法候选上改变行动，又避免错误/过期 belief 损害官方收益？** 研究名称可暂用 *Decision-Calibrated Belief-Usable Planning for Executable Language Negotiation*，但当前代码不能称已完成 decision-calibrated planner。

1. **Action-conditional, evidence-calibrated belief。** 对每个候选输出 `P(accept, counter, reject, quit | action, public history)` 与可信区间/覆盖率，区分 preference、reservation、aspiration、response policy、counterparty 和 regime；自然语言 claim 保留来源，formal action 才作为 verified response。当前 shared schema/事件链提供起点，尚缺可校准 counter/reject 分布及共同评估接口。与 Konishi/GENEGO 的差异是预测**候选后果**和 decision value，而不只是偏好 ranking。
2. **Decision-level abstention 与安全 planning。** Belief 的 reliability gate 应按候选分数变化是否足以跨越不确定区间来决定是否采用，而不仅用一个泛化 confidence 数值插值。如果 posterior 对最佳行动排序不稳定，执行冻结强基线/安全 candidate。当前基础 planner 已有 reliability interpolation、AgenticPay 有 terminal/IR validator、NA V8 有 provenance trust，但它们不同步；novelty 要靠同一 gate 的 wrong/shuffled、held-out opponent、收益下界实验成立。
3. **Decision-relevant probe 与互惠 contingent plan。** 把 probe 的价值定义为未来候选最优值的改善，扣除一轮成本、泄露和退出风险；把 concession 和自身高价值条款的 gain 绑定，并显式估计 accept/counter/reject 后续一步或两步。当前 CaSiNo 的 `info_gain` 近似 entropy bonus，NA 有局部 reciprocity/CVaR，AgenticPay 有 public trade ledger，但尚非共同实现。与 Cosentino 论文相比，必须证明数值策略控制真的改变完整 deal，而不只是 turn-level 文本看起来更好。
4. **跨 topology 的可执行接口。** 同一 posterior factor、score/gate/contingency 定义应用于 Simple price、CaSiNo allocation、AgenticPay contract/multi-seller、NA buy–sell/resource；adapter 只做合法动作/utility/protocol。与 He/OG-Narrator 相比，新增的是 belief-conditioned、安全拒绝、多 counterparty 的**整个决策闭环**。必须提交一份冻结方法规范与环境字段来源审计，避免环境专用规则在 adapter 内偷承担主 planner 功能。
5. **Belief usefulness 的因果证据。** 预注册同状态、同候选的 no/static/frozen/shuffled/wrong/oracle intervention，测预测变化→candidate rank/action flip→最终 deal/reward，分开 renderer/validator 贡献。这个评估本身不能单独称首次；价值在于它证明上述方法在多种合同 topology 中何时有效、何时安全退化。

若 1–3 无法在确认性 test 支撑，论文可诚实转向“可执行跨环境系统 + belief usefulness 负结果/benchmark validity audit”，不能用 Simple/AgenticPay 的总体提升替代 belief 因果证明。

## 四、baseline 对比如何设计才公平

### 4.1 三层矩阵

| 层 | Baseline/对照 | 回答的问题 |
|---|---|---|
| 统一 prompting | native、Direct、CoT、history/summary、historical full、belief-in-prompt-only、planner-without-belief | 总收益是否来自结构化行动而非更长 prompt/更多计算？ |
| 强相关工作 | Simple 上 OG-Narrator/规则 offer generator；NA 上 OS BoN-N=5 paper-aligned reimplementation；CaSiNo 上 Chawla-style issue ranker/Preference Estimation-style Bayesian estimator；多属性上 reciprocity-template/无数值 ledger；长程可获取时 HAR-style；机制诊断上 TERMS-Bench | 是否胜过最接近的一环，而不是仅胜过弱 Direct？明确 official、作者代码、paper-aligned reimplementation、style adaptation 四种 provenance |
| 组件互换与消融 | 同候选同 renderer/validator 下换 belief estimator；同 belief 同候选下换 planner/gate；同 planner 同 belief 下换 validator/renderer；no/static/frozen/shuffled/wrong/oracle、no probe、no contingency、no reciprocity、no AWR | 哪一环带来行动与官方 reward 的增量？ |

所有方法只替换 focal buyer/agent；seller/partner、private scenario、scorer、max turns、随机种子、模型快照固定。对于 OS，首先报告**原计算预算**下的结果，再在相同 acting backbone 与调用/token 上限下比 cost frontier；不能把 OS 的 10 次调用压成 1 次还称精确原方法。对于 OG-Narrator/GENEGO/HAR 等，只有作者 setting 和 artifact 可用时写“论文复现”；自行实现思想只能写 `-style`。AgenticPay expanded suite 与论文原表不直接比较绝对分数。

### 4.2 具体实验协议与统计

**第一关：有效行。** 优先补 AgenticPay 修复后 `multi_products_multi_seller` 29/29、all-116/all-231 与 focal-only multi-buyer；smoke 后同 manifest/seller/model/seeds 跑 Direct/CoT/full/V60。记录每个 task×seed×variant 唯一有效行、0 adapter/runner errors、API failures 及 resume 过程；旧 error 行仅留审计，不能进入 reward 分母。focal multi-buyer 除官方 aggregate BuyerScore 外还报告 Buyer 1 native reward 与被选中率，不自造 focal BuyerScore。

**第二关：共同算法接线。** 在 dev 先写 `CandidateFeature/ResponsePrediction` 契约，做 four-adapter field audit：own utility 是否确切可得、opponent proxy 是否只是公开证据、base acceptance 是固定 prior 还是隐含环境策略、info gain 如何计算、accept 是否仅针对精确未决 offer。对 AgenticPay V60 拆合同语法/issue-role/router/selector，回归固定旧行为；对 CaSiNo 把 allocation 候选与精确 P1 utility 送进 shared engine，并给 generator type/action 锁定回归；对 NA 先建适配层，不急于删除 V8 独立代码，它是机制对照。最终冻结一个 planner/gate 定义，明确允许的 role/topology normalization 和参数来源。

**第三关：确认性主表。** Simple 用新的独立 split/held-out seller style（至少 3 rollouts），比较 Direct/CoT/full/OG-Narrator/V5.9/V6.3/最终方法；CaSiNo official 100 至少 3 rollouts，paired P1/joint/agreement/invalid；NA repeated 四设置均一方法对 Direct/OS，并分别报告首局、新对手、后续重复局、opponent switch；AgenticPay 按 family 分层的 all-116/all-231 与 focal-only。每个任务聚类 paired bootstrap CI，预注册方向与最小有意义效果，报告 raw reward、agreement、invalid、timeout、API errors、calls/tokens/latency。不能用 best-per-setting Ours 或 post-test 选阈值。

**第四关：belief 机制。** 离线预测校准需注意**只观察实际发出的 offer 的回应**：未选择候选没有真实 accept 标签，不能把模拟器预测当 ground truth。先在 train/dev 的 logged actions 上评估 Brier/log loss/ECE/coverage、按价格/issue/role/topology 分层；若要做 common-candidate counterfactual accuracy，应在可控固定 opponent simulator 中随机分配合法候选或记录 propensity，再在确认性 online runs 看 reward。same-state intervention 固定 state/candidate/renderer/seed，只修改 posterior；随后 online paired replay 才能把 action flip 与 final reward 连起来。Oracle 使用 evaluator truth 仅作上限分析，不进入正常 planner；而 preference oracle 不等于 response-policy oracle。

**第五关：泛化。** 至少第二 backbone、未见 seller/profile、repeated opponent 和 switch/change point；AgenticPay held-out clause/issue ontology 与模糊 factual-vs-negotiable issue；NA resource-first opening 单独诊断。如果 wrong/shuffled 比 learned 强，检查 posterior 错校准、gate 过强/过弱、candidate set 缺覆盖、accept/continue 阈值，再在新 dev split 修版本，不能重复用同一 test 作为确认实验。

## 五、论文结果如何组织及阶段门槛

主表 1 用一个冻结 Ours 对各环境官方 focal 指标，带 CI 与错误分母；主表 2 用固定候选/component swap 分离 belief、planner、validator；主图展示 reliability/identifiability × belief-induced action flips × reward delta；NA 附一张 reward–inference-cost 曲线直接对 OS；AgenticPay 附 topology scaling 与合同/路由错误类型。定性案例需要一条成功 probe、一条错 belief 被 gate 拒绝、一条 multi-seller 完整合同、一条失败继续导致 timeout；案例先脱敏。

下列门槛应按顺序检查：**G0 协议有效**（修复后零基础设施错误）；**G1 预测有效**（候选响应概率至少优于固定 prior，含可靠性覆盖）；**G2 决策有效**（真实 evidence 使 candidate rank/action 改变，wrong/oracle 有方向性）；**G3 收益有效**（这些改变在官方 reward 上形成 paired 增量，风险/timeout 不恶化到抵消收益）；**G4 泛化有效**（一套冻结算法跨四拓扑/第二 backbone，不凭 adapter 偷写专属策略）。G1 不成立时不应训练更深 planner；G2/G3 不成立时不应宣称动态 belief；G4 不成立时只称“通用接口”。

最短执行顺序：先 P0 AgenticPay 无效行修复与 paired 全集；同时写字段来源审计和 frozen method spec；再接 CaSiNo/NA shared interface、在 dev 做 component swap 与校准；最后冻结 test、第二 backbone 和论文。每次变更记录 hypothesis、commit SHA、model/seller/task manifest、预期 action flip、实际 reward/CI 和负结果，并同步更新 `docs/shared/CLAIMS_LEDGER_CN.md`。发表前处理 Simple V6.3 checkpoint artifact、NA packaging、原始 trajectory 脱敏与第三方代码 provenance。
