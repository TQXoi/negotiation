# Negotiation 相关工作核查：BPG 需要与谁比较，以及还能主张什么

检索与核查日期：2026-11-10。本文服务于 BPG wrapup 和导师讨论，不更新实验队列成绩。配套：[实现审计](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_实现细节与Baseline审计_CN.md)、[导师报告](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_Wrapup_导师汇报更新_CN.md)、[分类文献清单](/work5/qixint/negotiation_final/docs/shared/2026-11-10_Negotiation相关工作文献清单_CN.md)。

## 1. 先给结论

**只围绕 OS 和 OG 讲故事已经不够，但不需要把所有论文都重跑一遍。** 新意审查与实验 baseline 选择是两件事：论文可能在方法上非常接近，却因角色、动作空间或评价目标不同，不适合直接塞入 AgenticPay 排名。

当前最应补进相关工作的，是 ASTRA、BOND、Preference Estimation、BEDA、TERMS-Bench，以及 2026 年 10 月的 GLEE 混合求解器。它们分别覆盖了“对手模型驱动报价优化”“显式概率 belief 和决策”“语言证据的贝叶斯融合”“belief 对战略动作的约束”“预测与决策收益的分离”“数值规划与语言生成的三模块组合”。对应原文见第 3 节。

**最值得新增的实际比较：忠实的 ASTRA 对照，以及低成本的 MERIT/ICL-MF prompt 对照。** 前者检验我们是否优于已有结构化谈判框架，后者检验复杂模块是否只是替代了一个好的效用推理提示。先在适配可信的环境做小规模接入验收，再冻结正式实验；不能拿现有轻量 ASTRA-like 充当原版。

RLVR 必须认真讨论；是否补完整训练实验取决于主张。如果论文说“比训练更好/更省数据”，完整且同预算的 RL 对照就是必要条件。如果只研究一种结构化决策实现及其适用边界，可以明确范围，不必为了列全名字重训多个 RL 系统。

**目前不能把 BPG 定位成首次提出 belief→planner→generator，也不能把“准确 belief 未必提高收益”单独当成新发现。** 更可检验的研究问题是：在语言谈判中，收益究竟来自候选覆盖、后续策略、评估器还是执行约束；这些作用在真实 LLM 对手与协议变化时是否保留。这个定位仍需要受控实验和强对照支持，不能仅靠换一种说法成立。

## 2. 检索范围、证据等级与限制

本次搜索覆盖 arXiv、OpenReview、ACL Anthology、ICML/PMLR、AAMAS/ANAC 官方页面、作者项目网站与代码仓库。检索词包括 negotiation/bargaining、opponent modeling、Bayesian belief、offer generation、dialogue planning、MCTS、reinforcement learning/self-play、multi-seller/procurement、multi-party/multi-issue、agentic commerce；再沿 OS、OG、ASTRA 和新发现工作的参考文献扩展。

这是围绕本项目的广覆盖文献核查，**不是可证明穷尽的系统综述，也不是每篇都已经复现**。清单标明“正文方法/实验核查”“官方摘要核查”“官方索引核查”。优先阅读直接重合论文的正文；周边工作按官方摘要筛选。搜索摘要或作者自称 SOTA 不等于我们确认其在统一协议下最优。

部分 OpenReview 页面触发浏览器验证。本次使用公开索引中的官方 PDF 内容和作者/正式会议页面交叉核验，没有据此推断审稿结论。例如 OS 已查到 **ICML 2026 正式 PMLR 页面**，不能继续只称 ICLR 匿名在审稿；HAR 则不据 workshop 或在审版本称为主会录用。[OS 正式出版](https://proceedings.mlr.press/v306/liu26ef.html)、[HAR 作者页面](https://rm-rf-ryan.github.io/)。

所有“接入成本”“优先级”“对我们的影响”是本次研究判断；文中他人结果均是作者报告，不能与本地分数直接横比。未找到代码入口表示**本次未确认**，不表示作者一定没有公开代码。

## 3. 与我们最接近的工作，具体重合在哪里

### 3.1 OS：仍是主对照，但其贡献不只是 best-of-N

OS 在重复博弈中通过上下文学习对手的历史行为，再用对手模拟评估候选，联系 smooth fictitious play。它讨论在线适应而不更新参数。我们的比较必须保留跨局历史条件、预算、对手设置，并区分原论文协议复现与本地 backbone/环境适配。[论文](https://proceedings.mlr.press/v306/liu26ef.html)

**对 BPG 的要求：**不能用“我们也做 BoN，但分数更高”解释贡献。至少固定候选与后续策略换评估器，再固定评估器换候选；同时计入 BPG 离线响应拟合与 OS 在线模拟的资源。已有本地机制实验支持候选覆盖的作用，但不支持所有环境中概率 belief 一定更好。

### 3.2 OG-Narrator：锁定数值、再生成语言，已经是明确先例

OG 通过确定性 Offer Generator 控制价格，再让 Narrator 表达；AmazonHistoryPrice 也出自该工作。论文是 *Measuring Bargaining Abilities of LLMs: A Benchmark and A Buyer-Enhancement Method*，Findings ACL 2024。[论文](https://aclanthology.org/2024.findings-acl.213/)

**对 BPG 的要求：**动作约束和语言分离是必要工程设计，却不能独立充当新贡献。AgenticPay 必须继续保留公平 OG-adapted，即同协议、同模型、同生成条件下的强对照；现有未稳定胜过 OG 的结果应原样报告。

### 3.3 ASTRA：最应补齐的结构化方法对照

ASTRA 将对手理解、工具驱动的报价优化和策略/候选评估组合起来，原任务包含 CaSiNo 的多议题资源分配。它是 EMNLP 2025 正式工作，有作者公开实现，并非一个普通线性让步规则。[论文](https://aclanthology.org/2025.emnlp-main.821/)、[作者代码](https://github.com/DSincerity/ASTRA-NegoAgent)

**本地核查发现两个不同层级的实现：**

- [SimpleEnv ASTRA-price](/work5/qixint/negotiation_final/Simple_Env/buyer/astra_price.py)：保留阶段流程与多次评估，改为估计卖方底价，并把价格映射到 36 分量表。单价格任务使原多议题 LP 退化；必须标为 price-adapted。
- [AgenticPay ASTRA-like](/work5/qixint/negotiation_final/experiments/agenticpay_framework/baselines/astra_baseline.py)：文件明确声明不是原版，只是对手估计与规则报价的轻量近似。它不能作为“已击败 ASTRA”的证据。

**建议：**若保留多议题通用性主张，在现有 CaSiNo 接口上运行原作者算法最有解释力；若收窄为价格谈判，先审计 Simple 价格适配并披露退化。不要仅为了增加表格列数继续扩展 ASTRA-like。

### 3.4 BOND：显式概率 belief 与可审计决策，已经很接近

BOND 对 CaSiNo 的六种对手优先级维护概率判断，用 teacher 的决策输出蒸馏学生。正文主实验是 150 个留出对话上的 1054 个回合预测，主要属于离线重放；不是同协议下的在线买方利润测试。其干预实验中，强制错误 posterior 仅改变约 1.8% 的学生动作，作者因此区分可审计性与实际 belief-action 耦合。[正文](https://arxiv.org/html/2605.04507v1)

作者代码与结果 artifacts 已确认公开，不能沿用旧报告“未确认开源”的状态。[代码](https://github.com/kaneis1/CaSiNo_negotiation-agent)

**对 BPG 的要求：**显式分布本身不新，“模型说出的 belief 未必驱动动作”也已有证据。我们的机会是检查显式数值评估能否在闭环交互中真正改善决策；若做 CaSiNo，应优先比较其 teacher/menu 决策，不能只拿预测精度与我们的交易收益横比。蒸馏 8B 不必成为本轮默认追加的大训练工程。

### 3.5 Preference Estimation：语言线索进入贝叶斯更新已有直接先例

*Preference Estimation via Opponent Modeling in Multi-Agent Negotiation* 使用 LLM 抽取语言线索，将其转成概率形式，与报价证据融合，持续估计对手偏好。原实验是多方、多议题协商，重视偏好估计和整体协议达成。[arXiv](https://arxiv.org/abs/2604.15687)、[Findings ACL 2026 正文](https://aclanthology.org/2026.findings-acl.1398.pdf)

**对 BPG 的要求：**不能把“自然语言→概率证据→Bayes”作为独立首创。可比较的是本项目的响应似然、证据相关性处理、校准目标，以及它们在实际决策上的作用。多方共识与买方选卖家不是同一种目标；不建议未定义映射就强行加入 AgenticPay。

### 3.6 BEDA：不仅估计 belief，而且约束战略动作

BEDA 通过可能世界、belief 估计和条件生成，将战略对话行为写成概率约束，覆盖竞争与合作任务。AAMAS 2026 官方收录为三页扩展摘要；另有较完整 arXiv 版本。[正式版本](https://www.ifaamas.org/Proceedings/aamas2026/pdfs/ZJJG5330.pdf)、[arXiv](https://arxiv.org/abs/2512.24885)

**对 BPG 的要求：**“把 belief 用起来”已经是明确研究方向。区别应落在报价及后续让步计划的可执行搜索、响应预测和收益优化上；BEDA 不等于一个可直接替换的多卖家价格 planner。

### 3.7 TERMS-Bench：已经直接研究 belief 好但决策不好

TERMS-Bench 使用可重复的随机策略对手，并分别给 agent 正常观察、oracle posterior、真实类型等信息，再对照已知模型的规划 oracle。作者发现提供准确 posterior 的收益弱且不一致。环境不是另一个自由生成策略的 LLM 卖家。[正文](https://arxiv.org/html/2605.13909v1)、[项目页](https://terms-bench.github.io/)

**对 BPG 的要求：**预测误差、剩余不确定性与控制错误的区分不是我们的独有发现。它是很好的诊断环境候选：我们可以检验一个实际可执行 planner 是否缩小控制缺口。但本次尚未从项目页确认可运行源码，不能承诺立即接入；oracle 使用额外模型信息，必须独立列示，不能当作同信息量普通 baseline。

### 3.8 GLEE 混合求解器：三模块架构重合尤其直接

2026 年 10 月的 *Game-Theoretic Solvers with Bayesian Opponent Modeling and Moral Rhetoric Framing for GLEE* 组合经典数值求解器、在线贝叶斯对手建模和 LLM 话术。其任务包括 bargaining、negotiation、persuasion，也讨论理论策略在真实对手上失配和修复规则。[论文](https://arxiv.org/abs/2610.37397)

**对 BPG 的要求：**这篇必须正面讨论。不能以“三模块＋失配分析”概括独特贡献。可考察我们是否提供更清晰的候选/评估器受控分解，以及历史响应模型到未见 LLM 对手的验证；这些是待证据支持的差异，不是凭名称成立的优势。本次未确认其完整开源实现，不宜承诺一两天完成忠实复现。

### 3.9 MERIT / ICL-MF：值得优先尝试的强 prompt 对照

MERIT/AgoraBench 是 ACL 2026 正式工作，包含九类市场设置，既有 ICL-MF 提示方法，也有基于偏好对话的 SFT。ICL-MF 引导 agent 显式估计对手成本并计算经济效用；不能把整篇工作简单称为“一个 reward prompt”，也不能用任意自写提示冒充复现。[论文](https://aclanthology.org/2026.acl-long.1155/)、[作者代码](https://github.com/ericoh929/Agorabench)

**建议：**首先移植作者实际 ICL-MF 提示，保留其可观测信息限制。需核对原指标、提前退出机制、商品选择与本地计分的差异。它可能用更少代码回答“让 LLM 自己按效用规划是否已经足够”；SFT 部分暂不默认加入。

### 3.10 经典谈判方法：结构化搜索也有长期积累

BOA 早已拆分 bidding、opponent model、acceptance，并通过交换组件分析各自贡献；MIA-RVelous 研究有 reservation value 时，在给定 belief 下求较优报价序列。因此“模块交换实验”和“概率模型下搜索让步序列”也不能笼统称为首次。[BOA 组件分析](https://research.vu.nl/en/publications/the-significance-of-bidding-accepting-and-opponent-modeling-in-au/)、[MIA-RVelous](https://arxiv.org/abs/2404.19361)

**建议：**不要求 linear/boulware/fixed-cap 全部大规模重跑；保留一项廉价 sanity check 即可。但若强调 planner 的算法新意，应该解释与这种优化式报价策略的假设差别，必要时在匹配假设的结构化环境加入一个代表，而非只和弱启发式比。

## 4. RL、自博弈与语言规划：哪些要跑，哪些要引用

| 工作线 | 与我们关系 | 本轮建议 |
|---|---|---|
| [RLVR 买方训练](https://arxiv.org/abs/2604.09855) | 真实商品价格任务、受约束卖家、经济收益训练；与 Simple 很近 | 必须讨论。若主张优于训练，做完整且公平训练对照；否则明确已有小预算 RL 仅为探索 |
| [多买家市场 RLVR](https://arxiv.org/abs/2607.05863) | 单卖家面对多个买家，联合分配交互资源 | 必须纳入复杂市场相关工作；角色与我们的采购买方不同，不直接当 AgenticPay 买方 baseline |
| [Learning to Sell](https://arxiv.org/abs/2609.33289) | 多商品库存、买方异质性与资源约束 | 同上；不能宣称多商品战略市场此前空白 |
| [PPDPP](https://arxiv.org/abs/2311.00262) / [DPDP](https://aclanthology.org/2024.acl-long.262/) | 学习对话策略；DPDP 结合搜索与策略 | 若保留“通用对话 planner”主张，选一个代表；不需要两套都重训 |
| [DMNA](https://aclanthology.org/2025.acl-long.1161/) | 训练战略决策，再增强表达；含搜索/偏好训练 | 多议题或策略与表达分工相关，原协议优先；移植成本高 |
| [HAR / StrategicBench](https://openreview.net/pdf?id=91bXwfHP0Y) | 分开长期目标与可修订战术，并研究 RL 迁移 | 长程语言策略相关工作；不是已核验的 AgenticPay 即插即用 baseline |
| [SPIRAL](https://openreview.net/pdf?id=7Yayy5fNLg) / [非零和自博弈](https://arxiv.org/abs/2406.18872) | 多轮自博弈与学习；部分目标是通用推理或人机合作 | 引用并解释目标差别，本轮不默认重跑整套训练 |
| [GDP-Zero](https://aclanthology.org/2023.emnlp-main.439/) / [STRIDE](https://arxiv.org/abs/2405.16376) | LLM 模拟搜索、外部算法工具 | 规划方法前史。原任务不等同于买方价格收益，讨论优先 |

本地已有 RL 实验不能标成“完整复现 RLVR”：实现审计显示它是小预算 group-relative policy gradient/LoRA 探索，训练日程和优化细节不等同于原论文；BPG 自己还有历史数据拟合成本。不能将一个尚未稳定训练好的 baseline 作为“RL 无效”的结论。

若正式追加 RL，先冻结：同基础模型和角色、训练商品与卖家隔离、总交互预算、验证集选 checkpoint 规则、全部数据收集成本。主表同时给学习曲线、留出对手、失败率和总成本。若拿作者 checkpoint 做异构模型比较，应单独列为外部参照。

## 5. 多卖家与更多 benchmark：不是只要参与者多就合适

需要区分四种任务：一个买方在多个替代卖家间选择；多个参与者协商同一份协议；一个中心 agent 顺序签多个相互影响的合同；多个主体在完整经济体里生产和交易。它们都叫 negotiation，但要求的 planner 不同。

| 环境/工作 | 实际测什么 | 公开与本地状态 | 对 BPG 的价值与优先级 |
|---|---|---|---|
| [AgenticPay](https://arxiv.org/abs/2602.06008) | 自然语言买卖交易、多角色/商品拓扑 | [官方代码](https://github.com/SAIL-Research-Lab/AgenticPay)；本地已有，但需锁定版本 | **第一优先**：补完整、公平、冻结的现有矩阵，比继续扩环境更重要 |
| [ANL2025](https://autoneg.github.io/anl2025/tutorials/Tutorial_run_a_negotiation/) | 顺序多合同、组合效用；结构化动作 | 官方工具与参赛代理；本地已经接入 | **继续利用已有结果**；比较对应赛道的实际强代理，不能只比 Linear/Boulware |
| [CaSiNo](https://aclanthology.org/2021.naacl-main.254/) | 双方多议题资源分配 | 公开语料，本地有接口；交互协议需另行明确 | 若主张多议题通用性，适合 ASTRA/BOND；不是多卖家证据 |
| [AgoraBench](https://aclanthology.org/2026.acl-long.1155/) | 欺骗、垄断等市场条件与多商品议价 | 作者仓库已确认 | 较直接的市场条件扩展；优先用于 faithful ICL-MF 对照，不等于同时多卖家 |
| [TERMS-Bench](https://arxiv.org/abs/2605.13909) | 隐藏类型与可控策略的诊断谈判 | 项目页公开，运行源码本次未确认 | 高诊断价值；区分预测与控制，但不能代替未见 LLM 卖方实验 |
| [Magentic Marketplace](https://arxiv.org/abs/2510.25779) | 消费者助理与竞争商家的搜索、选择及市场交互 | [微软代码](https://github.com/microsoft/multi-agent-marketplace) | 真正多商家外部场景；需新增搜索/调度决策，不能只塞一个报价函数 |
| [E-Commerce Bench](https://arxiv.org/abs/2608.30730) | 多店经营、供应商谈判、库存与现金流 | [作者代码](https://github.com/QwenLM/E-CommerceBench) | 采购模块可作扩展候选；整年总资产混入运营能力，成本高；供应商决策由确定性内核驱动 |
| [SidConArena](https://arxiv.org/abs/2606.27397) | 多主体交易、生产和资产拍卖 | 论文确认，代码可运行性本次未核实 | 更复杂多商品经济；适配远超现有价格 planner，wrapup 不优先 |
| [Scoreable Games](https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf) | 多方多议题达成共同协议 | [作者代码](https://github.com/S-Abdelnabi/LLM-Deliberation) | 适合偏好估计/共识；不是买方择优采购 |
| [SCML](https://anac.cs.brown.edu/scml) | 供应链中并发采购销售、相互依赖合同 | 官方竞赛/工具 | 成熟结构化强基线；可测联合规划，不能直接证明自然语言优势 |
| [PACT](https://github.com/lechmazur/pact) | 双方隐藏价值，bid/ask 交叉时按规则结算 | 公开开发者 benchmark | 双边 cross-play 扩展，非多卖家；结算方式不同，保留开发者项目身份 |
| [PieArena](https://arxiv.org/abs/2602.05302) / [StrategicBench](https://openreview.net/pdf?id=91bXwfHP0Y) | 更丰富语义与人类谈判案例 | 论文可查；接入材料逐项验收 | 适合谈判策略广度，不是当前阶段最省成本的多卖家复核 |
| [TradeWar / TACTIC](https://arxiv.org/abs/2610.42004) | 多国谈判、关税和网络结算 | 论文可查；未做运行验收 | 联合约束与执行相关，但领域/效用差异大，暂不迁移 |

**特别需要关注 CANO。** 它研究买方并发采购时同时选择谈判线程数和价格上限，考虑线程成本与过量承诺。它不是自由自然语言 benchmark，但已直接处理多卖家采购规划。[论文](https://arxiv.org/abs/2610.06017)

对本项目的启发是：多卖家优势应体现在“为何联系这个卖家、再投入多少回合、是否切换/并行、何时结束所有谈判”，而不仅是给每个卖家分别运行同一段双边策略。本地 AgenticPay 主要仍是逐线程报价与环境级执行；不能把环境有多个 seller 等同于算法已实现跨线程联合最优规划。

本轮不建议同时开 Magentic Marketplace、E-Commerce Bench 和 SidConArena。先完成已有 AgenticPay/ANL 的冻结证据；若必须新增一个外部自然语言多商家环境，先对 Magentic Marketplace 做小型协议验收，再判断能否隔离采购决策。若目标是查明机制，TERMS 比更大市场更有针对性，但受源码状态约束。

## 6. 最小、有解释力的追加实验方案

以下是建议，不表示已开跑或已得到结果。执行时间取决于接入验收、平均回合数和实际吞吐，不给未经测量的 GPU 小时承诺。

| 要支持的主张 | 最少需要的对照 | 推荐环境 | 新增工作性质 |
|---|---|---|---|
| 完整系统有实用收益 | Direct/合理 reasoning prompt、OG、OS、冻结 BPG | 现有 Simple/Arena/AP | 首先完成现有公平矩阵；不能以开发挑出的最佳版本替代冻结版 |
| 优于已有结构化谈判方法 | 忠实 ASTRA，或明确标注且审计通过的 price-adapted | CaSiNo 或 Simple；之后再考虑 AP | **优先新增一项方法对照**；现有 ASTRA-like 不足 |
| 优势不是单纯提示改善 | 作者 ICL-MF 对照 | Simple/AgoraBench；AP 须披露适配 | **优先低成本新增**，不默认同时做 SFT |
| 搜索覆盖产生收益 | 候选源×评估器因子实验；统一后续策略与执行器 | Simple/Arena，外加一个已冻结 AP 条件 | 固定候选规模与 token/模拟预算；同时报告纯组件和端到端两类比较 |
| belief 真被 planner 使用 | 无更新/静态/动态/诊断 oracle；动作改变率和闭环收益 | 可控环境，必要时 TERMS | 既测校准，也测动作排序/选择；oracle 单列，不混入部署排名 |
| 能迁移到未见对手 | 训练卖家与留出卖家隔离，模型族和策略族变化 | AP 与现有 Simple/Arena | 反复用于调试的 Llama 已成为开发对象，不能再次称全新盲测 |
| 比训练方法更好或更省样本 | 同预算、充分训练的 RLVR 代表 | Simple 原协议最合适 | 条件必要；不主张这一点就无需为了表格强上多个 RL |
| 跨 seller 联合规划有用 | 独立线程 BPG、无状态共享版本、对应赛道强代理 | ANL；未来真正有调度决策的市场 | 当前三模块框架不足以自动支持此主张 |

实验公平性至少同时记录：可见信息、历史数据和隐藏标签使用、基础模型、实际 token/调用/延迟、模拟次数、可用回合、语言生成器、合法动作及结算器。不能只令 N 相同就称同计算预算。

统计上，以任务/场景为配对单位，保留各 seed 的结果并报告区间；重复同一任务三次增加稳定性信息，却没有创造三倍独立泛化任务。开发挑选与最终测试要隔离。新卖方、新任务模板、价格/预算分布变化是不同泛化维度，不要混写。

## 7. 对现有 story 的直接修改建议

| 原先可能采用的说法 | 文献与本地证据要求的修改 |
|---|---|
| 首次将 belief、planner、language generator 组合 | 删除“首次”；与 BOA、CICERO、ASTRA、GLEE 等明确区分 |
| 显式概率 belief 比 OS 的隐式 belief 更好 | 改为待检验假设；目前没有跨环境普遍机制证据 |
| 发现准确预测不保证高收益 | 引用 BOND、TERMS 等；贡献需进一步落到受控因素与可复现决策机制 |
| 有多卖家环境，因此解决了多卖家联合规划 | 区分环境拓扑与算法决策范围；对照 CANO/ANL 的联合约束问题 |
| 已与 SOTA ASTRA 比过 | 分别标注 Simple price-adapted 与 AP lightweight approximation |
| 已证明比 RL 好 | 不成立；已有训练探索不等于完整 RLVR 公平复现 |
| 一个 universal、无需训练的框架 | 改为共享决策接口和部分规划核心；披露各环境响应拟合及 adapter |
| 未见 Llama 成绩证明最终泛化 | 一旦反复据此改进，就应改称跨模型开发/确认，另留真正未见测试 |

建议导师讨论时这样讲：

> 我们补查了结构化谈判、概率对手模型和 RL 文献。三模块框架本身已有多条先例，因此不应作为唯一新意。我们的研究可以更具体地回答：自然语言谈判中，候选覆盖、后续策略与对手评估如何共同影响收益，以及这套决策在不同 LLM 卖家和协议下何时失效。现有证据支持部分系统收益和候选覆盖价值，但 AgenticPay 尚未稳定超过公平 OG。接下来优先补忠实结构化 baseline 和强 prompt 对照，再决定论文主张；不以增加 benchmark 数量替代关键比较。

## 8. 投稿前应保留的核查记录

1. 将版本、标题、会议状态与原始链接保存在文献清单中。OS 用 ICML 正式出处；BargainArena 旧预印本已撤回，不作为独立有效新 benchmark，优先引用正式 MERIT/AgoraBench。[撤回记录](https://arxiv.org/abs/2505.22998)
2. 摘要可确认相关性，但不能确认算法细节、代码可运行性或统一排名。对将实际接入的每个方法，再逐项做 prompt、数据、checkpoint、结算协议验收。
3. 不同 benchmark 的买方利润、联合效用、成交率、偏好预测、LLM judge 得分不得混成一条 SOTA 排名。报告作者原始指标与本地复现指标。
4. 保留负结果和所有版本。修改后的测试集身份、开发预算、隐藏标签使用需要与正结果同样明确。
5. 本次检索不更改实验实现，也没有把新找到的方法标成已完成 baseline。当前文献证据充分支持重新审视 story，但是否达到投稿门槛仍取决于冻结实验和导师对贡献范围的判断。
