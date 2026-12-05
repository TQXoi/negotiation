# Negotiation 相关工作分类清单

可筛选版本：[CSV 文献表](/work5/qixint/negotiation_final/docs/shared/2026-11-10_Negotiation相关工作文献清单.csv)。

核查日期：2026-11-10。共 69 项，包括论文、竞赛协议和一个撤回记录；不是 69 项均已全文精读或运行的声明。详见[核查报告与实验优先级](/work5/qixint/negotiation_final/docs/shared/2026-11-10_Negotiation相关工作全面核查与对比建议_CN.md)。

**读法：**“方法/正文核查”表示检查了相关方法或实验段落；“官方摘要核查”只用于相关性筛选；“官方索引”可能来自搜索可见的官方 PDF 片段。代码链接表示入口已核查或原文明确给出，**不表示已安装、跑通或确认覆盖全文**。空白表示本次未确认。简称保留用于搜索，正式引用请用来源页面导出的完整标题和作者。

## 核心

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R01 | [OS — Scaling Inference-Time Computation via Opponent Simulation](https://proceedings.mlr.press/v306/liu26ef.html)（2026） | ICML 2026（PMLR 正式页面） | 方法/协议核查 | 重复博弈的对手模拟与在线适应；核心公平对照；**主实验保留** | 未确认 |
| R02 | [Measuring Bargaining Abilities of LLMs: A Benchmark and A Buyer-Enhancement Method（OG-Narrator）](https://aclanthology.org/2024.findings-acl.213/)（2024） | Findings ACL | 方法/协议核查 | 确定性报价与语言表达分离；AmazonHistoryPrice 来源；**主实验保留** | 未确认 |
| R03 | [ASTRA: A Negotiation Agent with Adaptive and Strategic Reasoning via Tool-integrated Action for Dynamic Offer Optimization](https://aclanthology.org/2025.emnlp-main.821/)（2025） | EMNLP main | 方法/代码入口核查 | 对手理解与工具优化；本地 price-adapted 与 AP-like 不是同一级复现；**优先补忠实对照** | [入口](https://github.com/DSincerity/ASTRA-NegoAgent) |
| R04 | [Distilling Bayesian Belief States into Language Models for Auditable Negotiation（BOND）](https://arxiv.org/abs/2605.04507)（2026） | arXiv | 正文实验/代码入口核查 | 概率状态、菜单决策、蒸馏；主要是留出对话的回合级重放；**必讨论；CaSiNo 条件对照** | [入口](https://github.com/kaneis1/CaSiNo_negotiation-agent) |
| R05 | [Preference Estimation via Opponent Modeling in Multi-Agent Negotiation](https://aclanthology.org/2026.findings-acl.1398.pdf)（2026） | Findings ACL；另有 arXiv 2604.15687 | 正文方法核查 | 语言线索与报价证据的概率融合；多方偏好估计；**必讨论；语言 belief 主张下条件对照** | 未确认 |
| R06 | [BEDA: Belief Estimation as Probabilistic Constraints for Performing Strategic Dialogue Acts](https://www.ifaamas.org/Proceedings/aamas2026/pdfs/ZJJG5330.pdf)（2025/2026） | AAMAS 2026 扩展摘要；arXiv 2512.24885 | 正文/正式状态核查 | 将 belief 变成战略对话动作约束；**必讨论；不默认移植价格任务** | 未确认 |
| R07 | [TERMS-Bench: Diagnosing LLM Negotiation Agents Beyond Deal Rate](https://arxiv.org/abs/2605.13909)（2026） | arXiv | 正文实验/项目页核查 | 通过 oracle 信息干预区分预测、不确定性和控制；固定策略对手；**必讨论；诊断环境候选** | [入口](https://terms-bench.github.io/) |
| R08 | [Game-Theoretic Solvers with Bayesian Opponent Modeling and Moral Rhetoric Framing for GLEE](https://arxiv.org/abs/2610.37397)（2026） | arXiv；不据正文抬头推断主会接收 | 正文方法核查 | 数值求解器、在线贝叶斯对手模型、LLM 话术；架构高度接近；**必讨论；代码未确认** | 未确认 |
| R09 | [MERIT Feedback Elicits Better Bargaining in LLM Negotiators](https://aclanthology.org/2026.acl-long.1155/)（2026） | ACL main | 正文/官方仓库核查 | AgoraBench 九类市场；ICL-MF 与 SFT 是不同方法；**优先补作者 prompt 对照** | [入口](https://github.com/ericoh929/Agorabench) |
| R10 | [Parallelism or Concession? Concurrency-Aware Procurement Negotiation for Agentic Commerce（CANO）](https://arxiv.org/abs/2610.06017)（2026） | arXiv | 官方摘要核查 | 买方联合优化并发线程和价格上限；非自由语言 benchmark；**多卖家联合规划必讨论** | 未确认 |

## 规划

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R11 | [Plug-and-Play Policy Planner for Large Language Model Powered Dialogue Agents（PPDPP）](https://arxiv.org/abs/2311.00262)（2023/2024） | ICLR 2024 | 方法与官方出版入口核查 | 学习 dialogue-act planner，接冻结语言模型；**学习 planner 代表候选** | 未确认 |
| R12 | [Planning Like Human: A Dual-process Framework for Dialogue Planning（DPDP）](https://aclanthology.org/2024.acl-long.262/)（2024） | ACL main | 官方方法介绍核查 | 学习策略与 MCTS 的组合；**与 PPDPP 择一；非全部重训** | 未确认 |
| R13 | [A Dual-Mind Framework for Strategic and Expressive Negotiation Agent（DMNA）](https://aclanthology.org/2025.acl-long.1161/)（2025） | ACL main | 官方摘要核查 | 战略决策训练与表达增强；与策略/生成分离相关；**多议题主张下重点讨论** | 未确认 |
| R14 | [Hierarchical Agenda Reasoning for Strategic Multi-Turn Dialogue Agents（HAR）](https://openreview.net/pdf?id=91bXwfHP0Y)（2026） | OpenReview 在审稿/作者列 workshop；主会状态未确认 | 官方索引正文片段/作者页交叉核查 | 长期目标与战术分离；StrategicBench；有 RL 扩展；**长程语言规划必讨论** | [入口](https://rm-rf-ryan.github.io/) |
| R15 | [Prompt-Based Monte-Carlo Tree Search for Goal-oriented Dialogue Policy Planning（GDP-Zero）](https://aclanthology.org/2023.emnlp-main.439/)（2023） | EMNLP main | 官方摘要核查 | LLM 作为模拟与价值组件的 MCTS；主要非经济议价任务；**规划前史；不强制追加** | 未确认 |
| R16 | [STRIDE: A Tool-Assisted LLM Agent Framework for Strategic and Interactive Decision-Making](https://arxiv.org/abs/2405.16376)（2024） | arXiv；会议状态本次不作判断 | 方法摘要/代码入口核查 | 工具与算法实现战略决策，包含 bargaining；**工具规划相关；条件对照** | [入口](https://github.com/Y-Agent/STRIDE) |
| R17 | [Game-theoretic LLM: Agent Workflow for Negotiation Games](https://arxiv.org/abs/2411.05990)（2024） | arXiv | 官方摘要核查 | 基于博弈结构组织 agent workflow；**相关；可选工作流控制** | 未确认 |
| R18 | [One Planner To Guide Them All! Learning Adaptive Conversational Planners for Goal-oriented Dialogues（PADPP）](https://aclanthology.org/2025.emnlp-main.1123/)（2025） | EMNLP main | 官方摘要核查 | 多目标偏好变化下的适应性对话规划；**讨论 universal 含义；不默认追加** | 未确认 |
| R19 | [Strategic Tool Enhanced AI Agent for Multi-Issue Negotiation](https://ojs.aaai.org/index.php/AAAI/article/download/42230/46191)（2026） | AAAI Student Abstract | 官方摘要/论文类型核查 | LLM 与传统多议题策略工具结合；**短篇先例；不要称主会完整 SOTA** | 未确认 |
| R20 | [BDI-based Opponent Modeling and Strategy Generation for Multi-Issue Negotiation](https://ojs.aaai.org/index.php/AAAI/article/download/42246/46207)（2026） | AAAI Student Abstract | 官方索引正文核查 | 对手行为/效用建模，候选报价策略；**短篇先例；不默认复现** | 未确认 |

## RL

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R21 | [Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2604.09855)（2026） | arXiv | 正文训练设置核查 | 买方收益 RLVR；与 Simple 最接近的训练代表；**必讨论；训练优势主张时必比** | 未确认 |
| R22 | [Strategic Bargaining in Multi-Buyer Markets: Reinforcement Learning from Verifiable Rewards for LLM Negotiations](https://arxiv.org/abs/2607.05863)（2026） | arXiv | 官方摘要核查 | 卖方面对多个买方，资源分配与泛化；**复杂市场必讨论；角色不同** | 未确认 |
| R23 | [Learning to Sell: Reinforcement Learning for Strategic Large Language Model Agents in Multi-Product Markets](https://arxiv.org/abs/2609.33289)（2026） | arXiv | 官方摘要核查 | 多商品库存、异质买家和交互资源；**多商品相关；不作直接买方 baseline** | 未确认 |
| R24 | [Do Small Language Models Learn to Negotiate? A Controlled Scaling Study of RL-Trained Sellers](https://arxiv.org/abs/2610.06204)（2026） | arXiv | 官方摘要核查 | 卖方 RL 的规模与训练超参数控制；**训练实验设计参考** | 未确认 |
| R25 | [SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning](https://openreview.net/pdf?id=7Yayy5fNLg)（2025/2026） | 官方 PDF 标明 ICLR 2026 | 官方 PDF 索引核查 | 多轮自博弈与角色条件 advantage；含 Simple Negotiation；**自博弈背景；不等于买方利润 SOTA** | 未确认 |
| R26 | [When Human Data Runs Out: Self-Supervised Reasoning via Negotiation Self-Play](https://openreview.net/pdf/944a649dff89483b68a775ebe21884e7b02b8c43.pdf)（2026） | OpenReview 在审稿；最终状态未确认 | 官方索引核查 | 谈判自博弈用于推理学习；**背景；不默认复现** | 未确认 |
| R27 | [Efficacy of Language Model Self-Play in Non-Zero-Sum Games](https://arxiv.org/abs/2406.18872)（2024） | arXiv；另有 OpenReview 版本 | 官方摘要/作者稿核查 | DoND 自博弈与人类交互；filtered behavior cloning；**非零和自博弈代表** | 未确认 |
| R28 | [Improving Language Model Negotiation with Self-Play and In-Context Learning from AI Feedback](https://arxiv.org/abs/2305.10142)（2023） | arXiv | 官方摘要核查 | AI 反馈与跨局改进；不是梯度 RL 的同义词；**重复交互背景；廉价控制候选** | 未确认 |
| R29 | [EmoDistill（情绪策略与表达训练）](https://aclanthology.org/2026.findings-emnlp.1078/)（2026） | Findings EMNLP | 官方摘要核查 | 学习情绪选择和语言表达；价格以外的行为影响；**语言策略相关；非本轮主对照** | [入口](https://github.com/Yunbo-max/EmoDistill) |
| R30 | [Building automated negotiating agent with offline-to-online deep reinforcement learning（ANAgent）](https://www.sciencedirect.com/science/article/pii/S1568494625016874)（2025/2026） | Applied Soft Computing；按出版页面 | 出版方摘要核查 | 结构化谈判的离线到在线训练；**经典训练路线；不是 LLM 即插即用** | 未确认 |

## 环境

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R31 | [AgenticPay: A Multi-Agent LLM Negotiation System for Buyer-Seller Transactions](https://arxiv.org/abs/2602.06008)（2026） | arXiv | 论文/官方仓库核查 | 多买卖方多商品自然语言交易；版本差异须锁定；**现有主环境** | [入口](https://github.com/SAIL-Research-Lab/AgenticPay) |
| R32 | [ANL 2025: Automated Negotiation League 官方协议](https://anac.cs.brown.edu/files/anl/cfp2025anl.pdf)（2025） | ANAC 官方规则/教程 | 官方协议核查 | 中心 agent 顺序完成具有组合效用的多个合同；**已有扩展；强赛道代理对照** | [入口](https://autoneg.github.io/anl2025/) |
| R33 | [The Automated Negotiating Agents Competition (ANAC) 2025 Challenges and Results](https://arxiv.org/abs/2604.13914)（2026） | arXiv；竞赛总结 | 官方摘要核查 | 多合同与供应链并发谈判结果/挑战；**选择赛道 baseline 的入口** | 未确认 |
| R34 | [Magentic Marketplace: An Open-Source Environment for Studying Agentic Markets](https://arxiv.org/abs/2510.25779)（2025） | arXiv | 官方摘要/代码入口核查 | 消费者助理、商家竞争、搜索机制与市场效用；**外部多商家候选；较高接入成本** | [入口](https://github.com/microsoft/multi-agent-marketplace) |
| R35 | [E-Commerce Bench: Evaluating LLM Agents on Long-Horizon Autonomous Business Operation](https://arxiv.org/abs/2608.30730)（2026） | arXiv | 官方摘要/代码入口核查 | 全年经营；确定性供应商内核与 LLM 表达；**先考虑隔离采购模块** | [入口](https://github.com/QwenLM/E-CommerceBench) |
| R36 | [SidConArena: An Environment Evaluating Agents in Open-Ended, Positive-Sum Bargaining Game](https://arxiv.org/abs/2606.27397)（2026） | arXiv | 官方摘要核查 | 自然语言交易、生产、拍卖的多阶段经济；**高成本；wrapup 不优先** | 未确认 |
| R37 | [Cooperation, Competition, and Maliciousness: LLM-Stakeholders Interactive Negotiation](https://proceedings.neurips.cc/paper_files/paper/2024/file/984dd3db213db2d1454a163b65b84d08-Paper-Datasets_and_Benchmarks_Track.pdf)（2024） | NeurIPS Datasets and Benchmarks | 官方摘要/协议说明核查 | Scoreable Games；多方多议题共同协议；**与买方择优采购区分** | [入口](https://github.com/S-Abdelnabi/LLM-Deliberation) |
| R38 | [[Re] Benchmarking LLM Capabilities in Negotiation through Scoreable Games](https://arxiv.org/abs/2602.18230)（2026） | arXiv | 官方摘要核查 | 复现与协议敏感性；**使用 Scoreable Games 前需读** | 未确认 |
| R39 | [A Benchmark for Multi-Party Negotiation Games from Real Negotiation Data](https://arxiv.org/abs/2603.14066)（2026） | arXiv | 官方摘要核查 | 从真实案例构造博弈，强调 binding commitments；**多方协议候选；非直接价格适配** | 未确认 |
| R40 | [PieArena](https://arxiv.org/abs/2602.05302)（2026） | arXiv | 官方摘要核查 | 现实谈判案例与人类参照；**语义广度候选；非必跑** | 未确认 |
| R41 | [TradeWar / TACTIC](https://arxiv.org/abs/2610.42004)（2026） | arXiv；接收信息按作者说明，未另验 | 官方摘要核查 | 多国贸易、关税及网络结算；**联合约束相关；迁移成本高** | 未确认 |
| R42 | [PACT — Pairwise Auction Conversation Testbed](https://github.com/lechmazur/pact)（2026） | 开发者开源 benchmark；非论文录用声明 | 官方仓库协议核查 | 20 回合双边隐藏价值、bid/ask 交叉结算；**可选 cross-play；不是多卖方** | [入口](https://github.com/lechmazur/pact) |
| R43 | [Supply Chain Management League（SCML）](https://anac.cs.brown.edu/scml)（持续更新） | ANAC 官方竞赛 | 官方赛道说明核查 | 并发买卖、生产和相互依赖的合同；**结构化联合规划参照** | 未确认 |
| R44 | [The Automated but Risky Game: Modeling Agent-to-Agent Negotiations and Transactions in Consumer Markets](https://arxiv.org/abs/2506.00073)（2025） | arXiv；另有 NLLP workshop 摘要 | 官方摘要/作者稿核查 | 商品买卖，超预算和不合理成交等执行风险；**环境/错误类型相关** | [入口](https://github.com/ShenzheZhu/A2A-NT) |
| R45 | [Evaluating Multi-Turn Bargain Skills in LLM-Based Seller Agent](https://arxiv.org/abs/2509.06341)（2025） | arXiv | 官方摘要核查 | 电商卖方、多轮 buyer intent 与过程评价；**过程指标参考；卖方角色不同** | 未确认 |

## 基础

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R46 | [Deal or No Deal? End-to-End Learning of Negotiation Dialogues](https://aclanthology.org/D17-1259/)（2017） | EMNLP | 官方摘要核查 | 资源分配、RL、dialogue rollout；**必须覆盖的自然语言谈判前史** | 未确认 |
| R47 | [Decoupling Strategy and Generation in Negotiation Dialogues](https://aclanthology.org/D18-1256/)（2018） | EMNLP | 官方摘要/方法介绍核查 | 粗粒度策略动作与语言生成分离；CraigslistBargain；**架构前史；不能宣称首次分离** | 未确认 |
| R48 | [Human-level play in the game of Diplomacy by combining language models with strategic reasoning（CICERO）](https://github.com/facebookresearch/diplomacy_cicero)（2022） | Science；作者仓库核对 | 官方仓库/论文入口核查 | 战略推理与受控自然语言交流结合；**必讨论架构前史；不移植全游戏** | [入口](https://github.com/facebookresearch/diplomacy_cicero) |
| R49 | [The significance of bidding, accepting and opponent modeling in automated negotiation](https://research.vu.nl/en/publications/the-significance-of-bidding-accepting-and-opponent-modeling-in-au/)（2014） | ECAI；作者机构出版记录 | 作者机构摘要核查 | BOA 组件组合及贡献分析；**模块化/消融研究前史** | 未确认 |
| R50 | [A Negotiator's Backup Plan: Optimal Concessions with a Reservation Value（MIA-RVelous）](https://arxiv.org/abs/2404.19361)（2024） | arXiv | 官方摘要核查 | 给定 belief 和 reservation value 的报价序列优化；**planner 算法主张时重点比较** | 未确认 |
| R51 | [Automated Configuration of Negotiation Strategies](https://arxiv.org/abs/2004.00094)（2020） | arXiv | 官方摘要核查 | 自动配置 bidding/acceptance 策略；**离线策略参数选择前史** | 未确认 |
| R52 | [CaSiNo: A Corpus of Campsite Negotiation Dialogues for Automatic Negotiation Systems](https://aclanthology.org/2021.naacl-main.254/)（2021） | NAACL | 官方摘要/数据入口核查 | 三类物品、私有优先级和人类对话语料；**原数据须引用；非现成在线市场** | [入口](https://github.com/kushalchawla/CaSiNo) |
| R53 | [Opponent Modeling in Negotiation Dialogues by Related Data Adaptation](https://aclanthology.org/2022.findings-naacl.50/)（2022） | Findings NAACL | 官方摘要核查 | 部分对话中推断对手优先级；相关数据迁移；**reader 与偏好估计前史** | 未确认 |
| R54 | [Let's Negotiate! A Survey of Negotiation Dialogue Systems](https://aclanthology.org/2024.findings-eacl.136/)（2024） | Findings EACL | 官方摘要核查 | 综述与参考文献扩展入口；**文献覆盖参考；不是 baseline** | 未确认 |

## 评估

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R55 | [Evaluating Language Model Agency through Negotiations](https://arxiv.org/abs/2401.04536)（2024） | arXiv 注明 ICLR 2024 接收；2026 修订 | 官方摘要核查 | 多轮 self-play/cross-play，谈判评估；**能力评估与对手矩阵相关** | 未确认 |
| R56 | [Are LLMs Effective Negotiators? Systematic Evaluation of the Multifaceted Capabilities of LLMs in Negotiation Dialogues](https://aclanthology.org/2024.findings-emnlp.310/)（2024） | Findings EMNLP | 官方摘要核查 | 理解、ToM、策略和沟通分开评价；**机制评价相关** | 未确认 |
| R57 | [NegotiationToM](https://aclanthology.org/2024.findings-emnlp.244/)（2024） | Findings EMNLP | 官方摘要核查 | 谈判中对心理状态的判断；**诊断能力不等于闭环收益** | 未确认 |
| R58 | [The Price of Thought](https://aclanthology.org/2026.findings-eacl.27/)（2026） | Findings EACL | 官方摘要核查 | 谈判推理的收益与成本；**强 reasoning Direct 与成本控制参考** | 未确认 |
| R59 | [The Illusion of Rationality: Tacit Bias and Strategic Dominance in Frontier LLM Negotiation Games](https://arxiv.org/abs/2512.09254)（2025） | arXiv | 官方摘要核查 | NegotiationArena 中锚定、偏差和模型间优势；**解释环境/对手依赖；非新优化器** | 未确认 |
| R60 | [Diversity Without Fidelity: A Solver-Sampler Mismatch in Multi-Agent LLM Negotiation Simulation](https://arxiv.org/abs/2604.11840)（2026） | arXiv v3；曾名 When Reasoning Models Hurt Behavioral Simulation | 官方最新摘要/版本核查 | 会求最优动作的模型不一定忠实模拟行为；**OS 模拟器选择与有效性相关** | 未确认 |
| R61 | [When LLM Agents Negotiate: Private Information and Dynamic Bargaining in Supply Chains](https://arxiv.org/abs/2608.07538)（2026） | arXiv | 官方摘要核查 | 私有需求下数量/支付合同，对照均衡预测；**结构化信息与经济评价相关** | 未确认 |

## 邻近

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R62 | [ProMediate: A Socio-cognitive framework for evaluating proactive agents in multi-party negotiation](https://aclanthology.org/2026.findings-acl.1479/)（2026） | Findings ACL | 官方摘要核查 | 主动调解与多方共识；**调解者不等于利润最大化买方** | 未确认 |
| R63 | [EQ-Negotiator](https://arxiv.org/abs/2511.03370)（2025） | arXiv | 官方摘要核查 | 情绪/状态跟踪用于特定谈判场景；**邻近；不默认追加** | 未确认 |
| R64 | [Do LLM Agents Negotiate Rationally? A Mechanism-Design Framework for Verifiable Multi-Agent Interaction over A2A/MCP](https://arxiv.org/abs/2608.14613)（2026） | arXiv | 官方摘要核查 | 协议、结构化交互与可验证执行；**执行约束相关工作** | 未确认 |

## 状态纠正

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R65 | [LLM Agents for Bargaining with Utility-based Feedback（旧 BargainArena）](https://arxiv.org/abs/2505.22998)（2025） | arXiv 已撤回 | 撤回状态已核查 | 不要与正式 MERIT/AgoraBench 重复作为独立新成果；**改引用正式工作** | 未确认 |

## 补充：原环境与经典对手建模

| 编号 | 工作与来源 | 发表/版本状态 | 核查深度 | 与 BPG 的关系及建议 | 代码/项目 |
|---|---|---|---|---|---|
| R66 | [How Well Can LLMs Negotiate? NegotiationArena Platform and Analysis](https://proceedings.mlr.press/v235/bianchi24a.html)（2024） | ICML 正式 PMLR | 官方摘要/出版状态核查 | 价格、资源交易和 ultimatum；本地 Arena 的原环境应引用此工作；**现有环境来源必引** | 未确认 |
| R67 | [Negotiation decision functions for autonomous agents](https://www.sciencedirect.com/science/article/pii/S0921889098000293)（1998） | Robotics and Autonomous Systems | 出版方摘要/作者机构记录核查 | 传统报价、让步和接受策略的基础；**经典策略引用；不要求全部重跑** | [入口](https://eprints.soton.ac.uk/252117/) |
| R68 | [Opponent Modelling in Automated Multi-Issue Negotiation Using Bayesian Learning](https://ii.tudelft.nl/pub/koen/AAMAS385Final.pdf)（2008） | AAMAS；作者机构记录 | 作者原文摘要/机构元数据核查 | 由报价学习议题偏好与权重的贝叶斯模型；**概率 belief 的重要前史** | 未确认 |
| R69 | [Learning about the opponent in automated bilateral negotiation: a comprehensive survey of opponent modeling techniques](https://repository.tudelft.nl/file/File_c6ad1888-3385-4301-aba5-919e2f200809)（2015/2016） | Autonomous Agents and Multi-Agent Systems | 作者机构全文摘要/分类核查 | 区分偏好、行为策略和对手类型，并讨论不同评价方法；**经典 OM 文献扩展入口** | 未确认 |

## OpenReview 的单独核查说明

本次检索涵盖 OS、PPDPP、HAR、BEDA、SPIRAL、LSSG 等 OpenReview 条目。部分页面访问时出现浏览器验证，不能由此读取完整讨论或最后决定；相关元数据优先以正式会议页面和作者公开页面为准。

- OS：ICML 2026 正式 [PMLR 页面](https://proceedings.mlr.press/v306/liu26ef.html) 已确认；[OpenReview 条目](https://openreview.net/forum?id=Bu8meM5k7l) 访问受验证限制。
- PPDPP：[OpenReview](https://openreview.net/forum?id=MCNqgUFTHI)；同时可查 [ICLR 2024 正式 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/29e8437db7b549160ce03d336ff66f65-Paper-Conference.pdf)。
- HAR：[在审稿 PDF](https://openreview.net/pdf?id=91bXwfHP0Y)、[workshop 条目](https://openreview.net/forum?id=3OJJcwvWk0) 与[作者页面](https://rm-rf-ryan.github.io/)；不把 workshop 记录当主会接收。
- BEDA：[workshop 稿](https://openreview.net/pdf?id=7vmn2GcdCD)；正式 AAMAS 三页版本见 R06。
- SPIRAL：[官方 PDF](https://openreview.net/pdf?id=7Yayy5fNLg) 搜索索引明确显示 Published as a conference paper at ICLR 2026。不要与其他同名 SPIRAL 混淆。
- *Are LLM Agents Exploitable Negotiators?*：[候选条目](https://openreview.net/forum?id=fFlYDBrihr) 仅定位到链接，正文和最终状态未能核实，**暂不纳入已核实方法结论或正式清单计数**。

## 检索范围与遗漏处理

覆盖价格议价、资源分配、多方协议、对手建模、策略/语言分离、搜索、工具优化、RL、自博弈、市场环境及诊断评价。没有把所有使用 negotiation 一词的价值对齐、机器人协商、通信协议论文都认作经济谈判 baseline。对于没有客观效用/交易协议的工作，优先作为邻近研究。

本清单不是统一 SOTA 排名。不同任务的 Brier、预测准确率、成交率、买方收益、联合效用、LLM judge 和通用推理成绩不可直接排序；也不以最新时间或会议级别决定是否必须复现。

