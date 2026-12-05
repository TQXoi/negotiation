# 多卖家 / 多议题谈判：benchmark 与可比较的 baseline 调研

> 后续更新：见 [2026-10-26_核心实验更新与多卖家Benchmark比较_CN.md](2026-10-26_核心实验更新与多卖家Benchmark比较_CN.md)，已补入 OS 模块替换、AgenticPay 共享 belief 消融、换卖家结果及外部 benchmark 核查。共享 belief 的总体收益尚未成立；Magentic 的协议支持交流与提案，旧版对其不能谈判的概括请以更新中的限定说明为准。


**日期：2026-10-10。** 三路检索：LLM 时代的 benchmark、LLM 谈判方法、经典自动谈判（ANAC / NegMAS 等）。每一项都对照过 arXiv 页面或 GitHub 仓库。2607.05863、2610.06017、2604.15687、2605.04507、2608.30730 这几篇由我再次核对过原文。只在摘要里看到的数字会标明。2026 年的条目大多是未经评审的预印本。

仓库里 08 月已有一份相关工作调研（`OPENREVIEW_2026_NEGOTIATION_RELATED_WORK_AND_NOVELTY_STORY_CN.md`，含 Opponent Simulation、MIND、HAR、GENEGO、EvoTac 等），本文不重复，只补“多卖家 / 多议题”这条线。

## 一句话结论

1. **“一个买家同时和几个卖家谈”在 LLM 方向基本是空白**：
   - 没有找到任何在 AgenticPay 或 Magentic Marketplace 上评测过的方法，AgenticPay 原文只比较了现成 LLM。
   - 也没有找到实证的“LLM 买家对多个卖家”方法。
   - 最接近的是同一组作者的**卖家**侧工作（1 个卖家对 3 个买家，数据也是 AmazonHistoryPrice），以及一篇不含 LLM 的纯解析采购模型。
2. **“代码定价、LLM 只负责说话”不是新东西**：
   - OG-Narrator（2024，正好用的是 AmazonHistoryPrice）；
   - negmas-llm；
   - CraigslistBargain 原文（2018，“Decoupling Strategy and Generation”）；
   - E-Commerce Bench 的供应商端。

   C3 的新意不能落在“锁价”上，只能落在“学到的卖家反应模型 + 依据 belief 的规划”，以及多卖家联合规划上。
3. **最值得补的 baseline 是便宜的那几个**：OG-Narrator、时间依赖让步 + LLM 措辞、经典贝叶斯底价买家。审稿人很可能会问“和这些有什么区别”，而我们目前一个都没跑。

## 1. 环境 / benchmark

| 环境 | 设置 | 现有 baseline | 接入难度 | 推荐 |
|---|---|---|---|---|
| **Simple_Env 多卖家版**（仿照 2607.05863 *Strategic Bargaining in Multi-Buyer Markets*，Liu…Simchi-Levi，2026-07，无代码） | 原文：1 个卖家对 N = 3 个买家（OOD 测试 N = 5），并发、互不可见，总消息数 T = 7（OOD 为 9），只谈价格。买家是 RLVR 训练过的 Qwen3-30B-A3B。数据为 AmazonHistoryPrice，802 / 128 划分 | 约 12 个 LLM。训练后的卖家 reward +0.580，最好的 gpt-5.1-high 为 +0.123 | **低**：数据、模型、协议都和 Simple_Env 一样，只需把角色镜像成“1 个买家对 N 个卖家”。不能直接比它的数字（它是卖家侧） | **首选** |
| **AgenticPay 合同模式**（SafeRL-Lab/AgenticPay，MIT） | 最新版仓库已超出论文版：价格 + 连续条款（交货天数等）+ 离散条款（退货等），双方有私有偏好权重。`only_multi_seller` 是 1 个买家对 2–3 个卖家，分并行和顺序两种 | 只有 LLM | **中**：我们早先接过最新版（当时的提升主要来自合同处理）。belief 和 planner 要扩展到多议题。本地是 17cecd0，远端已更新到 1ff4e1a，未拉取 | 第二 |
| **LLM-Deliberation**（Abdelnabi 等，2309.17234，NeurIPS'24 D&B，MIT） | 6–7 方、5–6 个议题，私有分数和阈值，有两方有否决权 | CoT / 规划类 prompt，以及贪心和对抗 agent | **中偏高**：没有买家 / 价格角色，belief 要改成“对方的议题权重” | 第三，用来证明“不只是价格” |
| ↳ Konishi 等，*Preference Estimation via Opponent Modeling in Multi-Agent Negotiation*（2604.15687，Findings ACL 2026，未见代码） | 同上环境 | 用 LLM 抽取话语线索，更新贝叶斯对手模型。完全达成率 0.62，纯数值贝叶斯为 0.56，纯 LLM 为 0.37（数字来自检索 agent 读的正文） | — | 这是现成的“LLM 读 + 贝叶斯算”的对手，和 C1 正面重叠 |
| **ANL 2025**（ANAC，NegMAS） | 一个中心方**依次**和多个对手谈，最终效用依赖整组协议，没有语言 | 官方 Boulware / Linear / Conceder 和参赛 agent | **低**：08-05 已有 harness，见 `docs/auxiliary/ANL2025_BELIEF_GLOBAL_PLANNER_INTEGRATION_REPORT_CN.md`，当时只做了冒烟测试 | 附加 |
| SCML OneShot（ANAC，`pip install scml`） | 多对多并发谈判，议题是数量 + 单价，但价格只有两个相邻整数可选 | 历届冠军 agent，没有 LLM 参赛者 | 中：考的是数量协调，不是猜底价 | 可选，最多放附录 |
| E-Commerce Bench（2608.30730，QwenLM，2026-08） | 365 天的店铺经营模拟，含多家供应商（其中有欺诈供应商）。供应商价格由确定性内核决定，LLM 只负责措辞 | 18 个 LLM | 高：完整的经营模拟，谈判模块没有作为独立接口说明 | 暂不 |
| Magentic Marketplace（2510.25779，Microsoft，MIT） | 顾客对多家商户，只收报价，不能还价 | 随机、最便宜、最优；多个 LLM | 中：测的是选卖家，不是讨价还价 | 暂不 |
| CaSiNo / Deal or No Deal / CraigslistBargain | 一对一，3 个议题（前两个）或只谈价格（Craigslist） | 大量 | 低 | 只作诊断 |

## 2. 方法 / baseline

| 方法 | 核心 | 环境 | 代码 | 能否在我们的环境复现 | 对应主张 |
|---|---|---|---|---|---|
| **OG-Narrator**（Xia 等，2402.15813，Findings ACL 2024） | 规则生成出价（随轮次上升），LLM 只负责说出来 | **AmazonHistoryPrice**（我们 Simple_Env 的数据来源） | 有 | **完全可复现，几乎零成本**；多卖家时可以按线程各跑一份 | “只锁价、没有 belief 和 planner”的对照，直接检验 C3 中我们多出来的部分 |
| **时间依赖让步 + LLM 措辞**（Faratin 等 1998；negmas-llm 的 `LLMMetaNegotiator`） | Boulware、Conceder 等让步曲线定价，LLM 写话 | NegMAS | `pip install negmas-llm`（AGPL） | 很便宜，可以自己移植 | 最低档 baseline，与 OG-Narrator 同类 |
| **经典贝叶斯底价买家**（Zeng & Sycara 1998；BLGAN 2009）+ 最优让步序列（MIA-RVelous，AAMAS 2024） | 对对方底价做贝叶斯推断，再按 belief 算最优出价序列 | 经典 | 未找到 | 便宜，可以自己实现 | “BPG 的经典版”，用来说明学到的卖家反应模型和读话模块带来什么 |
| **ASTRA**（2503.07129，EMNLP 2025，Apache-2.0） | LLM 估对手偏好 → 线性规划给出候选 → LLM 按策略和估计的接受率挑一个 | CaSiNo，3 个议题，一对一 | 有 | 中等：每轮多次调用 GPT-4o，线性规划部分要改成价格或价格 + 条款 | C2 / C3 的直接竞争者（出价仍由 LLM 选）。我们 08 月在 CaSiNo 上已经用它的环境和 baseline 做过对比（`/work5/qixint/ASTRA_Env`），之前的文档里“ASTRA”指的就是这个对比对象 |
| **BOND**（2605.04507，2026-05） | LLM 打分 → 对 6 种优先级排序做贝叶斯后验 → 菜单式规划，再蒸馏到 8B | CaSiNo | 有 | “教师”部分可复现 | 最接近 BPG 的 C1 / C2。它报告蒸馏后 belief 与动作的耦合变弱，可作为支持 C3 的旁证 |
| **CANO**（2610.06017，2026-10，不含 LLM） | 解析式地决定同时开几条卖家线程，以及统一的价格上限 | 纯模拟 | 无 | 便宜，可以放在我们的 belief 上面 | 多卖家时“开几个、上限多少”的规划对照 |
| PPDPP（2311.00262，ICLR 2024）/ DPDP（ACL 2024） | 训练出来的对话行为规划器 + LLM 生成，价格由 LLM 给 | CraigslistBargain 买家 | 有 | 需要 SFT + RL | 检验 C3 拆分粒度：锁对话行为还是锁价格 |
| Hua 等，game-theoretic workflow（2411.05990） | 在 prompt 里做贝叶斯更新 | Deal or No Deal | 有 | 只靠 prompt | “belief 写在 prompt 里”的对照 |
| GDP-Zero（EMNLP 2023）、solver steering（Gemp 等，2402.01704） | 由 LLM 担任先验、价值函数和对手模拟的 MCTS，或 CFR 搜索 | 说服对话、简单博弈 | 有 | 很贵，和 OS 高度重叠 | 不必再加 |
| BEDA（2512.24885，AAMAS 2026 扩展摘要） | belief 估计 → 选动作 → 生成受 belief 约束 | CaSiNo 等 | 未找到 | — | 只引用（数字仅来自摘要） |

**没找到的**：
- 在 AgenticPay 或 Magentic Marketplace 上评测过的方法；
- 实证的“LLM 买家对多个卖家”的方法；
- SCML 或 ANL 中的 LLM 赛道或 LLM 参赛者；
- BargainArena（2505.22998）已撤稿。

## 3. 对论文主线的影响

- **C3 的新意要改写**：锁价（代码定价、LLM 说话）已有 OG-Narrator、negmas-llm、He 等 2018。我们能主张的是：锁价**加上**依据 belief 和学到的卖家反应模型的规划，比单纯锁价多拿多少。这必须用 OG-Narrator 这类 baseline 来量化。
- **C1 有直接竞争者**：Konishi 等（多方、多议题）和 BOND（一对一、多议题）都是“LLM 读话 + 贝叶斯算”。我们的区别在三点：
  1. 推断对象是**底价**，并用真实底价检验校准；
  2. 有 E1 的剂量-反应因果证据；
  3. 有学到的卖家反应模型。
- **多卖家是可以占住的空位**：买家侧没有现成方法。在 Simple_Env 多卖家版上跑“逐线程 BPG 和联合 BPG”，加上 OG-Narrator、单体 LLM 和 CANO 式上限规划作对照，会是比较干净的新结果。

## 4. 建议的实验顺序（都要先写判据）

| 顺序 | 实验 | 成本 | 回答什么 |
|---|---|---|---|
| 1 | **Simple_Env 单卖家补 baseline**：OG-Narrator、Boulware + LLM 措辞、经典贝叶斯底价买家，first-128 × 4 | 约半天 GPU，不需要训练 | BPG 比“只锁价”和“经典 belief + 让步”多多少（C2、C3） |
| 2 | **Simple_Env 多卖家版**：1 个买家对 3 个卖家，消息预算参照 2607.05863（T = 7）。对照组为单体 LLM、OG-Narrator 逐线程、BPG 逐线程、BPG 联合，以及 CANO 式上限 | 搭环境约 1–2 天，跑 1 天 | 多卖家联合 belief 和规划的价值；占住买家侧空位 |
| 3 | **AgenticPay 合同模式多卖家**：belief / planner 扩展到价格 + 条款 | 较大 | 多议题 |
| 4（可选） | LLM-Deliberation 对比 Konishi 等；ANL 2025 正式跑 | 中 | “不只是价格”；与经典 agent 对比 |

## 5. 主要来源

- Liu 等，*Strategic Bargaining in Multi-Buyer Markets: RLVR for LLM Negotiations*，arXiv 2607.05863
- Xu & Zhu，*Parallelism or Concession? Concurrency-Aware Procurement Negotiation for Agentic Commerce*，arXiv 2610.06017
- Konishi 等，*Preference Estimation via Opponent Modeling in Multi-Agent Negotiation*，arXiv 2604.15687（Findings ACL 2026）
- Cui & Lin，*Distilling Bayesian Belief States into Language Models for Auditable Negotiation*（BOND），arXiv 2605.04507；github.com/kaneis1/CaSiNo_negotiation-agent
- Fan 等，*E-Commerce Bench*，arXiv 2608.30730；github.com/QwenLM/E-CommerceBench
- Xia 等，*Measuring Bargaining Abilities of LLMs*（OG-Narrator），arXiv 2402.15813；github.com/TianXiaSJTU/AmazonPriceHistory
- ASTRA，arXiv 2503.07129；github.com/DSincerity/ASTRA-NegoAgent
- Abdelnabi 等，LLM-Deliberation，arXiv 2309.17234；github.com/S-Abdelnabi/LLM-Deliberation
- Magentic Marketplace，arXiv 2510.25779；github.com/microsoft/multi-agent-marketplace
- AgenticPay，arXiv 2602.06008；github.com/SafeRL-Lab/AgenticPay
- negmas-llm：github.com/autoneg/negmas-llm；SCML / ANL：anac.cs.brown.edu
- He 等，*Decoupling Strategy and Generation in Negotiation Dialogues*（CraigslistBargain），EMNLP 2018
- Zeng & Sycara，*Bayesian learning in negotiation*，IJHCS 1998；Nguyen & Jennings，*Coordinating multiple concurrent negotiations*，AAMAS 2004
