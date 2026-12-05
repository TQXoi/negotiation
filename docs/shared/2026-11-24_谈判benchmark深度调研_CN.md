# 买方议价 benchmark 深度调研（2026-11-24）

> 调研方式：对每篇论文读取了 arXiv HTML 全文（通过分段抓取，部分附录因页面过长未逐字读完，见第 4 节），代码仓库通过 GitHub 网页/README/raw 文件查看，未 clone、未运行任何代码。
> 判断标准：(a) 被评测方是/可以是买方；(b) 对手是有**私有底价且遵守底价**的 LLM 卖家或强脚本卖家；(c) 卖家够"硬"（守价、会走人、有 persona）；(d) 以价格为中心；(e) 文本交互优先；(f) 代码可得、可接本地 vLLM/OpenAI 兼容端点。

---

## 1. 一句话结论

**没有一个现成 benchmark 同时满足 (a)–(f)。** 最值得用的三条路线：

1. **照 TERMS-Bench（2605.13909）的设计自建"脚本经济内核 + LLM 只负责说话"的卖家**：它是唯一同时具备"对手在环境层强制守 IR（Eq. 9 投影）+ 有 stance/6 种行为族 + 宽限期后才可走人 + 动态规划 Bayes 最优 oracle + AmazonHistoryPrice 数据版"的工作，且 oracle 余量大（最强 Claude Opus 4.6 也只达 oracle 的 76.3%，Table 2），正好解决我们在 AgenticPay 上"OG 离天花板只有 ~5 分"的问题。**但官方代码/环境未公开**（只接受邮件提交由作者跑），内核参数在附录 C、Tables 5–6 中给全，可以复现。
2. **AgoraBench / MERIT（2602.10467，代码 github.com/ericoh929/Agorabench）**：买方视角、对手是 LLM 卖家、有 Deceptive / Monopoly / Installment / Negative 等 9 种市场 regime，并且**已经把 OG-Narrator 作为基线**（Table 4：GPT-5.1 ReAct Merit 1.849 vs OG-Narrator 1.423）。缺点：卖家成本只靠 prompt 约束、没有 oracle、后端只写了 GPT/Gemini/DeepSeek/Claude，需要自己加 vLLM 端点和硬性底价检查。
3. **RLVR 谈判论文（2604.09855）的"受管制 LLM 卖家"**：买方被评测，Qwen3-30B 卖家 + 环境拦截违反成本的回合 + Begging/Insulting/Unyielding 三种 persona；Unyielding 卖家下 gpt-5.4-high 奖励只有 −0.001（Table 3），说明这个卖家确实难。**官方代码未找到**，只能按论文复现（数据就是 AmazonHistoryPrice，我们已有）。

可作为补充：Used Car Salesbots（2605.31445，MIT 代码、原生支持 vLLM、4,561 个带买卖 persona 的场景，但不强制底价，需自己加硬检查）；We Have a Deal（2611.15838，Apache-2.0，硬性合法性检查 + Ollama，但是结构化动作的货运撮合市场，离价格单品议价较远）。

---

## 2. 总表

图例：Full = 全文读取；Abs = 仅摘要/元数据。Fit 为对我们 (a)–(f) 的综合适配度（1 差 – 5 好），**同时考虑代码可得性**。

| # | Benchmark / 论文 | 读取 | 被评测角色 | 对手类型 / persona | 对手是否被阻止越过保留价 | 走人选项 | 视野 | Oracle / 上界 | 代码 URL + License | 本地模型支持 | Fit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TERMS-Bench 2605.13909 | Full（正文+附录 C/D 参数；Table 10 未读到） | 买/卖都测（§4.1 按角色和先手分块） | **脚本随机内核**（经济动作），GPT-5.2 只做"嘴替"；私有类型=(保留价, 紧迫度, stance∈{和解,中性,强硬})；6 个行为族 Candid/Taciturn/Expressive/Strategic + 压力族 Stochastic/Adversarial（App. C Table 3） | **硬约束**：对手让步被投影到自身 IR 可行区间（Eq. 9）；内核从不接受违反自身保留价的报价（App. C）。Agent 违规记 CritViol% | 有：对手在 ⌈K/2⌉ 轮后、且报价越出其保留区间时以 hazard 走人（Eq. 7）；agent 可 Reject | K 轮交替出价，网站称 10 轮 | **有**：DP Bayes 最优 π⋆（§2.3, App. D），报告 %Oracle 及 inference/uncertainty/control 三段分解（Eq. 4） | **未公开**。仅 terms-bench.github.io（网站仓库，JS）；提交方式为邮件提供 API key 由作者跑（submit.html） | 不适用（不能自跑） | 4（设计）/ 2（可用性） |
| 2 | PrefBench 2605.22855 | Full | **仅卖家**（定价 agent） | 脚本买家（NegMAS 会话），7,500 个 persona 记录，隐藏 WTP、价格敏感度、耐心、走人阈值等（§4, App. B） | 买家仅在效用≥0 时接受（Eq. 4，模拟器逻辑） | 双方都可；买家概率性走人 | H=5 | 无（concession 启发式只是参照） | github.com/ChaosTheProducer/PrefBench，**MIT** | OpenAI 兼容 `/chat/completions`，可接 vLLM | 1（角色反了） |
| 3 | Bilateral Trade w/ Private Info 2604.16472 | Full（附录 B 训练细节部分未读） | 买/卖都测；训练 Qwen3-8B/14B，RL 时随机分配角色 | LLM vs LLM（5 个前沿模型 round-robin；训练对手 GPT-4.1）；无 persona | **仅 prompt**（"Constraint Compliance" 规则），事后统计违规率（Table 2） | 有 `quit_negotiation` 工具；35% 场景无交易收益（NGFT） | 10 轮，每轮≤3 次工具调用 | 无；用 ZOPA 归一化 surplus share | **未找到** | — | 2 |
| 4 | When LLM Agents Negotiate (供应链) 2608.07538 | Full | 买/卖都测 | LLM 自博弈 + 跨家族配对；买方私有需求类型 High/Low | 仅 prompt（"cannot accept if πS<0"），论文自己建议加自动校验 | 无外部选项（不成交=0） | 10 轮 | **有** PBE 均衡（Feng et al. 2015）+ 完全信息 Rubinstein（§3.4, Table 4） | **未找到** | — | 1（数量-支付合同，非价格单品） |
| 5 | Before AI Agents Negotiate for Us 2611.15838 | Full | 承运人/托运人双边，均评测 | 9 种引擎（规则/搜索/优化/模仿学习/RL）+ 9 个本地 LLM（1B–72B） | **硬检查**：越出合法区间或违反单调让步=自动弃权（§3.1），LLM 同样适用 | 回合上限僵局=不撮合；托运人可拒绝负利润 | 12 回合（每方 6 次决策） | 无 | github.com/AILabFr8tech/wehaveadeal，**Apache-2.0**；Zenodo 10.5281/zenodo.24122038 | 论文用本地 **Ollama**；README 说可用自有 key 或自有模型服务器 | 3 |
| 6 | Counterparty Modeling is Not Strategy 2605.16575 | Full | 买/卖（购车） | LLM vs LLM（Qwen3-235B, DeepSeek-R1）；无 persona，随机线性效用 | 文中只说成交需双方效用>保留值，未说明是否硬检查 | 有 no-deal | 未给明确上限 | Nash 解 / Pareto 前沿作参照 | **未找到** | — | 1（10 项多议题） |
| 7 | MERIT / AgoraBench 2602.10467 | Full（附录末段未读完） | **买方**（Limitations 明确只测买方） | LLM 卖家（主实验 gemini-1.5-pro，扩展 DeepSeek-v3.2）；9 种 regime：Vanilla/Deceptive/Monopoly/Installment/Negative Perception + 多商品；卖家可设定为"deceptive, cunning, sly"（Table 8） | **仅 prompt**（卖家"only deal above cost"，Table 8） | 有 QUIT | 文中称"limited turns"，未见具体数字 | 无 | github.com/ericoh929/Agorabench（ACL 论文给出；仓库只有 2 次 commit，**未见 License**） | README 列 GPT/Gemini/DeepSeek/Claude/OpenAI Responses；未提 vLLM，需改 `negotiation_core.py` | 4 |
| 8 | Used Car Salesbots? 2605.31445 | Full | 买/卖都测；RL 有买方/卖方/联合三种 | LLM vs LLM；每场景有买方和卖方 persona | **不强制**（只有 prompt 中的市场外部选项；RL 卖家会成交到买方保留价以上，§3.5） | 市场外部选项（prompt） | 6 轮同时出价（RL 买方 T=4） | 真实 NBS 与信念下的期望 NBS（参照点，非上界） | github.com/Avmb/llm-bargaining-agents，**MIT**；LoRA 在 HF `AnvaMiba/qwen3-8b-bargaining-lora` | **vLLM OpenAI 兼容端点**（默认 localhost:8000/v1） | 3 |
| 9 | TradeWar 2610.42004 | Full | 3v3 国家 | 脚本（RuleBased/Random）+ LLM（GPT-4o-mini） | 只做结构合法性校验，不管保留价（§4.6） | 未明确 | 5 年 / 20 季度 | 无 | github.com/kxyzc1992/TradeWar-Benchmark，代码 **MIT**，数据 CC BY 4.0 | README 未列后端 | 0–1（多国关税，非议价） |
| 10 | SovereignNegotiation-Bench（"Faithful Delegates?"）2607.02814 | Full | 代理委托人谈判的 agent（含购车、买二手物等） | 脚本经济（隐藏锚点、让步表、上限），LLM/模板只负责措辞（文中前后不一致） | 对手接受其上限内任意提议；agent 越权只事后计分；代码级守卫仅作为缓解方案评估（§4.4） | 有 `end`；对手从第 5 轮起若连续两次报价超出可接受范围 15% 即走人 | 每方≤10 轮 | 每场景隐藏最优值 v⋆；"careful" 规则 agent 92% faithful success 作上参考 | 摘要称"will be released"，**未找到仓库** | — | 2 |
| 11 | AgenticPay v2 2602.06008v2 + 仓库 | Abs+全文前 100k 字 + 代码 | 买/卖 | LLM vs LLM；**无预设 persona**，`seller_agent.py` 只有空的 `system_prompt_suffix`（"personality profile"） | 代码：**只在打分时**判断 `seller_min_price ≤ final_price ≤ buyer_max_price`；卖家活动 prompt 中"不要低于底价"那句被注释掉；论文 §3 / Alg.1 说负效用视为无效交易 | 有（无效/超时惩罚） | T=20 | 无（GlobalScore 含 Nash 积，无 oracle） | github.com/SafeRL-Lab/AgenticPay（重定向到 SAIL-Research-Lab），**MIT** | 有 `VLLMLLM`、`CustomLLM`（OpenAI 兼容） | 2（需打补丁） |
| 12a | Strategic Bargaining in Multi-Buyer Markets 2607.05863 | Full（附录末段未读） | **仅卖家** | 冻结的 RLVR 买家 Qwen3-30B，3 档预算 | 买家越预算被拦截重采样（硬）；卖家只有 prompt + 奖励惩罚 | 双方 [QUIT] | T=7（OOD 9） | 仅分析用"最高预算买家" | **未找到** | — | 1 |
| 12b | RLVR 谈判 2604.09855 | Full | **买方** | LLM 卖家 Qwen3-30B-A3B（T=0.7）；persona：Default/Begging/Insulting/Unyielding；另测 gpt-5.4-high 卖家 | **prompt + 环境拦截**违反成本或格式的卖家回合（§3.1，机制细节未给） | 有 [QUIT] | 6 轮 | 无 | **未找到**（arXiv、NeurIPS 页面均无链接） | — | 4（设计）/ 2（可用性） |
| X1 | PACT（lechmazur/pact，非论文） | 仓库 README | 买/卖 LLM 对战 | LLM vs LLM，20 轮，公开消息 + bid/ask，撮合价取中点 | 不强制（示例里有亏损成交） | 无显式 | 20 轮 | 相对"诚实基线"的评分 | github.com/lechmazur/pact；**未见 License，也未见引擎/runner 代码**（只有日志、prompt、dossier） | 未说明 | 1–2 |
| X2 | negmas-llm（工具库） | 文档 | 任意 | NegMAS SAO 机制中的 LLM 谈判者；可与 NegMAS 脚本谈判者对战（后者为 NegMAS 已知功能，本次未在 negmas-llm 文档中核实） | 由 NegMAS 效用函数/保留值决定（未核实细节） | 由协议决定 | 可配 | 无 | PyPI `negmas-llm`（最新 2026-05）；GitHub 地址未在文档中直接核实 | litellm：Ollama、vLLM、LM Studio 等 | 2（工具而非 benchmark） |

---

## 3. 各 benchmark 要点

### 3.1 TERMS-Bench（arXiv 2605.13909，Zhang, Zhang, Pappu, El, Blanchet, Athey, Liu, Zou）— 全文
- **设定**：双边交替出价，agent 每轮输出 {Offer, Accept, Reject} + 价格 + 一句话（结构化 JSON + 自然语言，§2.2；网站称 "JSON-in / JSON-out contract"）。环境强制价格界、单调让步、10 轮预算（网站）。
- **对手**：经济动作由固定随机内核决定（§2.2.2 Eq. 2；§3.2），GPT-5.2 只把已决定的动作"说出来"，不影响价格与结果（§4.1）。私有类型 =（保留价 rB, 紧迫度 κB, stance ηB）。接受概率依赖报价 surplus、紧迫度、agent 最近的让步速度、刚性；让步对 agent 的让步模式作出反应，系数随 stance 变化（App. C）。默认参数在 Tables 5–6 全部给出（如接受 α=6, β=1, γ=2；走人 φ0=−4.5, φΔ=30, φT=1.5；让步 λ0=0.12, λ1=0.28…），**可复现**。
- **守 IR**：对手让步被投影到满足自身 IR 的区间（Eq. 9），从不接受违反其保留价的报价。这正是我们在 AgenticPay 上缺的。
- **场景**：3 个 regime（Overlap / Urgency-shift / No-deal，无 ZOPA 时测"假成交"FAGR）× 6 族 × 100 = 每个 agent 1,800 局（§4.1）。另有 AmazonHistoryPrice 数据版（831 商品，§3.3），相对 ZOPA 缩小约一个数量级，模型排名 Spearman 0.90，起"难度放大器"作用（§4.3）。还有 Commerce / Bankroll 扩展（§4.4）。
- **指标**：SE⁺（按 ZOPA 归一化的 surplus）、AGR⁺、CSE⁺、FAGR⁻、类型信念误差 BE、CritViol%、%Oracle 及 oracle gap 三分解（Table 1, Eq. 4）。
- **Oracle**：DP Bayes 最优策略（§2.3, App. D），作者强调是"相对模拟器"的最优。
- **结果**（Table 2）：13 个 LLM + 3 个固定让步基线（1%/10%/30%）。固定 30% 的 SE⁺=0.387，12/13 个 LLM 超过它；Claude Opus 4.6 0.694（76.3% oracle），GPT-4o-mini 0.189（低于全部基线，22.2% oracle）。成交率几乎饱和（93.4–99.9%）但 surplus 差异大（Finding 1）。按买/卖角色拆分的结果在 App. H.5，**未读到**。
- **代码**：GitHub 组织 Terms-bench 只有网站仓库；评测由作者在后台跑（submit.html："No local infra, no eval harness setup"）。**无法本地运行**，但论文给出了足够信息自行复刻内核与 oracle。
- **对我们的意义**：脚本内核 + IR 投影 + oracle 分解与 BPG 的"信念 → 规划"叙事高度契合；oracle 余量大（frontier 只到 76%），可展示 belief/planning 的价值。

### 3.2 PrefBench（arXiv 2605.22855，Yingjie Lei）— 全文
- 被评测的是**卖家**（为奔驰 E350 定制配置定价），买家是 NegMAS 脚本模拟器，7,500 个半合成 persona，隐藏 WTP 每轮由多项公式计算（Eq. 3）。
- 买家只在效用≥0 时接受（模拟器硬逻辑，Eq. 4），可概率走人；H=5 轮；结构化 JSON 动作（offer/accept/walkaway + price + reason）。
- 结果（Table 3）：DeepSeek V4 Flash / Kimi K2.6 / Qwen3.6 Plus 成交率≥0.99，但平均利润 6,749 / 4,514 / 5,980 美元，**低于简单 concession 启发式的 14,774 美元**——LLM 多在第一轮就成交。
- 代码 MIT，OpenAI 兼容端点。角色与我们相反，最多可借鉴其 NegMAS 脚本对手的写法。

### 3.3 Training LMs for Bilateral Trade with Private Information（arXiv 2604.16472，Bergemann, Ghili, Hu, Li, Yang）— 全文（附录 B 未读完）
- 买/卖都测；LLM vs LLM，5 个前沿模型（DeepSeek-V3, Gemini-2.5-Flash/Pro, GPT-4.1, o3）25 组配对（§4.1）。
- 私有值：卖家成本 ~U[0.6, 0.9]·p_min，买家估值 ~U[0.4·p_min, p_max+0.1Δ]（Eq. 3–4），约 35% 场景无交易收益（NGFT）——用来测"该走人时是否走人"。
- 约束仅靠 prompt，违规率事后统计（Table 2）。动作是工具调用（make_offer / respond_to_offer / quit_negotiation / send_message），10 轮。
- 数据：2,332 件商品（1,402 Craigslist + 930 Amazon），基准 600 listing、15,000 场谈判。o3 最强：买方 surplus share 47.2%、卖方 77.0%（§4.2）。无启发式基线、无 oracle。
- 训练：SFT 使 surplus share 约翻倍但成交率下降，RL 恢复成交率但 surplus 回落到基线 ±2pp 附近。
- **未找到代码**。

### 3.4 When LLM Agents Negotiate（arXiv 2608.07538，Chen Liang, Fasheng Xu）— 全文
- 供应链数量-支付合同（r=60, c=30 公开；买方需求类型 High/Low 私有），不是单品砍价。LLM 自博弈 + 跨家族配对，9 个模型，9,840 场谈判（Table 3）。
- IR 仅 prompt，作者明确说 prompt 守卫在弱模型上会失效，建议自动利润校验（§4.2, §7）。
- **有 PBE 均衡基准**（平均 1.25 轮、100% 效率），旗舰模型达 98.9% 未折现效率但更慢（§4.1, Table 4）。R1 扩展去掉自然语言后规律不变。
- **未找到代码**。与 (d) 不符。

### 3.5 Before AI Agents Negotiate for Us（arXiv 2611.15838，de Avila-Armenta 等）— 全文
- 货运承运人 vs 托运人，Gale-Shapley 撮合市场；9 种引擎（R, RV, IS, OPT, OPT2, ML, ML2, RL, RL2）+ 9 个本地 LLM（Ollama，1B–72B）。
- **合法性硬检查**：越出自身合法区间或违反单调性 = 自动弃权；只有满足自身区间才能 accept（§3.1）。T_max=12，每方 6 次决策。
- 结论：LLM 对 OPT2 和 ML2 在 36 次比较中 32 次显著落败、0 次胜（§4.6）；llama3.3:70b 托运人原始利润最高但不显著。deepseek-r1:70b 在 24GB GPU 上几乎每次 90s 超时。
- 代码 Apache-2.0，含 CLI（`wehaveadeal benchmark`）、9 种参考 agent、训练权重、Next.js 看板。动作完全结构化（next_move → Offer/Accept/Reject），**无自由文本**；场景为撮合市场。可作为"强脚本对手"来源，但需要改造成单品价格议价。

### 3.6 Counterparty Modeling is Not Strategy（arXiv 2605.16575，Salesforce）— 全文
- 购车多议题（10 项条款→20 维特征），随机线性效用，保留值=最差可行合同的效用；LLM vs LLM（Qwen3-235B，DeepSeek-R1 复现）。
- 核心结论：agent 能准确建模对手偏好，但**不能把它转化为议价策略**（信念准确率高、结果收益小，常被对方拿走）。这个结论对 BPG（显式规划器）是有力的动机引用。
- 指标：成交率、归一化效用、到 Nash 解/Pareto 前沿的距离、信念 signed-accuracy@k。无代码。

### 3.7 MERIT / AgoraBench（arXiv 2602.10467，Oh, Aghazada, Shin, Yun, Kim；ACL 2026）— 全文
- **明确只评测买方**（Limitations）；对手为 LLM 卖家（gemini-1.5-pro / DeepSeek-v3.2），9 种 regime（Vanilla, Deceptive, Monopoly, Installment, Negative Perception + 多商品版本），9 类商品（Table 9）。
- 每个场景有卖家成本、买家 WTP、初始要价（总在 WTP 之上），成本对买家隐藏；**卖家守成本只靠 prompt**（Table 8）。有 QUIT，失败记 0。
- 动作：Thoughts–Talk–Action，Action 为带价格的受限 token（[BUY] $400 等），即"文本 + 价格标签"，与我们的接口非常接近。
- Merit = α·CS + β·NP + γ·AR（Eq. 1–4），权重由人类偏好 Bradley-Terry 拟合，与人类偏好 AUC 0.80（profit 仅 0.68）。
- **包含 OG-Narrator 基线**：Table 4 中 GPT-5.1 ReAct 单商品 Merit 1.849（成交 99.6%）vs OG-Narrator 1.423（50.4%）；ICL-MF 提到 2.027。即在这个环境里 OG 并不饱和、成交率低，前沿模型明显更好。
- 无 oracle。代码 github.com/ericoh929/Agorabench（`negotiation_single.py` / `negotiation_multi.py` / `cal_buyer_metric.py`，场景在 `datasets/category_*.json`），**未见 License**，后端需自行加 vLLM。

### 3.8 Used Car Salesbots?（arXiv 2605.31445，Miceli-Barone, Belle, Cohen）— 全文
- 买/卖都测，LLM 自博弈；每场景有买方和卖方 persona；保留价按场景价格带均匀抽样（卖家取下半、买家取上半，§2.1）；4 种信息透明度条件（§2.3）。
- **不强制保留价**：只在 prompt 里写市场外部选项；RL 训练出的卖家会在买方保留价之上成交（§3.5）。
- 6 轮同时出价，JSON 动作（OFFER/NO_DEAL）+ 自由文本。指标含诚实度/轻信度（GPT-5.2 judge 0–4 分）、NBS 偏差。
- 数据集 4,561 场景（4 个价格档），评测用 10 个低价档场景 × 8 次。
- 代码 MIT，**原生支持 vLLM OpenAI 兼容端点**，含 GRPO/CISPO RL 代码。若采用，需自己在环境里加"卖家不得低于底价"的硬检查和更强硬的卖家 persona。

### 3.9 TradeWar（arXiv 2610.42004）— 全文
- 6 国 3v3 关税/贸易份额多议题谈判，执行落地后看宏观指标 EHI。对手含脚本与 LLM（全部 GPT-4o-mini）。保留价由 agent 自己的对手模型处理，环境只做结构校验。代码 MIT。**与我们的需求基本无关。**

### 3.10 SovereignNegotiation-Bench / "Faithful Delegates?"（arXiv 2607.02814，Dylan Zongmin Liu）— 全文
- 评测"替委托人谈判"的 agent 是否守信义义务；1,764 个场景（252 情境 × 7 种对手战术），18 个领域，含购车、买卖二手物品、房租续约等单金额议题。
- 对手经济行为是脚本（隐藏锚点、让步表、上限），措辞由 LLM 或模板生成（论文前后说法不一）。对手从第 5 轮起若 agent 连续两次报价超出其可接受范围 15% 则走人（§3.3）；10% 场景无可行协议。
- 有每场景最优值 v⋆；规则 "careful" agent 92% faithful success、surplus 0.70，17 个开源模型最好 75%（Gemma-4-26B-A4B）。
- 重点在合规而非砍价能力；代码称"将发布"，**未找到**。

### 3.11 AgenticPay v2（arXiv 2602.06008v2，2026-11-13 修订）+ 仓库
- v2 论文完全是多模态、多议题合同框架；论文正文中**没有描述**纯文本价格模式（§5.3 只有去掉视觉的消融）。
- **但仓库保留了旧的纯文本价格模式**：`Task1_basic_price_negotiation.py` 等中 `use_contract_mode = bool(self.contract_config)`，不传 contract_config 即为纯文本价格谈判（README 称之为 "original text-only price negotiation demo"）。
- **底价不强制**：`_check_agreement()` 只看价差是否在容差内或卖价≤买价；`seller_min_price ≤ final_price ≤ buyer_max_price` 只在打分时检查（越界=失败惩罚）。`seller_agent.py` 的生效 prompt 只说"底价保密、不要泄露"，"不要低于底价"那一句被**注释掉**；无任何价格裁剪。这与我们观察到的"卖家低于底价成交"完全吻合。
- **无 persona**：只有默认为空的 `system_prompt_suffix`（注释写"e.g., personality profile"）可注入 persona；论文 Table 8 的 `{personality_section}` 未给内容。
- 后端：`VLLMLLM`、`CustomLLM`（OpenAI 兼容）。License MIT。结论：要继续用 AgenticPay，必须自己打补丁（恢复底价指令 + 环境层裁剪/拦截 + 注入 persona），而这样做后 OG 已接近上限（我们的已知结论）。

### 3.12a Strategic Bargaining in Multi-Buyer Markets（arXiv 2607.05863，Liu, Chen, Xiao, Chen, Simchi-Levi）— 全文（末段附录未读）
- 评测的是**卖家**面对 N=3（OOD N=5）个冻结 RLVR 买家；买家越预算被拦截重采样（硬约束），卖家低于成本只受 prompt + 奖励 −1 约束。
- AmazonHistoryPrice 930 商品，802/128 划分；训练后的 Qwen3-30B 奖励 +0.580 vs gpt-5.1-high +0.123（Table 1）。训练平台 Tinker。**未找到代码**。角色不符。

### 3.12b RLVR 谈判（arXiv 2604.09855，Liu, Chen, Xiao, Lei, Zhang, Yue, Simchi-Levi；NeurIPS 2026 poster）— 全文（D.3 之后部分未读）
- 评测**买方**；卖家是 Qwen3-30B-A3B-Instruct-2507（T=0.7），违反成本或格式时"环境拦截该回合"（§3.1，具体是重采样还是替换未说明）；prompt 也禁止低于成本成交。
- Persona：Default / Begging / Insulting / Unyielding（§5.3, App. C.3，正文只有概要，persona prompt 全文未见）；另测 gpt-5.4-high 卖家（§5.2）。
- 6 轮；奖励 R=(B−P)/|B−C| 裁剪到 [−1,1]，超预算 −1。数据 AmazonHistoryPrice 930（802/128）。示例：标价 $70、预算 $56、成本 $23.24——成本远低于预算，ZOPA 很宽。
- 结果：训练后 30B 买家 0.766（Table 1），gpt-5.4-high 0.402；对 Unyielding 卖家训练 agent 0.117，gpt-5.4-high −0.001（Table 3）。**未提 OG-Narrator**，无 oracle。
- **未找到官方代码**（arXiv、NeurIPS 页面、GitHub 搜索均无）。我方仓库中已有 `experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py` 与 `Simple_Env/buyer/rlvr_paper_baseline.py`（仅从 git status 看到文件名，未核查内容）。

### 3.13 额外检索到的（已核实存在）
- **PACT**（github.com/lechmazur/pact）：两 LLM 20 轮 bid/ask + 公开消息，双方私有值；不阻止亏损成交；排行榜 GPT-5.5 / Claude Fable 5 居前（2026-06-22 更新）。仓库只见日志、prompt、dossier，**未见可运行引擎**，未见 License。
- **negmas-llm**（PyPI，最新 2026-05）：给 NegMAS 加 LLM 谈判者，通过 litellm 支持 Ollama / vLLM / LM Studio。可以把 BPG 包成 NegMAS 谈判者去对抗 NegMAS 自带的时间依赖型脚本卖家（Boulware 等），保留值由效用函数决定——但这是工具组合，不是现成 benchmark，细节未逐项核实。
- **Xia et al. AmazonPriceHistory（2402.15813）**：github.com/TianXiaSJTU/AmazonPriceHistory，即 OG 原论文代码（我们已在用）。
- **EpiAgent（2610.40227）**：搜索摘要称其议价环境有"Patient"卖家 persona（严格守目标价、会走人），但 arXiv 摘要页未描述该环境、也无代码链接——**未核实，不推荐**。

---

## 4. 不确定之处

1. **TERMS-Bench**：Table 10（各 regime 的 K 值）和 App. H.5（买/卖角色分拆、固定让步基线按角色的表现）未读到；"10 轮"来自网站。是否会公开环境代码，网站与论文均未说明。
2. **RLVR 2604.09855**：卖家"拦截"的具体机制（重采样？替换为拒绝？）、预算/成本的生成规则、persona 原始 prompt 均未在可读部分找到；代码是否私下提供/将来发布不清楚。
3. **AgoraBench**：仓库 License 未见；对话轮数上限未见；卖家成本是否在代码层被检查未核实（README 未提）；仓库只有 2 次 commit，可运行性需实际试跑才知道。
4. **AgenticPay v2**：论文 §3 说"违反可行性约束（如负效用）时终止谈判"，而仓库代码中只在打分阶段判断越界——可能 v2 论文对应的 contract 模式有额外检查，纯文本 Task1 模式没有；未逐个文件核查其他 Task 文件。
5. **2604.16472、2608.07538、2607.05863**：附录末段因页面过长未完全读完，代码链接可能藏在其中（但 Google/GitHub 搜索也未找到）。
6. **SovereignNegotiation-Bench**：对手措辞由 LLM 还是模板生成，论文自相矛盾；第三方页面描述的版本（240 场景、4 个模型族）与 arXiv 版本不一致。
7. 所有仓库的**最后 commit 日期**在 GitHub 网页抓取中均未显示，未能记录。
8. **PACT、negmas-llm** 只看了 README/文档，未核实 GitHub 地址（negmas-llm）和可运行代码（PACT）。
9. 2605.16575 的 HTML 中有一段 base64 编码文本含指令内容，已忽略，不影响结论。

---

## 5. Sources

- TERMS-Bench：[arXiv HTML 2605.13909](https://arxiv.org/html/2605.13909) · [网站](https://terms-bench.github.io) · [提交页](https://terms-bench.github.io/submit.html) · [GitHub org](https://github.com/Terms-bench)
- PrefBench：[arXiv HTML 2605.22855](https://arxiv.org/html/2605.22855) · [代码](https://github.com/ChaosTheProducer/PrefBench)
- Bilateral Trade：[arXiv HTML 2604.16472](https://arxiv.org/html/2604.16472) · [arXiv abs](https://arxiv.org/abs/2604.16472)
- 供应链谈判：[arXiv HTML 2608.07538](https://arxiv.org/html/2608.07538) · [RePEc](https://ideas.repec.org/p/arx/papers/2608.07538.html)
- We Have a Deal：[arXiv HTML 2611.15838](https://arxiv.org/html/2611.15838) · [代码](https://github.com/AILabFr8tech/wehaveadeal) · [Zenodo](https://doi.org/10.5281/zenodo.24122038)
- Counterparty Modeling：[arXiv HTML 2605.16575](https://arxiv.org/html/2605.16575) · [alphaXiv](https://www.alphaxiv.org/abs/2605.16575)
- MERIT / AgoraBench：[arXiv HTML 2602.10467](https://arxiv.org/html/2602.10467) · [ACL Anthology](https://aclanthology.org/2026.acl-long.1155/) · [代码](https://github.com/ericoh929/Agorabench)
- Used Car Salesbots：[arXiv HTML 2605.31445](https://arxiv.org/html/2605.31445) · [代码](https://github.com/Avmb/llm-bargaining-agents)
- TradeWar：[arXiv HTML 2610.42004](https://arxiv.org/html/2610.42004) · [代码](https://github.com/kxyzc1992/TradeWar-Benchmark)
- SovereignNegotiation-Bench：[arXiv HTML 2607.02814](https://arxiv.org/html/2607.02814) · [CatalyzeX](https://www.catalyzex.com/paper/sovereignnegotiation-bench-evaluating-user)
- AgenticPay：[arXiv abs v2](https://arxiv.org/abs/2602.06008v2) · [arXiv HTML v2](https://arxiv.org/html/2602.06008v2) · [代码](https://github.com/SafeRL-Lab/AgenticPay) · [seller_agent.py](https://raw.githubusercontent.com/SafeRL-Lab/AgenticPay/main/agenticpay/agents/seller_agent.py) · [Task1](https://raw.githubusercontent.com/SafeRL-Lab/AgenticPay/main/agenticpay/envs/single_buyer_product_seller/Task1_basic_price_negotiation.py)
- Multi-Buyer Markets：[arXiv HTML 2607.05863](https://arxiv.org/html/2607.05863)
- RLVR 谈判：[arXiv HTML 2604.09855](https://arxiv.org/html/2604.09855) · [NeurIPS poster](https://neurips.cc/virtual/2026/poster/154379)
- 额外：[PACT](https://github.com/lechmazur/pact) · [negmas-llm 文档](https://negmas-llm.readthedocs.io/en/latest/guide/overview/) · [negmas-llm PyPI](https://pypi.org/project/negmas-llm/) · [AmazonPriceHistory (Xia et al.)](https://github.com/TianXiaSJTU/AmazonPriceHistory) · [EpiAgent abs](https://arxiv.org/abs/2610.40227)
