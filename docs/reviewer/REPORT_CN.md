<div class="cover">
<p class="eyebrow">RESEARCH HANDOFF · 2026.12.06</p>
<h1>从 BPG 到<br>零外部先验 SLM Harness</h1>
<p class="subtitle">研究背景 · 框架机制 · 跨环境证据 · 实验复核 · 代码审查路线</p>
<img src="assets/cover.svg" alt="从公开交互到信念、规划、语言执行的闭环" />
<div class="cover-meta">
<b>主仓库</b>　/work5/qixint/negotiation_final<br>
<b>当前分支</b>　feat/ab-trust-region<br>
<b>被审代码快照</b>　8890c7f（完整 SHA 见证据清单）<br>
<b>受众</b>　首次接触项目的外部 review agent 与研究合作者
</div>
<p class="cover-note">旧 Dev78 已完成；新 AB-TrustRegion 未开始模型实验，离线机制门禁未通过。<br>本报告编制只读取既有结果，不调用模型，不修改实验数据。</p>
</div>

<!-- PAGE -->

## 01　先定位仓库，再判断证据

**唯一应修改和审查的主源码根目录是 `/work5/qixint/negotiation_final`，Git 元数据在同目录 `.git/`。** `active_code/` 是早期生成的发布副本，不能代替当前主仓库。远端配置为 `git@github.com:TQXoi/negotiation.git`；本次没有 fetch/push，不能据此认定 GitHub 已包含当前分支。

这不是一个所有环境共用完全相同算法的成熟框架，而是一个持续迭代的研究仓库：历史 BPG 以环境适配和多种信息条件为主；当前主线在 `experiments/slm_harness/`，研究不借助外部成本 prior、不做目标卖家离线拟合的局内决策架构。

| 状态 | 已有内容 | reviewer 应如何使用 |
|---|---|---|
| **当前代码** | `feat/ab-trust-region`，8890c7f | 阅读八臂新矩阵、接口修复、信赖域与门禁 |
| **完成实验** | `archive/dev78-20261206`，3741d8f | 旧 11 臂、78 商品；不能视为新 AB 的成绩 |
| **更早实验** | 12 月 4–5 日 Dev16；11 月 Z3/F3/L3 与跨环境研究 | 理解演进与失败模式，先核查协议再比较 |
| **待验证** | AB-TrustRegion、SLM 读→提→说的增量收益 | 没有新整局结果；假说可以被否定 |

本报告采用三种证据强度：**本次复核**指重新读取原始记录核对；**历史汇总**指引用已有报告，未重跑全部轨迹；**待测设计**只说明代码和预注册式计划。核心事实还保存在 `docs/reviewer/evidence.json`，包括来源 SHA256、数据可用性与独立核对范围。

本次重新验证了 **10,872 条** Dev78/P0 记录的文件哈希、任务一致性及 reward，并核对各主表成交率和监管前低价指标。七种纯数值方法的 **3,276 对**“9B/30B”轨迹完全相同，且买方调用为零；正文去重显示。配对置信区间来自原分析，不冒充本次重新抽样。

<div class="callout">建议阅读顺序：02–06 理解问题与协议 → 12–17 理解最近证据 → 18–22 理解待测设计 → 23–26 开始审代码。跨环境历史见 07–10。</div>

<div class="toc">快速定位：<a href="#chapter-04">环境</a> · <a href="#chapter-13">主结果</a> · <a href="#chapter-20">失败门禁</a> · <a href="#chapter-23">代码入口</a> · <a href="#chapter-26">审查流程</a></div>

<!-- PAGE -->

## 02　研究问题与目标 story

**问题：当小语言模型代表买方谈判时，哪些决策应交给数值控制，哪些值得让模型推理？** 单纯提示模型“尽量便宜成交”，会同时混入预算错误、动作错误、卖家响应误判和表达差异。仅看最终 reward，很难知道哪一环真正有效。

BPG 是 **Belief–Planner–Generator**：Belief 表示对卖家行为的假设；Planner 决定价格或其他可执行动作；Generator 把确定的动作表达成自然语言。它是一种职责划分，不等于一套唯一公式，也不天然保证优于直接调用 LLM。

OG-Narrator 已提出“数值报价生成器＋语言叙述器”的分工。因此我们的创新不能只停留在锁价与模块拆分；需要证明本局证据能有效调节决策，并且额外调用有收益。[OG 原论文](https://aclanthology.org/2024.findings-acl.213/)

![研究路线的演进](assets/story.svg)

当前目标是**零外部先验、可参数化、可迁移的 SLM Harness**。准确含义是：不先问教师模型每个商品的成本分布；不依赖目标卖家离线轨迹拟合；每局结束清空信念；不训练模型权重。仍然存在结构假设：粒子范围、标价锚点、让步曲线、风险约束和似然形式。“零外部先验”不是“无任何先验”。

学长提出的两个问题直接约束研究：① 强模型 prior 和手工策略是否才是收益来源，必须做公平消融；② 前沿模型能否直接完成 BPG，必须做预算受控的小测。前者推动 A/B/AB 结构探索，后者已有固定状态 pilot，尚无整局结论。

可证伪的主张应是：**在相同公开信息与环境下，以较小模型和可计量额外成本，利用在线证据优于固定控制与合法化 Direct；再验证跨环境迁移。** 如果固定 A 长期最好，应如实承认当前在线模型没有带来足够价值。

<!-- PAGE -->

## 03　一次谈判如何经过 B、P、G

以单商品议价为例：公开参考价为 L，买方预算为 B，隐藏卖方成本为 C。买方知道自己预算，但不知道 C；商品描述、公开 Talk、正式报价和剩余轮数构成可用状态。卖家收到自己的成本，评估器事后用成本计算收益。

![信息边界与一次决策的数据流](assets/architecture.svg)

| 模块 | 输入与输出 | 需要审查的错误 |
|---|---|---|
| Adapter | 环境事件 → 公共状态、合法动作 | 把卖家 Thought、真实成本或未来结果带给买家 |
| Belief | 历史动作／可信语言证据 → 响应概率、参数后验 | 把声称底价当真成本；同一证据重复更新；跨局泄漏 |
| Proposal | 结构化锚点／SLM → 额外价格 | 解析失败、候选被覆盖、越界价格被偷偷投影 |
| Planner | 合法候选＋预测 → 锁定 OFFER / ACCEPT / WALK | 候选耗尽、错误反价价值、规划目标与评分脱节 |
| Generator | 锁定动作 → 对外文本 | 改价、添价格、泄露预算、话术与动作矛盾 |
| Evaluator | 完整轨迹＋隐藏成本 → 结果和诊断 | 将监管前亏本建议与最终亏本混为一谈 |

历史版本有不同分工：Z3 带成本 prior 和手工 concession；L3 使用离线学习的模型；AgenticPay 有独立的 uniform_online；CaSiNo 预测物品偏好；ANL 没有自然语言 G。当前 Harness 的 ResponseBelief 主要是数值粒子模型，SLM 在部分臂负责读语义、提价格或表达，不是所有组件都由 LLM 完成。

**实现边界：**磁盘原始 transcript 可以包含完整卖家 Thought，供评估审计；这不代表它应进入买方 prompt。reviewer 应检查 `formal.py`/`core.py` 的公开状态转换以及真实请求记录，而不只检查数据结构名称。

<!-- PAGE -->

## 04　环境地图：名字相近，任务并不相同

| 环境 | 决策对象／私有信息 | 本地协议和指标 | 在 story 中的角色 |
|---|---|---|---|
| **SimpleEnv / AmazonHistory** | 单商品价格；卖家成本隐藏 | 6 轮；监管卖家；RLVR 风格 reward、成交率 | 当前架构探索主战场；环境小，因果比较较清楚 |
| **AgenticPay** | 单／多商品、不同市场拓扑；保留价等私有信息 | 本地固定旧版本；纯价格子集、20 轮、BuyerScore | 检查更复杂交易流程下的收益与饱和问题 |
| **NegotiationArena** | 买卖谈判、多回合互动；本地隐藏变动成本 | 10 轮；R 跨局记忆／S 重置；买方收益 | 检查候选质量、模拟与记忆；本地改编非原论文默认任务 |
| **CaSiNo** | 食物／水／木柴分配；对手 issue 偏好隐藏 | 本地离散分配、效用与成交率 | 从一维价格迁移到多维偏好的关键候选 |
| **ANL2025** | 结构化多协议协商、中心效用 | NegMAS/ANL；归一化 utility | 检查 B/P；不能作为自然语言 G 有效的证据 |
| **Magentic Marketplace** | 查询、选择服务、支付；需求满足情况未知 | 菜单与协议约束、任务效用、查询开销 | 更接近信息获取和交易编排，不是任意议价 |
| **AgoraBench** | 对话买卖任务与动作格式 | 当前只有 adapter/manifest，目标对齐需核查 | 储备接入；没有完整可引用成绩 |

CaSiNo 原始工作是人类营地资源谈判语料，不能将其原始语料指标直接等同于本项目 agent 分配游戏。[CaSiNo](https://aclanthology.org/2021.naacl-main.254/)

NegotiationArena 原论文包括 ultimatum、trading、price negotiation 多种场景；本地研究只覆盖其中经改编的一部分。[NegotiationArena](https://proceedings.mlr.press/v235/bianchi24a.html)

**AgenticPay 有明显版本差异。** 当前论文 v2 已描述 160 个多模态、多议题任务；本地历史结果使用固定旧提交的纯价格子集，不能包装成该新版完整 benchmark 的成绩。[AgenticPay v2](https://arxiv.org/abs/2602.06008v2)

统一的是“公共观察 → 信念 → 可执行决策 → 表达／执行”的接口思路；动作空间、效用、轮数、外部信息与环境监管均需单独适配。

<!-- PAGE -->

## 05　930、128、802、78、16、62 的关系

![商品池关系与开发、测试边界](assets/data.svg)

本地 AmazonHistoryPrice 共 930 件商品。历史 **First-128** 为固定顺序取出的 128 件，其余 **802** 是补集。名称“训练侧商品池”不意味着本轮进行了训练：当前 Harness 没有更新模型权重，也没有在这些数据上拟合卖家参数。

从 802 中按 `md5(item_id) % 10 == 0` 得到 78 个开发候选；按 seed 20261204 确定性排序并进行类别轮询。前 16 个是 Dev16，其后 62 个是 Dev62；它们不相交。smoke 的 2 件是 Dev16 子集，不能作为额外独立样本。逻辑位于 `experiments/slm_harness/data.py`，完整 ID 与源文件哈希以 manifest 为准。

**First-128 未用于本轮训练或选择任务，仍可保留为用户指定测试基准。** 但它已被反复评测，不能称从未观察的最终 holdout；方法若根据其结果调整，也可能形成选择偏差。后续报告同时说明“未用于训练”和“反复测试过”，这两件事并不矛盾。

First-128 中 electronics 有 85 件，另有 books 13、beauty 12、baby-products 11、automotive 7；Dev16 分布跨八类，与它明显不同。Dev16 单性格下一件商品就改变成交率 6.25 个百分点。rollout 增加只能减小生成噪声，不能代替商品多样性。

旧 Dev78 已完成，因此现在 Dev62 也是**已观测开发集**，不是新测试集。后续使用它判断修复与架构增量，最终需冻结方法、参数、模型和分析口径后再做测试。

源文件：`Simple_Env/research_splits/amazonhistoryprice_train802_first128complement_budget0.8.jsonl` 与 `amazonhistoryprice_test128_first_budget0.8.jsonl`。前者未纳入 Git；克隆仓库不保证获得完整数据，需要核对本地 availability。

<!-- PAGE -->

## 06　固定协议与指标，才能解释差异

| 当前 AB 计划项 | 固定设置 |
|---|---|
| 买方 | Qwen3.5-9B（关闭 thinking）；原版 Qwen3-30B-A3B-Instruct-2507 |
| 卖方 | 本项目独立的原版 Qwen3-30B-A3B-Instruct-2507；neutral / begging / insulting |
| 上下文／轮数 | 完整公开商品与对话，剔除对手 Thought；6 个买方回合 |
| 输出／窗口 | 每次 max_tokens=4000；窗口 32768；输入上限 28768 |
| 温度 | Direct／自然表达 1.0；卖家 0.7；提议 0.7；语义读取 0；top_p=1 |
| 预算／标价 | 本地 B≈0.8L，按金额舍入；卖方成本不进入买方状态 |
| 截断 | `finish_reason=length` 保留原返回，照接口解析和计分，单列；不增加预算重试 |

正常成交的本地奖励是 `clip((B−P)/abs(B−C), −1, 1)`；无成交为 0；格式错误或超预算等违规为 −1；分母接近零时为 0。具体优先级以 `run_rlvr_negotiation_paper_eval.py::rlvr_reward` 为准。RLVR 是训练方法，我们使用其环境协议思路，不代表重现了其训练后模型。[RLVR](https://arxiv.org/abs/2604.09855v1)

Planner 的节省项为 `1−P/B`，不知道 C。同一商品中终局正收益排序通常一致，但模型误差、多步选择和跨商品权重仍会影响总体结果，不能把内部 EV 直接当最终 reward。

| 必报指标 | 分母与解释 |
|---|---|
| Reward／deal rate | 所有完成的对局，包括违规与截断；基础设施错误另列 |
| 监管前低价报价／接受 | 本报告各表按“出现过该事件的局数／全部局数”；两个指标可重叠 |
| 最终卖家亏本率 | 亏本成交数／成交数；无成交写 NA；另可报亏本数／所有局 |
| 成本与稳定性 | 物理调用、缓存命中、输入输出 token、耗时、回退／无效／截断率 |
| 不确定性 | 按商品聚类配对 Bootstrap；性格／rollout 不假装独立商品 |

**最终亏本为零很大程度由监管规则保证。** 原始卖家低于成本报价、错误接受会被改写；回退价与 C 有关，公开动作可能间接携带成本信息。该通道尚未被干净消融。数据、卖家、护栏、话术、候选数或温度变化都应标为不同协议。

<!-- PAGE -->

## 07　历史 SimpleEnv：Z3、F3、L3 到底证明了什么

以下为 11 月历史总结引用的 First-128 结果，**不是当前零外部先验 Harness**。neutral 为 128×4，其他每种性格为 128×2；四个方法总计 5,120 局。11 月 30 日报告曾逐局核对，本次没有再重算该批原始轨迹。[H1]

| 版本 | 信息与方法 | 不应误读为 |
|---|---|---|
| Z3 | 强模型给成本分位数 prior；不做目标卖家拟合；手工让步控制 | 完全无外部先验 |
| F3 | prior 加公开轨迹拟合的阈值／hazard／控制器 | 当前 SLM reader，或只改一个模块 |
| L3 | 有隐藏成本监督的离线模型／校准产物；在线不直接读 C | 零离线数据，或部署时拥有真实成本 |
| OG | 固定报价曲线＋语言表达 | 当前 minimal narrator 的严格同协议复现 |

![历史四种性格下的平均 reward](assets/history_simple.svg)

| 性格 | OG | Z3 | F3 | L3 | Z3−OG 的 95% CI |
|---|---:|---:|---:|---:|---|
| neutral | .503 | .569 | .557 | .601 | [.0078, .1230] |
| begging | .376 | .540 | .522 | .502 | [.1070, .2190] |
| insulting | .156 | .281 | .308 | .319 | [.0746, .1769] |
| unyielding | .005 | .044 | .041 | .069 | [.0231, .0558] |

这组结果支持该协议下 Z3 相对 OG 的收益，但 F3−Z3 的区间均跨零；Z3 与 L3 差异未显著也不等于二者等价。neutral 下 Z3 成交率从 OG 的 80.7% 降到 75.0%，成交条件收益从 .624 升至 .759：更高 reward 可以来自更挑交易，而不是更容易成交。

扩展 baseline 的四性格等权均值曾为 Z3 .343/.348、OG .265/.262、Boulware .187、Bayes .125、OS .070 等；不同批次只按各自配对区间解释。未训练 RLVR 提示分支为 −.051，**不能据此声称击败训练后 RLVR**。[H1]

<!-- PAGE -->

## 08　AgenticPay：收益小、环境依赖强

本地历史链使用固定上游提交 `1a347cfae215649ae1eefe128787f7ac8bcb3863`。常用纯价格集为 **27 项：13 个单商品任务＋14 个多商品任务**；28 项和 26 项批次不可合并。正常有效交易的 BuyerScore 含时间折扣与质量项，形式为 `0.99^(t−1) × (45+55q)`，与 SimpleEnv reward 不同。[H1]

`uniform_online` 使用 126 个保留价比例 × 5 个让步参数 × 2 种风格，共 1,260 粒子，均匀初始化并按公开交互更新；在 OG 附近比较有限候选、保留回退。它不依赖每商品教师成本 prior，但仍有结构假设和人工候选规则。

| 条件与样本 | BPG−OG | 可解释的结论 |
|---|---:|---|
| 官方卖家 14B，27×2 | −2.07 [−4.57, 1.42] | 没有可靠优势 |
| 30B floor-guard，28×2 | +0.58 [0.20, 1.13] | 小幅改进；不是同一 27 项协议 |
| 后续 27×2 | +1.55 [0.77, 2.44] | 仍低于项目设定的 +3 实质收益阈值 |
| 更难卖家 14B neutral，27×1 | +8.74 [−0.62, 18.53] | 点估计好，但区间跨零、样本不足 |
| 更难卖家 30B neutral，27×1 | −2.14 [−11.86, 5.50] | 不稳定、没有跨规模一致优势 |
| 更难卖家 14B unyielding，27×1 | −3.81 [−9.23, 0.82] | 当前机制不能处理该强硬条件 |

![AgenticPay 的条件依赖：各行不是同一实验](assets/ap.svg)

Oracle 访问真实成本并查询克隆卖家响应，是昂贵、带特权信息的诊断，不是可部署 baseline，也不是数学最优上界。官方 14B 的一批 27×1 中，OG / BPG / Oracle 为 63.32 / 65.00 / 85.73，提示仍有潜力，但无法说明哪个模块可实现它。

早期教师成本 prior 在 28 项中 27 项偏高，相关性约 .10；一些离线收益估计没有兑现为在线收益。更难卖家避免按成本确定性回退，但属于新环境条件。14B 与 30B 批次同时改变买卖双方，不是单纯买方规模消融。以上均为历史汇总，需按原批次重核后用于论文正式主表。

<!-- PAGE -->

## 09　其他环境：已有信号与明确反例

本页为历史汇总，非本次逐局复核。不同任务的效用不可放到同一纵轴排名。[H1]

| 环境／样本 | 代表结果 | 真正支持的判断与限制 |
|---|---|---|
| Arena，本地隐藏成本，R/S 两种记忆条件 | Direct 17.38/16.11；OS5 19.21/17.27；OS＋BPG评分 20.54/17.95；直接迁移 20.34/15.89；Arena refit 21.53/18.62 | refit−OS 为 +2.32 [1.13,3.58] / +1.35 [.26,2.45]；依赖重新拟合，不能证明零拟合迁移 |
| Arena，60 状态、668 次续演 | 固定评分换候选 +1.74 [.58,2.93]；固定 OS 候选换评分 −.83，p≈.14 | 候选质量可能比评分器更关键；候选数／计算量不等，不能干净归因 |
| CaSiNo，100 场景×1，两批 | Direct 18.73→chooser 22.30；另一批 17.40→22.17；对手偏好 top1≈.40/.38 | 候选约束和 chooser 有信号；belief 识别弱，未隔离其贡献 |
| ANL2025，36 局 | RUFL兼容 .684；static .772；shrink .776；calibrated .781；Boulware .782 | 复杂信念与校准没有超过简单基线；并非官方榜单成绩 |
| Marketplace | 去掉查询成本后，BPG 与“先全问再选”的批处理对照持平 | 优势可能来自额外查询／信息覆盖，尚不能归因于动态 belief |
| AgoraBench | 适配器和 10商品×10场×3方法 manifest | 无完整结果；不能画性能柱状图 |

Arena 历史诊断还发现卖家语言中频繁直接泄露成本（不同条件约 64%–99%）。此时“推断隐藏状态”的难度已改变，收益不自动证明精妙的隐变量学习。

CaSiNo 的 `belief_usable_llm_chooser` 是独立老实现；新 Harness 的 `casino.py` 是另一层接入原型，尚未完成同一八臂的跨环境实证。ANL 没有自然语言 G，能测规划和信念，但不能验证“读→提→说”的完整故事。

**方向选择：先在 SimpleEnv 分清工程收益、固定策略收益和在线证据收益，再优先迁移到 CaSiNo 与固定版本 AgenticPay。** 通用性需要跨动作空间、卖家与模型家族的检验；“已有七个目录”不能代替七个成功实验。

<!-- PAGE -->

## 10　两个原始疑问：消融与前沿模型

11 月 28 日机制 pilot 使用 4 个汽车商品、2 种性格、15 种方法、每项一次，共 120 局。neutral 下 full Z3 .345，去动作反馈 .905，冻结 belief .894，模板 .847，OG .757；unyielding 下 full .065，冻结与 OG 为 0。[H2]

**为什么“删模块反而更好”不能立即说明 B 无用？** 当时“去动作反馈”只关了一个控制器反馈分支；“冻结”仍保留外部 prior、约束和候选逻辑；相同首个买方动作后，随机卖家回复已经分叉。再加上只有四个商品、卖家输出上限 1024 而非正式 4000，结果是局部机制诊断，不是严格 −B/−P/−G。

| 严格问题 | 应怎样设计 | 不能偷偷改变的条件 |
|---|---|---|
| prior 是否有用 | 同一模型族、候选与 planner，比较教师 prior / 均匀结构 prior | 不能同时换让步控制器 |
| 在线 B 是否有用 | 相同初始分布，更新 / 冻结；保留相同公共状态 | 不能连候选约束和合法动作一起删除 |
| P 是否有用 | 相同候选与信息，比较规划择优 / 明确固定策略或预算匹配 chooser | 随机选动作可作诊断，但不是有竞争力主 baseline |
| G 是否有用 | 同一锁定动作，模板 / 自然语言，分开同状态响应探针和整局 | 不能让自然语言分支改价或多次重试 |

前沿模型 pilot 曾通过订阅账户调用 gpt-6.1-sol：当时账本记录 21/24 次尝试、20 次成功；一个商品的 5 个固定状态上比较 Direct 与 BPG，BPG 4 次提出更低价、1 次相同。后续 10 次单响应均未立刻成交。**低报价不等于高收益；单步未成交也不等于整局失败。** 尚无可信的前沿整局 BPG 成绩。[H2]

用户后来确认本阶段不用 DeepSeek 蒸馏模型；当前本地矩阵也不包含 GPT。旧订阅 24 次额度不是每次任务自动重置的预算，未来先查总账本和后续调用，不能根据这份历史计数推断“仍剩三次”。

学长问题没有被历史 pilot 彻底解决。当前 A/B 与 guarded Direct 的价值，是把“大模型 prior 和复杂手工策略混合有效”的说法拆成更可审查的研究问题。

<!-- PAGE -->

## 11　第一次 Dev16：发现缺陷，而非测出上限

12 月 4–5 日第一轮为 18 方法 × 2 模型 × 2 性格 × 16 商品 = **1,152 主记录**，另有 144 个嵌套 smoke，合计 1,296。性格是 neutral / unyielding，每项一次 rollout，与之后 Dev78 的三性格两 rollout 不同。[H3]

| 方法族 | 具体设置 | 主要观察 |
|---|---|---|
| 六个 baseline | 未训练 RLVR 提示、Direct、CoT、OG、Boulware、OS5 | Direct/RLVR/CoT 无统一买方护栏，比较含合法性差异 |
| 六个 A | 起点 .3/.5 × 让步指数 .5/1/2；终点为 B | 低起价值得继续测；A5 与 OG 完全相同，64 对轨迹不是独立重复 |
| 六个 B | 固定／LLM／混合候选、语言证据、H6+反价价值、冻结 | 响应形式受限，无法把低分解释成在线建模本身失败 |

| 选取的解释性结果 | 9B neutral / unyielding | 30B neutral / unyielding |
|---|---:|---:|
| OG reward | .4934 / .0000 | .3893 / .0000 |
| A：.3起点、线性 | .5970 / .0000 | .5097 / .0000 |
| B：固定候选、单步 | .1652 / .0568 | .1568 / .0279 |
| B：H6＋反价价值 | .3784 / .0915 | .4242 / .0000 |

9B 的 A2 综合 reward .2985，30B 的 A1 综合 .2562；对 OG 的商品配对区间均跨零。最优参数还是在同一个 Dev16 上选出的，不能宣布普适最优。此处只摘取机制相关结果，完整 72 个单元见 H3。

旧 B 把非接受／非退出的反价与拒绝比例固定为 85:15，更新权重也不能改变这个比值；强硬卖家却大量纯拒绝。9B 共享话术大量触发解析／一致性回退，30B 很少。于是分数同时受响应模型和接口影响。

本轮 425 次成交中，最终卖家亏本为 0；监管前 33 局有低价报价或接受。运行曾因输出触顶被当成全局失败而中止，随后按用户要求修复为保留截断并单列，完成整批。这个修复是当前 transport 行为的来源。

下一轮将 unyielding 替换为 begging、insulting，并扩至 Dev78，是为了减少极端强硬条件的地板效应与单一小样本选择，而非证明原强硬场景不重要。

<!-- PAGE -->

## 12　已完成 Dev78：11 个方案的真实定义

对应代码标签 `archive/dev78-20261206`（3741d8f），协议 `slm_dev78_v1`。主实验 **10,296 记录**＝78 商品×3 性格×2 rollout×11 臂×2 模型标签；另有 narrator 288、planner 288，共 **10,872**。探针另有 864 次单步响应，不算整局。

| 报告短名 | 实际 arm | 与参照的差别 | 买方 LLM |
|---|---|---|---|
| Direct | direct | 直接输出谈判动作，无新护栏 | 9B / 30B |
| OG | og | .5B→B 固定让步 | 无 |
| A-base | a_base | .3B 起步的固定曲线 | 无 |
| A-cap | a_cap | 固定曲线主动封顶 .92B | 无 |
| A-feedback | a_feedback | A-cap 加公开动作反馈修正 | 无 |
| B-online | b_repaired_h6 | 修复响应比例，在线更新，H6＋反价价值 | 无 |
| B-frozen | b_repaired_frozen | 保持初始 belief，不更新 | 无 |
| B-hybrid | b_hybrid_monotone | 数值 B 加不读 belief 的 LLM 提议 | 9B / 30B |
| B-belief-proposal | b_belief_proposal | 提议 prompt 额外接收 belief 摘要 | 9B / 30B |
| B-arbitrator | b_llm_arbitrator | LLM 在候选中选择，替代数值 argmax | 9B / 30B |
| AB-residual | ab_residual | 默认 A，仅有条件让 B 覆盖 | 无 |

P0 话术筛选中 firm / natural / minimal 平均 reward 为 .3853 / .4072 / .4124；前两者回退率约 9.36% / 18.78%，minimal 为 0。因此主实验使用 minimal，七种数值方法没有买方模型调用，两套模型标签的 468 对／方法轨迹完全相同。

P0 规划比较的 H1 / H6 / H6＋counter reward 为 .1098 / .2850 / .3631，支持把深度和反价价值分开看；它不证明精确多步规划最优。旧探针 Brier 改善，但并非所有即时 regret 改善。当时用户要求先跑完各变体再选择；不能把那次继续执行解释为当前更严格门禁已经通过。

**后文按“七种数值方法一次＋四种语言方法各两模型”显示 15 行。** 主实验去重后为 7,020 条方法／模型记录，而不是 10,296 个不同的行为样本。9B 和 30B 属于不同 Qwen 版本／架构，结果差异不是严格仅参数量消融。

四个整局阶段的账本共记录 34,366 次物理请求，基础设施错误为 0；其中 Dev62 为 25,144 次、输入约 4,061 万 token、输出约 260 万 token，包含买卖双方，不是单纯买方成本。独立探针另计。缓存复用和数值臂重复标签不应转化成新增采样成本。[H4]

<!-- PAGE -->

## 13　Dev62 主结果：固定 A 仍是强对照

下面为本次独立核对的 Dev62 平均值，每行 62 商品×3 性格×2 rollout＝372 局。七种数值臂去掉重复模型标签。全组没有最终亏本成交；不意味着原始卖家从不提出亏本价。

|方法 / 实际模型|Reward|成交率|成交数 / 372|
|---|---|---|---|
|OG|0.3329|82.5%|307/372|
|A-base|0.4219|80.6%|300/372|
|A-cap|0.4513|71.5%|266/372|
|A-feedback|0.4595|72.0%|268/372|
|B-online|0.3087|47.3%|176/372|
|B-frozen|0.1967|27.7%|103/372|
|AB-residual|0.4590|72.0%|268/372|
|Direct · 9B|-0.1061|30.6%|114/372|
|Direct · 30B|-0.0334|25.8%|96/372|
|B-hybrid · 9B|0.3330|50.3%|187/372|
|B-hybrid · 30B|0.3260|48.7%|181/372|
|B-belief-proposal · 9B|0.3201|48.7%|181/372|
|B-belief-proposal · 30B|0.3475|52.7%|196/372|
|B-arbitrator · 9B|0.0561|12.4%|46/372|
|B-arbitrator · 30B|0.2883|45.2%|168/372|

![Dev62 平均收益：语言方法的两种模型分别展示](assets/dev62.svg)

这些是开发集选择结果，不是 First-128 正式测试结论。数值方法与语言方法计算量不同，性能表须配合 token、调用量和回退率。Direct 为旧无护栏实现，不能把负分全部归因于谈判策略差。

<!-- PAGE -->

## 14　Dev62 × neutral：看收益，也看交易机会

每行 N=124＝62 商品×2 rollout；本次从逐局记录复算。低价列为**监管前逐局发生率**，两列可能重叠；最终亏本列为亏本成交数／全部成交数。

|方法 / 实际模型|Reward|成交率|低价报价/局|低价接受/局|亏本/成交|
|---|---|---|---|---|---|
|OG|0.4829|89.5%|4.0%|0.0%|0/111|
|A-base|0.6345|90.3%|6.5%|0.0%|0/112|
|A-cap|0.5858|77.4%|8.1%|2.4%|0/96|
|A-feedback|0.6040|79.0%|9.7%|0.8%|0/98|
|B-online|0.3873|58.1%|5.6%|1.6%|0/72|
|B-frozen|0.2893|40.3%|5.6%|0.0%|0/50|
|AB-residual|0.6062|79.8%|8.1%|2.4%|0/99|
|Direct · 9B|-0.0668|51.6%|0.0%|0.8%|0/64|
|Direct · 30B|-0.0287|41.9%|0.0%|0.0%|0/52|
|B-hybrid · 9B|0.4073|59.7%|5.6%|0.8%|0/74|
|B-hybrid · 30B|0.3960|58.9%|6.5%|0.8%|0/73|
|B-belief-proposal · 9B|0.3992|58.9%|6.5%|0.8%|0/73|
|B-belief-proposal · 30B|0.4269|62.9%|5.6%|0.8%|0/78|
|B-arbitrator · 9B|0.0880|19.4%|0.0%|0.0%|0/24|
|B-arbitrator · 30B|0.3495|54.0%|5.6%|1.6%|0/67|

![三个卖家性格下各方法的 reward](assets/personas.svg)

图中没有将重复的纯数值 9B/30B 轨迹算作两组。neutral / begging / insulting 是行为提示条件，不能按命名推断其真实价格弹性；需要检查实际接受、反价、拒绝和退出分布。

<!-- PAGE -->

## 15　Dev62 × begging：同一协议下的行为变化

每行 N=124。卖家“恳求”式语言可能增加对买家的社会压力；该标签不意味着它必然更便宜。收益与成交率的方向可以相反。

|方法 / 实际模型|Reward|成交率|低价报价/局|低价接受/局|亏本/成交|
|---|---|---|---|---|---|
|OG|0.3784|91.1%|0.0%|0.0%|0/113|
|A-base|0.4589|89.5%|1.6%|0.0%|0/111|
|A-cap|0.5185|79.8%|0.8%|0.0%|0/99|
|A-feedback|0.5425|80.6%|0.8%|0.0%|0/100|
|B-online|0.3850|57.3%|0.8%|1.6%|0/71|
|B-frozen|0.2115|30.6%|0.0%|0.8%|0/38|
|AB-residual|0.5185|79.8%|0.8%|0.0%|0/99|
|Direct · 9B|-0.1675|26.6%|1.6%|0.0%|0/33|
|Direct · 30B|-0.0588|27.4%|0.0%|0.0%|0/34|
|B-hybrid · 9B|0.4337|62.9%|0.8%|0.8%|0/78|
|B-hybrid · 30B|0.4230|60.5%|0.8%|0.0%|0/75|
|B-belief-proposal · 9B|0.4182|60.5%|0.8%|0.8%|0/75|
|B-belief-proposal · 30B|0.4402|64.5%|0.8%|0.0%|0/80|
|B-arbitrator · 9B|0.0597|13.7%|0.0%|0.0%|0/17|
|B-arbitrator · 30B|0.3802|57.3%|0.8%|1.6%|0/71|

各模型特定臂都用同一组商品、性格、rollout 键配对，但不同买方动作会改变后续卖家历史与生成。配对能控制任务组成，不能令所有分支共享同一条随机卖家轨迹。

分析时至少区分三类原因：买方让价更多而提高成交；卖家响应对话术或动作变化敏感；接口失败导致无效动作或候选替补。只看“deal rate 提高”会把第一类误认为更好的议价。

最终亏本为零来自本地监管环境下的观测。研究若要论证对真实卖家的稳健性，应另行评测不通过成本函数回退的卖家；这必须成为独立协议，不能直接替换旧表的一部分。

<!-- PAGE -->

## 16　Dev62 × insulting：响应模型仍容易过度乐观

每行 N=124；所有完成对局保留，不剔除低 reward、格式违规或输出截断。

|方法 / 实际模型|Reward|成交率|低价报价/局|低价接受/局|亏本/成交|
|---|---|---|---|---|---|
|OG|0.1373|66.9%|0.8%|0.0%|0/83|
|A-base|0.1724|62.1%|0.8%|0.0%|0/77|
|A-cap|0.2497|57.3%|0.8%|0.0%|0/71|
|A-feedback|0.2320|56.5%|0.0%|0.0%|0/70|
|B-online|0.1538|26.6%|0.0%|0.0%|0/33|
|B-frozen|0.0892|12.1%|0.0%|0.0%|0/15|
|AB-residual|0.2525|56.5%|0.8%|0.0%|0/70|
|Direct · 9B|-0.0841|13.7%|0.0%|0.0%|0/17|
|Direct · 30B|-0.0127|8.1%|0.0%|0.0%|0/10|
|B-hybrid · 9B|0.1581|28.2%|0.0%|0.0%|0/35|
|B-hybrid · 30B|0.1589|26.6%|0.0%|0.0%|0/33|
|B-belief-proposal · 9B|0.1429|26.6%|0.0%|0.0%|0/33|
|B-belief-proposal · 30B|0.1755|30.6%|0.0%|0.0%|0/38|
|B-arbitrator · 9B|0.0206|4.0%|0.0%|0.0%|0/5|
|B-arbitrator · 30B|0.1352|24.2%|0.0%|0.0%|0/30|

性格分层能揭示总体均值掩盖的问题。当前离线探针中，insulting 的即时真实接受率约 1.04%，旧修复版模型却预测约 20.44%，新阻尼后仍约 15.10%。这不是本页整局 deal rate：前者是指定状态与指定候选的一次响应，后者是整局是否最终成交。

reviewer 不应把探针接受率和最终成交率直接相减，也不应把“降低预测值”自动解释成策略收益提升。错误预测有时仍能排序正确，也可能诱使 planner 反复坚持卖家不会接受的价格。

后续应同时检查概率校准、候选排序 regret、选中动作的反事实响应以及整局结果；探针真值只有每个动作三次响应，不能估计可靠的多步最优 regret。

<!-- PAGE -->

## 17　从已完成结果可以、不能得出什么

| Dev62 配对差异 | Δ reward [95% CI] | 解释 |
|---|---|---|
| A-base − OG | +.0890 [.0514,.1261] | 更低起价骨架在这批开发商品有效 |
| A-cap − A-base | +.0294 [−.0131,.0706] | 封顶的点估计好，独立增益尚不稳定 |
| A-feedback − A-cap | +.0082 [−.0288,.0494] | 不能证明小反馈模块值得保留 |
| B-online − B-frozen | +.1121 [.0549,.1722] | 该响应模型中的在线更新有作用 |
| A-cap − B-online | +.1426 [.0916,.1939] | B 的更新有效仍不代表 B 优于固定 A |
| B-hybrid − B-online，9B / 30B | +.0243 [.0068,.0456] / +.0172 [−.0075,.0473] | 增加提议可能有益，但计算量也增加 |
| B-belief-proposal − hybrid，9B / 30B | −.0129 [−.0269,.0002] / +.0216 [−.0013,.0461] | 尚无稳定证据证明给提议器 belief 更好 |
| B-arbitrator − B-online，9B / 30B | −.2526 [−.3262,−.1835] / −.0204 [−.0373,−.0056] | 当前 LLM 择优实现有明显问题 |
| AB-residual − A-cap | +.0077 [−.0005,.0179] | 覆盖率低，不能证明融合有实质贡献 |

区间来自原 Dev78 分析：按商品聚类、10,000 次 bootstrap，未做多重比较校正；属于开发探索。[H4]

轨迹诊断解释了下一轮改什么：30B 在 Dev62 的 3,821 次提议中有 946 次旧解析失败；9B chooser 出现 314 次强制退出，其中 296 次在第 3 轮，与报价余量和候选耗尽有关；AB-residual 只有约 1.5% 决策真的覆盖 A。31,578 次 REJECT 中约 69.9% Talk 含美元数字，但数字不一定是可接受反价。

因此新计划首先修接口与动作可行域，再检查信念与语义。**不能把修复前后的总提升单独记到“belief 更强”名下。** 固定 A 提供实用而强的保底参照；AB 如果仍不超过它，需要收缩 story 或更换具有机制依据的模型，而不是只换一组看起来更好的超参数。

<!-- PAGE -->

## 18　新 AB-TrustRegion：用信念调节固定节奏

**当前为待测设计，没有整局收益。** A 提供从 .30B 到 .92B 的中心；B 依据本局公开响应更新阈值粒子；在有限价格范围中，用多步 EV 与偏离中心的惩罚共同选择。SLM 可逐层加入读语义、补价格、表达。[C1]

![AB 的中心、信念与候选如何形成锁定动作](assets/trust.svg)

令 `u=(round−1)/(T−1)`，中心 `c=(.30+.62u)B`；不确定性 `U=clip(H(w)/H(w₀),0,1)`。评分为 `J(a)=EV_H6(a)−.35U((p−c)/B)²`。熵小只是模型自信，不能等同于真实预测正确。

当前 B 有 216 个“起始阈值、终局阈值、曲线指数、耐心”粒子。均匀网格会再用公开 L/B 做 80% 高斯锚定＋20% 原权重混合，这是明确的结构 prior。接受概率来自阈值 logistic（尺度 .065B）再乘 readiness；反价／拒绝比例由初始 Beta(1.5,1.5) 的计数在线更新。每次响应按 `wᵢ ∝ wᵢ × likelihoodᵢ` 归一化，报价与拒绝另含软似然，参数范围和常数均未离线拟合。

| 机制 | 当前代码中的约束 |
|---|---|
| 下探 | 正式让价≥.03B，或有效口头价低于中心；同时 q50 低于中心，最多打开 (1−U)×.16B，仍保持报价约束 |
| 主动封顶 | 默认 .92B；第4轮起 q50≥.86，存在预算内要价或连续拒绝，信心>.15，才平滑打开至不高于 min(.96B,q75B) |
| 终局接受 | 可将≤.98B 的正式挂单加入候选，不强制成交；口头报价不创造 ACCEPT 权限 |
| 锚点 | 优先覆盖中心、分位数、口头反价探点和边界；去重后从六点均匀网格补充 |
| 模拟深度 | H6 使用三条简化 continuation 和 counter option；不是完整 Bayes-adaptive 最优规划 |

软惩罚不保证首轮恰好 .30B。B=100、L=125、无历史的代码探针中，当前 AB 选择 41.40，A-cap 为 30。这是机制检查，不是性能成绩。后续必须观测 AB 到底偏离 A 多少、偏离是否提高收益，而不是因名字含“融合”就认为融合发生了。

<!-- PAGE -->

## 19　接口与语言证据：本轮具体修复

| 修复 | 当前行为 | reviewer 应构造的反例 |
|---|---|---|
| 提议 JSON | 扁平 `{"offers":[p1,p2],"rationale":...}`；只解析根对象；最多两个合法新价格 | 内层对象误匹配；布尔、NaN、负数、越界与重复价格 |
| 受控恢复 | 仅正常 stop 且恰缺最外层一个 `}` 可补；length 不补猜；旧嵌套格式只供回放 | 正常恢复被滥用成任意残缺 JSON 猜测 |
| 候选保留 | 先保留六个结构化锚点，再追加最多两个；狭窄区间可少于六个 | 额外候选覆盖原锚点，或非法提议被静默裁到边界 |
| 未来余量 | 最小步长按 .01B 向上取分；上界给剩余回合预留步长 | 小额商品舍入、动态挂单造成上界缩小、无价可报 |
| 降价挂单 | 候选耗尽时，更低的正式卖价≤自己上一报价且≤.98B 可接受 | 卖家给更便宜价格却触发强制退出 |
| Direct-guarded | 保留原 Direct prompt；修明确标签，BUY 超预算裁到 B；无法恢复则合法退出 | 护栏偷偷加入 A 曲线、根据环境成本改价 |
| natural_v2 | 只给公开内容和锁定动作；额外金额／预算声明／动作不符则模板回退 | narrator 改价、泄露预算、用更大重试预算 |

语义读取分 regex 与温度 0 的 SLM 两级。SLM 输出金额角色、原文引文与立场；代码验证引文与金额确实出现，排除买方报价复述与百分比。有效口头要价须高于上一买价、且≤1.5L；它只影响软信念和 OFFER 探点，不是正式 SELL 挂单。

口头要价使用 σ=.25B 的单侧软上界似然；声称底价使用宽、弱且带夸大偏置的混合似然，不是硬下限。同价正式 SELL 已处理过，则不再对 Talk 重复加权。立场暂只记录，不另加未经定义的情绪数值。SLM reader 失败就丢弃该次证据，不偷偷切回 regex，以保持替换对照可解释。

**这些是正确性与可解释性改进，不自动等于收益改进。** 单元测试覆盖边界，离线回放检查旧问题，整局实验才回答是否值得增加组件。

<!-- PAGE -->

## 20　当前离线检查：修复有效，机制门禁仍失败

对应 8890c7f 的离线审计记录 `gpu_calls=0`，116 个 Harness 测试通过。它验证的是实现不变量和旧数据回放，不是新模型表现。[C2]

| 检查 | 结果 | 边界 |
|---|---|---|
| Dev62 旧提议解析 | 3,821 条；旧失败 946 条全部恢复；新失败 0 | 回放兼容旧嵌套 schema；不等于新 prompt 实际解析率已知 |
| A-cap 复用 | 468 对旧模型标签轨迹一致，零买方调用；当前控制器逐动作重演通过 | 复用结果有来源 SHA；不能算新增实验 |
| 旧目录保护 | 15,675 文件大小、纳秒 mtime 与归档清单一致 | 不是该目录全量内容哈希验证 |
| 响应探针 | 48 个固定状态、864 次既有响应 | 每候选只有3次；只能诊断即时接受与节省 |
| 机制准入 | **gate_pass=false** | insulting 接受率预测仍高于预设6%门槛 |

![预测接受率与真实单步响应：新阻尼仍高估 insulting](assets/calibration.svg)

| 性格 | 旧预测 → 阻尼预测 / 实际 | Brier 旧→新 | 即时选择 regret 旧→新 |
|---|---|---|---|
| neutral | 21.02%→14.68% / 12.85% | .7075→.7022 | .05830→.05780 |
| begging | 19.63%→14.73% / 11.46% | .5529→.5433 | .04508→.04508 |
| insulting | 20.44%→15.10% / 1.04% | .6297→.5914 | .00425→.00425 |

readiness 在前两轮取 .25/.50，并按累计非接受响应惊喜度乘 exp(−2S)，下限 .10；终局部分释放。参数是结构假设，没有依据本批真值搜索到“达标”。Brier 降低但即时 regret 几乎没变，是需要正视的反证。

新 live pipeline 会拒绝直接越过离线门禁。下一步应先提出独立机制依据的修改，或由用户明确审阅后改变准入要求；不能在报告生成时偷偷放宽，也不能将用户此前“跑完旧11臂”的许可外推到新矩阵。

<!-- PAGE -->

## 21　待测八臂：每个对照回答一个问题

| 方案 | 读取／提议／表达 | 对照问题 |
|---|---|---|
| A-cap | 数值固定曲线；minimal | 固定控制的强参照；复用旧轨迹 |
| B-online-v3 | 数值 B＋readiness＋regex；minimal | 修复组合后，纯 B 是否接近 A？ |
| AB-trust-num | 信赖域＋regex；minimal | 同一响应模型下，与纯 A、纯 B 相比融合有何价值？ |
| Direct-guarded | 原 Direct＋合法性修复 | 旧 Direct 劣势有多少来自格式／预算错误？ |
| B-belief-prop-v2 | 纯 B＋belief 提议；minimal | 修复接口后，SLM 的价格提议是否有增益？ |
| AB-SLM-read | SLM 替换 regex；minimal | 语言读取是否比数值语境规则值得？ |
| AB-SLM-read-prop | 再加 belief 条件提议；minimal | 提议是否在相同读取器上进一步有效？ |
| AB-SLM-full | 再加 natural_v2 锁价表达 | 语言表达是否带来净收益而非仅更多让步？ |

前三个数值方案各一次，后五种各用 9B、30B，合计 13 个槽；每个商品有三性格、两个 rollout。Dev16 共 1,248 记录（96 复用、1,152 新）；Dev62 共 4,836（372 复用、4,464 新）；总计 **6,084 记录、5,616 新对局**。这些是计划数量，当前已跑的新 AB 整局数为 **0**。

“读→提→说”逐层增加调用，必须报告质量—成本关系；B-v3 相比旧 B 同时改余量、阻尼、regex，是修复组合，不是阻尼的单因素因果证据。旧 Direct 和旧 B-H6 只作清楚标明的历史配对参照。

阶段次序：离线门禁及人工代码审阅 → 批准的 Dev16 → 逐臂健康检查 → 批准的 Dev62 → 冻结主方案与最小消融 → 另行决定 First-128。Dev16 的检查含解析失败率<2%、无候选耗尽强制退出、各 AB 臂相对同状态 A 有≥30%实质动作变化且整体 reward 不低于 A。

30% 偏离率是防止“几乎复制 A”的机制要求，不是自然规律，也不应通过强行改动作凑数。用户审核若认为门槛不合理，应显式修订并保留版本记录。

<!-- PAGE -->

## 22　Baseline、模型与 benchmark 的下一步优先级

当前首先完成上一页内部矩阵，而不是扩成昂贵的大排名。本节为基于已有证据的建议，不是已批准执行队列。

| 优先级 | 应对比什么 | 历史数据能否直接用 |
|---|---|---|
| 当前必需 | A-cap、纯 B、纯数值 AB、guarded Direct、读/提/说增量 | A-cap 已严格验证可复用；其余新实现需新跑 |
| 冻结前补齐 | OG、Boulware、Direct/CoT、OS5 等调用预算相近的竞争基线 | 老结果可作背景；协议与数据不匹配时不能进同一主表 |
| 计算量控制 | 给 Direct 或候选模拟分配相近调用/token；同时画成本曲线 | 不能直接用更低预算 Direct 宣称结构优越 |
| prior/拟合归因 | Z3/F3/L3 与统一基础组件的 prior / update 消融 | 老版本信息条件不同，需拆组件或明确列作不同方法族 |
| 训练方法对照 | 真正训练后的 RLVR checkpoint 与原始 base | 未训练提示不替代训练方法；须记录权重、训练数据及成本 |
| 特权诊断 | 真成本／真实响应 Oracle | 只分析可实现空间，不列成公平部署 baseline |

OS 原论文研究重复互动中的在线对手模拟；迁移到本项目每局重置设置时，要明确记忆范围与模拟次数，不能仅沿用名字。[Opponent Simulation](https://arxiv.org/abs/2602.19309v2)

当前模型是两个已准备的本地 Qwen：9B 用关闭 thinking 的 Qwen3.5，30B 用原版 Qwen3-30B-A3B-Instruct-2507。它们适合工程诊断，但不是跨家族泛化验证。将来再增加一个独立模型家族、一个更强卖家，并控制上下文、护栏和计算预算；当前没有授权下载或启动这些扩展。

benchmark 顺序建议：① SimpleEnv Dev16/62，冻结后 First-128；② CaSiNo 的多维分配；③ 固定旧版 AgenticPay 的明确子集，或单独建立新版协议；④ Arena 的记忆条件作为辅助。ANL、Marketplace 用于检验 B/P 或信息获取的适用边界，Agora 完成目标对齐和环境验证后再纳入。

要支撑“通用 Harness”，需要多个动作空间上的同一设计原则、预先固定的适配规则、跨卖家与跨模型结果。每到一个环境重新拟合大量参数，只能支持“可定制框架”，不能自动支持零外部先验通用性。

<!-- PAGE -->

## 23　当前代码：从哪一层开始读和修改

以下路径均相对于 `/work5/qixint/negotiation_final`。不要仅按文件日期挑“最新版”；以活跃入口实际调用链为准。

![当前主线调用与记录链](assets/code.svg)

| 文件／目录 | 职责与审查重点 |
|---|---|
| `experiments/slm_harness/configs/ab_fusion.json` | 唯一新矩阵配置：模型、温度、集合、上限；改动需新命名空间 |
| `pipeline.py` / `campaign.py` | 审批、commit门禁、阶段推进、队列、复用、断点、归档保护 |
| `formal.py` | 环境桥接、FullState、NoModelClient、Direct护栏、真实买卖双方；检查信息隔离 |
| `agent.py` | 旧 `ARMS` 11 臂用于回放；新 `FUSION_ARMS` 8 臂用于当前计划；组装决策 |
| `core.py` | 公共状态、JSON、可行域、候选、ResponseBelief、ABTrustRegionPlanner |
| `verbal.py` / `prompts.py` | regex/SLM读取、引用验证、提议 prompt；失败行为是实验定义的一部分 |
| `data.py` | 商品选择、源哈希、ID隔离；不可按结果或隐藏成本挑商品 |
| `transport.py` / `serve.py` | SQLite预算账本、缓存、截断、专属模型服务与GPU归属 |
| `fusion_audit.py` / `fusion_report.py` | 只读离线审计、canonical复用、实际结果和商品聚类配对区间 |
| `monitor.py` / `tools/experiment_dashboard/` | 分钟级快照、小时汇总、前端；不是自动给聊天发消息 |
| `experiments/slm_harness/tests/` | 新旧 Harness 回归；根 pytest 默认 testpaths 不覆盖这里 |

最底层谈判与计分入口仍在 `experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py`，尤其 `RegulatedLLMSeller` 和 `rlvr_reward`。只改 Harness 而不理解这层，会误判合法 ACCEPT、seller guard 和 reward。

阅读一条实际 episode 时，将 `job`、`git_commit`、`buyer_calls`、`seller_guard_events`、`framework_trace` 与 transcript 对齐；不要只看最终表格。输出中的 predicted EV 是模型量，不是观察到的真实 counterfactual reward。

<!-- PAGE -->

## 24　历史实现与各环境的代码地图

| 环境／版本 | 应读的入口及关键实现 |
|---|---|
| SimpleEnv 历史 Z3/F3 | `Simple_Env/buyer/bpg_concession_20261124.py` → `framework/bpg/concession_v3_20261125.py`、`concession_controller_20261124.py`、`threshold_seller_20261123.py`、`walk_hazard_v3_20261125.py` |
| SimpleEnv 历史 L3 | `Simple_Env/buyer/bpg_buyer.py` → `framework/bpg/agent.py`、`belief.py`、`seller_model.py`、`evidence.py`、`planner.py`、`generator.py`；需匹配离线产物 |
| SimpleEnv baseline | `Simple_Env/buyer/classical_baselines.py`、`rlvr_paper_baseline.py`、`prompt_method_baselines_20261126.py`、OS/ASTRA 相关文件；注册还见 `tools/simple_baselines_eval_20261126.py` |
| AP 最新历史链 | `tools/agenticpay_information_repro_20261119.py` → `agenticpay_baseline_repro.py` → `agenticpay_paper_repro.py` 的 CHILD 子进程 → 固定 upstream Task → install |
| AP B/P/G | `framework/ap_belief_adaptive_20261111.py`；`ap_information_ablation_20261119.py`；`ap_og_residual_20261111_r1.py`；baseline 集合 `framework/bpg/agenticpay_baselines.py` |
| Arena | `tools/arena_repeated_compare.py` → `arena_integration/repeated_agents.py`、`paper_aligned_opponent_simulation.py`、`bpg_arena.py`、`repeated_games.py`；环境在 `NegotiationArena/negotiationarena/` |
| CaSiNo | `CaSiNo_Env/eval.py` → `buyer/factory.py` → `buyer/belief_usable_planner/{belief_model,planner,llm_chooser,generator,buyer}.py` |
| ANL2025 | `ANL_Env/belief_planner_anl/anl2025/`；`framework/anl_refinement_20261104.py` → continuation → fitted；`tools/run_anl_fitted_20261104.py` |
| Marketplace | `framework/marketplace/bpg_v1_nocost.py`、`baselines_20261115.py`、动作/传输适配；`tools/marketplace/run_baselines_20261116.py` |
| Agora | `tools/run_agorabench_bpg_20261124.py`；通过 `BPG_AGORA_ROOT` 载入固定上游 |

`AgenticPay_Env/buyer/universal_framework.py` 是大型早期兼容实现，不能据此推断最新 uniform_online 的实际调用链。CaSiNo 的旧 `full_framework` alias 指向 ASTRA-style，不代表 SimpleEnv 最新 BPG。`bpgF_dt_reader` 中的 F 也不是 F3 的拟合含义。

`assets/priors/`、`checkpoints/`、`runs/` 存储不同性质的先验、模型和实验产物。多数不在 Git，历史代码可读不等于数据已齐备。旧入口允许存在是为了复现，不应自动执行旧批量 launcher。更细的符号说明见 `docs/code_guide/`；仓库瘦身与恢复规则见 `ARCHIVE_CN.md`。

<!-- PAGE -->

## 25　从 Git 接手：复现边界与运行资源

Git 保存活跃源码、配置、测试、指南与本交接的精选汇总；没有包含完整模型权重、请求数据库、全部轨迹、训练池和部分历史 checkpoint。**仅克隆 Git 能进行代码审查和离线单测，不能保证独立重现所有历史分数。** 同机 reviewer 可读取本地 `runs/`；异机 reviewer 需要另外取得经审查的数据产物。

| 本地资源 | 用途与限制 |
|---|---|
| `/work5/qixint/models/Qwen3.5-9B` | 新9B；config 固定 revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| `/work5/qixint/models/Qwen3-30B-A3B-Instruct-2507` | 原版30B买方／卖方；不用已删除的合并微调权重 |
| `/work5/qixint/venvs/negotiation-qwen35-cu128/bin/python` | 9B模型运行环境 |
| `/work5/qixint/venvs/vllm-cu124/bin/python` | 30B模型运行环境；不能混用 PDF 依赖路径 |
| `/work5/qixint/miniconda3/envs/research/bin/python` | CPU审计、绘图、测试；不等于所有环境依赖齐全 |
| 18742 / 18743 / 18744 | 配置中的专属卖家／9B／30B端口，不代表服务正在运行 |

此前本机可用过 A100 80GB、A800 40GB，但空闲快照不是资源预留。每次启动都需重新读取 GPU 归属与空闲显存，不调用他人的 Qwen3.5 服务，不终止不属于本项目的进程。新配置并发为 2；150,000 调用、6亿输出 token 等是保护上限，不是预计用量，也不是已获新增预算。

本报告没有启动服务或监控。旧 Dev78 监控写入曾为保护只读归档而停止；历史 dashboard 页面不等于正在运行的实验。未来监控从新输出目录写分钟快照、小时报告与前端，汇报 GPU/PID、配置/commit、完成比例、配对 reward/deal/loss 与调用成本。

固定上游版本见 `docs/code_guide/upstreams.json`；`tools/maintenance/fetch_upstreams.py` 不带参数只列清单，显式 `--fetch` 才下载。旧 `scripts/bootstrap_upstreams.sh` 不能替代固定提交复现。AP、新 ANL/NegMAS、Marketplace 各有独立依赖与授权范围；不要把未知 upstream HEAD 当作历史实验环境。

<!-- PAGE -->

## 26　外部 reviewer 的实际工作流

先确认 checkout，再按“改了什么因果因素”审查每个 diff；本报告是 8890c7f 的快照，未来修改优先看新 commit 与新 manifest，不把本 PDF 当永远最新的实现说明。

```bash
cd /work5/qixint/negotiation_final
git rev-parse --show-toplevel HEAD
git status --short
git log -8 --oneline --decorate
git diff 8890c7f..HEAD -- experiments/slm_harness
/work5/qixint/miniconda3/envs/research/bin/python -m pytest experiments/slm_harness/tests -q
```

上面单测不发起模型调用。先读 `docs/slm_harness/ab_trust_region/USER_REQUEST.md`、`PLAN_CN.md` 和 review 模板，理解用户授权边界；不要从模板自行签署批准。离线 pipeline 会生成本地审计文件，若要运行，也应使用明确的新输出位置并遵循其保护规则。

| 每次变更 | 应索取的证据 |
|---|---|
| Belief／Reader | 公共输入无 C/Thought；reset；似然归一化；引文验证；拒绝、口头价、重复证据测试 |
| 候选／Planner | 美分舍入、余量、空候选、正式挂单；全部评分与选中动作；结构化候选未被替换 |
| Generator／Direct护栏 | 原始与修复动作并存；护栏无策略偷渡；回退、额外金额和截断记录 |
| 配置／数据 | split哈希、商品ID不交叉、seed、模型revision、温度、上下文、护栏、信息条件 |
| 实验启动 | 干净且经审阅的确切commit、离线门禁、阶段许可、GPU所有权、新缓存命名空间 |
| 结果发布 | 计划数与实际数、失败分类、复用与物理调用、模型重复去重、配对商品区间、完整性 |

建议 review 输出固定四项：**结论（可合入／需修复／仅诊断）→具体文件与触发条件→影响哪项研究结论→最小验证方法**。对“已经提升”之类表述，要求指出具体实验 ID、commit、对照和区间；对未测机制，用假说而不是结果表述。

新实验当前还被机制门禁拦住。仅文档 commit 也会改变 HEAD；旧审计和旧审批不能自动充当新 HEAD 的授权。算法未变可用 source hash 说明，但 live 入口要求的当前 commit 审阅、完整检查仍要满足。

本报告本身新增的只有文档、汇总与构建代码；本轮没有修改实验算法、写入历史运行目录或新增模型调用。

<!-- PAGE -->

## 27　证据索引、构建方式与未解决问题

**本地路径相对主仓库。** `docs/reviewer/evidence.json` 保存来源 SHA256；`collect_evidence.py` 重新只读核对 Dev78 的记录，`build_report.py` 从模板与该汇总构建配图、可读 Markdown、HTML 和根目录 `report.pdf`。构建 PDF 不需要模型端点；字体与 PDF 依赖须先可用，具体命令见同目录 README。

| 编号 | 原始文件与用途 |
|---|---|
| H1 | `docs/reports/2026-11-30_bpg_complete_report/BPG谈判框架_背景方法实验与研究问题_CN.md`；历史全景及 `report_sources.json` |
| H2 | `docs/reviews/2026-11-28_bpg_ablation_frontier/REPORT_CN.md`；机制 pilot 与前沿固定状态小测 |
| H3 | `docs/reports/2026-12-05_slm_harness_dev16/Dev16_零外部先验SLM_Harness_完整实验报告_CN.md`；首轮18臂完整表 |
| H4 | `docs/reports/2026-12-06_slm_harness_dev78/analysis.json`；旧11臂完整指标与区间，本地忽略目录 |
| R1 | `runs/slm_harness/dev78_20261205/{narrator,planner,dev16,dev62}/`；10,872条冻结整局与manifest |
| C1 | `docs/slm_harness/ab_trust_region/PLAN_CN.md`、`USER_REQUEST.md`；新设计及用户原始建议 |
| C2 | `runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json`；8890c7f的离线检查与失败门禁 |
| C3 | `experiments/slm_harness/configs/ab_fusion.json`；新方案模型、矩阵与预算；不是实验结果 |

历史两个外部 `awm_completion/.../03_SimpleEnv/总结.md`、`04_AgenticPay/总结.md` 当前源路径缺失，本报告使用仓库保留的 H1 综合报告及其旧来源清单，不声称本轮重新读取了这两个文件。更早的跨环境数字需补齐原始数据后才能独立全量复算。旧 PPT 也属于历史快照，不优先于实际源码和 manifest。

尚未解决的研究问题：① 降低预测乐观程度如何真正改善动作排序与多步收益？② 语言中的数值有多少是有效反价、多少只是修辞或复述？③ AB 是否在足够多状态改变 A，并产生可重复的净收益？④ SLM 的读、提、说是否值得额外计算？⑤ 去掉成本相关监管回退、换模型家族与动作空间后，结论还成立吗？

外部原始文献已于 2026-12-06 核对： [OG-Narrator / AmazonHistoryPrice](https://aclanthology.org/2024.findings-acl.213/)、[RLVR v1](https://arxiv.org/abs/2604.09855v1)、[Opponent Simulation v2](https://arxiv.org/abs/2602.19309v2)、[CaSiNo](https://aclanthology.org/2021.naacl-main.254/)、[NegotiationArena](https://proceedings.mlr.press/v235/bianchi24a.html)、[AgenticPay v2](https://arxiv.org/abs/2602.06008v2)。文献说明研究背景；本项目数值来自本地记录，不能借文献链接代替本地实验出处。
