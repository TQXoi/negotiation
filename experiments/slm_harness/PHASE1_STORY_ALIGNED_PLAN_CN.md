# 零先验通用参数化 SLM Harness：第一阶段实验计划

> 历史方案：当前执行计划以 [README_CN.md](README_CN.md) 与 configs/dev78.json 为准。2026-12-05 用户要求将主矩阵卖方改为 neutral / begging / insulting，旧文中的 neutral / unyielding 不再是待运行配置。

日期：2026-12-04（北京时间）。状态：**待实施与执行的研究计划，不是已完成实验报告**。本计划优先于旧 `PHASE1_PLAN_CN.md` 的实验排期；现有 JSON 配置仅为实现起点，不能直接视为下表完整实现。

## 0. 本轮用户指定采用 RLVR 对齐协议

2026-12-04 调研 OG-Narrator、RLVR、Stackelberg Speaker、TERMS-Bench 后，确认 AmazonHistoryPrice 没有统一解码协议。参数核查与选择见 [独立参数报告](PARAMETER_PROTOCOL_REPORT_CN.md)。用户明确指定先按 RLVR 设置开展 baseline 与 A/B 测试，因此将其冻结为本轮主协议。此前的短上下文、买方温度 0.7、512/1024 输出限制是工程成本选择，没有实验依据说明它们不改变策略排名，不作为正式架构选择或主表默认协议。现有 compact runner 保留作工程入口；新增 `formal.py` / `campaign.py` 是完整信息协议入口。首批仅执行 baseline smoke/dev16，再执行 A/B smoke/dev16，不表示下文全部扩展已实现。

论文 A.2 Table 6 明确给出：买方温度 1.0、卖方 0.7、max_tokens=4000 per response、6 回合、128×4 rollout；§3.1 的状态包含完整对话历史与详细商品信息，且仅移除传给对方的私有 reasoning。这里的完整历史指完整合法公开对话，不包括对手私有 Thought 或隐藏成本。

正式开发筛选和正式测试均保留既有环境、卖方 prompt/监管器/可见信息、商品描述与完整公开历史，避免只在 compact 协议选出优胜者再迁移。Direct/CoT/OS 等 baseline 保持各自既有原实现；只将新 A/B 的内部决策接入原环境。自有 Harness 可使用结构化内部消息，最终按原有 Talk/Action 外部协议发送。共享 narrator 的对照作为另一个明确的方法变体，不覆盖原 OG/OS 的历史身份。

买方对外生成及 baseline 采用 1.0，卖方 0.7；双方响应上限恢复 4000。B/P 的温度 0 或短 JSON 是 Harness 的内部设计因素，必须显式配置和计入总 token，不改其他方法的生成设置。主实现先保留足够的内部输出上限，靠 schema/prompt 约束短输出，不先用过小硬上限截断；若采用更紧内部上限，另作敏感性/效率配置。多模块 4000/调用也不等于整局与 Direct 同预算，完整记录所有调用。

4000 是生成上限，EOS 后正常结束，并非每次必定生成 4000 token。省算力优先减少方法/商品组合、分阶段推进、缓存合法重复请求、控制并发；不先改变 benchmark 的信息集。完整 prompt 超过服务上下文时应增大上下文或减少并发并重新核查资源，不能偷偷截短公开历史。

与旧结果复用：恢复原协议后，原 OG/OS/提示基线可按数据、模型、prompt、seed、采样、guard、解析器与历史策略逐项核验复用；共享新 narrator 的机制变体仍需新跑。与 RLVR 论文原始数字的严格比较，还需确认 exact split、预算/成本构造、卖方实现和训练权重身份；当前 First-128 可用并不自动等于作者的同一 128 个商品。论文报告值可单列引用，训练后 RLVR 若要作直接本地基线，需要真实 checkpoint 或明确标注的复现模型，不能以未训练 prompt 代替。

参考：[RLVR 论文 §3.1、Appendix A.2/B/C](https://arxiv.org/html/2604.09855v1)。

## 1. 本阶段要回答什么

保留研究主线：**寻找零先验通用参数化 SLM Harness，使中小模型无需微调，在未知卖方面前依靠公开交互稳定决策。** 第一阶段认真探索两类结构的能力边界，不预设哪一类必胜：

- **A：固定参数化让步骨架控制。** 时间曲线负责主决策；公开动作、语义变化、离场风险只能在有限幅度内调整。它应得到充分的曲线与反馈探索，不能拿一个弱化控制器陪跑。
- **B：候选提议 → 在线卖方响应模型 → Planner 择优 → 受控话术。** 分别寻找候选覆盖、响应预测、有限步规划与 LLM 决策头的有效组合。

本阶段的“上限”指**在预先声明的结构族和计算预算内，能稳定获得的最好收益及收益—成本边界**，不是数学最优策略或真实卖方 oracle。允许最终结论为 A 更优、B 只在多议题有效、动作更新优于语义更新，或两者无可辨别差异。

“零先验”在实验中固定为：不读取外部强模型成本分位数、不加载目标环境拟合 checkpoint、不接触卖方隐藏成本/偏好、不微调模型；每局从相同的宽初始响应分布出发，只用本局公开交互更新。参数化结构本身是明确声明的设计假设。开发集用于结构选择，不能把这层开发过程描述成完全没有利用过评测数据。主线不做 Self-SLM 成本预询问；它作为额外初始化对照另列。

## 2. 可用资源与模型

### 当前资源快照

2026-12-04 本次只读查询：GPU 0、2、3 均为 A100 80GB，各占 4 MiB、利用率 0%；GPU 1 占约 68 GB；GPU 4–7 为 A800 40GB，已有约 31–35 GB 占用且繁忙。空闲快照不是预约，启动前重查。

| 角色 | 模型 | 建议 GPU | 用途与状态 |
|---|---|---:|---|
| 固定卖方 | Qwen3-30B-A3B-Instruct-2507，BF16 | 0 | 独立服务；已实际加载与生成验证 |
| 主买方 1 | Qwen3.5-9B，BF16、关闭 thinking | 2 | 专属下载、独立 CUDA 12.8 运行时；已验证 |
| 主买方 2 | Qwen3-30B-A3B-Instruct-2507，BF16 | 3 | 使用已有权重及兼容运行时，另起独立买方进程 |
| 后续跨家族买方 | 本地 Llama-3.1-8B-Instruct | 结构冻结后替换买方卡 | 只测入选结构，非本阶段全矩阵 |
| 前沿参照 | GPT-6.1-Sol 当前订阅账户 | 无本地 GPU | 已验证；原 24 次预算仅剩 2 次，不足以做有效整局对照，不纳入本阶段统计实验 |
| DeepSeek | 暂缓 | — | 按用户决定，不下载蒸馏版，也不将 DeepSeek 列入已就绪模型 |

常态使用三张空闲卡：一卖两买；每种买方最多先开 2 局并发，总计 4 局，同一卖方服务限流。若 GPU 3 已被占用，则退为两卡：卖方常驻，9B 与 30B 买方分波次跑。不要把“全机八卡”写成我们的可用算力。

**启动器现状限制：** `serve.py` 目前是一对买卖服务的共同 owner；不能同时启动两套并让它们各自占 GPU 0。三卡模式需补三角色 supervisor/共享卖方所有权清单与跨 runner 限流。该支持完成前用两卡串行模式；不可接入别人的 endpoint。

已验证的 9B 工程配置为 context 10240、max_num_seqs=4、显存比例 0.60，但这只验证了短请求。正式配置按完整公开 prompt 加 4000 输出余量重新核查上下文和显存，不沿用 8192 输入/1024 输出/512 卖方的 compact 限额。买方外部生成 1.0、卖方 0.7；30B-2507 为 non-thinking，9B 用模板参数 `enable_thinking=false`。内部 B/P 的解码设置明确标为方法因素。先测原协议完整对局吞吐再定并发，不用首次短请求的 70 秒冷启动延迟估计稳态速度。

## 3. Benchmark 与实验集

### 主场：SimpleEnv / AmazonHistoryPrice 项目适配

使用现有 regulated seller、6 个买方回合、budget=0.8 的固定场景。主条件为 `neutral` 与 `unyielding`；`begging`、`insulting` 在结构冻结后只做少量外推检查，不进入每轮结构搜索。

双方保留既有 RLVR 对齐入口的商品公开标题/描述/features、完整公开 Talk/Action 历史及各自合法私有信息；只剥离传给对方的 Thought，不截断为最近 4 条话术。买方不读取卖方成本。保留监管器事件日志，报告不同方法触发守卫的比例。这个版本明确称为项目 regulated-seller 适配，不与原论文未改协议混称。

| 数据池 | 路径/选择 | 用法 |
|---|---|---|
| 802 开发母池 | `Simple_Env/research_splits/amazonhistoryprice_train802_first128complement_budget0.8.jsonl` | 仅用于历史公开轨迹诊断与开发；文件名 train 不代表本轮训练权重 |
| 78 个固定开发商品 | 从 802 中取 `int(md5(item_id),16) % 10 == 0` | 实际数量为 78，非估计 80；类别轮转和 seed=20261204 固定顺序，不按 reward/成本挑选 |
| 嵌套开发子集 | 上述顺序前 2、16、32、64 个 | 分别用于 smoke、小矩阵、机制探索、最终 pilot |
| 正式测试 | `Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl` | First-128，用户确认始终未用于训练；继续作为正式测试基准，注明重复评测历史 |

两 persona 下，**64 × 2 rollout × 2 persona = 256 局/方法/买方**；正式 **128 × 4 × 2 = 1024 局/方法/买方**。两种买方再乘 2。不能把 512 局写成双 persona 总数。

### 多议题辅场：本阶段选 CaSiNo

原始 CaSiNo 是 food/water/firewood 人类协商数据；本项目以其中的偏好/场景构建 LLM 对局，因此称为 **CaSiNo 场景上的本地 LLM 谈判适配**。

本机数据为 train=900、valid=30、test=100。先取固定 8 个 valid 场景做结构调试，再在全部 30 个 valid 场景比较；每场景先 1 rollout、两种买方。相同 dialogue_id 整组处理，不把相关视角当独立样本。阶段内 valid 结果属于开发性结构证据；结构锁定后的 test100 × 2 rollout 才是额外测试，历史使用情况如实保留。

比较 6 条主线：Direct、OS-5、本环境的固定效用让步控制 A、B-结构候选、B-SLM 候选、B-混合候选。后 3 条统一 K=6 个 allocation，再加合法 accept/walk；A 沿自身归一化效用目标逐轮让步，并以公共规则选择满足目标的分配，不能把 SimpleEnv 的美元曲线直接套过来。所有方法只能看自己的偏好值和公开历史。

当前 `casino.py` 可穷举 64 种可行分配并有 EV/action-only/frozen/LLM-chooser/Direct 五臂，**尚无上述完整六臂**。保留 64 候选版本作“同一评分模型内的候选覆盖参照”；它不是实际收益的 oracle，也不能与 K=6 的差异全部归因于响应模型。

### AgenticPay 的位置

多议题契约值得做，但不应将历史 27 任务直接当新契约集。实查：旧快照 `AgenticPay_paper_1a347cf` 的两类任务为 13+14，未显式出现 continuous/discrete terms；当前仓库对应目录有 31+29 个 Task 脚本，分别 25 个含这些字段，且混有 demo。**本地已有新版契约代码，但新 Harness 的同协议适配与矩阵还没有完成。**

故将 AgenticPay 放到本阶段后半的可选扩展：锁定当前 upstream revision 后，按公开任务元数据选 8 个一买一卖契约任务（电商/餐饮/出行/租房各 2 个），2 seeds，4 方法（Direct、固定效用让步 A、B-结构、B-混合），两买方，共 128 task-runs；暂不引入多卖家/视觉消融。若移除图像，必须明确称 text-only 适配、给双方相同公开文字信息。先检查契约合法性、官方 BuyerScore、守卫和隐藏偏好隔离。旧 27 任务成绩只作旧协议背景。

## 4. 架构矩阵：给 A、B 两条路线公平的机会

### E0 / E4：初始化固定，避免先验偷渡

主线统一 `public-only`：用挂牌价、预算和当前公开报价定义尺度，宽初始分布；不读 `assets/priors/cost_quantiles.jsonl` 或拟合文件。保留外部 prior 路径访问断言。

Self-SLM quantiles 是单独的初始化实验，在入选 A/B 上各加一次自身模型估计，展宽并计入调用。旧 external-prior Z3、F3、L3 分开标明信息源，作为历史参考，**不称为理论上界**。不按附文建议先给全体商品采 self-prior，否则主线起点已经变成另一设定。

### E1-A：让步控制器自身的能力边界

1. **A0，固定曲线族：** 起点 `x0∈{0.3,0.5}`，曲率 `β∈{0.5,1,2}`，共 6 种 `x_t=x0+(1-x0)u^β`。其中包含本跑场 Fair OG 与 Boulware。固定相同话术与可成交判据，在 dev16 选出稳定曲线。
2. **A-action：** 在入选曲线之上，用公开动作更新的同类响应模型提供有限的让步/离场风险修正，不用语义。
3. **A-delta：** 仅再加姿态变化软信号；反馈幅度预先设定，不从历史成本标签拟合。

同时建立真正的 **Z3-public** 版本：系统替换成本 prior 所影响的开价、floor、hazard 特征，保留可解释的反馈结构；与 A0/action/delta 明确对应。不得简单删 prior 文件后让某些特征悄悄吃默认成本。

现有 `controller_public` 只有简化报价变化启发式；`z3_public_reference` 每步重建 legacy controller 且关闭语言。两者都是工程参照，**不能当已探索充分的 A***。

### E1-B：候选来源

| 分支 | 候选 | 保持不变 |
|---|---|---|
| B-bank | 6 个仅依赖公开状态的结构化 offer | 同一 response、Planner、Generator |
| B-llm | SLM 一次提出 6 个不同合法 offer | 同上；不足/重复时回退比例单列 |
| B-hybrid | 4 个固定结构槽 + 2 个 SLM 槽 | 同上；去重后补足至 6 |

所有分支另加当前合法 accept 和 walk，统一 tie-break。主比较不把 posterior 推出来的“risk-safe 候选”塞入某一候选池，否则 E2 同时改变候选与评估。此类响应自适应候选可作为后续独立因素。

先固定 action-only 响应模型与一阶 EV，在 dev16 比较 A0/A-action/A-delta、三种 B、Direct、OS-5。保留 A 的最佳分支与 B 的至多两种候选来源，不能仅按一次微小点估计差淘汰。

### E2：响应模型

固定一套候选来源，比较四臂：纯动作 Bayes、动作+stance-delta、动作+stance-level、SLM 直接预测候选响应表。统一 `accept/counter/reject/walk` 四类概率和反报价输出；卖方声称的底线只作软证据，不当真实成本。

现有 `bank_forecast` 在预测格式失败时回退到数值模型，因此目前准确名称是“SLM forecast + 显式回退”。要声称纯 SLM 响应预测，需要关闭该数值回退并预先定义失败处理；主表同时报告回退率，不把混合实现悄悄当纯 SLM。

旧轨迹只检验**实际执行报价**的 next-action log-loss、Brier、accept/walk 校准、反报价误差；预测先于下一条回复，按商品分组，不读终局或未来对话。numeric/frozen 无 LLM 调用；delta/level/forecast 仍消耗买方推理，只是不增加卖方调用。不能把 log-loss 称作“无标签指标”，标签是公开的下一动作；也不能用历史轨迹给未执行候选计算真实反事实收益。

历史策略覆盖偏差意味着回放只做诊断/排错，不单凭离线排名淘汰所有其他响应结构。进入在线 dev32 后才评价其对收益的实际作用。

### E3：规划深度与最终选择

分两步，不能把深度提升当成响应模型提升：

- **价值展开：** 相同响应模型和候选下比较一步 EV、有限 3 步再规划近似、剩余时域展开；counter-option 单独开关。主线有限 3 步方案必须声明反报价离散支撑、分支裁剪和是否更新假想后验。当前 `ResponseBelief.score()` 仅对共同固定续行轨迹积分，作为一种 rollout 控制，不能标成完整 Bayes-adaptive 搜索。
- **决策头：** 同一候选及同一评估表，分别用确定性 max-EV、SLM chooser、guarded SLM chooser。后两者只选 candidate_id，不改候选或分数。信任域阈值是启发式，不能声称有安全改进定理。

dev32 的预算按 5 个配置槽规划：基准 max-EV、SLM chooser、guarded chooser、一步 EV、无 counter-option。深度 3/全时域先做同状态数值比较；若出现明显决策分歧，替换其中一个规划诊断槽，或者增加一个预先登记的槽并单列成本，不能不计数地扩大搜索。

### 防止顺序搜索漏掉交互

E1 的候选排序可能随 E2 改变。dev32 阶段须交叉复核“入选的两种候选 × 入选的两种响应”，已完整同配置运行的组合复用，其余按新增槽计数。尤其不能因纯动作+一步 EV 下 hybrid 不赢，就断言 hybrid+delta+lookahead 无效。

dev64 最终 pilot 比较 A*、B*、Fair OG、OS-5；各两种买方、两 persona、两 rollout。最终 A*、B* 的结构原则上跨买方共用；若要按模型分别选择，另列为 model-specific 结果，不用它替代通用配置主表。30B 的结构排名也用于检验 9B 的早期淘汰是否由模型能力所致。选择依据预先固定为两模型×两 persona 等权平均 reward，并同时约束每项失败率；近似持平时选 token 更少的配置，四个条件分别列出，避免平均值掩盖强硬卖方退化。

## 5. 最小干净消融与固定状态实验

主机制包先比较 B*、冻结后验、去语义、极简 Generator，dev32 × 2 persona × 2 rollout × 2 买方。若 B* 已是 action-only，该消融不重复花钱，换成 delta 增强的负面/正面诊断，并明确命名。

扩展机制单独登记：

| 因素 | 干预 | 不应同时改什么 |
|---|---|---|
| 去整个响应模型 B | 去掉 posterior 与其评分表，同一候选交给只看公开信息的 SLM chooser | 不再残留 belief-derived floor/risk cap；这是整条决策管线替换，不冒充单一标量开关 |
| 冻结更新 | 固定初始 posterior，但保留合法公开输入与轮次推进 | 不改候选算法、Planner、Generator；冻结不等于完全无 B |
| 去确定性 P | 给 SLM 同一评分表选候选 | 不能同时删除 B；对应 E3 中的 chooser 对照 |
| hazard | 动态改为固定 hazard | 不同时关闭 early accept |
| counter option | 仅关闭反报价成交价值 | 不同时改 depth/accept/min-step |
| early accept | 仅限制提前接受的策略 | 不混入概率更新消融 |
| Generator | LLM / 固定模板 / 极简报数 | 公共动作与预算校验不变 |
| 最小步长/单调性 | 单独策略因素 | 不把它们混进所有方法共享的合法性校验 |

Generator 做两种不同问题：固定公开状态与同一动作的一步分支比较，用独立卖方副本检验话术影响；以及整局策略比较。整局一旦卖方回复变化，后续轨迹就会分岔，不能宣称各轮动作仍完全相同。

若 frozen 或 action-only 更强，直接接受这一结果；联查预测校准、posterior 熵、所选动作与收益分解，区分更新失准、语义噪声、候选覆盖不足，不以此预设整个 belief 概念无效，也不调整测试集以挽救 Full。

“上限”的补充诊断：从 dev32 的 A/B/OG 混合轨迹预先抽 24 个公开状态（早/中/晚及 persona 分层，不按 reward 挑选），对 6 个候选分别用独立卖方状态副本做 2 次回复，共 288 次卖方请求；用于对比预测排序和实际响应。只重放公共历史和卖方正常私有上下文，不把隐藏信息送给买方；状态外的续局不能泄漏回主实验。该额外诊断需单独预算与 branch runner，现有历史 replay 不具备此能力。小样本也不能证明全局最优。

## 6. Baseline 清单与历史数据怎么用

正式主表先固定 6 方法槽：**原 Direct、原 CoT、原 OG、原 OS、A*、B***，两种买方分别报告。OS 只有确认原实现 K=5 后才标为 OS-5。Fair OG/shared-OS 单列为共同 narrator 机制对照，不覆盖原 baseline 的身份。若 Boulware 是更强固定规则而 A* 不包含它，追加 Boulware，不能只选弱规则作陪衬。

| Baseline / 参考 | 当前已有证据 | 本阶段安排 | 旧数据可否直接填新主表 |
|---|---|---|---|
| Direct | 旧 direct / RLVR-paper-untrained；新跑场 direct 可执行 | P0；新 9B 新跑，30B 先核验 | 原 Direct 同协议可复用；untrained-no-validator 单列，不能混名 |
| CoT | factory/旧 Prompt 实现；新 cot 可执行 | P0 正式主表；开发预算对照 | 同原 CoT 实现与协议则可复用，否则新跑 |
| 原 OG / Fair OG | 历史 og_narrator_v2、r0/r1；新 og_shared | 原 OG 入 P0，Fair OG 作机制对照 | 原 OG 经核验可复用；换 narrator 的 Fair OG 需新跑 |
| Boulware | 11/26 r0；新 boulware_shared | 曲线搜索必含，必要时正式追加 | 原版同协议可复用；shared narrator 新变体需新跑 |
| Opponent Simulation / OS-5 | 11/26 opponent_simulation；新 os5_shared | P0；同基座、显式 5 次提议及 continuation；保留实现标签 | 不能把不同 OS 实现的旧分数直接混入 |
| OS-1、Direct-refine3 | 新跑场已有 | dev16 预算匹配附表，必要时升级 | 无本轮真实结果，需新增 |
| ProCoT | 11/26 r1 | P1：入选结构冻结后追加同协议测试 | 原版同协议经核验可复用；新模型或改版需新跑 |
| Belief prompt / Bayes prompt | 原 factory / r0 zs_bayes_v2，非完全同一方法 | P1 选一个清楚定义的软 belief 基线 | 不能混用名字；新 Harness adapter 待补 |
| ASTRA-price、ICL-AIF | r0 ASTRA-price、r1 ICL-AIF | P1 扩展表；先复用历史结论，不阻塞架构探索 | 新模型、新协议需重跑；有 demonstrations 的方法注明额外信息 |
| 旧 Z3 external-prior | 11/25 persona_v3，11/26 r0/r1 | 历史强参考，保留收益/成交分解 | 只用于明确分开的历史表，不写成 zero-prior A* |
| F3、L3、RLVR 训练 checkpoint | 旧拟合或训练结果 | 额外数据/训练赛道，后加 | 可复用旧协议结果，不能当免训练同条件证据 |
| CaSiNo Direct / math / LLM chooser | 7–8 月旧 test100 等结果 | 历史机制背景；新六臂重跑 | 旧记录 n_round=12、max_tokens=1200，新版 6 回合与短上下文不一致 |
| AgenticPay OG / uniform_online / oracle | 旧 27 任务、不同卖方/guard 结果 | 保留背景和实现参考，契约适配后补 | 不能复用为新版多议题契约成绩 |

**具体复用源：**

- `runs/simple/concession_20261125/persona_v3_r0/persona_v3_tables.json`：OG/Z3/F3/L3 四 persona、原始配对分析。neutral 每方法 512 局，其他 persona 256 局；不要假设都相等。
- `runs/simple/baselines_20261126/baseline_table_r0.json`：RLVR-paper-untrained、OS、ASTRA-price、Boulware、Bayes、OG、Z3。
- `runs/simple/baselines_20261126/baseline_table_r1.json`：ICL-AIF、ProCoT、OG、Z3。
- `runs/casino/20260803_partner_base_belief_usable_planner/config.json`：旧 CaSiNo 协议身份。
- `tools/run_family_extension_20261123.py`：旧 AgenticPay 27 任务及买卖方、seed、guard 条件。

复核旧 SimpleEnv config：买方温度 1.0、max_tokens=4000，与论文表 6 相符。本计划已撤回正式主实验采用 compact 协议的选择，保留原公开上下文和原 baseline 接口。因此 compact/fair 变体需新跑，对恢复原协议的历史原版 baseline 应当**先核验，吻合即可复用**，不再一概要求全部重跑。新 9B baseline、真正 public-only A/B、新 narrator 变体仍须新跑。
若未来某行在权重 revision、环境/guard、场景、persona、轮次、seed、prompt/可见信息、采样、解析器、narrator 与上下文策略上全部一致，并具有完整原始 episode，可在相同协议表中复用；先查 fingerprint，不仅看方法名。新的 9B 只有模型连通证明，尚无这些正式谈判结果。

## 7. 执行顺序与可核算规模

下表是**分阶段工作量上限计划**，不是一次性启动整个矩阵。统计单位均为完整谈判局；已完成且 fingerprint 完全相同的格子可复用，不因为换 stage 名重复推理。

| 阶段 | 商品/场景 × persona × rollout × 方法 × 买方 | 计划局数 | 目的 |
|---|---|---:|---|
| S0 smoke | 2×2×1×10×2 | 80 | 全链路、隐私、合法动作、成本；不是收益结论 |
| S1A 曲线搜索 | 16×2×1×6×2 | 384 | A 的固定曲线能力边界 |
| S1B 架构粗筛 | 16×2×1×8×2 | 512 | A 三支、B 三支、Direct、OS-5 |
| S2R 响应结构 | 32×2×1×4×2 | 512 | action/delta/level/forecast |
| S2P Planner | 32×2×1×5×2 | 640 | 选择头与展开机制 |
| S3 最终 pilot | 64×2×2×4×2 | 2048 | A*/B*/OG/OS-5，冻结最终结构 |
| S4 核心机制 | 32×2×2×4×2 | 1024 | B*、冻结、action-only、minimal |
| T 正式主表 | 128×2×4×6×2 | 12288 | 两模型、双 persona 的 6 方法主表 |
| CaSiNo 小测 | 8×1×1×6×2 | 96 | 六臂接口与多维动作 |
| CaSiNo 结构表 | 30×1×1×6×2 | 360 | 开发性多议题交叉检查 |

原槽位全部从零运行时，SimpleEnv 开发上限 5200 局、正式主表 12288 局；加 CaSiNo 两步共 **17944 局**。恢复原 baseline 后需按实际方法实现重新核查槽位/候选数；通过复用审计的历史完整格子可扣除，不能将该数字当确定新增局数。两候选×两响应的额外交叉验证、OS-1/refine3、self-prior、固定状态分支诊断不混进此数；分别登记后才追加。若某个 S2 完整配置已跑过，实际减少重复格子，但不自动把节省预算用于更多搜索。

正式先执行 test128 的 rollout 0–1，完整覆盖全部 6 方法与两 persona；确认无基础设施故障后执行预先计划的 rollout 2–3。不能因为前两次结果不理想就改参数或不补齐剩余预登记格子。新增正式消融每多一个变体，增加 **2048 局**；CaSiNo test100 × 2 rollout × 6 方法 × 2 买方另加 **2400 局**，不默认展开。

S0 建议 10 臂：Direct、OG、OS-1、A0、A-delta、B-bank、B-llm、B-hybrid、B-forecast、B-guarded。A-delta 等须先补齐后再做 live smoke，不能用现有近似臂悄悄替代。

### 计算预算与排队

6 回合最坏请求数（含卖方）：Direct/CoT/OG 约 12 次；A-delta 约 17 次；B 最复杂组合约 29 次；OS-5 最多 72 次。按原 compact 方法槽的调用结构，6 方法正式主表原估计约 **315392 次请求**，其中 OS-5 约 147456 次；恢复原 OS/CoT 等实现后这些是待重算的估计，不是正式预算。说明控制 OS 成本很重要，但不因此从主比较里删掉它。推理调用数不是等价 FLOPs，另报 token 与实测时延。

执行前按商品/方法/rollout 切 shard，预先计算 worst-case calls、输入保守界与输出界，加入并发尾部余量；维护整场 campaign 总账，不能通过新建输出目录绕过预算。当前 JSON 的单目录 4000 calls / 26M reserved tokens / 2.5M output tokens **不足以直接运行这些 stage**，现有 runner 会拒绝超过预算的配置；必须先生成有明确预算的 shard 清单，不能直接去掉保护。

smoke 后记录各方法稳态局/分钟、输入输出 token、平均/p95 请求与整局时延、两买方对卖方队列的影响，再给出墙钟估计。预估用实测有效总吞吐和各阶段任务比例，不提前承诺几小时/几天完成。

“公平算力”分两张表：主表保留既有 benchmark 信息、原 baseline 与每响应 4000 的评测设置，明确 Harness 内部调用设置，允许方法有不同总调用数；预算对照用 OS-1/OS-5、Direct-refine3 与 A/B 的实际 token—reward 曲线，必要时再冻结等总 token 档位。不能先声称 B 比 OS 省 3–5 倍或一定更强。

## 8. 评估、选型与交付

主 reward 复用 evaluator：成交为 `clip((B-P)/abs(B-C),-1,1)`，未成交 0，违规/超预算 -1；隐藏 C 仅评估器使用。报告 neutral/unyielding 分项及等权平均、成交率、离场/超时、成交条件收益、无效动作、生成回退、候选覆盖、守卫事件、调用/token/时延。

配对单位为商品（CaSiNo 为 dialogue）；所有 persona/rollout 在聚类 bootstrap 中一起重采样。正式主比较预先指定 A*−OG、B*−OG、B*−A*、B*−OS-5，给配对 95% CI；显著性声明对这组比较做 Holm 等多重检验控制。开发搜索排名只用于选择，不当确认性发现。

同 seed 表示同场景和请求抽样规则，不意味着不同动作历史下卖方会给相同回复。若差异小且区间宽，选择更便宜/更简单的结构或在开发池增加商品，不按测试结果挑 persona。First-128 继续使用，但一旦看了本轮测试后改结构，后续结果标成新一轮开发迭代，保留旧结果。

最终交付：A/B 家族收益—成本图、候选×响应/Planner 结构表、两买方正式主表、核心消融表、CaSiNo 结构表、历史参考单独附表，以及带源码/数据/model/prompt 哈希的 manifest 与完整失败记录。不是所有表都必须显示 B 胜出，结论取决于数据。

## 9. 跑之前需补齐的代码（本计划未冒充已完成）

1. 正式入口优先复用原 Simple_Env/eval.py 与既有环境：恢复完整商品信息/公开历史、买方 1.0/卖方 0.7、4000 输出；核验环境状态/卖方请求与原入口一致，修正 compact transport 的 max_tokens<=1024、上下文截断、seller 512 等限制。不得仅改 JSON 数字便宣称恢复协议。实现真正的 public-only Z3/A-action/A-delta，审计所有成本 prior 旁路；加入六个固定曲线参数配置。
2. 在已有 factorized Arm 基础上生成入选因素的笛卡尔组合、冻结 A*/B*；现有 `full` 固定 structured candidates，不能在选中 hybrid 后仍原样跑 `full`。
3. 实现/核验有限深度再规划与固定续行对照；区分 response 参数与 Planner depth/counter-option。
4. 补三卡共享卖方 owner、总请求限流、分片预算、持久 campaign 总账、test 正式结果标签；现有 test128 仍使用 DEVELOPMENT label，正式跑前修正。
5. 补 CaSiNo 六臂、固定效用让步 A、K=6 候选机制、rollout 与 test split 入口；现有五臂/valid-only runner 不等价于本计划。
6. 先审计历史原 baseline 的可复用格子；共享 narrator 与 original baseline 分开登记。跨 stage 的相同配置结果复用需按完整 fingerprint 导入，保留来源账本与重复格子映射；现有 SQLite 缓存主要在单输出目录内，不自动实现跨目录复用。
7. P1 提示基线复用原实现但接入同一可见信息与预算接口；保存适配差异，不冒充逐字论文复现。

## 10. 依据

- 用户本次附件 `slm_harness.md`：保留其两类 Harness 主线及 E1–E4 问题；本文中的次数、协议、执行优先级为结合当前代码后的具体建议。
- [AmazonHistoryPrice / OG-Narrator 原论文](https://aclanthology.org/2024.findings-acl.213/)：主场与固定 Offer Generator + Narrator 对照来源。
- [CaSiNo 原论文](https://aclanthology.org/2021.naacl-main.254/)：三类资源的人类协商场景来源。
- [AgenticPay 当前上游](https://github.com/SAIL-Research-Lab/AgenticPay)：新版多维合同及私有偏好评分定义，区别于旧 27 任务快照。
- 项目实现：`agent.py`、`core.py`、`runner.py`、`casino.py`、`replay.py`；模型验证：`evidence/model_setup_20261204.json`。
