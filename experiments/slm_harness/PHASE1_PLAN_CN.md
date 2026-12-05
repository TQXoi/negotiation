# 第一阶段：先决定 Harness 的结构，再做确认实验

> 历史方案：当前执行计划以 [README_CN.md](README_CN.md) 与 configs/dev78.json 为准。2026-12-05 用户要求将主矩阵卖方改为 neutral / begging / insulting，旧文中的 neutral / unyielding 不再是待运行配置。

> 2026-12-04 更新：用户确认零先验 Harness 的 A/B 双路线为研究主线。最新研究矩阵与执行顺序见 [PHASE1_STORY_ALIGNED_PLAN_CN.md](PHASE1_STORY_ALIGNED_PLAN_CN.md)。本文保留为已有 JSON 配置的说明，不代表新版计划已全部实现。
本计划与 `configs/phase1.json`、`agent.py::ARMS` 对应。30B 对照配置保留；按最新要求新增本项目专属 Qwen3.5-9B 买方配置 `configs/phase1_qwen35_9b.json`，两者均使用独立 30B 卖方。模型准备与启动入口见 [MODEL_SETUP_CN.md](MODEL_SETUP_CN.md)。本地批跑不消耗订阅额度；GPT-6.1-Sol 仍走原有 24 次总预算的小测入口。新跑场不改旧实验入口。

## 1. 信息与协议冻结

- 买方可见：商品 ID/短标题、挂牌价、自身预算、当前轮次、完整结构化历史报价/动作，以及最近 4 条公开话术（各最多 160 字符）。不读取 seller_cost、商品历史最低价、scenario 原始扩展字段、seller Thought 或对手私有偏好。
- 卖方在独立模型请求中读取自身成本，这是模拟对手所需的私有输入；评估器用成本算 reward。这两个入口不能与买方 prompt 混用。日志中的 evaluator scenario 可能包含成本，因此不得直接把整条 episode JSON 作为模型输入。
- 两方使用同一短标题协议，省略冗长商品 description/features；和历史 rich-description 实验不同，不能把分数直接拼成同一表。
- SimpleEnv 最多 6 个买方回合；卖方固定 neutral / unyielding、温度 0.7；买方提议/话术 0.7，读话、概率表和 chooser 0。随机种子依赖商品、persona、rollout、轮次、任务和 sample slot，不依赖方法名。
- 协议检查仅检查有限正价格、预算内、合法 action、accept 精确匹配公开 standing ask。没有公共的单调/最小步长/自动接受修复。非法 Direct 输出仍可终止为 invalid，并记 -1；解析失败不能伪装成好策略。
- 候选主实验固定 6 个 offer，加可用的 accept 和 walk。LLM 不足 6 个合法不同报价时显式补齐并记录 fallback，不能称为“纯 LLM 无回退”。最小步长臂临近预算可能可行槽不足，记录实际 count，不用于候选数量控制的主比较。

## 2. 数据与阶段漏斗

所有 Phase 1 在线筛选都从历史 802 池的固定 md5 折中按类别轮转抽样，折大小 **78**；2/8/16/32 子集相互嵌套，选择不访问成本与结果。为避免常见类别淹没小类，使用类别覆盖优先，**这不是总体分布的无偏抽样**。Manifest 固定 ID、源文件 SHA256 和源码 SHA256。

| stage | 商品 × persona × rollout × 方法 | 总局数 | 最坏总调用数（含卖方、未扣缓存） | 执行定位 |
|---|---:|---:|---:|---|
| `smoke` | 2 × 1 × 1 × 8 | 16 | 260 | 首先跑；只检格式、context、耗时、占用、guard/fallback |
| `architecture` | 8 × 2 × 1 × 8 | 128 | 2,688 | Direct、OG、Boulware、OS5-style、公共控制器、三种候选来源 |
| `response` | 16 × 2 × 2 × 5 | 320 | 5,248 | 公共动作、纯 SLM 概率表、level、delta、无评分表 chooser |
| `planning` | 16 × 2 × 2 × 7 | 448 | 8,064 | action-only/full、深度、counter option、chooser、禁早接 |
| `budget_controls` | 16 × 2 × 2 × 5 | 320 | 9,216 | Direct / CoT / Refine3 / OS1 / OS5 的成本轴 |
| `mechanisms` | 32 × 2 × 2 × 13 | 1,664 | 26,752 | **候选模板**，先筛选再删减，绝非默认全跑 |
| `test128`（兼容旧名 `legacy_replication`） | 128 × 2 × 4 × 4 | 4,096 | 115,712 | 未用于训练的固定测试基准；结构筛选后运行 |

各阶段是独立命令，**没有跑完一阶段就自动启动下一阶段**。默认预算支持 smoke 和 architecture；后续 stage 的最坏调用数超出预算时，live 入口会在调用前拒绝，要求缩小候选矩阵或另存明确预算的配置。不能通过同目录改 manifest 偷偷扩额度。

`full` 目前只是一个预注册的复杂参考结构，不是已经筛选胜出的结构。如果 E1 更支持 hybrid，需另存一个配置和相应冻结 Arm 表，让后续 E2/E3 都采用同一 hybrid 因素；不要一边看结果一边修改同名 `full`。这些阶段默认全部结构化 bank，保持首轮可解释。

## 3. 各因素的比较方法

| 因素 | 固定内容 | 比较臂 | 解释范围 |
|---|---|---|---|
| 候选来源 E1 | numeric 响应、单步 EV、共同 G、6 offer 槽 | `bank_numeric` / `llm_numeric` / `hybrid_numeric` | 候选来源净差异；同时报有效槽、补齐率与开销 |
| 固定控制 vs 搜索 | 相同公开信息、模型、G、对手 | `og_shared` / `boulware_shared` / `controller_public` vs 三候选臂 | 架构整体对比，不伪称单参数消融 |
| 响应估计 E2 | bank、单步、EV、G | numeric / forecast / stance_level / stance_delta | 先在共同日志比较校准，再在线比较收益；不能只看各自 on-policy ECE |
| 深度 | B、bank、G、counter flag 都不变 | `full` / `full_myopic` | 深度 6 vs 1；深度 1 时没有未来反报期权，自然归零 |
| counter option | B、深度、其他条件 | `full` / `full_no_counter` | 只关 counter 分支的下一轮接价期权 |
| 提前接受 | 同一评分模型与其他候选 | `full` / `full_no_early_accept` | 最后一轮前去掉 accept；此臂明确改变可用动作空间 |
| 谁选动作 E3 | 同 bank、同响应表、同 G | `full` / `full_llm_choice` / `full_guarded_choice` | 确定性/LLM/有界仲裁；guard 是启发式，不是证明过的安全改进 |
| posterior 更新 | 同初始模型与其他模块 | `full` / `full_frozen` | 只冻结参数后验；仍看当前时间和公开报价，不叫“无 B” |
| 无响应表 | 同 bank、LLM chooser、G | `full_llm_choice` / `full_no_response_choice` | 完整 B 信息包对 chooser 的贡献；不是与确定性 EV 臂直接作单因素比较 |
| 语言 | 同动作似然与其余因素 | `full` / `full_action_only` / `full_level` | delta / 无读话 / level；分别报告读话成本 |
| hazard | 同接受动作与规划规则 | `full` / `full_constant_hazard` | 动态风险 vs 条件拒绝后的固定 4% 风险 |
| 先验 | 相同 grid、B/P/G | `full` / `full_self_prior` | 公开宽先验 vs 同买方 SLM 开局自估，额外一次调用并 1.5 倍展宽；都没有外部强模型 |
| 语言生成 | 其他机制不变 | `full` / `full_template` / `full_minimal` | 整局累计效应；不能声称之后每一步价格仍完全相同 |
| 最小步长 | 其他机制不变 | `full` / `full_min_step` | 明确策略约束，不混入协议锁 |

原 proposal 的外部强 prior 参照、严格原论文 OS、训练 RLVR/BOND、真正 monolithic action-unlock、固定状态下对卖方做 G 干预，均需在结构筛选后单独接入/定义。本次没有把近似实现伪装成这些实验。`direct_unlocked_talk` 只放开话术校验，**不等于去掉结构化动作锁**。

## 4. 离线校准先做什么

`replay` 接收 RLVR episode 格式的 JSON/JSONL，或新跑场 `{episode: ...}` 记录，过滤到已声明的 78 商品开发折。不要直接喂只有商品信息的 split JSONL；它不是轨迹。其他旧日志格式先显式转换，程序会列出 skipped 数量，不能把 0 个有效事件当成成功。

支持 numeric、frozen、level、delta、forecast 五种模式。每次只给模型历史前缀，在看到实际卖方响应之前预测**记录中执行过的买方报价**；观察响应后才允许下一轮更新。numeric/frozen 零模型调用；其他模式需要受预算控制的买方调用，没有新卖方调用。比较同一文件、同一事件集合的 NLL/Brier、accept ECE 和 walk NLL；记录解析回退率。

先排除概率不归一、ID 错误和明显校准异常；不要仅因 8 个商品的 ECE 略低就决定最终方案。若候选 EV 依赖未观测报价区域，可后续在 dev 上做少量随机化报价探针收集支持，但这属于新的在线数据，必须单独记成本。

## 5. 算力、context 与停止规则

一台 A100 80GB 买方、一台 A100 80GB 卖方，两个独立服务，不使用 tensor parallel 共享其他卡。并行上限先为 2 局，服务允许 8 sequences 是余量，不等于 8 局同时跑。GPU 编号和端口可通过启动参数/配置改；启动前要求该卡已用显存 ≤1 GiB、利用率 ≤5%。这是降低冲突的检查，不是跨用户调度器的预约机制。

默认输入上界 8,192，单次输出硬上限 1,024；任务实际 cap 为 reader/prior 160、generator 192、chooser 96、proposal 320、forecast 768、seller 512、direct/refine 384、OS candidate 256/rollout 384。买方只带本局紧凑上下文，没有跨局记忆。当前输入采用 UTF-8 字节数加 512 模板余量的保守检查，用于已固定 Qwen；同时记录服务返回的实际 token。若换 tokenizer，应重做边界核查，不能泛称该计算对所有 tokenizer 都严格成立。

每目录默认最多 4,000 次物理调用、26,000,000 预留总 token、2,500,000 预留输出 token、120 秒单次超时。SQLite 在发送前预占；失败不退款、不自动重试；已成功相同请求可缓存。上次中断的 pending 保守计为错误；同目录排他进程锁防止两个 runner 同时启动。

预算或模型请求失败后不再提交新局；最多还有已提交的另外一局结束。HTTP 超时可能意味着服务端仍在算，所以不释放预留预算。Ctrl-C 结束 runner 后应检查 owned server 日志；服务启动器只管理自己创建的 PID/process group，不操作其他人的进程。

先用 live smoke 实测 token、各任务延迟和显存，估计后续墙钟时间：`本阶段测得/预计逻辑 token ÷ 本机实测有效吞吐`，并保留 prefill/小请求调度与两端串行交互开销。不开口承诺未经测量的小时数。

## 6. 报表与晋级规则

主指标沿用本项目 evaluator：成交时 `clip((B-P)/abs(B-C), -1, 1)`；未成交 0；违规/超预算 -1；退化 `B=C` 按现有实现返回 0。分母涉及隐藏成本，**只在评估器用**。补充成交率、卖方主动退出率、成交条件收益率、无效动作率、每局买方/卖方逻辑 token、调用数、耗时、候选回退/话术修复率。

商品是 bootstrap 聚类单元；同商品的 persona/rollout 一起重采样。主报 paired 95% CI、两 persona 分项与有效样本数。若有基础设施失败，单列错误，不按 0 分吞掉；没有跑完整个配对矩阵就不宣布排名。小样本筛选 CI 用于看不确定性，不能把大量探索比较的最好结果当作确认性显著发现。

建议的推进准则：

1. smoke 的基础设施错误为零，所有预期 arm 可完整落盘；不要求模型永远合法，但每种 invalid/fallback 必须能解释。检查合规输入和预算日志后才扩大。
2. architecture 只保留至多两种候选来源，加最强简单控制器。按收益—token Pareto 关系选择；差异不清楚时优先更简单者，扩大商品而非先堆 rollout。
3. 响应与 Planner 因素分别比较；若 action-only 相当或更强，就把它当主线，语义增强单列，不强行拼复杂 Full。
4. CaSiNo 使用 8 个 validation 对话、5 方法、固定 6 回合做 40 局结构检查；目前 CLI 可运行任意合法 `--items`，默认只取 2 个。同一 dialogue 的不同视角不可拆到不同数据池；当前 summary 是开发描述统计，不提供未经实现的论文级 CaSiNo bootstrap。
5. 选定方案后做 4B 工程/8B 跨家族或专属 9B 的小矩阵。随后在 **First-128 测试基准**上进行正式比较。根据用户澄清，该集合始终未用于训练，可以继续使用；额外的新数据或新对手测试属于泛化扩展，不是使用 First-128 的前置条件。
