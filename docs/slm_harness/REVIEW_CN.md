# SLM Harness 重构：代码审核说明

前期已完成文件瘦身、Git 管理、P0 与 A/B/AB 代码及离线验证。**用户最新授权：加入 B-belief-proposal 并完成各方案测试，再根据结果与轨迹选择架构及是否加入语言证据。** 实时运行状态以 runs/slm_harness/dev78_20261205/pipeline_status.json 为准。 原始需求完整保存为 [P0_DEV78_TASK.md](P0_DEV78_TASK.md)，本说明补充实现解释，不改写原文。

## 当前卖方性格修订（2026-12-05）

根据用户最新要求，待运行主矩阵改为 **neutral / begging / insulting**，不再包含 unyielding。保留 neutral 作为中性对照，另两种分别要求哀求式与攻击式表达；它们并不保证容易成交。原 unyielding 提示明确要求拒绝几乎所有报价，可能压缩成交与策略差异。模型、商品、成本约束、轮数和 A/B/AB 方案不因性格替换而改变。各性格分别报告，完整平衡矩阵再等权汇总。

新性格没有旧 Dev16 对局可供直接复用，因此 baseline、P0 与主实验均需重测。旧 unyielding 结果仅保留为历史参照。原始需求文件 P0_DEV78_TASK.md 保持逐字不变，本节记录后续变更；最新用户消息已授权运行；历史记录仍只读保留。

## 1. Git 与历史数据

- 远端确认：`git@github.com:TQXoi/negotiation.git`。
- Dev16 manifest SHA256：`c11c05728d37e13ca03d259abae07a99931faa803bb864b4e66d084501fb89a0`，与要求完全匹配。
- 建档前逐项核对了 manifest 中 75 个源码文件，全部一致。当前工作区既有研究源码与待清理历史代码先提交，再创建 annotated tag `archive/dev16-rlvr-20261204`，对应基线提交 `7e496a6`。
- 工作分支：`feat/slm-harness-p0-dev78`。清理提交 `fe7ec30`；首个 P0 提交 `6de638d`。后续实现与审核冻结见 `git log`。
- 557 个可恢复历史文件从 `past_code/` 及两套 `docs/shared/` 合作者快照删除；删除前逐个核对 Git blob 的 SHA256。恢复目录见 [archive_inventory.json](archive_inventory.json)。少量未进入 Git 的历史二进制资产保留在被忽略的 `local_artifacts/legacy_assets/`，没有销毁。
- 活跃模块中的带日期文件仍被其他环境引用，保留原 import 路径；不按文件名机械删除。SLM 主入口删除旧配置与 compact replay，旧十余种实验分支从 `agent.py` / `formal.py` 裁掉，没有新建日期版 Python 副本。
- `runs/`、`checkpoints/`、数据库、模型文件、pkl/npz、凭证和日志被忽略。已有的两份大体积 CaSiNo 数据仅取消 Git 跟踪，本地文件保留；Dev78 所需本地大数据集也不提交。
- 本次使用本地 Git 提交与标签，尚未推送远端；审核不需要启动实验或写入旧 runs。

恢复示例：`git show archive/dev16-rlvr-20261204:experiments/slm_harness/core.py`。完整运行旧版本时应另建隔离 checkout，不能覆盖当前待审源码再向历史结果目录续跑。

## 2. 先读哪些代码

| 入口 | 职责与审核重点 |
| --- | --- |
| `experiments/slm_harness/core.py` | 类型化公开状态、共同候选边界、局内响应后验、轨迹簇多步估值 |
| `experiments/slm_harness/agent.py` | 十一臂注册、A 控制器、候选合并、LLM 拍板、残差覆盖 |
| `experiments/slm_harness/formal.py` | 完整公开上下文、Narrator 提取/锁定、真实环境适配、raw/regulated 审计 |
| `experiments/slm_harness/narrator_replay.py` | 只读 SQLite 的历史原始输出重放，无模型客户端 |
| `experiments/slm_harness/probes.py` | 三种性格共 48 个新话术阶段状态、旧 Git 模型与新模型预测、显式执行的 864 次响应探针 |
| `experiments/slm_harness/campaign.py` | Git 来源、审核文件、P0 门禁、单阶段执行、两轮续跑 |
| `experiments/slm_harness/configs/dev78.json` | 三个独立服务及冻结的数据/任务矩阵；待锁定选项为 null |
| `experiments/slm_harness/report.py` | Dev62/78 分层统计、10,000 次商品聚类 bootstrap、图与 MD/PDF |
| `experiments/slm_harness/tests/` | 状态清零、金额锁、单调性、缓存、真实环境适配及断点续跑测试 |

具体命令见 [跑场 README](../../experiments/slm_harness/README_CN.md)。

## 3. P0 已完成什么

### Narrator：兼容格式与动作锁分开

支持 `Sentences:`、`Sentence:`、`Talk:`、JSON talk、引号与无引号文本；剥离 Thought/Action 元数据块，但话术里残留协议标记仍拦截。动作由代码锁定，生成文本无法更改执行价格。

OFFER/ACCEPT 必须出现目标金额（0.01 美元容差）；非目标金额仅允许此前公开的参考价/动作价格；预算金额及预算表述拦截；无法可靠核验的文字金额或异常货币格式保守回退。每次保留细分原因，最终回退为最短合法模板。

说明：OG/a_base 最后一轮可能合法报出恰等于 B 的目标价；这是报价公开了一个与预算相等的数值，不是允许说“我的预算就是 B”。为避免与“锁定价必须出现”自相矛盾，目标价等于 B 时允许该数字，但仍拦截预算表述。数值/格式规则及对抗样例可以验证，不能声称已形式化证明所有自然语言都绝不间接泄露信息。

只读重放统计采用**去重后的实际请求**，与前一报告按逻辑回合统计的分母不同：

| 模型 | 独立请求 | 原解析失败 | 新解析失败 | 新解析失败率 | 最终交付文本违反检查器 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9B | 1,604 | 545 | 1 | 0.0623% | 0 |
| 30B | 1,633 | 1 | 0 | 0% | 0 |

完整结果：[narrator_replay.json](narrator_replay.json)。新的严格动作锁仍使 9B 的 556 条、30B 的 42 条请求回退，这包括原本格式可解析但缺少目标价等问题；因此不能宣传“总回退率已经低于 2%”。是否用 `firm_t03` 降低这些回退，需要后续真实微消融。

三种模式均已支持：`natural_t10`、`firm_t03`、`minimal`。配置尚未锁定，代码没有伪造优胜模式。所有非 Direct 主臂最终共享同一个已审核模式；混合候选温度 0.7，LLM chooser 温度 0，所有模型响应仍为 4,000 token 上限，公开历史不裁剪。

### 响应模型：局内学习与结构假设

- 每局 Beta(1.5,1.5)，counter/reject 分别加一；4 次纯拒绝后 rho=1.5/7≈0.2143。冻结臂同时冻结粒子与 Beta，不只冻结其中一个。
- 公开 L/B 锚定起始阈值权重：标准差 0.25、80% 锚定权重混合 20% 均匀权重。没有读真实成本或从 Dev16/探针标签拟合。
- 纯拒绝的软证据额外乘 `exp(0.35*(end−0.7)−0.25*log(power))`，向高终局阈值与慢让步倾斜。这是明确公开的新增启发式，不是已验证的真实似然。
- 保留随时间、步长停滞、报价与阈值差距上升的退出风险形式；所有公开响应的联合似然都会更新耐心，包括未退出事件。没有跨局累积。
- 接受 logistic 尺度 0.065B、还价似然尺度 0.18B 等保持原声明值；后续看校准证据，不以拟合探针结果的方式使门禁通过。

### 候选与多步规划

结构化与 SLM 候选共用：首轮 >=0.30B；以后 >=上轮报价+0.01B；主动报价 <=min(0.94B, ask−0.01美元)。边界用整分向内取整。可用区间过窄时，去重后候选可以少于六个；无可行主动报价时只保留合法 ACCEPT/WALK，不能制造重复报价或违反上下界来凑 K。

多步同时评估 beta=0.5/1/2 三种单调延续轨迹，目标末轮 0.92B；先对每条轨迹算后验期望，再择优，不针对每个隐藏粒子偷偷挑不同最优策略。H1/H6 和 counter_option 独立开关。延续轨迹主动报价到 0.92B 后不再假设有新的合法主动报价。合法首候选可以在 (0.92B,0.94B]，这种候选只评估当前报价及随后接受还价的机会，不虚构下降的延续路径。该规划仍是固定轨迹簇近似，既不拟合未来观测，也不是最优 POMDP。

## 4. 十一臂实现与具体边界

| 臂 | 已实现行为 |
| --- | --- |
| direct | 标准 Direct 提示；无动作修复器；独立生成动作与话术 |
| og | 0.50B→1.00B，线性；低于当轮目标的挂单可接受 |
| a_base | 0.30B→1.00B，线性 |
| a_cap | 0.30B→0.92B；末轮独立接受 <=0.97B 的挂单 |
| a_feedback | a_cap 加 -0.05B / +0.04B 有界动作反馈；后半程连续两轮不让步且 ask<=0.88B 提前接受 |
| b_repaired_h6 | 六个结构化候选、修复在线模型、多步数值择优；无额外 LLM 规划调用 |
| b_repaired_frozen | 与上一臂全部因素相同，仅 online=False（粒子、Beta 一起冻结） |
| b_hybrid_monotone | 四个结构化 + 两个 SLM 提议，投影、去重、补齐；统一数值打分 |
| b_belief_proposal | 与 b_hybrid_monotone 完全相同，仅提议输入增加局内 belief 摘要、接受阈值分位数与六个参考报价的响应概率；同一次 SLM 调用、同温度和输出预算、同数值 Planner |
| b_llm_arbitrator | 同一候选与预测表交给 SLM，返回 choice_id/reason；无效选择或被支配 WALK 回退数值最优 |
| ab_residual | a_cap 默认；第二轮起有卖方观察且多步 EV 优势 >=0.03 才覆盖 |

A 的早期接受规则沿用“挂单不高于当轮主动目标时接受”；末轮独立放宽至 0.97B。反馈后的下界超过 0.92B 时不反向降价：先检查允许的接受，否则退出。AB 先前被 B 覆盖后，下一轮 a_cap 基准也须尊重真实历史的单调约束，不能回到低于上一实际报价的虚构骨架动作。这些边界已写入测试。

**新增发现：旧 Direct 不是纯 Direct。** 原 `DirectPromptNoValidatorBuyer` 重命名 variant 后，父类提示词 dispatcher 会附带 `Private concession schedule`。新的 `formal.make_buyer` 明确调用标准 Direct 提示词路径，与动作验证开关分离；标准 Direct 的情境化格式示例仍保留。旧 Dev16 Direct 的历史分数保留，但不能当作新 Direct 的同协议重复结果，后续必须重新测。这也修正了旧报告对 Direct 具体实现的描述；旧 PDF 不被静默覆盖。

另外，提前解析本仓库 `Simple_Env` 包并核验来源，避免被相邻 `/work5/qixint/Simple_Env` 同名包抢占。

## 5. 跑场准备与真正未完成的实验门禁

| 阶段 | 任务数 | 本次状态 |
| --- | ---: | --- |
| Narrator 3 模式，a_base，Dev16 | 288 局 | 已写好；未执行 |
| 48 冻结状态 × 6 候选 × 3 响应 | 864 次卖方调用 | 等待新性格话术阶段轨迹；未选点、未执行 |
| H1 / H6 / H6+counter，Dev16 | 288 局 | 已写好；未执行 |
| 十一臂 Dev16 工程回归，两次 rollout | 2,112 局 | 已核对任务计划；未执行 |
| 十一臂 Dev62 前瞻确认，两次 rollout | 8,184 局 | 已核对任务计划；未执行 |
| Dev78 合并 | 10,296 局 | 由上述 Dev16+Dev62 合并，不另跑一份 |

48 个探针每种性格 16 状态，早/中/晚为 6/5/5；来源改为当前 Git 提交下已完整完成的 Narrator 阶段，仅使用审核选定话术模式的真实轨迹。不能将旧 neutral/unyielding 历史重新标注为新性格；轨迹不足时停止选点。评估器筛 B>C，预测器只见公开状态。样本按固定哈希挑选，不按 reward 挑选。同一状态使用同一历史、同一候选、三个配对随机种子；预测在取新标签之前冻结。旧响应模型直接从归档 Git 代码加载，不在主目录复制旧版文件。

探针四分类 Brier 以单次响应 one-hot 为标签。选择 regret 明确定义为**即时接受的预算节省后悔**，不是整局 H6 反事实收益。每候选只有三次样本，噪声可能很大。门禁按商品聚类 bootstrap：每一种配置性格的 Brier 和即时 regret 新减旧区间上界均小于零才通过；不再预设 counter 必须比 reject 少，而是报告预测与实测的完整四分类频率。按用户“先测完再选”的最新要求，这一显著性判据仅作诊断，不再阻止十一臂主评测；轨迹缺失、执行错误和版本不匹配仍停止。不离线拟合修成“通过”。单因素整局测试用于独立验证 H6/counter 的收益。

主评测需要审核文件写明 narrator、counter_option，并引用同 Git 提交下完整的 P0 阶段记录与探针诊断结果。配置中的 null 不能用作已选定配置。Git 工作区不干净、提交不匹配、阶段未批准或 P0 未完成均不允许启动该阶段。执行入口会根据本次明确授权记录 execution_review.json，绑定冻结提交；不视为用户已批准任何最终主架构。

Dev16 沿用原 16 件；Dev62 是同一固定 78 件开发池中其余 62 件。First-128 只读取 ID/文件指纹用于排除交集，不读取标签给模型、不生成测试任务。Dev62 未用于第一轮本次挑参，但属于历史使用过的来源池；“前瞻”不等于保证总体分布无偏。

## 6. 统计与复现

`report.py` 分 Dev16/Dev62/Dev78、模型与性格（及等权合并）输出 reward、deal rate、成交条件均分、首轮报价比、原始低价报价/接受逐局率、实际亏本/成交、话术回退、每局逻辑请求与输出 token。类别及成本带分层在 JSON 中，报告含奖励图和完整主表。

每商品内先平均性格与 rollout，再按商品做 10,000 次配对 bootstrap；完整平衡矩阵才生成主比较区间。AB 对同一 Dev62 中挑出的最优 A/B 比较标为选择后的探索性比较，不把它称作无选择偏差的显著胜出。版本/共享配置不一致的 Dev16 与 Dev62 禁止合并；错误或缺失记录不填成零分。

所有新 manifest 记录 Git commit、源码 SHA256、配置与数据指纹；请求键增加 commit/协议/共享选项命名空间，禁止旧逻辑缓存污染。重复阶段的缓存命中只影响物理调用量，统计仍区分逻辑调用和物理调用。输出 token 触顶沿用原始截断文本评分，单列截断事件，不重试加预算。

审核建议先看 `agent.ARMS` 的因素差异、`controller` 的三个接受分支、`ResponseBelief.observe/score` 和 `FormalHarness.render`，再看运行入口的门禁。当前提交的离线通过只说明实现满足已测约束，**不意味着新 A/B 比旧实现更好、P0 实验已通过或唯一主架构已确定。**

## 7. 本次离线验收记录

- `python -m pytest -q experiments/slm_harness/tests`：**83 passed**，包括十一臂真实环境适配器的固定回包联调（不连接模型），以及 Direct 提示词/隐藏成本隔离回归。
- 历史 Narrator SQLite 重放：3,237 条独立请求，零新模型调用，解析门槛通过；动作锁回退仍如上单列。
- 冻结状态计划：48 状态，6/5/5 轮次分层 × 三种性格；当前新轨迹尚不存在，未选点、未采样新卖方。旧 32 状态仍可只读用于离线回归测试，不作为本轮执行来源。
- [integrity_audit.json](integrity_audit.json)：归档标签 75 个源码哈希匹配；历史 1,296 条 episode 的 SHA256 与此前报告完全一致；manifest 未变；新实验目录不存在。
- `git diff --check` 与 Python 编译检查通过。尚未进行真实模型效果检验，也未锁定最终 Narrator/counter_option。

可重复审计：`python -m tools.maintenance.audit_slm_harness`。审核时以当前分支 `git rev-parse HEAD` 为冻结版本；完整性记录同时保存受测 Python 源码哈希。

## 十一臂执行与轨迹复盘

`pipeline.py` 将完整执行 Narrator 288 局、Planner 288 局、固定状态卖方探针 864 次、Dev16 2,112 局和 Dev62 8,184 局。主评测共 10,296 局；每阶段每轮先完成 Direct、OG，再按注册顺序跑完其余方案。先跑 rollout 1，确认所有对局落盘、无基础设施/成本约束错误，再继续 rollout 2。不会提前淘汰低分 variant，不运行 First-128，不加入语言 belief。

共享接口选择在本次运行前声明：Narrator 以 Dev16 模型×性格等权 reward 最大者为共享模式；并列时比较回退率，再按 natural / firm / minimal 固定顺序。Counter option 仅当 H6+counter 平均 reward 高于 H6 时启用；H1 保留作诊断。两项选择是开发集上的探索性设置，不代表统计显著，所有主臂共享同一设置，Dev62 分开报告。没有根据 Dev62 重新选择控制项。

新增首要配对对照：`b_belief_proposal - b_hybrid_monotone`。提议阶段增加的信息不更新 belief；posterior 仍只读公开动作与价格。两臂共享同一提议提示模板，区别仅是新臂有 belief 数据字段；实际输入 token 增加单列成本。轨迹记录 proposal_belief、原始 proposed_offers、解析失败、投影/补齐次数、最终候选响应概率/EV、chosen_id、锁定动作与卖方后续回应。完整原始模型请求/回复保存在本阶段 SQLite。

后台每分钟更新全阶段观测，每小时保存汇报与前端快照。新前端端口为 18746（仅本机监听），不会覆盖旧 18745 实验页面。STOP 文件、版本变动、服务异常或完整性错误停止后续任务并释放本项目模型服务；输出达到 4000 token 仍按截断结果评分。完成后输出 MD、图与 PDF（若 PDF 依赖缺失则显式记录待补状态）。

首次启动在任何模型推理前因 PDF 依赖的 NumPy 通过 PYTHONPATH 污染 vLLM 而失败，日志保留在 runs/slm_harness/startup_failures/。已将模型进程环境与 PDF 子进程完全分离，不改权重、不更改实验策略。
