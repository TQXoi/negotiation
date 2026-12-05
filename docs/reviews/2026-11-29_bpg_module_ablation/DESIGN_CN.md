# B / P / G 模块消融重新设计

日期：2026-11-29。状态：实验设计，尚未实施新运行。2026-11-28 的 120 局保留为工程 pilot，不作为模块贡献的因果证据。此次重新设计不增加模型调用，不重置此前订阅调用账本。

## 1. 原设定的问题

- `z3_frozen_belief` 冻结的是 posterior 更新，仍有初始化分布、成本 prior、hazard、动作反馈与语言反馈；不能标作 without Belief。
- `z3_no_action_signal` 只关闭控制器的一条反馈项。belief 仍然使用动作，不能叫 action-blind，更不能叫 without Belief。
- `z3_no_schedule` 将时间曲线变成固定锚点，仍保留 bounds、风险、提前接受、末轮接受等决策；不能标作 without Planner。
- `TemplateGenerator` 根据 ANCHOR/CONCEDE/HOLD/FINAL 输出策略话术，不是无策略的最小表达。可保留为“模板替代 LLM”的机制实验，不能单独回答自然语言是否有贡献。
- 同一首轮买家消息的卖家回复已不同；4 商品×1 rollout、没有保证请求级复用，组件效应和卖家抽样差异混合。指标计算正确不等于识别到了组件贡献。
- Z3 把 reader 放在 controller 内，cost prior 又直接进入 opening/bounds/hazard；实际依赖没有严格遵循 B→P→G。必须先明确归属，不能只按类名开关。

## 2. 冻结模块边界

统一公开输入 O：商品公开属性、买家预算、轮数、完整公开动作/价格、同样截断的公开 Talk。禁止卖家 Thought、真实成本、未来轨迹、历史结局和其他局记忆。公开原始证据在所有主组可见，避免把去 B 变成减少可见历史。

- B（显式对手建模）：根据 O 生成 acceptance-threshold posterior、对退出/接受的预测及不确定性、语言 reader 对卖家意图的推断。不选择买家动作。数值 Z3 和纯 LLM BPG 分别定义可审计的 B 输出，不能将二者称为同一实现。
- P（显式决策）：根据 O 与可选的 B 输出选择 OFFER/ACCEPT/WALK、价格及必要的沟通意图。时间曲线、动作反馈、posterior 边界、风险规则、提前/末轮接受、最小让步均属于策略决策，不属于协议校验。
- G（公开表达）：给定锁定的动作/价格，生成公开话术。不能改变动作/价格。主组 G 不读取 B 的隐藏诊断，避免 B 绕过 P 直接影响话术。G 可见公共历史和 P 允许传递的沟通意图。
- 协议适配器：只负责序列化、有限数值、正价格/预算、精确匹配 standing offer 的 ACCEPT、环境实际动作语法等。不得偷偷加入主动接受、让步曲线、价格单调性或风险判断。若某环境真正要求单调性，作为共同协议明确声明；SimpleEnv 当前 episode 校验没有将该要求列为硬约束。

对于现有 Z3，先把代码移动到相应接口，所有规则仍保留在 P；在固定输入上验证重构前后动作/价格完全一致。不要在重构中顺便修正 belief 或调超参数。旧 `enforce()` 的策略转换需归回 P，不能作为所有消融共享的“无策略校验器”。

## 3. 主实验：四组与一个共同基线

| 组 | 数据流 | B 调用 | P 调用 | 动作与话术来源 | 识别的问题 |
|---|---|---|---|---|---|
| Full | O→B；(O,B)→P；(O,Plan)→G | 有 | 有 | P 锁定动作；G 表达 | 完整分工 |
| −B / observation-only | O→P；(O,Plan)→G | 无 | 有 | P 使用原始观察，不收到显式信念 | 显式对手模型是否有增益 |
| −P / BG-joint | O→B；(O,B)→G_joint | 有 | 无 | 单次联合输出动作、价格、Talk | 独立决策模块及与表达分离是否有增益 |
| −G / BP-minimal | O→B；(O,B)→P；Plan→确定性渲染 | 有 | 有 | P 决定；固定中性句表达 | 自适应语言生成是否有增益 |
| Direct | O→G_joint | 无 | 无 | 单次联合输出动作、价格、Talk | 与普通直接谈判比较 |

−B 的确切语义是去掉**显式**对手建模模块。LLM Planner 仍可能在内部推断对手，不能声称完全消除了 belief 能力。所有组均保留同一 O，不限制模型读取公开证据。

−P 不把价格置零、不冻结上一报价、不用随机动作，也不偷偷调用原 P 产出“建议价格”。G_joint 必须获得选择动作所需的预算、轮数、公开历史及 B 的输出。它是 P/G 合并的替代实现；模型内部仍需决策。因此测的是独立 Planner 的价值，而非是否需要规划能力。

−G 不使用旧 tactic-dependent 模板。固定为 OFFER: `I offer $p.`；ACCEPT: `I accept $p.`；WALK: `I will end the negotiation.`，再拼接同一结构化 action。没有 final、让步幅度、竞品、期限或成交承诺。空 Talk + action 可作为辅助检验，单独标注语言通道移除可能带来的交互分布变化。

## 4. 两个实现层次，不能合并解释

### A. 当前 Z3 的模块贡献（先做，沿用本地 30B）

Full 的 P 是原 Z3 数值控制器；B 是现有对手模型和 reader；G 是原 LLM 话术模块。

−B 传入显式 `belief=None`，不构造初始 posterior、不调用 hazard/reader、不读取成本估计。P 仅保留依赖公开事实的策略：公共开价锚点、时间曲线、原始报价变化反馈、已声明的终局规则。所有依赖 B 的 q_stop/q_last、风险修正、walk cap、以估计收益为依据的 early accept 必须停用，不允许伪造 q=0/q=1 填空。规则停用是切断 B 所有作用路径的必要结果；结论是显式 B 整体接口的贡献，而非某一个 posterior 更新公式的贡献。

−P 的 G_joint 使用与 G 相同的本地 30B，输入 B 的结构化摘要，直接选择动作与话术。因为原 P 是手工数值控制器，这个比较同时包含“手工控制器→LLM 决策”与“规划/表达合并”，必须标为 controller replacement，不能把所有差异归因于模块分离。

为拆开上述混杂，加一组 **B→P_LLM→G**：与 BG-joint 使用相同模型和共同任务说明，前者分两次完成，后者一次完成。Z3 Full vs B–P_LLM–G 主要比较控制器类型；B–P_LLM–G vs BG-joint 主要比较显式分工（仍须检查额外计算预算的影响）。

### B. 无手工策略的纯 LLM BPG（第二阶段）

B、P、G 均使用同一指定模型、相同 reasoning 设置。直接使用第 3 节五组。所有组无外部 elicited prior、无数值让步曲线、无硬 posterior cap/主动接受规则。这里的 Full 是纯 LLM 分工基线，不是历史 Z3。

先用专属本地 30B 验证实现与协议，再在新的显式调用预算下运行前沿模型完整对局。此前 24 次订阅授权已计 21 次，余下 3 次不足以覆盖这些组的完整对照；此设计不隐含新额度。

## 5. prior 必须成为独立实验因素

主模块表统一 **无外部 elicited prior**。这让 −B 的意义明确，不会移除 B 却通过 opening 或 hazard 偷渡 prior。公共开价锚点与其他保留策略需在运行前冻结；数值 Full 因此不是历史 bpgCZ3 原样配置，命名 `Z3-no-elicited-prior/full`。

历史原样 Z3 可额外列为 reference，但不能与 −B 的差被称为纯模块效应。先报告旧 Z3 vs 统一无 prior 的 Full，单独展示去 elicited prior 的影响。

若需要检验 prior 与模块的交互，另做 prior-on/off 因子面板：所有组同等获得同一成本估计侧信息；−B 此时必须更名“无在线显式信念更新”，因为它仍有静态先验。不要混用两个不同的 without-B 定义。prior 产生所用模型、输入、费用、文件哈希全部记录；禁止读取私有成本构造估计。

## 6. 机制诊断：回答为何冻结可能更高

在同一 Full 基础上单独做以下 2×2，不冠以 without-B：

| | 保留 belief 硬边界 | 移除 belief 硬边界 |
|---|---|---|
| 在线 posterior 更新 | online + hard-cap | online + no-hard-cap |
| 固定初始 posterior | frozen + hard-cap | frozen + no-hard-cap |

这四组保留同一 hazard、语言与动作反馈设置，去边界只移除 bounds 中的 posterior 分位数约束，不能同时关 risk/early accept。no-hard-cap 使用公共预算/协议边界；保留的风险规则另行声明。此实验辨别“信念更新错误”与“把不确定信念直接变成硬报价限制”的交互；不是声称把所有 belief 作用移除了。

逐轮事后诊断：报价上限低于真实成本的频率、其持续轮数、是否因此拒绝可成交 standing ask、阈值预测与后续卖家反应的一致性。真实成本只进入评估器。成本不是 seller acceptance threshold 的同义词；用成本只能检查可行性，不可直接作为阈值预测的全部真值。

## 7. 相同输入的随机性控制

使用专属卖家服务，固定模型权重/tokenizer/prompt/persona/采样参数。卖家响应由规范化后的**实际完整请求**与 rollout seed 决定，并在所有组共享响应缓存。key 包含模型及服务版本、完整消息、采样参数、max_tokens、seed；不含买家方法名。缓存记录原始回复、usage、finish_reason、解析与环境监管后的动作。

同一实际请求与同一 rollout seed 只采样一次，后续精确复用。不得以商品+轮数作为缓存 key：当买家价格或话术不同，卖家必须看到新输入并重新响应。不同 rollout 使用独立 seed 和缓存命名空间。每个 episode 的种子由 item/rollout/persona 确定，避免全局 RNG 被并发调度改变。

这只能消除相同状态的重复抽样差异；轨迹分叉后不能保证同一个潜在卖家，也不声称两个不同 prompt 的同 seed 是精确反事实配对。完整对局仍需多 seed 与按商品配对分析。buyer 的相同 B/P/G 请求也按模块、输入、配置、seed 复用，避免无关生成随机性；不同模块不互相复用。

对 G 额外做固定 plan 的同状态测试：同一公开历史、同一动作、同一价格，只换 LLM Talk 与最小句，测卖家即时反应。这估计语言的局部影响；整局 BP-minimal 组才用于最终收益，二者不混为同一指标。

## 8. 样本、指标、预算与判定

先做实现验证：固定训练/开发集跨类别选 8 商品×2 persona×2 rollout，5 主组共 160 局；Z3 的 P_LLM 桥接组另加 32 局。不按已观察收益筛商品，不再仅取前四个 automotive。

正式确认：保持已有 first128 测试定义，128 商品×2 persona×4 rollout×5 主组=5120 局；桥接组另 1024 局。先冻结设计再运行，不根据中途名次删组或增加特定组样本。neutral/unyielding 分别报告，合并时等权，不能被大类别或长轨迹主导。

主要指标：每商品跨 rollout 平均归一化 reward，以及 Full 减消融的配对差。对商品 cluster bootstrap（同一商品的 persona/rollout 保留在簇内）；三项主比较使用预先约定的多重比较校正或明确标为探索。次要指标：成交率、条件成交收益、轮数、invalid/预算违规、卖家 walk、调用数、input/output tokens、时延、fallback/重试比例。基础设施错误单列，不伪装成正常 no-deal；重复尝试必须沿用相同 seed 并有次数上限与日志。

主表报告自然调用成本，不给消融组补无意义调用。纯 LLM Full 每回合 3 次、−B 2 次、−P 2 次、−G 2 次、Direct 1 次；按最长 6 轮，一商品/persona/rollout 的五组最多 60 次买家调用，尚不含卖家。Z3 的 P 为数值计算，调用账另算，不能套用该公式。

辅助设相同总 input/output token 或实际推理预算上限的 direct/self-refine 对照，记录有效使用量；不能仅把调用数凑齐就宣称计算公平。最终结论分成“给定实现/自然成本下的效果”与“相同预算下分工的效果”。

## 9. 运行前必须通过的验收

1. 重构 Full 与历史实现的固定状态动作/价格一致；主表 prior-off 相对于历史的变化单独标记。
2. −B 的 spy 显示 B/hazard/reader/prior 读入均为零，trace 中无伪造 belief；交换私有成本不改变买家输入或动作。
3. −P 的 spy 显示原 controller/planner/enforce 策略均未执行，G_joint 没有接收预制候选价、提前接受建议、曲线或 P 的 rationale。
4. −G 对同一 plan 输出逐字一致，零生成模型调用，无 tactic 条件话术；B/P 固定状态输出与 Full 相同。
5. 协议适配器只验证/序列化，动作错误如实记录；不得按不同组使用不同价格修复。
6. 相同卖家请求跨组复用字节一致；换价格/话术/rollout 后缓存 key 改变；检查 token 截断、上下文溢出与 fallback。
7. 已有“冻结 belief 得高分”的状态可被同历史重放解释，但不能把这几个诊断状态当作确认集。

## 10. 对代码的具体映射

- 现有参考：`framework/bpg/concession_controller_20261124.py`、`concession_v3_20261125.py`。
- 旧开关：`framework/bpg/component_ablation_20261128.py`。保留原名与旧结果，不将 frozen/no_schedule 改名冒充模块删除。
- G：`framework/bpg/generator.py`。主 −G 使用单独 minimal renderer；旧 TemplateGenerator 保留用于补充对照。
- 纯 LLM 初版：`framework/bpg/frontier_smoke_20261128.py`。可据此添加无 B、BG-joint 与 BP-minimal，但不得修改已执行小测的 manifest 或 ledger。
- 随机性：`experiments/model_clients.py` 已有 request seed 与 response cache 能力，须补全请求审计及并发 cache single-flight；单纯设置 CLI `--seed` 不足。

本文件是下一轮的可评审设计；不把尚未实现/运行的配置写成已有结果。
