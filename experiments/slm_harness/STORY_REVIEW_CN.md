# SLM 谈判 Harness：方向评审与对照选择

核查日期：2026-12-04（北京时间）。依据用户提供的 `slm_harness.md`、本仓库活跃实现、当地算力与公开一手资料。本文件中的方法优势是待检验假设；新增跑场的 mock 输出不构成实验结果。

## 1. 建议保留方向，改写结论与创新点

推荐研究问题：**在固定开源基座、公开对话信息与有限推理预算下，什么样的候选生成—对手响应估计—动作选择—语言生成结构，能改善谈判的收益、稳定性与计算成本？**

目标是找出质量—成本的有效边界，以及结构在什么条件下有效、失效。不能预先写成“零先验稳健保底”“一定击败 OG/OS”“省 3–5 倍计算”。冻结 belief 更好、动作模型优于读话、多候选输给固定控制器，都应当是能被接受的研究答案。

BPG 把对手估计 B、计划 P、表达 G 分开。当前新方向比“模块解耦”更具体：让语言模型负责它可能擅长的公开话术理解、提议和表达，把明确的动作合法性和候选比较交给可检查的程序；通过消融确定哪些环节值得调用语言模型。这里的程序仍带有先验假设，不能称为没有先验。

**主线准确名称：不微调权重、不加载外部强模型估价、不加载目标环境拟合参数的在线 Harness。** 均匀参数网格、让步形状、风险函数、固定候选、语义软似然都是结构先验。用历史 dev 表现选超参数也属于开发，不是完全没有使用数据。后续少样本校准应单独报告，不能混入主线。

研究空间确实存在，但“Bayes + LLM”“对手建模 + 搜索”“确定性报价 + 话术”本身不能作为新颖性：AmazonHistoryPrice/OG-Narrator 已将报价与语言生成分离；2026 年的偏好估计工作、对手感知 MCTS、BOND 进一步覆盖了这些组合。应突出**共同动作接口、干净的因素比较、公开信息约束、计算成本和迁移边界**，而不是声称首次提出这些组件。[OG-Narrator](https://aclanthology.org/2024.findings-acl.213/)、[偏好估计与对手建模](https://aclanthology.org/2026.findings-acl.1398/)、[Opponent-aware MCTS](https://aclanthology.org/2026.findings-emnlp.2277/)、[BOND](https://arxiv.org/abs/2605.04507)。

## 2. 原 story 中必须修正的具体问题

| 原设定 | 核查与修正 |
|---|---|
| First-128 是“从未触碰”的论文独立测试集 | 根据用户澄清，First-128 始终未用于训练，继续作为**训练之外、重复评测的测试基准**。反复测试本身不是训练泄漏，也不使基准失效。保留测试使用记录；现有脚本的划分仍不能直接宣称为原论文官方 exact split。 |
| 802 中 md5 验证折能直接变成全新验证集 | 实际有 78 个商品，而且旧 reader 校准已使用该折。可以继续用于开发，不能抹去接触历史。 |
| 离线 log-loss/ECE 是“无标签、零成本” | 下一步真实公开动作就是标签；不需要隐藏底价标签。复用轨迹不增加卖方调用，但 SLM 读话、概率预测仍需要买方调用。 |
| 旧轨迹能比较所有候选的反事实收益 | 只有实际执行动作有后续响应；没有未执行候选的反事实标签。统一日志可比较预测，但不能直接证明新策略收益。 |
| E2d 是另一种 belief | 它改变的是前瞻深度和 continuation 的估值，应移入 Planner 因素。 |
| `enforce` 完全是安全协议 | 预算、格式、匹配已有报价是协议；单调让步、最小步长、强制接受属于策略。不能藏在每个消融的公共安全层里。 |
| B4 同时关动态 hazard 和提前接受 | 两个机制一起变了。新设计只换 hazard；禁提前接受另设一臂。 |
| P2 同时去掉 counter option 和 early accept | 拆为两臂，否则无法解释。单步前瞻也另列。 |
| 去掉 B = 冻结 B | 冻结仍然保留初始响应模型；时间、已有公开报价变化仍影响预测。真正移除评分信息要用同一候选与同一 LLM chooser 的“有表/无表”配对。 |
| G 全局消融可锁定整局所有未来报价 | 首轮话术改变卖方反应后，后续公开状态就不同。固定状态 G 配对识别局部响应差异，整局 G 对比识别累计效应，不能混称。 |
| 128 × 4 = 双 persona 每方法 512 局 | 加上两种 persona 是 **1,024 局/方法/买方模型**；两种买方模型则 2,048 局。 |
| 27 个 AgenticPay 旧任务中选契约条款子集 | 本地 `AgenticPay_paper_1a347cf` 与旧 27 任务实现没有新 `continuous_terms/discrete_terms` 接口。不能把上游新版本的任务描述套到旧数据与守卫上。 |
| CaSiNo 可以零改动做干净消融 | 旧偏好模型是启发式，旧 chooser/候选/接受处理不完全一致；需统一公共候选和 accept 候选，才可做可解释比较。 |

数据类别也并非同分布：First-128 中 electronics 85、books 13、beauty 12、baby 11、automotive 7；802 池主要是 other 288、electronics 199、tools-home-improvement 144、movies-tv 75 等。在开发集确定设置后使用 First-128 测试是合理的，但不能把类别差异和泛化能力混为一谈。完整审计由 `evidence/data_audit.json` 保存。

## 3. 为什么冻结 belief、关闭反馈可能更好

这不是自动说明 belief 无用，也不能直接归因于“消融失效”。至少有四种可检验解释：

1. **观测模型错配**：LLM 卖方会策略性报高价、受话术影响；counter 不是成本或未来接受阈值的严格上界。把它当硬约束会让后验越来越自信、越来越错。
2. **语义证据偏置或重复计数**：强硬 persona 每轮都说 firm。如果将绝对强硬标签反复解释为新的底线信息，会持续推高报价；动作与话术高度相关时，直接相乘也会过度计证据。差分只是一种缓解假设，不保证解决。
3. **固定策略已经很强**：旧控制器有单调、接受、截止期和风险保护。关掉读话但保留这些策略，保住收益并不奇怪。
4. **闭环分布不同**：不同方法选不同报价，就看到不同卖方反应。单看它们各自轨迹的 ECE，不能公平判断哪个响应模型更好。

所以同时看：共同日志上的 next-action NLL/Brier、配对在线总收益、各 persona 结果、接受/离场位置、实际候选与 fallback、成本。若读话没有稳定增益，主线就应采用 action-only，把语义通道作为失败分析或条件性增强，而不是强行保留。

## 4. 推荐比较的 baseline

| 层级 | 方法与跑场名称 | 能回答什么／边界 |
|---|---|---|
| P0 | `direct`、`cot` | 同模型端到端策略；共享公开历史和协议，分别一次生成。并非 RLVR 训练模型。 |
| P0 | `og_shared`、`boulware_shared` | 固定时间表与共同 G。OG 风格公平结构对照；不是声称逐字复现原论文所有参数。 |
| P0 | `controller_public` | Z3 风格公共价格控制器，完整公式在代码；不能冒充原版 Z3。 |
| P0 | `z3_public_reference` | 真正调用旧 ConcessionAgent，关闭语言、传入空外部 quantile 映射。保留旧策略约束，标为参考，不当作单因素消融。 |
| P0 | `bank_numeric` / `llm_numeric` / `hybrid_numeric` | 相同响应模型、固定 6 个 offer 槽、相同 accept/walk 与 G，只变候选来源。 |
| P0 | `bank_no_response_chooser` | 无响应评分表、相同候选的 LLM 选动作。为判别模型信息贡献需与相同 LLM chooser 的有表版本配对。 |
| P0 | `os1_shared`、`os5_shared` | 本跑场独立候选 + 自模拟 continuation 的预算对照；明确是 **OS-style proxy**，不是论文重复博弈 OS 的完整复现。 |
| P0 成本控制 | `direct_refine3` | 三次调用的自修改策略，对比“收益来自结构还是多花了调用”。调用数只是成本轴之一，还应比较 token/延迟。 |
| P1 | belief prompt / ProCoT / ASTRA | 在主结构筛完后，复用旧实现做额外提示方法对比；精确入口核查，当前仓库 ASTRA 价格方法名为 `astra_price`，不是随意写 `astra`。 |
| 训练方法单列 | RLVR、BOND | 要有真实训练权重与训练成本才能称为该方法结果；不能用 prompt 模仿后挂论文名字。主线不微调，训练方法应单独一栏。 |

OS 原论文涉及重复交互和对手模拟，不能把单局 BoN-5 完全等同于论文机制。保留仓库中已有重复博弈实现，后续在相应环境按论文协议比较。[OS](https://arxiv.org/abs/2602.19309/)。RLVR 则是使用可验证奖励训练买方的方法，和本次不微调的研究轴不同。[RLVR](https://arxiv.org/abs/2604.09855/)。

## 5. 模型选择与实际算力

| 角色 | 本轮选择 | 依据与限制 |
|---|---|---|
| 主买方 | `Qwen3-30B-A3B-Instruct-2507` | 本地已有基座权重；固定精确版本。30.5B 总参数、3.3B 激活参数，不是只占 3B 显存；此版本仅 non-thinking。 |
| 标准卖方 | 同版独立 30B 服务 | 固定模型与两种 persona，先控制问题复杂度；自身同家族实验不能代替跨家族验证。 |
| 工程低成本检查 | 本地 `Qwen3-4B` | 额外配置已提供；它是 4B 工程对照，不能写成 9B 结果。 |
| 紧凑型正式买方 | `Qwen3.5-9B` | 本次已下载官方权重并校验 SHA256，固定 revision；使用本项目专属运行时与服务，不接入别人的服务。官方模板支持 `enable_thinking=false`，不泛化假设所有模型支持 `/no_think`。 |
| 跨家族控制 | 本地 `Meta-Llama-3.1-8B-Instruct` | 结构定型后只测入选方法，检验是否只适合 Qwen。预先锁定 tokenizer/模板、上下文和采样。 |
| 前沿卖方或买方参照 | GPT-6.1 Sol、Claude Sonnet 5.5、DeepSeek 系列精确版本 | 官方名称可核实，不因名称新就判断不存在。需独立接口、预算和版本快照；本轮跑场不含云端调用。DeepSeek 别名路由可能变化，不能只写 “V4”。 |

模型依据：[Qwen 30B 官方卡](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)、[Qwen3.5-9B 官方卡](https://huggingface.co/Qwen/Qwen3.5-9B)、[GPT-6.1 Sol 官方目录](https://developers.openai.com/api/docs/models/gpt-6.1-sol)、[Claude Sonnet 5.5 官方页](https://www.anthropic.com/claude-sonnet-5-5)、[DeepSeek 官方更新](https://api-docs.deepseek.com/updates/)。

本机只读快照为 4 × A100 80GB + 4 × A800 40GB；GPU 0、2 查询时各仅占 4 MiB，其他卡在使用。推荐先在 2 上独立起买方、0 上独立起卖方，30B 对照配置为单卡 BF16，localhost 18741/18742、context 10240、max_num_seqs 8、显存比例 0.90；新 9B 配置使用买方端口 18743、4 sequences、显存比例 0.60 与专属 CUDA 12.8 运行时。**空闲快照不是预约**，启动器会重查占用；它不清理任何外部服务。下载前磁盘余量约 63 GiB；按用户本次要求已下载 9B（约 19.3 GB），不复制已有 30B 权重。DeepSeek 按用户后续指示暂不准备。

2026-12-04 已实际加载本项目 Qwen3.5-9B 与独立 30B 卖方，分别通过一次短 JSON 连通请求，验证后停止服务。GPT-6.1-Sol 当前账户也已验证，仍受原有 24 次总预算限制。详见 [模型配置与验证记录](MODEL_SETUP_CN.md)。这些检查只证明当前配置能启动和生成；谈判吞吐、长上下文稳定性及正式收益仍需 live smoke 实测，不能根据参数量虚构“几小时可完成”。

## 6. Benchmark 组合

**Phase 1 主场：SimpleEnv / AmazonHistoryPrice 的本项目 regulated-seller 适配。** 一维价格让我们定位“模型估错、规划选错、语言没用”分别发生在哪里。保持 6 轮，reward 使用 evaluator 私有成本；买方评分只用 `(budget-price)/budget`。双方公开上下文统一压缩，seller 的成本约束由既有 regulated 实现执行。由于 persona、压缩历史和守卫，本轮不宣称完全复现原论文。[AmazonHistoryPrice](https://aclanthology.org/2024.findings-acl.213/)。

**Phase 1 辅场：CaSiNo 的本地 LLM 对局适配。** 使用已有 validation 场景，三种物资各 3 份，穷举 64 个公共可行分配；统一加入 accept/walk。复用偏好启发式，但以 `own_normalized_utility × predicted_accept` 为统一 EV，不把旧版含公平/信息增益加权的 composite score 叫作纯 EV。它证明结构可用于多维动作，不自动证明跨环境参数不变或多候选必胜。原 CaSiNo 是人类多议题谈判数据，本地 LLM simulator 是项目适配。[CaSiNo](https://aclanthology.org/2021.naacl-main.254/)。

**第二步再迁移 AgenticPay 当前契约版本。** 上游现在有连续/离散条款任务，而本地旧实现没有同一协议。先固定上游 revision，检查条款动作 schema、成交判定、买卖双方效用、守卫对条款的约束和可见信息，再新增 adapter。不要把旧 27 任务直接标为联合契约实验。[AgenticPay 仓库](https://github.com/SAIL-Research-Lab/AgenticPay)、[论文版本记录](https://arxiv.org/abs/2602.06008/)。

**后续外部压力测试**：NegotiationArena 用来考查行为话术与不同机制；TERMS-Bench 的已知潜在类型适合检查 belief 是否真正识别对手；Agora/MERIT 用于更多社会/协商设定，但不宜第一步铺满全部环境。它们不是可互换的“都叫 negotiation”数据集。[NegotiationArena](https://proceedings.mlr.press/v235/bianchi24a.html)、[TERMS-Bench](https://arxiv.org/abs/2605.13909/)、[MERIT / Agora](https://aclanthology.org/2026.acl-long.1155/)。

## 7. 对新实现的准确定位

新跑场位于本目录。它复用旧 SimpleEnv episode、reward、regulated seller；旧 Z3 通过单独 adapter 调用；CaSiNo 复用数据、episode 和偏好模型。候选/响应模型/chooser 的干净实验核心是**新实现**，不是把旧 `WalkAwareBeliefV3` 改个名称后宣布严格复现。

响应模型使用归一化 aspiration 曲线和 patience 的有限网格；counter 报价用宽高斯软似然，动作四分类概率归一。语言只施加有界软因子；声称的 floor 不是硬价格下界。Planner 是固定公共 continuation schedule 的有限深度评估，并非 Bayes-adaptive 最优 POMDP 求解器。所谓 guarded chooser 也是启发式信任域，没有数学安全改进保证。

目前最值得验证的命题不是“加的模块越多越好”，而是：**公开动作驱动的小响应模型是否已足够；语义只在什么状态值得额外调用；多候选与前瞻的收益能否抵偿成本。** 若简单版本胜出，就应将它作为主方法，保留复杂版本的负结果与失败解释。
