# SimpleEnv：不使用任务离线拟合产物的 BPG

本版本实现用户提出的第一类预测来源：原始 LLM 只看当前局的公开对话和买方已知信息，估计对手，然后交给结构化规划器。它不训练模型，不提前向目标卖方收集轨迹，不加载成本先验、拟合响应模型、reader、语言校准或由数据计算的报价支持下界。预训练 LLM 的常识和程序中的模型表示仍然存在，因此应称“无本任务离线拟合”，不能称“完全没有先验”。

## 怎么理解它

每一轮先问 LLM 三件事：

1. 对方的底价大概落在哪些范围，各有多大可能？
2. 假如我的报价比对方底价低、略高或者高很多，对方会接受、还价、拒绝还是离开？临近结束时会不会不同？
3. 如果对方还价，可能离自己的底价还有多远？

LLM 输出概率分布，规划器枚举不同的报价与后续让步路径，比较期望收益，执行最好路径的第一步。生成器只负责把已确定的动作说出来。下一轮从完整的本局公开历史重新预测，不额外乘入上一轮的后验，避免重复计入相同证据；换一局不保留预测或卖方记忆。

## 实现边界与复用

- 注册方法：`bpg_online_episode`。
- [预测模块](/work5/qixint/negotiation_final/framework/bpg_online.py)：JSON 校验、后验离散化、响应概率插值、还价分布、调用记录。
- [SimpleEnv 适配器](/work5/qixint/negotiation_final/Simple_Env/buyer/bpg_online_buyer.py)：显式白名单读取公开场景字段、清除私有 Thought／think 标签、组装协议动作。
- `OnlineDecisionPlanner` 继承原 `DecisionPlanner`，直接复用 `schedules`、`value_of_schedules`、`plan` 和动作约束。只替换初始化及响应预测接口，不运行需要拟合 sklearn 模型的构造函数。
- 保留未来可接受还价的价值计算；不读取旧版 counter table。还价离散 CDF 由本轮 LLM 输出构造。
- 语言生成使用共享默认提示词，不读取历史上经过开发集选择的 `gen_firm` 文件。生成失败的模板回退与每次尝试均记录。
- 所有买方预测、生成和重试的原始提示、输出、tokens、模型与耗时写入每轮 trace。无效预测最多按校验错误重试一次；再次失败则整局记录失败，不回退到人工底价或旧拟合模型。
- 环境规定卖方不能接受不高于成本的买方报价。若 LLM 给这些动作分配概率，代码将其置零，按原相对比例重新归一化剩余反应，并记录 `protocol_projections`。这是已知协议约束，不是拟合出来的接受参数；如果剩余动作全部为零，仍报错／重试，不填默认值。

**尚有固定设计选择。** 底价网格沿用共享核心的预算比例 0.05–1.20；LLM 给出 12 个分箱的质量，箱内均匀分配到网格。响应表示为 3 个时间锚点 × 5 个报价减底价锚点 × 4 类动作。还价用 6 个相对位置的离散分布。报价步长 0.01、终点步长 0.025、路径形状 0.5/1/2/3、最低报价 0.15 均为继承的搜索设计，不是当前卖方上估计出来的反应规律。

这是一种紧凑的近似模型：未来反应主要依赖利润空间和剩余时间，没有独立输入假想的未来话术或让步步幅；还价分布在本轮规划中不随未来阶段变化。不能把这种近似描述成精确的卖方模拟。

**与旧 fitted BPG 的直接差值不是干净的来源消融。** 新接口的响应表示、默认生成提示和支持下界与旧主版本存在差异。后续第二、三类应使用同一接口／表示、同一候选计划、同一生成器，只改变参数来自 LLM 单局推断、固定训练集拟合或源卖方拟合。Arena 迁移再固定接口及规划核心，仅适配效用和协议。

## 已做验证与实时记录

[自动测试](/work5/qixint/negotiation_final/tests/test_bpg_online.py) 的 5 项测试通过，验证：概率有限且归一化、环境禁止低于成本接受、还价 CDF 正确、共享规划方法未重写、不同预测改变计划估值、私有成本访问会触发异常且实际未被访问、私有 Thought 不出现在任何模型提示、构造与行动不读取文件／拟合组件、重复使用买方对象不保留上一局历史、格式重试次数有上限且留下记录。另外 AgenticPay 评分修复的 2 项测试通过。

运行命令：

```bash
cd /work5/qixint/negotiation_final
/work5/qixint/miniconda3/envs/research/bin/python -m unittest tests.test_bpg_online -v
```

真实模型检查使用开发集 `dev64_from802.jsonl` 的前 2 项，14B 买方／14B 卖方，每项 1 局、6 轮上限、单并发。复用 AgenticPay 已启动的本地服务，目的是检查协议，不作为主实验或 30B 效果结论。

- 首轮 `smoke14b`：2 局在首次预测时失败；模型给出全零概率，校验正确拒绝。原始输出和失败记录完整保留。
- 修订仅针对格式有效性：明确没有证据时应输出不确定分布，增加一次 schema 错误反馈。没有读取成交收益或真实成本来调提示。
- 第二轮 `smoke14b_v2`：被共享模型服务停止打断，子进程按记录终止；不是预测有效性或收益结果。
- 第三轮 `smoke14b_v3`：第一局 `other_0032` 在第 5 轮以 55.99（等于预算）成交，reward=0；10 次买方模型调用、零预测重试、零话术回退、零计划约束修正。说明流程运行，**不说明收益好**。第二局模型在成本相等处预测了正接受概率，格式反馈一次仍未改正，记录失败。由此将已知协议约束改为显式投影，保留原始输出和修正计数；未依据收益调整预测或策略。
- 第四轮仅验证这一协议修复；调用超时 180 秒，并限制 CPU 数值库线程避免过度争用。当前状态：[status.json](/work5/qixint/negotiation_final/runs/simple_online_20261102/smoke14b_v4/status.json)。
- 完整运行配置与源码快照：[manifest.json](/work5/qixint/negotiation_final/runs/simple_online_20261102/smoke14b_v4/manifest.json)。
- 过程日志：[driver.log](/work5/qixint/negotiation_final/runs/simple_online_20261102/smoke14b_v4/driver.log)。

第四轮已完成 2/2 局，运行前后源码哈希一致，未记录失败；[审计记录](/work5/qixint/negotiation_final/runs/simple_online_20261102/smoke14b_v4/audit.json)。

| 开发样例 | 完整结果 | Reward | 买方调用／tokens | 协议投影 |
|---|---|---:|---:|---:|
| other_0032 | 第 5 轮以预算 55.99 成交 | 0 | 10／9,108 | 0 单元 |
| electronics_0219 | 第 5 轮卖方退出；该样例卖方成本高于买方预算，无双方可行成交区间 | 0 | 10／9,608 | 3 个概率单元 |

两局均无预测重试、话术模板回退、动作格式错误或计划约束修正。第二局的 3 个单元因禁止成本处接受而投影，不能漏报为“模型完全遵守约束”。这验证了完整接口，也暴露第一局没有争取到剩余收益；两个开发样例不足以评估方法效果。表中只统计买方调用 tokens，不冒充买卖双方总成本。

启动一次新的验证批次（已有目录会拒绝覆盖）：

```bash
cd /work5/qixint/negotiation_final
/work5/qixint/miniconda3/envs/research/bin/python -u tools/run_simple_online_smoke_20261102.py \
  --model openai@http://127.0.0.1:8006/v1:Qwen3-14B \
  --num 2 --out /work5/qixint/negotiation_final/runs/simple_online_20261102/new_smoke
```

正式效果评测仍需在冻结接口后，配对 Direct／OS 与新版本，记录实际 tokens／耗时以及无效局率。不能在两个开发样例跑通后声称收益超过 OS，也不能忽略更高推理成本。

## AgenticPay 独立继续

SimpleEnv 新增实现没有修改 AgenticPay 冻结清单中的文件。独立继续 AgenticPay 时，发现 OS 的一项模拟给出超过官方最高 100 分的 108.25 分，触发 smoke 门槛。已单独修复为一次公开 schema／评分范围反馈重试，归档旧 Direct／OS smoke 及冻结清单，再冻结新的 218 项哈希并重新运行。所有修复调用计入推理成本。

现有监督程序继续依次执行 smoke → 14 个一买多卖任务的 Direct／OS／OG／BPG 主比较 → fixed-cap 检查；只有全部 smoke 校验通过才进入正式批次。

截至 2026-11-02 15:58 北京时间，五种方法的 **20/20 个 smoke 任务全部通过**，最终 evaluator failure 和 candidate parse fallback 均为 0；已自动进入 `primary` 的 Direct、seed=202611021。主比较仍在运行，不能将 smoke 均值当成正式效果。

全量逐任务结果和后续 Llama 未见卖方、买方 30B／卖方 30B 配置，继续由[综合报告](/work5/qixint/negotiation_final/docs/shared/2026-11-02_BPG_Wrapup综合报告_持续更新_CN.md)记录。SimpleEnv 新预测不混入 AgenticPay 已冻结主版本。
