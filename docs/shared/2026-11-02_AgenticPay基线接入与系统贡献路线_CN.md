# AgenticPay 基线接入与系统贡献路线

## 研究目标调整

主贡献可以是 belief–planner 整体的结构化搜索与规划：在相同公开信息、合法行动、环境与预算下，获得更好的目标买方收益。belief 独立增益不再是论文成立的必要条件。机制实验用于解释边界，不为追求单模块显著而改实验。

## 不必自行发明所有市场设置

第一层直接用 AgenticPay 论文版原生任务：only_multi_seller 的2/3卖家、parallel/sequential；再扩到 multi_products_multi_seller、multi_buyer_multi_seller 和完整 topology。使用既有官方成交与计分，不更改成对我们有利的规则。

第二层仅更换卖家端模型/提示，市场任务保持不变，属于对手迁移；混合人设在同一个市场需要新增按seller身份的配置，目前接口只支持所有卖家统一换骨干。

第三层才是5卖家、不同成本相关性、不同总消息预算等自定义压力测试；需独立命名并固定场景种子，不能称官方原生结果。任何新增场景对所有baseline提供同样的信息与行动权限，不影响建立公平对照。

## 本次新增代码

- `framework/bpg/agenticpay_baselines.py`：纯公开信息baseline，不加载BPG checkpoint或oracle底价。
- `tools/agenticpay_baseline_repro.py`：单独runner，复用历史paper runner的官方任务执行，不修改历史复现脚本。
- `tools/test_agenticpay_baselines.py`：四项控制和环境集成测试。

支持 `--buyer-impl`：

| 方法 | 行动生成/选择 | 定位 |
|---|---|---|
| native | 官方原生买方 | 官方参照 |
| direct_safe | 一次战略提示，结构化动作投影 | OS actor的单样本对照；不是原生prompt的逐字复现 |
| bon_eval | N次独立战略候选，每个候选直接评分 | 分离搜索与模拟作用 |
| os_adapted | N次独立战略候选，每候选一次完整未来对话模拟，按预测BuyerScore选择 | OS思想的AgenticPay适配，非作者官方实现 |
| linear | 0.5预算起步，按轮次线性让步至预算；可精确接受当前ask | 无学习的简单策略，并行时由官方调度对各卖家应用 |
| meet_ask | ask在预算内即精确接受；没有ask时给预算 | 执行协议的低复杂度参照 |
| bpg | 既有BPG/联合BPG，模式由BPG_AP_MODE指定 | 主方法；建议显式指定冻结v1产物 |

新增策略统一渲染中性价格消息并约束预算，避免某个baseline只因出价格式错误失败。OS与BoN保留原始候选、投影结果、逐候选预测、提示与选择日志。当前OS候选是结构化动作而非原论文的完整自然语言消息，未来模拟也是序列化生成式估值，不是调用真实卖家获取答案。

每次决策默认OS 5次候选+5次评估；direct 1次；linear/meet_ask零次决策模型调用。比较必须同时报告收益与token/调用/时延成本，不声称算力已经匹配。也不能将linear标为完整OG-Narrator或CANO；这些需要各自忠实实现。

## 多卖家权限和局限

OS看到当前线程和环境公开的其他conversation_history线程，以及买方预算、公开报价。不会将current_state/context整体序列化，以避免混入seller_min_price。只保留公开商品字段。公开对话中卖家自行透露的成本允许使用。

AgenticPay环境决定线程调用顺序，baseline没有自行跳过一个seller或改变调度的权限。当前适配在这些线程内选报价，不能声称已经实现任意多卖家搜索/调度的完整OS。要比较调度能力，需另做所有策略共享行动接口的实验。

OS按论文版官方BuyerScore公式估值，未知卖家底价只能从公开证据推断；不访问TRUE_SELLER_MINS。其估值准确性和多商品汇总目标仍待实测核验。所有买方会被替换；此runner尚不是focal-only，不能用aggregate分数宣称目标买方自身收益改善。

seed由runner记录；卖家请求与买方评估请求分开处理，增加OS评估调用不会推进卖家seed。BPG的既有Generator另有调用路径，真正的共同随机数/计算预算对齐仍需正式跑前审计，不能仅凭同seed就宣称完全对齐。

## 验证状态

已通过4项测试：隐藏底价不进入所有新增模型提示及跨线程信息可见；预算/精确接受/解析兜底；生成的子进程代码编译；OS-adapted输出通过原版双卖家环境step并正确成交。

测试使用Fake模型，验证工程协议，不验证LLM战略质量。已dry-run枚举原生多卖家任务。尚未进行真实模型冒烟、收益比较、模型混合或focal-only扩展。

## 如何运行

研究Python：`/work5/qixint/miniconda3/envs/research/bin/python`。runner不隐式启动GPU服务，需已有OpenAI兼容endpoint。示例使用占位服务端口8006，应先确认实际服务。

```bash
/work5/qixint/miniconda3/envs/research/bin/python tools/agenticpay_baseline_repro.py \
  --buyer-impl os_adapted --served-model Qwen3-14B \
  --endpoint http://127.0.0.1:8006/v1/chat/completions \
  --tasks only_multi_seller/Task1_,only_multi_seller/Task2_,only_multi_seller/Task3_,only_multi_seller/Task4_ \
  --seed 20261102 --n 5 --workers 4 \
  --out runs/agenticpay_os_adapted/pilot_os
```

替换buyer-impl和输出目录，比较direct_safe、bon_eval、linear、meet_ask、native。BPG对照设置 `BPG_AP_MODE=joint` 与 `BPG_AP_ARTIFACTS=checkpoints/bpg/agenticpay_paper_v1`，同时保留mode=full的逐对基线。参数不能在同一输出目录内改变；配置与任务/新代码哈希会检查。`--dry-run`只列举任务，不调用模型。

## 推荐正式实验顺序

1. 原生4个结构任务做真实模型冒烟，覆盖2/3卖家和parallel/sequential；核查完成状态、价格等式、公共信息、LLM错误、调用预算与评分。
2. 冻结一个完整BPG版本，对全部only_multi_seller任务运行native/direct_safe/bon_eval/os_adapted/linear/BPG逐对/BPG联合，多seed配对；收益和计算成本并列，报告最强baseline而不只报direct。
3. 冻结方法后换卖家骨干，扩展其他原生多卖家topology；多买家主张前补focal-only接口和自身收益指标。
4. 最后再设计自定义数量、异质性与消息预算压力测试。无需等待belief单独显著，但不得把整体胜利解释成belief已被单独证明。

本次完成的是可测试的初版baseline接入；真实模型比较和全面公平性审计仍待执行。
