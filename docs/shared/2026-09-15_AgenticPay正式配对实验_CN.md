# AgenticPay 修复后正式配对实验：冻结协议与审计记录

本实验补齐修复后的 `multi_products_multi_seller` 29/29、四拓扑 all-116、八拓扑 all-231，以及只替换 Buyer 1 的 multi-buyer 116。正式 run root 是 `runs/agenticpay/formal_seeded_20260915/`；`live_report.md` 会定时更新，全部严格审计通过后生成 `final_report.md`。在最终报告出现前，任何均值和差值都只属于探索性进度，不作性能主张。

## 固定比较条件

三个种子为 `20260915, 20260916, 20260917`。每个 seed 的 all-buyer 阶段依次运行 Task5 smoke、`multi_products_multi_seller` 29、四拓扑 all-116、八拓扑 all-231；后两阶段扩充同一 JSONL，已经有唯一有效行的格会跳过，因此它们不是重复计费的独立 rollout。四种 buyer 条件固定为 Direct、CoT、full framework、V60。focal-only 阶段在四个 multi-buyer family 的 116 个任务上比较 repo-native、Direct、CoT、full、V60，非 focal buyer 保留官方原生 `BuyerAgent`。

Buyer 和 seller 均使用本地 `/work5/qixint/models/Qwen3-30B-A3B-Instruct-2507`，API alias 为 `Qwen3-30B-A3B-Instruct-2507-base`，seller variant 为 `native`。V60 使用既有 AWR checkpoint，SHA256 为 `a51da150bb03dd46fbfa898efcb7128c93b0a07d591d09f1d50bcf95de134051`。seller、scorer、task 参数和协议脚本在四种条件间不改变。

本地 vLLM 服务的启动参数、GPU 选择、launcher SHA 与日志位置单独固化在 `model_server_config.json`；代码 HEAD、runner patch 和源码 SHA 在同一 run root 中。该服务只绑定本机 `127.0.0.1:8002`。

Python、NumPy、Torch 的 task 随机状态在每个 task×variant 前重置到该 seed。本地 OpenAI 兼容客户端又把该 seed 与完整请求内容哈希成 vLLM 请求 `seed`；同一个请求可在 resume 后重现。变体改变了 buyer 表达和后续公开历史时，seller 后续请求内容也可能改变，因而配对保证相同起始任务、模型、seller policy 与随机控制，而不是强迫不同谈判轨迹收到同一句 seller 回复。

统一上下文策略为窗口 `12288`、输出上限 `2048`、字符/token 安全估计 `1.75`、保留 `2048` token 安全余量。它同时作用于所有 buyer 条件和原生 seller。长上下文压缩只保留最近完整轮次及规则尾部，`context_audit.jsonl` 记录压缩长度和 prompt 哈希，不记录私有 prompt 原文。策略值写入每个 manifest 与有效/错误行，以防续跑混用不同配置。

## 有效行、错误和断点续跑

`task_results.jsonl` 保留所有原始行；审计以 task path、seed、variant、focal index、buyer/seller model、seller variant 和请求 seed 对齐，每个预期格必须恰好有一条有效、有限的任务级 BuyerScore 行。通常它直接来自官方 top-level `buyer_score`。`only_multi_products` 少数任务缺少该字段时，runner 明确使用官方 per-product BuyerScore 的算术平均作为 task macro，并在行中标记 `buyer_score_source=macro_product_results`；all-231 报告会单列这些格，不能把该宏平均称为官方 top-level aggregate。focal multi-buyer 的 aggregate BuyerScore 全部直接来自官方 top-level 摘要，不使用这个宏平均。运行器要求源 `summary.json` 对应当前官方 task，并把官方在部分任务名后追加 family 后缀的命名视为同一 task。错误行只供审计，绝不计作 no-deal，也不进入 BuyerScore、agreement 或 Buyer 1 指标的分母。真正的 timeout/no-deal 由官方摘要给出，仍是有效 episode。

八拓扑扩展的静态预检还发现官方 `single_buyer_product_seller/Task14_s11_taxi_1.py` 在源代码里把摘要 `task` 固定写成 `Task4_s1_taxi_ride_negotiation`，但输出文件仍按 Task14 脚本名保存。runner 为这一条源脚本添加了显式别名校验，仍拒绝其他 task 的摘要；它只修正记录身份判断，不改官方 score。

每一阶段保存精确 task manifest、stdout、逐行结果、严格审计 JSON、`stage_history.jsonl`。历史写明每次 `attempt` 和续跑前原始行数；若严格审计发现未回填的格，调度器最多重试三次，只重新执行未完成格。预期验收是所有格唯一有效、最终未解决错误为零，并分别披露原始 API/runner 错误及重试后是否归零。三种 seed 的任务聚类 paired bootstrap CI 由 `tools/analyze_agenticpay_formal_matrix.py` 产生，并按 task family 分层报告。

focal 的主分数仍是官方 aggregate `BuyerScore`；另外直接抄取 `buyer1_reward` 为 Buyer 1 native reward，并把 `selected_buyer=1` 作为被选中事件，无成交的 `selected_buyer=null` 记为未被选中。没有重新定义 focal BuyerScore。四个 multi-buyer family 的 116 个脚本已静态检查，首个 BuyerAgent 构造对象均为 `buyer1`；有效行还要求实际只替换一个 buyer 实例，审计见 `focal_constructor_audit.json`。

## 已完成的诊断与在线 smoke

诊断 run `runs/agenticpay/formal_20260915/` 与正式分母隔离：Task5 首次缺少 checkpoint 形成 1 条 runner error，重试后成功；随后 29-task 的未冻结请求 seed 版本产生 5 条 API 400，上下文长度超出 12288。该 run 的 59 条原始行仅用于配置审计，不能与新协议的分数作配对比较。

正式协议的 seed `20260915` Task5 真实 smoke 于 2026-09-15 15:04 UTC 完成：1/1 唯一有效，0 API、adapter、runner error，0 重复，官方 BuyerScore `22.650629652140097`。29-task 原始一遍随后暴露了部分官方 Task15–Task29 的摘要 task 名追加 family 后缀；新加的严格相等校验误报为 runner error。这个校验已修复并有回归测试，原误报行保留审计，自动 attempt 2 已按同一冻结生成配置完成回填。`protocol_events.jsonl`、修复前后源码 SHA 和 patch 记录这次纯 runner 校验修复；buyer 方法与 seller 行为没有改变。

**seed `20260915` 的 29-task 阶段现已闭合。** 2026-09-15 16:01 UTC 的 `family29.audit.json` 给出 116/116 唯一有效格、reward 分母 116、0 未解决错误、0 API failure、0 有效重复、0 product-macro fallback。attempt 1 的 40 条过严命名校验误报作为原始错误审计保留，attempt 2 在续跑前 116 行的边界上重新执行这 40 格，40 条新增行全有效且 0 修复后 runner/API 错误。单 seed 的官方 BuyerScore 均值：Direct 23.5166、CoT 22.7880、full 23.2305、V60 40.2013；三 seed paired CI 尚未得出，不能据此宣称显著领先。调度器已扩充到同 seed 的 all-116。

代码验证：`tests/`、`Simple_Env/tests/`、`NegotiationArena/tests/`、`AgenticPay_Env/tests/` 共 187 项通过；新增的行有效性、seed/resume、focal null-selection、官方 task 后缀、评分来源与修复前后错误边界回归 15 项通过。报告和审计脚本在 `tools/`，正式调度与监视器在 `scripts/`。
