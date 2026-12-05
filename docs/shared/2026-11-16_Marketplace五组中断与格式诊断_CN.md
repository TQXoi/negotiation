# Marketplace 五组实验中断与格式诊断

北京时间 2026-11-16T13:39:58.800216+08:00；状态 complete。

## 当前可报告结果

五组 20261116_r0 在首个开发 seed 的 OS 阶段停止。official、fixed_batch、OG-adapted 均完成 3 客户、效用 0、成交 0/3；OS 未完成，BPG 尚未执行。这些零分不能用作方法排名：此前能成交的 fixed_batch 也退化，说明必须排查新适配。固定询问的 18 次卖方响应全部是 text，没有结构化订单。OS 的失败输出出现字符串中嵌入重复 JSON 片段、4096 token 截断和超出剩余模拟轮数。

## 本轮限定诊断

暂停整批重跑。固定两个历史上成功生成订单的卖方请求，每个比较五种 schema/提示组合；固定一个失败的 OS 评估请求，比较原版和显式格式、字符串/轮数上限版本。共 12 个单请求，无格式重试。模型仍 Qwen3-14B，统一 guidance 紧凑 JSON 解码；只诊断接口，不统计为谈判收益。这里使用历史固定请求和已见场景，不属于新泛化实验；不得据此挑选有利交易结果。

| 请求 | 版本 | HTTP | 结束原因 | 动作/轨迹数 | 输出 token |
|---|---|---:|---|---|---:|
| seller_1 | legacy_old_prompt | 200 | stop | text | 144 |
| seller_1 | branch_old_prompt | 200 | stop | text | 137 |
| seller_1 | branch_generic_prompt | 200 | stop | text | 142 |
| seller_1 | branch_role_schema | 200 | stop | text | 146 |
| seller_1 | legacy_role_schema | 200 | stop | text | 156 |
| seller_2 | legacy_old_prompt | 200 | stop | text | 139 |
| seller_2 | branch_old_prompt | 200 | stop | text | 132 |
| seller_2 | branch_generic_prompt | 200 | stop | text | 131 |
| seller_2 | branch_role_schema | 200 | stop | text | 118 |
| seller_2 | legacy_role_schema | 200 | stop | text | 148 |
| os_failed | original | 200 | length | None | 4096 |
| os_failed | bounded_explicit_schema | 200 | stop | 1 | 70 |

诊断不自动触发整批实验。须先检查订单字段、OS 模拟有效性和完整交易链，再冻结新配置。

```json
{}
```

原始记录：/work5/qixint/negotiation_final/runs/marketplace_transport_diagnostic_20261116_r0

## 完成后的解释

12/12 固定请求完成，没有重试。两个卖方上下文各 5 种配置，全部返回 text，均没有 order_proposal；其中第二个上下文对应的商家具备全部需求。换回旧 schema/提示或增加角色专用说明仍未恢复订单。因此不能把问题简单归因于通用买方提示，也不能宣称卖方协议已经修复；下一步应隔离解码后端及原配置差异，再验证完整订单—支付链。第一例商家缺少 Large Groups，返回拒绝/文字本身可以合理，不能把每个文字回复都判为错误。

OS 原请求再次 4096 token 截断且 JSON 不完整；显式 schema 加动态轮数和文本长度上限的组合用 70 token 正常结束，输出 1 个模拟回合、无购买、支付 0。通过现有 Continuation 类型和 rollout_score 一致性检查，且不超过剩余 18 回合与每段 240 字符限制。这是一个故障请求的恢复，不证明预测准确、模拟充分或完整 OS 比较已经通过；组合修改尚未分离各因素贡献。

本轮模型服务已退出，未自动启动全量队列。所有原始请求、响应、旧负结果和本次版本均保留。此前有效收益结论仍为：开发 3 seeds 上 BPG nocost 与固定批量询问同为 21.2600，contractors 一个 seed 上二者同为 609.983，官方为 503.436；尚无 BPG 超过 OG/OS 的证据。
