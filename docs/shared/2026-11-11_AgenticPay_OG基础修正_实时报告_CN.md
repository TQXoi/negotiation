# AgenticPay：以 OG 为默认策略的修正实验

状态：complete_negative_development；北京时间：2026-11-11T03:57:45.997192+08:00。

上一轮已完成486局：确认集Qwen卖方 public_mean 80.58，OG 72.15；差值+8.42，场景聚类CI [-1.36, 20.29]、Holm p=0.111，未达显著。
Llama卖方 public_mean 22.92，OG 59.59；差值−36.67，Holm p=0.031。公开反应预测未形成跨卖方稳定优势。
Llama上public_mean有15/42局已成交但非正分，OG为1/42。低开价/降价诱发低于卖方底价的成交是待检验机制；底价只用于事后诊断，不输入新算法。

本轮五组：OG；OG小幅修正（均值）；OG小幅修正（配对优势门槛，预指定主版本）；公开规划35%开局；同一公开规划50%开局。
修正版本只使用当前对话，默认OG，至少两次可用反应后比较当前动作；所有模拟都接同一OG后续策略。
保守门槛是模型内部的判断，不是经过校准的置信界。50%开局消融只改开局，不删除后续低价候选。

开发：Qwen/Llama各14任务×2seeds×5组。主版本在两设置各不低于OG超过1分、且平均增益≥3才进入独立确认。
确认：OG、主版本、50%开局规划，各设置14任务×3新seeds。最高552局，包含20局smoke。未过门槛保留负结果并停止本轮。
任务和模型已经见过，不声称未见泛化。没有离线拟合，但有人工模型假设。

| 阶段/设置/版本 | 完成/计划 | BuyerScore | 成交但非正分 | 决策偏离OG/总决策 |
|---|---:|---:|---:|---:|
| smoke_primary/primary/og | 2/2 | 91.824 | 0 | — |
| smoke_primary/primary/residual_mean | 2/2 | 91.363 | 0 | 0/15 |
| smoke_primary/primary/residual_robust | 2/2 | 91.363 | 0 | 0/15 |
| smoke_primary/primary/public_open35 | 2/2 | 92.280 | 0 | — |
| smoke_primary/primary/public_open50 | 2/2 | 91.813 | 0 | — |
| smoke_unseen_seller/unseen_seller/og | 2/2 | 87.262 | 0 | — |
| smoke_unseen_seller/unseen_seller/residual_mean | 2/2 | -2.605 | 1 | 0/55 |
| smoke_unseen_seller/unseen_seller/residual_robust | 2/2 | 43.001 | 1 | 0/38 |
| smoke_unseen_seller/unseen_seller/public_open35 | 2/2 | -2.212 | 1 | — |
| smoke_unseen_seller/unseen_seller/public_open50 | 2/2 | 43.993 | 1 | — |
| development_primary/primary/og | 28/28 | 76.607 | 3 | — |
| development_primary/primary/residual_mean | 28/28 | 70.186 | 5 | 1/223 |
| development_primary/primary/residual_robust | 28/28 | 76.392 | 3 | 0/225 |
| development_primary/primary/public_open35 | 28/28 | 80.068 | 2 | — |
| development_primary/primary/public_open50 | 28/28 | 75.549 | 5 | — |
| development_unseen_seller/unseen_seller/og | 28/28 | 61.400 | 2 | — |
| development_unseen_seller/unseen_seller/residual_mean | 28/28 | 48.813 | 3 | 8/427 |
| development_unseen_seller/unseen_seller/residual_robust | 28/28 | 57.842 | 2 | 8/389 |
| development_unseen_seller/unseen_seller/public_open35 | 28/28 | 15.208 | 13 | — |
| development_unseen_seller/unseen_seller/public_open50 | 28/28 | 27.940 | 8 | — |

## gate

```json
{
  "passes_gate": false,
  "development_deltas": {
    "primary": -0.2145873278028887,
    "unseen_seller": -3.5571410445295655
  },
  "version": "residual_robust",
  "confirmation_unread": true
}
```

部分结果仅作运行监控。失败局保留；协议/服务错误停止并写needs_attention，不重跑低分。

{}

<!-- COMPLETED_ACTION_AUDIT_20261111 -->

## 完成后的动作审计

本轮完成20局协议检查及280局开发实验，均通过执行审计；因未过预定门槛，未进入3-seed确认。目前该监督进程的实验队列已结束，不应描述为仍在跑确认实验。

保守修正版在Qwen的225次决策中，实际偏离OG为0次；在Llama的389次决策中偏离8次，全部在Task1。均值修正版分别偏离1/223和8/427次。将每条实际动作与同一公开历史下原OG动作重新计算比较，偏离标记没有不一致。

因此当前证据是：小幅修正版本几乎退回OG，尚未证明对手理解带来了有效的策略改善。Qwen保守版与OG的分差不能归因于报价策略改变；语言生成、卖方响应或执行差异需进一步分离。也不能把Llama的全部分差归因于那8次调整。

仅把公开规划开局由35%改为50%，Llama平均分从15.21升至27.94，仍远低于OG的61.40；成交但非正分的局数从13/28减至8/28。因此提高开局有一定缓解迹象，但不能解决后续规划和有效成交问题。Qwen相应由80.07降至75.55，没有形成统一提升。

这些是2-seed开发结果，不作显著性或泛化结论。下一步诊断应先分离相同报价策略下的轨迹差异，再评估更有意义的动作选择和增益估计，避免继续调整一个几乎不改变动作的门槛。

审计文件：runs/ap_og_anchor_20261111_r1/completed_action_audit.json。
