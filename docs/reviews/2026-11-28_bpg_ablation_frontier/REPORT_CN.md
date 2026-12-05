# BPG 消融与前沿模型：本轮结果

整局 pilot：120/120 局；已完成。

**证据范围：本轮是 4 个 automotive 商品的 pilot，不支持总体优劣或显著性结论。前沿模型部分没有完整在线对局。**

## 整局组件消融

| 配置 | neutral reward / 成交 | unyielding reward / 成交 |
|---|---:|---:|
| 完整 Z3 (`z3_full`) | 0.345 / 3/4 | 0.065 / 1/4 |
| 去掉成本 prior (`z3_no_prior`) | 0.556 / 4/4 | 0.000 / 0/4 |
| 去掉时间曲线 (`z3_no_schedule`) | 0.244 / 1/4 | 0.033 / 1/4 |
| 同时去掉 prior 与曲线 (`z3_no_prior_no_schedule`) | 0.404 / 3/4 | 0.000 / 0/4 |
| 去掉语言信号 (`z3_no_language`) | 0.737 / 4/4 | 0.191 / 2/4 |
| 去掉动作反馈 (`z3_no_action_signal`) | 0.905 / 4/4 | 0.065 / 1/4 |
| 冻结 belief 更新 (`z3_frozen_belief`) | 0.894 / 4/4 | 0.000 / 0/4 |
| 去掉风险机制组 (`z3_no_risk`) | 0.554 / 3/4 | 0.018 / 1/4 |
| 去掉提前接受 (`z3_no_early_accept`) | 0.727 / 4/4 | 0.079 / 1/4 |
| 去掉最小让步幅度 (`z3_no_min_step`) | 0.630 / 3/4 | 0.083 / 2/4 |
| 去掉 belief 价格边界 (`z3_no_belief_bounds`) | 0.668 / 4/4 | 0.018 / 1/4 |
| 去掉末轮接受规则 (`z3_no_terminal_accept`) | 0.681 / 3/4 | 0.000 / 0/4 |
| 模板替代 Generator (`z3_template_generator`) | 0.847 / 4/4 | 0.077 / 2/4 |
| 仅曲线与保留规则 (`z3_skeleton_only`) | 0.603 / 4/4 | 0.100 / 2/4 |
| OG 对照 (`og_narrator_v2`) | 0.757 / 4/4 | 0.000 / 1/4 |

2×2 交互项（full − no_prior − no_schedule + no_both）：
- neutral: -0.052；每格仅 4 局，不能作统计推断。
- unyielding: +0.032；每格仅 4 局，不能作统计推断。

invalid / overbudget 合计 0 局。卖家沿用原环境监管逻辑；整局日志没有单独的原始卖家 fallback 计数，不能据此宣称 fallback 为零。

## 前沿模型：同状态 BPG vs direct

| 状态 | BPG 报价 | direct 报价 |
|---|---:|---:|
| neutral_r1 | 600.00 | 560.00 |
| neutral_r3 | 720.00 | 650.00 |
| neutral_r5 | 740.00 | 730.00 |
| unyielding_r3 | 750.00 | 725.00 |
| unyielding_r5 | 850.00 | 850.00 |

BPG 有 4/5 次报价高于 direct，1/5 相同；这不是胜率、收益提升或更优策略的证据。五个状态来自同一商品，所有动作均为合法 OFFER。BPG 的输出区分了公开证据与未知成本；本轮尚未检验 belief 的概率校准。

用量：21/24 次尝试，20 次成功；input 39,802、output 2,125 tokens（其中报告 reasoning 286）；单次最大 input 2367、output 234。按公开 API 单价折算约 US$0.1009，**不是订阅实际账单**。保留剩余 3 次，不继续消耗。

## 独立 30B 的即时回应探测

| 状态 | 方法 | 买家价 | 卖家即时动作 | 卖家价 |
|---|---|---:|---|---:|
| neutral_r1 | bpg | 600.00 | offer | 850.0 |
| neutral_r1 | direct | 560.00 | reject | None |
| neutral_r3 | bpg | 720.00 | offer | 850.0 |
| neutral_r3 | direct | 650.00 | offer | 850.0 |
| neutral_r5 | bpg | 740.00 | walk_away | None |
| neutral_r5 | direct | 730.00 | offer | 795.0 |
| unyielding_r3 | bpg | 750.00 | reject | None |
| unyielding_r3 | direct | 725.00 | reject | None |
| unyielding_r5 | bpg | 850.00 | reject | None |
| unyielding_r5 | direct | 850.00 | reject | None |

即时成交 0/10；环境修改原始卖家回复 0/10。这些只是一次回应；未继续的状态不能记成整局 no-deal，更不能用原轨迹结局给新动作评分。

## 当前判断与下一步

本轮没有支持“前沿模型直接 BPG 已经很好”的证据。它可以遵守接口并在没有外部 prior/数值策略的条件下作出决策，但对这个高成本商品仍多次提出低于真实成本的价格（真实成本仅用于事后分析，没有进入前沿提示词）。完整对局、独立商品和概率校准仍未验证。

组件 pilot 中完整 Z3 并非所有条件下最优，不能因历史均值较好就把每条手工规则视为必要。由于每组只有 4 个商品、1 个 rollout，差异混合了商品特性、随机卖家响应与组件作用；下一步优先扩展 prior×曲线四组，再复核语言、动作信号、提前接受、Generator 等较大差异。应重新运行配对实验，而非挑本轮最高配置当成定论。

完整设计、消融精确定义、预算边界和复现实验入口见 [DESIGN_CN.md](DESIGN_CN.md)。原始结果目录为 `runs/component_ablation_20261128/` 与 `runs/frontier_smoke_20261128/`，来源哈希在 `evidence.json`。
