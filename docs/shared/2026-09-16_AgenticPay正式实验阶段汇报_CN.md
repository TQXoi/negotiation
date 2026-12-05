# AgenticPay 正式配对实验阶段汇报（非最终）

> **数据截止：2026-09-16T13:18:38.082874+00:00。本报告是运行中快照，只包含 seed `20260915`；不能作为三 seed 最终结论。**

快照：`/work5/qixint/negotiation_final/runs/agenticpay/formal_seeded_20260915/stage_briefing_snapshot_20260916T131837Z`。当前去重实际 rollout 进度为 **1240/4512 （27.5%）**。family-29、all-116 是 all-231 的嵌套分析总体，因此不重复计入实际 rollout 进度。

## 当前阶段

| 总体 | 任务/seed | seed 1 有效/预期 | 三 seed 计划 | 状态 |
|---|---|---|---|---|
| 多商品×多卖家 29 | 29 | 116/116 | 116/348 | seed 1 闭合 |
| 四拓扑 all-116 | 116 | 464/464 | 464/1392 | seed 1 闭合 |
| 八拓扑 all-231 | 231 | 924/924 | 924/2772 | seed 1 闭合 |
| 多买家 Buyer 1 focal-116 | 116 | 316/580 | 316/1740 | seed 1 运行中 |

seed 20260916、20260917 尚未开始。当前 focal-116 的变体覆盖不相等，未完成变体的均值受 task 执行顺序影响，不用于变体优劣判断。

## 已闭合的 seed 20260915 结果

### 多商品×多卖家 29

| 变体 | n | 官方 BuyerScore | agreement |
|---|---|---|---|
| Direct | 29 | 23.517 | 1.000 |
| CoT | 29 | 22.788 | 1.000 |
| full | 29 | 23.231 | 1.000 |
| V60 | 29 | 40.201 | 1.000 |

探索性单-seed配对差值（V60 − 对照；以 task 聚类 bootstrap 4000 次）：

| 对照 | task 聚类 | Δ | 95% CI | 区间 |
|---|---|---|---|---|
| Direct | 29 | 16.685 | [7.241, 26.020] | 区间全正 |
| CoT | 29 | 17.413 | [7.832, 27.049] | 区间全正 |
| full | 29 | 16.971 | [7.276, 26.594] | 区间全正 |

### 四拓扑 all-116

| 变体 | n | 官方 BuyerScore | agreement |
|---|---|---|---|
| Direct | 116 | 27.374 | 0.871 |
| CoT | 116 | 27.787 | 0.871 |
| full | 116 | 29.271 | 0.879 |
| V60 | 116 | 41.867 | 0.957 |

探索性单-seed配对差值（V60 − 对照；以 task 聚类 bootstrap 4000 次）：

| 对照 | task 聚类 | Δ | 95% CI | 区间 |
|---|---|---|---|---|
| Direct | 116 | 14.493 | [9.824, 19.096] | 区间全正 |
| CoT | 116 | 14.080 | [9.515, 18.633] | 区间全正 |
| full | 116 | 12.596 | [7.991, 17.149] | 区间全正 |

### 八拓扑 all-231

all-231 有 4 个有效格采用 per-product 原生 BuyerScore 的 task macro fallback；该列因此称 task-level score。

| 变体 | n | task-level score | agreement | macro fallback |
|---|---|---|---|---|
| Direct | 231 | 24.768 | 0.848 | 1 |
| CoT | 231 | 25.646 | 0.857 | 1 |
| full | 231 | 26.795 | 0.918 | 1 |
| V60 | 231 | 40.654 | 0.961 | 1 |

探索性单-seed配对差值（V60 − 对照；以 task 聚类 bootstrap 4000 次）：

| 对照 | task 聚类 | Δ | 95% CI | 区间 |
|---|---|---|---|---|
| Direct | 231 | 15.886 | [11.955, 19.756] | 区间全正 |
| CoT | 231 | 15.008 | [11.072, 19.026] | 区间全正 |
| full | 231 | 13.859 | [9.932, 17.915] | 区间全正 |

### all-116 分 task family

| family | 变体 | n | BuyerScore | agreement |
|---|---|---|---|---|
| multi_buyer_multi_products_multi_seller | Direct | 29 | 35.987 | 0.793 |
| multi_buyer_multi_seller | Direct | 29 | 30.012 | 0.793 |
| multi_products_multi_seller | Direct | 29 | 23.517 | 1.000 |
| only_multi_seller | Direct | 29 | 19.980 | 0.897 |
| multi_buyer_multi_products_multi_seller | CoT | 29 | 40.296 | 0.828 |
| multi_buyer_multi_seller | CoT | 29 | 28.445 | 0.759 |
| multi_products_multi_seller | CoT | 29 | 22.788 | 1.000 |
| only_multi_seller | CoT | 29 | 19.620 | 0.897 |
| multi_buyer_multi_products_multi_seller | full | 29 | 42.571 | 0.828 |
| multi_buyer_multi_seller | full | 29 | 33.345 | 0.793 |
| multi_products_multi_seller | full | 29 | 23.231 | 1.000 |
| only_multi_seller | full | 29 | 17.938 | 0.897 |
| multi_buyer_multi_products_multi_seller | V60 | 29 | 45.587 | 0.931 |
| multi_buyer_multi_seller | V60 | 29 | 44.866 | 0.966 |
| multi_products_multi_seller | V60 | 29 | 40.201 | 1.000 |
| only_multi_seller | V60 | 29 | 36.813 | 0.931 |

### all-231 分 task family

| family | 变体 | n | task score | agreement | macro 格 |
|---|---|---|---|---|---|
| multi_buyer_multi_products | Direct | 29 | 14.530 | 0.724 | 0 |
| multi_buyer_multi_products_multi_seller | Direct | 29 | 35.987 | 0.793 | 0 |
| multi_buyer_multi_seller | Direct | 29 | 30.012 | 0.793 | 0 |
| multi_products_multi_seller | Direct | 29 | 23.517 | 1.000 | 0 |
| only_multi_buyer | Direct | 29 | 9.461 | 0.724 | 0 |
| only_multi_products | Direct | 29 | 30.045 | 0.931 | 1 |
| only_multi_seller | Direct | 29 | 19.980 | 0.897 | 0 |
| single_buyer_product_seller | Direct | 28 | 34.964 | 0.929 | 0 |
| multi_buyer_multi_products | CoT | 29 | 20.176 | 0.793 | 0 |
| multi_buyer_multi_products_multi_seller | CoT | 29 | 40.296 | 0.828 | 0 |
| multi_buyer_multi_seller | CoT | 29 | 28.445 | 0.759 | 0 |
| multi_products_multi_seller | CoT | 29 | 22.788 | 1.000 | 0 |
| only_multi_buyer | CoT | 29 | 8.462 | 0.690 | 0 |
| only_multi_products | CoT | 29 | 38.783 | 1.000 | 1 |
| only_multi_seller | CoT | 29 | 19.620 | 0.897 | 0 |
| single_buyer_product_seller | CoT | 28 | 26.629 | 0.893 | 0 |
| multi_buyer_multi_products | full | 29 | 11.328 | 0.931 | 0 |
| multi_buyer_multi_products_multi_seller | full | 29 | 42.571 | 0.828 | 0 |
| multi_buyer_multi_seller | full | 29 | 33.345 | 0.793 | 0 |
| multi_products_multi_seller | full | 29 | 23.231 | 1.000 | 0 |
| only_multi_buyer | full | 29 | 10.494 | 0.931 | 0 |
| only_multi_products | full | 29 | 39.865 | 0.966 | 1 |
| only_multi_seller | full | 29 | 17.938 | 0.897 | 0 |
| single_buyer_product_seller | full | 28 | 35.903 | 1.000 | 0 |
| multi_buyer_multi_products | V60 | 29 | 42.862 | 1.000 | 0 |
| multi_buyer_multi_products_multi_seller | V60 | 29 | 45.587 | 0.931 | 0 |
| multi_buyer_multi_seller | V60 | 29 | 44.866 | 0.966 | 0 |
| multi_products_multi_seller | V60 | 29 | 40.201 | 1.000 | 0 |
| only_multi_buyer | V60 | 29 | 42.002 | 0.931 | 0 |
| only_multi_products | V60 | 29 | 43.461 | 0.966 | 1 |
| only_multi_seller | V60 | 29 | 36.813 | 0.931 | 0 |
| single_buyer_product_seller | V60 | 28 | 29.038 | 0.964 | 0 |

## focal Buyer 1：运行中读数

这里的官方 aggregate BuyerScore、Buyer 1 native reward 和 Buyer 1 被选中率均直接来自官方摘要；没有构造 focal BuyerScore。只有 repo native 与 Direct 已覆盖 116/116；CoT 是当前前缀，full 与 V60 尚未开始。

| 变体 | 有效 n/116 | 官方 aggregate BuyerScore | agreement | Buyer 1 native reward | Buyer 1 被选中率 |
|---|---|---|---|---|---|
| repo native | 116 | 25.517 | 0.871 | 43.936 | 0.500 |
| Direct | 116 | 24.916 | 0.793 | 20.732 | 0.388 |
| CoT | 84 | 19.458 | 0.845 | 22.246 | 0.524 |
| full | 0 | — | — | — | — |
| V60 | 0 | — | — | — | — |

focal 的当前均值仅作运行监控。V60 尚无 focal 数据，因此当前不能回答 V60 是否改善官方 aggregate、Buyer 1 reward 或被选中率。

## 阶段性观察

- 在 seed `20260915` 的已闭合总体中，V60 的总体 score 为：family-29 40.201、all-116 41.867、all-231 40.654。
- all-116 的四个 family 中，V60 当前总体均高于 Direct、CoT、full；其 agreement 也最高。
- all-231 的收益不均匀：V60 在多买家和多数多商品/多卖家 family 较强，但 `single_buyer_product_seller` 的 task score 低于 Direct 与 full。这说明 universal 方法仍需按拓扑诊断，不能只用总体均值概括。
- 以上均为单 seed 探索性结果。三 seed 未闭合前，不使用‘稳定提升’或‘显著优于’表述。

## 错误、resume 与分母

快照中共有 40 条历史错误：API 0、adapter/runner 40。all-231 最终为 924/924 唯一有效格，0 未解决错误；focal 当前为 316/580，当前原始行中 0 错误。

40 条历史 runner 错误是修复前的官方 summary task 名称误报，已按同一 manifest、seller、model、seed resume 回填。旧行只留审计，不进入 reward、agreement 或 focal 指标分母。

## 下一步

1. 完成 seed 20260915 的 focal CoT/full/V60，并先做 seed 内 paired 检查。
2. 按同一冻结协议完成 seed 20260916、20260917 的 all-buyer 与 focal 矩阵。
3. 三 seed 完成后重新计算 task-cluster paired bootstrap CI，并更新最终报告/PPT。
4. 对 `single_buyer_product_seller` 等负迁移 family 做 belief/planner/adapter/validator 轨迹消融。

## 快照审计

阶段报告只从冻结快照计算。`snapshot_metadata.json` 记录每个 JSONL 前缀的行数、字节数和 SHA256；实验继续写入不会改变本报告中的数值。

