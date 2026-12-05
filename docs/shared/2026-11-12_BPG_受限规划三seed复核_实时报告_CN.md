# BPG 受限规划：冻结版本与三个新 seed 复核

## 三个新 seed 的最终结论

北京时间 2026-11-12 14:34 完成全部 252 局，18 个运行批次均通过审计，无执行错误。每种方法在每种卖方设置下均为 14 任务 × 3 seed = 42 局。

| 方法 | Qwen3-14B 卖方 | Llama-3.1-8B 卖方 |
|---|---:|---:|
| OG | 73.49 | 50.28 |
| 受限 BPG | 74.48 | 51.83 |
| 完整旧版 BPG | 72.90 | 30.22 |

受限版相对 OG 的均值差为 +0.99 / +1.55 分，两个主要对比的 Holm 校正 p 均为 1.00；探索性场景聚类 95% 区间分别为 [-12.17, 14.00]、[-18.54, 28.60]。当前不能宣称稳定或显著优于 OG，也不能将未显著解释为已经证明等效。

受限版相对完整旧版在 Llama 上改善 +21.62 分；该次要探索性对比的未校正 p=0.00293，区间 [8.67, 42.07]。Llama 成交数为 OG 30/42、受限版 32/42、完整旧版 23/42；正分局数分别 27/42、30/42、20/42。这支持限制规划激进程度能缓解旧版退步，但没有独立验证 belief 的收益。

此前开发集上 Qwen 的 +5.26 分优势在新 seed 上缩小到 +0.99 分。应以本次完整复核为准；保留开发结果，不混合两批数据选择性宣称优势。历史 prior 的离线信息优势及反复观察任务/模型的限制仍然成立。

状态：complete；完成：252/252；更新时间（UTC）：2026-11-12T06:34:40.422961+00:00。

## 已完成的开发结果

14 个一买多卖任务 × 2 seed，每组 28 局；买方均为 Qwen3-14B。BuyerScore 越高越好。

| 方法 | Qwen3-14B 卖方 | Llama-3.1-8B 卖方 |
|---|---:|---:|
| OG | 60.968 | 52.914 |
| 完整 prior 在线规划 | 76.413 | 21.121 |
| 受限 prior 规划 | 66.228 | 53.202 |
| 受限规划 + 改价预测 | 66.228 | 50.752 |

原先预指定的组合版没有通过开发门槛，原负结果保留。受限版是查看开发结果后选出的候选；尚未证明稳定优于 OG。
受限版保留历史 prior 与公开对话更新，但先观察两次卖方反应，并限制整条候选让步日程最多超出 OG 当轮报价 5% 预算。它仍在候选集合内根据 belief 排序。
Llama 的成交数由完整版本 12/28 恢复到 20/28，与 OG 相同；正分局数为 19/28，OG 为 18/28。不能据此认定 belief 已有独立贡献。

## 冻结复核计划

同一代码、参数和 prior：OG、受限版、完整旧版 × 两种卖方 × 14 任务 × 3 个新 seed = 252 局。
Seed：[2026111231, 2026111232, 2026111233]。不在复核中继续调参，不按低分重跑。运行错误会停止并保留现场。
主要对比为受限版减 OG；按 11 个场景簇做配对符号翻转检验，并对两个卖方设置做 Holm 校正，报告探索性聚类置信区间。完整旧版对比为次要分析。
历史 prior 使用额外离线数据，不能称为免训练或与 OG 信息量相同。新 seed 仅用于重复验证；当前任务、卖方已反复观察，不属于盲测泛化。
此前两种设置的重复 OG 轨迹一致性检查已通过，本轮沿用同一请求缓存实现，但使用全新的缓存目录。Token 为逻辑调用量。

| 阶段/设置/方法 | 完成/计划 | BuyerScore | 成交 | 正分 | 错误 |
|---|---:|---:|---:|---:|---:|
| validation_primary/primary/og | 42/42 | 73.491 | 42 | 37 | 0 |
| validation_primary/primary/prior_bounded | 42/42 | 74.481 | 42 | 36 | 0 |
| validation_primary/primary/prior_full | 42/42 | 72.900 | 42 | 41 | 0 |
| validation_unseen_seller/unseen_seller/og | 42/42 | 50.284 | 30 | 27 | 0 |
| validation_unseen_seller/unseen_seller/prior_bounded | 42/42 | 51.831 | 32 | 30 | 0 |
| validation_unseen_seller/unseen_seller/prior_full | 42/42 | 30.215 | 23 | 20 | 0 |

部分完成的分数不用于宣称优势。

## 完整统计

```json
{
  "comparisons": {
    "primary/og": {
      "mean_delta": 0.9893925266003036,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -12.171142925609297,
        13.998549883184237
      ],
      "exact_sign_flip_p": 0.873046875,
      "holm_p_two_og_tests": 1.0
    },
    "primary/prior_full": {
      "mean_delta": 1.5813170213328662,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -24.458029662250865,
        18.07858417403055
      ],
      "exact_sign_flip_p": 0.8896484375
    },
    "unseen_seller/og": {
      "mean_delta": 1.5464487008192862,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -18.542239881851366,
        28.603590958779243
      ],
      "exact_sign_flip_p": 0.92578125,
      "holm_p_two_og_tests": 1.0
    },
    "unseen_seller/prior_full": {
      "mean_delta": 21.61548901430919,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        8.671551805134957,
        42.06764824849654
      ],
      "exact_sign_flip_p": 0.0029296875
    }
  },
  "posthoc_development_selection": true,
  "fresh_seed_replication": true,
  "historical_data_advantage_disclosed": true
}
```

原始记录：/work5/qixint/negotiation_final/runs/ap_bounded_confirmation_20261112

{}
