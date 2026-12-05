# AgenticPay：公开反应规划与公平 OG 的有限实验

状态：complete；更新时间：2026-11-10T18:07:28.588028+00:00。

目标是检验能否超过强固定策略，不能预设结果。使用官方未改动的一买多卖14任务、Qwen14B买方，保留全部版本与负结果。
新版本不加载离线prior、卖方响应或reader。公开报价更新底价/让步率假设，比较少量完整计划；噪声与响应方程为声明的人工假设，不声称无先验。
原OG、冻结v1及低开价固定日程均作对照。fixed_low用于分离开价变化与规划贡献，不冒充新BPG。所有版本共享公开上下文、原语言生成提示和精确成交确认。

开发：两个新seed，每版14任务；仅在两个开发seed合计比OG高至少3分时冻结一个新规划版本进入确认。
确认：被选版本、OG、v1、fixed_low，在Qwen和Llama卖方上各14任务×3seeds；不按确认结果重选。最高486局（含10局smoke）。
新seed不是新任务，Llama此前也已用于开发。独立重复和场景聚类置信区间不能替代真正未见任务测试。

| 阶段/设置/版本 | 有效/计划 | BuyerScore | 错误 | 买方tokens |
|---|---:|---:|---:|---:|
| smoke/primary/og | 2/2 | 91.824 | 0 | 8778 |
| smoke/primary/v1 | 2/2 | 70.095 | 0 | 2179 |
| smoke/primary/fixed_low | 2/2 | 43.957 | 0 | 15210 |
| smoke/primary/public_mean | 2/2 | 92.746 | 0 | 12747 |
| smoke/primary/public_cautious | 2/2 | 44.440 | 0 | 17465 |
| development/primary/og | 28/28 | 68.654 | 0 | 202980 |
| development/primary/v1 | 28/28 | 75.957 | 0 | 70473 |
| development/primary/fixed_low | 28/28 | 45.022 | 0 | 283537 |
| development/primary/public_mean | 28/28 | 80.430 | 0 | 140921 |
| development/primary/public_cautious | 28/28 | 78.989 | 0 | 138763 |
| confirmation/primary/public_mean | 42/42 | 80.578 | 0 | 200779 |
| confirmation/primary/og | 42/42 | 72.154 | 0 | 297167 |
| confirmation/primary/v1 | 42/42 | 69.469 | 0 | 107717 |
| confirmation/primary/fixed_low | 42/42 | 60.490 | 0 | 407872 |
| transfer/unseen_seller/public_mean | 42/42 | 22.916 | 0 | 775946 |
| transfer/unseen_seller/og | 42/42 | 59.588 | 0 | 630438 |
| transfer/unseen_seller/v1 | 42/42 | 40.982 | 0 | 777537 |
| transfer/unseen_seller/fixed_low | 42/42 | 44.647 | 0 | 756568 |

部分结果仅是运行进度，不用于宣称优势。

原始记录与冻结计划：/work5/qixint/negotiation_final/runs/ap_public_portfolio_20261110

## selection

```json
{
  "selected": "public_mean",
  "means": {
    "og": 68.65437420494139,
    "v1": 75.95748871404935,
    "fixed_low": 45.02166621441856,
    "public_mean": 80.42968514761442,
    "public_cautious": 78.98916415671485
  },
  "passes_gate": true,
  "confirmation_unread": true
}
```

## analysis

```json
{
  "selected": "public_mean",
  "comparisons": {
    "primary/og": {
      "mean_delta": 8.424283014598283,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -1.3554224663675605,
        20.287271764436557
      ],
      "exact_sign_flip_p": 0.111328125,
      "holm_p_two_og_contrasts": 0.111328125
    },
    "primary/v1": {
      "mean_delta": 11.108888048942974,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -3.6330132277060057,
        29.36799192548766
      ],
      "exact_sign_flip_p": 0.212890625
    },
    "primary/fixed_low": {
      "mean_delta": 20.08775286972111,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        8.219017023889027,
        38.474693989017524
      ],
      "exact_sign_flip_p": 0.0048828125
    },
    "unseen_seller/og": {
      "mean_delta": -36.67160267361034,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -52.99587546309525,
        -14.12885096871261
      ],
      "exact_sign_flip_p": 0.015625,
      "holm_p_two_og_contrasts": 0.03125
    },
    "unseen_seller/v1": {
      "mean_delta": -18.065906334851807,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -37.51524259764744,
        7.548713562628952
      ],
      "exact_sign_flip_p": 0.349609375
    },
    "unseen_seller/fixed_low": {
      "mean_delta": -21.73080357409552,
      "scenario_clusters": 11,
      "paired_episodes": 42,
      "exploratory_ci95": [
        -39.72840893098391,
        0.7203932135291978
      ],
      "exact_sign_flip_p": 0.15625
    }
  },
  "substantial_qwen_advantage_established": false,
  "v1_and_fixed_low_exploratory": true,
  "task_templates_previously_observed": true
}
```

