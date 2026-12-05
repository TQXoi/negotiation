# 单局学习三 seed 重复验证：配对分析

原开发 seed 为 202611035；用户在看到负结果后要求补跑 202611036、202611037。策略保持冻结，新增两 seed 与合并三 seed 分开报告，不称为原预注册确认。

| 环境/方法/seed | 完整 14 任务均值 |
|---|---:|
| primary/context/202611035 | 74.919 |
| primary/context/202611036 | 66.103 |
| primary/context/202611037 | 75.000 |
| primary/og_context/202611035 | 73.091 |
| primary/og_context/202611036 | 64.316 |
| primary/og_context/202611037 | 76.776 |
| primary/online/202611035 | 58.901 |
| primary/online/202611036 | 56.814 |
| primary/online/202611037 | 70.565 |
| single_buyer_multi_product/context/202611035 | 78.715 |
| single_buyer_multi_product/context/202611036 | 70.753 |
| single_buyer_multi_product/context/202611037 | 78.681 |
| single_buyer_multi_product/og_context/202611035 | 81.700 |
| single_buyer_multi_product/og_context/202611036 | 83.236 |
| single_buyer_multi_product/og_context/202611037 | 70.326 |
| single_buyer_multi_product/online/202611035 | 64.364 |
| single_buyer_multi_product/online/202611036 | 72.260 |
| single_buyer_multi_product/online/202611037 | 60.117 |

| 范围/环境/比较 | 配对局数 | 任务数 | 均值差 | 探索性 95% 区间 |
|---|---:|---:|---:|---|
| new_two_seeds/primary/online_minus_context | 28 | 14 | -6.862 | [-21.912, 7.870] |
| new_two_seeds/primary/online_minus_og_context | 28 | 14 | -6.856 | [-24.085, 7.917] |
| new_two_seeds/single_buyer_multi_product/online_minus_context | 28 | 14 | -8.529 | [-22.723, 5.408] |
| new_two_seeds/single_buyer_multi_product/online_minus_og_context | 28 | 14 | -10.592 | [-29.552, 8.735] |
| all_three_seeds/primary/online_minus_context | 42 | 14 | -9.914 | [-24.046, 3.221] |
| all_three_seeds/primary/online_minus_og_context | 42 | 14 | -9.301 | [-25.704, 4.694] |
| all_three_seeds/single_buyer_multi_product/online_minus_context | 42 | 14 | -10.470 | [-24.524, 2.614] |
| all_three_seeds/single_buyer_multi_product/online_minus_og_context | 42 | 14 | -12.840 | [-30.151, 3.074] |

仅比较完成的完整集合。先对同任务各 seeds 求平均，再按任务 bootstrap；未校正多重比较。三个 seeds 不等于三个新环境，也不足以单独证明普遍泛化。
