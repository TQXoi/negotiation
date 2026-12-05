# ANL belief 诊断与改进（持续更新）

既有 ANL 独立适配器的版本化改进；不是 AgenticPay handshake 的直接迁移。只测 center、30 步、share_ufuns=False，不访问对手效用。无需离线拟合；固定超参数仍属于算法先验。

问题假设：单次报价被频率归一化为极端偏好，概率排序偏向低己方价值报价，而接受门槛又依赖被选中的报价；偏好排序正确不保证得到高收益。

固定候选：偏好收缩；静态 belief＋独立收益门槛；连续 belief＋同门槛；收缩 belief＋同门槛。同门槛同时约束报价和接受。另保留原 static、continuous、无信息增益、Boulware、RUFL 兼容版。

预检 8 局；开发 5 类场景 × 3 seeds × 9 方法 = 135 局。按全部开发场景等权均值选 1 个候选，固定次序打破平局。确认 2 类生成场景 × 10 新场景 seeds × 3 对手组合 × 5 方法 = 300 局。三个对手组合是 mixed、全 Boulware、全 Conceder。确认集按生成场景聚类，不把三个组合当独立场景。

不以开发收益宣称泛化；既有固定场景均已观察。确认集只测试两类生成效用，未覆盖所有组合效用或官方 center/edge 综合排名。RUFL 兼容版使用已公开的 30 步和自身动作空间。

状态 `complete`；完成 443/最多 443；更新时间 UTC 2026-11-04T07:16:11.884902+00:00。

| 阶段/方法 | 有效/已结束 | Center utility | 偏好排序准确率 | 接受 Brier |
|---|---:|---:|---:|---:|
| smoke/anl_shrink_v1 | 2/2 | 0.1160 | 0.7005 | 0.0331 |
| smoke/anl_guard_static_v1 | 2/2 | 0.1357 | 0.5000 | 0.0541 |
| smoke/anl_guard_continuous_v1 | 2/2 | 0.1373 | 0.7452 | 0.0442 |
| smoke/anl_guard_shrink_v1 | 2/2 | 0.1373 | 0.7435 | 0.0481 |
| development/framework_static_belief_global_planner | 15/15 | 0.5497 | 0.5000 | 0.2439 |
| development/framework_continuous_belief_global_planner | 15/15 | 0.4534 | 0.6652 | 0.2775 |
| development/boulware2025 | 15/15 | 0.5267 | — | — |
| development/rufl2025 | 15/15 | 0.4702 | — | — |
| development/framework_no_information_gain | 15/15 | 0.4534 | 0.6634 | 0.2779 |
| development/anl_shrink_v1 | 15/15 | 0.4806 | 0.6664 | 0.2765 |
| development/anl_guard_static_v1 | 15/15 | 0.5497 | 0.5000 | 0.2441 |
| development/anl_guard_continuous_v1 | 15/15 | 0.5497 | 0.6578 | 0.2477 |
| development/anl_guard_shrink_v1 | 15/15 | 0.5459 | 0.6605 | 0.2439 |
| confirmation/framework_static_belief_global_planner | 60/60 | 0.7107 | 0.5000 | 0.0320 |
| confirmation/framework_continuous_belief_global_planner | 60/60 | 0.5864 | 0.7684 | 0.0127 |
| confirmation/boulware2025 | 60/60 | 0.7252 | — | — |
| confirmation/rufl2025 | 60/60 | 0.6196 | — | — |
| confirmation/anl_guard_static_v1 | 60/60 | 0.7112 | 0.5000 | 0.0320 |

Brier 在各方法自己的交互轨迹上计算，正负样本分布不同，不能直接将较低 Brier 当作更好的策略。原始轨迹、错误、模型源文件和全部中途版本均保留；运行错误不作为零收益。

执行信息：`{"selected": "anl_guard_static_v1"}`

## 完整确认集的配对差

候选 `anl_guard_static_v1`；20 个生成场景，每个场景三种对手组合。区间为探索性场景聚类 bootstrap，不作多重比较校正。

| 对照 | 平均差 | 探索性 95% 区间 | 场景胜/负 |
|---|---:|---|---:|
| framework_static_belief_global_planner | +0.0005 | [-0.0007, 0.0020] | 4/5 |
| framework_continuous_belief_global_planner | +0.1247 | [0.0849, 0.1660] | 18/2 |
| boulware2025 | -0.0140 | [-0.0420, 0.0123] | 7/13 |
| rufl2025 | +0.0915 | [0.0463, 0.1397] | 16/4 |
