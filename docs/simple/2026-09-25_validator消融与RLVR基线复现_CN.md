# validator 消融与 RLVR untrained 基线复现（全 930 条真实数据）

**编制时间：2026-09-25。** 运行：`runs/simple/all930_validator_ablation/`。数据为真实 AmazonHistoryPrice 全部 930 条（非合成），经济参数规则与 OG-Narrator 官方代码一致（见 `AMAZONHISTORYPRICE_SPLIT_PROVENANCE_CN.md`）。模型双方均为 `Qwen3-30B-A3B-Instruct-2507`，`max_turns 6`、`max_tokens 4000`、buyer_temp 1.0 / seller_temp 0.7、neutral seller。每 arm 930 局，0 failed。

## 1. 主表

| arm | n | reward | dealMI | barg | over% | fmt% | 首轮报价比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 论文 prompt, validator **OFF** | 930 | **−0.0551** | 0.5148 | 0.0856 | **7.20** | 2.47 | 0.842 |
| 论文 prompt, validator **ON** | 930 | **+0.0486** | 0.5841 | 0.0879 | 0.00 | 0.00 | 0.838 |
| 我们 prompt（参数化示例）, ON | 930 | +0.0745 | 0.6205 | 0.1269 | 0.00 | 0.00 | 0.809 |
| *论文 untrained（报告值，未公开 128 条）* | *512* | *+0.0126* | *0.7344* | *0.2392* | *10.35* | — | — |

配对 bootstrap（同商品）：

| 对比 | Δ | 95% CI |
|---|---:|---|
| validator 净效应（论文 prompt，ON−OFF） | **+0.1037** | [+0.0805, +0.1272] |
| 我们 prompt − 论文 prompt（均 ON） | **+0.0259** | [+0.0129, +0.0396] |

## 2. validator 的全部价值 = 堵住 9.7% 的自杀局

| 子集 | ON − OFF | n |
|---|---:|---:|
| OFF 侧违规（超预算或格式错） | **+1.0398** | 90（9.7%） |
| **剔除违规后** | **+0.0033** | 840 |

`1.0398 × 0.097 = 0.101`，与总效应 +0.1037 吻合。

**结论：validator 不改变议价能力，只消除 −1.0 边界罚分。** 在不违规的 840 局上其效应为 +0.0033，实质为零。因此：

- 它**不是**「刷分」机制 —— 环境本就对超预算判 −1.0，避免违规是合法优化，论文自己的 RLVR-trained agent overshoot 亦为 0.10%；
- 但**不得**把我们相对论文 untrained 的优势宣传为议价能力优势 —— 其中约 0.10 来自约束合规；
- **保留 validator**，同时在任何对外表格中把「约束合规」与「议价效率」分列。

## 3. 论文 untrained 基线：进入同一量级，未完全复现

| | overshoot | reward |
|---|---:|---:|
| 我们（论文 prompt, OFF） | **7.20%** | −0.0551 |
| 论文报告 | **10.35%** | +0.0126 |

overshoot 同量级，validated 侧同为 0.00%。reward 仍差 0.069，且我们的 deal rate 明显更低（0.5148 vs 0.7344）。

**必须诚实表述为「进入同一量级，未完全复现」。** 剩余差异的候选来源（未区分）：① split 不同（我们全 930，论文为未公开的 128）；② 采样与实现细节；③ 我们的 seller 实现与论文的「regulated seller」行为差异。

## 4. 已证伪：「参数化示例是缺陷」

我们的 prompt 相对论文 prompt **+0.0259 [+0.0129, +0.0396]**，CI 不跨 0，**我们的更好**。

2026-09-24 基于单条轨迹（`automotive_0001`）推断「参数化示例把模型锚到预算上导致失败」**下得过早**。该轨迹的推理崩坏是真实的，但它不是系统性差异的来源 —— 论文原版 prompt 的 bargained ratio（0.0879）比我们（0.1269）更低。

## 5. 但「把预算当目标价」是系统性的（新证据）

`direct_prompt` 成交局的 bargained ratio 分位数：**p10 = 0.000，中位数 = 0.000**，p90 = 0.499。

**超过一半的成交压在预算上限、零剩余。** 这与 RLVR 论文对未训练模型的描述一致：*"it treats its maximum budget as a target rather than a limit."* 典型轨迹（`automotive_0001`，budget 898.8 / cost 795）：

```
r1 buyer 700  → r1 seller 850  → r2 buyer 870(↑)  → r2 seller 900  → r3 buyer 898.8 → 成交, reward 0.0000
```

r2 的 Thought 原文：*"$850 is within my budget of $898.80, but I can still push for a lower price. I'll aim to get closer to my target of $898.80 ... I'll offer $870, a small reduction from their offer"* —— 同时出现三处错误：把预算当目标、把 870 说成 850 的「reduction」、放弃了可直接 `[DEAL] $850`（reward 0.470）的机会。

**这一条对 action lock 是正面证据**：V5.9/V6.3 的 bargained ratio 为 0.61–0.67，因为价格由 planner 在合法候选上选定，LLM 无法在自由文本里犯这类方向/算术错误。此前未量化过这一价值。

## 6. 交叉验证：数据自洽

| | n | reward | dealMI | barg |
|---|---:|---:|---:|---:|
| 本次 all-930 ∩ first-128 | 128 | +0.1011 | 0.675 | 0.1597 |
| 既有 first-128 × 3 正式运行 | 384 | +0.0961 | 0.647 | 0.1583 |

两次独立运行在同一批商品上几乎重合。all-930 中不在 first-128 的 802 条略难（reward +0.0703，dealMI 0.612），非量级差异。

**split 不解释与论文的缺口**：`direct_prompt` 在 first-128 与 all-930 上 reward 分别为 +0.0961 / +0.0745，而论文 untrained 为 +0.0126。

## 7. 顺带确认：CI 场景处理正确

50 个 CI（B<C，无互利解）场景**走开率 100%、reward 恰为 0.0000**，两个 split 一致。agent 在无解局上理性退出，未强行成交吃 −1.0。此前未报告过该项。

## 8. 一处表述更正

2026-09-24 曾写「三个 arm 的 bargained ratio 只有 0.086–0.127，而我们框架变体在 128 条上是 0.61–0.67」，暗示此为 930 vs 128 的差异。**错误**：0.61–0.67 是 V5.9/V6.3 的数字，`direct_prompt` 在 128 条上本就只有 0.1583。该差异是**变体间**差异，与 split 无关。
