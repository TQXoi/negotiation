# AmazonHistoryPrice 经济参数与 split 溯源

**核查日期：2026-09-24。** 三方交叉验证，用于任何与 arXiv 2604.09855（RLVR 谈判论文）的对照。

## 1. 数据集本体

| 项 | 值 | 依据 |
|---|---|---|
| 商品总数 | **930** | 本地实测 18 个类别 JSON 合计 930；论文 Appendix B 亦称 930 |
| 类别数 | **18** | 本地实测；论文称 "18 diverse categories" |
| 本地路径 | `negotiation_past/third_party/external_negotiation_envs/AmazonPriceHistory/data/AmazonHistoryPrice/` | — |
| 上游 | `github.com/TianXiaSJTU/AmazonPriceHistory`（Xia et al., Findings ACL 2024） | — |

## 2. 经济参数推导规则：三方一致

OG-Narrator 官方 `product.py:100-103`：

```python
listPrice = float(p['list_price'] ...)
highPrice = float(p['highest_price'] ...)
price     = max(highPrice, listPrice)      # 展示给买家的 List Price / reference_price
cost      = float(p['lowest_price'] ...)   # seller_cost，对买家隐藏
```

| 规则 | 我们的 split | OG-Narrator 代码 | RLVR 论文 |
|---|---|---|---|
| `reference_price` | `max(highest_price, list_price)` | ✅ 同 | ✅ 由示例反推一致 |
| `seller_cost` | `lowest_price` | ✅ 同 | 未直接给出（对买家隐藏） |
| `buyer_budget` | `0.8 × reference_price` | — | ✅ 示例验证 |

**论文示例的验证（Appendix C.1）：** 商品 "Happy By Clinique For Men. Cologne Spray 1.7 Oz."，论文 prompt 展示 `List Price: $70.0`、`budget: $56.00`。数据集该条为 `list_price $41.00`、`highest_price $70.00`、`lowest_price $23.24`。

- `0.8 × list_price` = 32.80 ✗
- **`0.8 × max(highest, list)` = 56.00 ✓**

即论文展示的 "List Price" 是 `max(highest, list)` 而非数据集的 `list_price` 字段，预算为其 0.8 倍 —— 与我们的规则吻合。

## 3. 唯一不可对齐的部分：哪 128 条

论文 Appendix B 原文：

> "AmazonHistoryPrice dataset ... comprises 930 product listings ... We **hold out a fixed test set of 128 products** and train on the remaining 802 items."

**论文未说明这 128 条如何选取**（随机 / 前 128 / 分层均未指明），亦未发布 split 文件。上游仓库同样不含 split。

因此我们自建两份 128 条 split，规则已记录在各自 metadata：

| 文件 | 选法 | cost/budget 均值 | MI 比例 |
|---|---|---|---|
| `amazonhistoryprice_test128_first_budget0.8.jsonl` | 前 128 条 | 0.652 | 0.938（120 MI / 8 CI） |
| `amazonhistoryprice_test128_seed2025_budget0.8.jsonl` | 随机 seed 2025 | — | — |

位置：`negotiation_past/legacy_code/data/rlvr_negotiation/`（原 `/work5/qixint/data/` 路径已失效，正式运行 config 中记录的是旧路径）。

## 4. 对照论文时的硬性约束

1. **绝对值不可并列。** 我们与论文在不同的 128 条上评测，且论文的 RLVR-trained 模型未公开（经 Tinker 训练），`0.7664` 永不可复现，只能引用为「论文在未公开 128 条 holdout 上报告」。
2. **只比 delta，且 baseline 自跑。** 需在我们的 split 上跑论文的 untrained 基线（用论文 Appendix C 的 prompt，非我们的 `direct_prompt`——后者得 0.0961，论文 untrained 为 0.0126，说明 prompt 不同），以其为共同 anchor 比较增量。
3. **跨 split 稳健性。** 至少在 `first` 与 `seed2025` 两份上报告；必要时直接评测全部 930 条以彻底消除 split 选择这一自由参数。
4. **数据来源必须声明为「同数据集、同参数规则、不同 128 条子集」**，不可写「同 split」。

## 5. 一个已修的静默失效

`Simple_Env/eval.py` 在未传 `--scenarios-jsonl` 时会**静默回退到合成场景生成器**（`run_rlvr_negotiation_paper_eval.py:1687`，生成 `synthetic_ahp_*` / "Wireless Headphones #1" 之类）。`runs/simple/rlvr_aligned_128x4` 即因此跑在合成数据上，须作废重跑。

**任何用于对外报告的运行必须同时传 `--scenarios-jsonl <真实 split> --require-scenarios-jsonl`**，后者会在文件缺失时报错而非回退。项目既有的 128×3 正式运行已正确传入，其结果有效。

---

## 6. 追加（2026-09-27）：不可对齐的不只是「哪 128 条」，还有类别几何

数据集文件按类别排序，因此「前 128 条」这一选法得到的 holdout 是**按类别分块**的：其 128 条覆盖 5 个类别，其中 4 个（books 13 条、beauty 12 条、baby-products 11 条、automotive 7 条，合计 43 条）在余下 802 条中**条数为 0**。

后果是任何带类别特征、在 802 条上训练的组件都无法泛化到该 holdout。实测我们的成本先验：

| split | 先验 MAE | 偏差 | corr | 常数基线 MAE |
|---|---:|---:|---:|---:|
| 802 池（拟合） | 0.1460 | +0.020 | +0.468 | 0.1704 |
| first-128（类别分块） | **0.2366** | **+0.160** | **−0.211** | 0.1822 |
| 随机 128（可交换） | 0.1592 | +0.034 | +0.420 | 0.1845 |

因此：

1. **论文未说明其 128 条的选法，这是第二个不可对齐的自由参数**（第一个是「哪 128 条」）。若其为前 128 条，其 trained 模型面对同一漂移；若为随机，则不面对。
2. 我们的对照须同时报告两种几何。已上线的先验改为**仅价格特征**（`checkpoints/simple/scenario_cost_prior_v2_price_only.json`），它在两种几何下都不劣于常数基线（0.1701 / 0.1697）。
3. `Simple_Env/research_splits/dev64_from802.jsonl` **是拟合池的子集**，故任何在 dev64 上评测、且组件在 802 上训练的结果都是样本内的，绝对值偏乐观；同一 split 内的配对对比不受影响。
