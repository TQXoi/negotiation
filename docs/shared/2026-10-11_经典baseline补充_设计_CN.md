# 补充 baseline：三种“代码定价、LLM 说话”的做法 + ASTRA —— 设计与预设判据

**日期：2026-10-11，在线实验运行前写定。** 来源：`2026-10-10_多卖家多议题_benchmark与baseline调研_CN.md` 的第 1 步。同日应要求加入 ASTRA（第 2b 节），与另外三个 baseline 在同一批里运行，运行前补写判据。

## 1. 要回答的问题

“代码定价、LLM 只负责说话”已有先例（OG-Narrator、negmas-llm、He 等 2018）。这次要量化的是：**BPG 的 belief、学到的卖家反应模型和 DT planner，比这些先例多带来多少得分。**

## 2. 三个 baseline（`Simple_Env/buyer/classical_baselines.py`）

三者的接受规则和说话方式完全相同，只有定价方式不同。

| 组 | 定价 | 出处 |
|---|---|---|
| `og_narrator` | 第 t 轮（t = 0…5）出价 = 预算 ×（0.5 + 0.5 × t / 5），即 0.5B, 0.6B, …, 1.0B | OG-Narrator（Xia 等，Findings ACL 2024，arXiv 2402.15813）。官方仓库 `utils/Strategy.py` 的 `linear` 策略，起点 0.5、终点 1.0；论文 6.1 节公式相同。`run_3stages.sh` 里传的参数是 `linear` |
| `boulware_llm` | 出价 = 预算 ×（0.5 + 0.5 ×（t / 5）^4），起点和终点与 OG 相同，但前几轮几乎不让步，最后才让 | 时间依赖让步（Faratin、Sierra、Jennings 1998），Boulware 形状 |
| `zs_bayes` | 对卖家底价维护 101 点离散 belief，范围是公开的 [0, 标价]，先验均匀。每看到卖家一次报价，就按“报价相对底价的对数加价 ~ N(0.559, 0.451)”做贝叶斯更新。出价 = 0.9 × 底价估计（后验均值）+ 0.1 × 预算，且每轮至少比上轮高 1% 预算 | Zeng & Sycara（IJHCS 1998）。原文是 101 点向量、按“领域知识”中的加价更新、出价公式含 a = 0.10。原文例子的加价是 17%；这里用训练商品的对局估计（5,636 次报价，测试商品排除，中位加价 +60%） |

**共同的接受规则**：卖家当前报价不高于本轮计划出价时，按卖家报价成交。这就是 OG-Narrator 的规则：它的草拟出价会比卖家报价付得更多时就成交。最后一轮，只要卖家报价不超过预算就成交。

> 与 Zeng & Sycara 原文的差别：原文的学习型买家在卖家报价低于自己保留价时就接受。Simple_Env 里卖家开局报价常在预算的 0.76–1.01 之间，照搬会在开局就成交，所以改用上面这条标准规则。

**共同的说话方式**：照 OG-Narrator 仓库 `utils/ActionNarrator.py` 移植的 narrator prompt。
- 输入是商品信息、对话、角色和动作，带一个示例，输出 `Sentences: "..."`。
- 温度 0.7，最多 3 次，与 BPG generator 相同。
- 3 次都解析失败时用固定句子，回退率单独报告。
- 价格和动作由代码写入消息。

## 2b. ASTRA 的价格版移植（`Simple_Env/buyer/astra_price.py`）

ASTRA（Kwon 等，EMNLP 2025，arXiv 2503.07129；官方仓库 `DSincerity/ASTRA-NegoAgent`，本地 `/work5/qixint/benchmarks/ASTRA-NegoAgent`，9eccfd0）原本做 CaSiNo：3 个议题，双方各 36 分。移植时流程、prompt 和常数都保留，只把价格映射到同一个 36 分制：

- 我方得分 = 36 ×（预算 − 价格）/（预算 − ĉ），对方得分 = 36 − 我方得分。
- ĉ 是 ASTRA 自己的对手模型给出的“卖家最低可接受价”估计。原版这一步推断的是对方对三种物资的偏好；价格谈判里，对应的就是这个估计。

每轮买家决策的步骤（官方默认：top_n 5，n_OSAD 5，n_self_assessment 5，fine-grained OSAD，w1 0.35，w2 0.65；论文 α = 0.35，β = 0.65）：

0. **对手模型**：LLM 估计卖家最低价 ĉ。
1. **第一阶段**：LLM 判断卖家最新报价是否公平（fair / unfair / unknown）、立场是否大方（generous / greedy / neutral）。阈值沿用原文：相差不超过 3 分、对方低于 19 分。
2. **第二阶段**：
   - LLM 给出线性规划参数 max_bound 和 λ。max_bound 不能超过我方上一轮报价的得分；不在 (10, 36] 内时，退回上一轮报价的得分。
   - 线性规划给出“我方得分不超过 max_bound、我方至少 10 分、对方至少 5 分”的报价（仓库里的阈值），取得分最高的 5 个，每个相差 1 分。
   - 只有一个议题时，目标函数对价格单调，所以每个上限对应的解就是上限本身，λ 不起作用。
3. **第三阶段**：
   - 对每个候选，模拟卖家打 5 次分（TS、SIIO），得到接受概率 PAP = 0.7·TS + 0.3·SIIO。
   - 自评 5 次：从原文的回合策略里选一个，并给候选排序。
   - 最终分 = 0.35·PAP + 0.65·排名分。
   - 如果选中的报价和上一轮相同，且策略不是 NCR / RNC，就改选第二名。

**接受与走人**（照搬 `make_negotiation_decision`）：
- 卖家报价不高于选定价格，并且是卖家至今最低的报价，就接受；或者此前已有 3 次“报价已够低但没接受”，也接受。
- 卖家报价高于预算（低于 BATNA，即不成交）且比上次高，就走人；卖家连续 3 次报同一个价，也走人。
- 最后一轮：报价不超过预算就接受，否则走人。
- 话术用 ASTRA 的“基于选定报价生成回复”的 prompt。

**与原版的差别**（都是单议题价格谈判带来的，或是为了公平）：
1. 不问对方偏好（Preference Asker 问的是三种物资的优先级）；对手模型改为估计卖家最低价。
2. BATNA 设为 0（不成交），原版是最看重物资的分值。
3. 没有主持人提醒（Simple_Env 没有这个角色）。
4. 生成回复时加了一句“不要透露预算和分数”，免得因泄露预算吃亏，对 ASTRA 不公平。
5. 模型换成 Qwen3-30B-A3B，和其他组相同；原版用 GPT-4o / 4o-mini。温度 1.0（与 API 默认相同）；需要 n 个样本的调用用 5 个种子；JSON 解析失败最多重试 3 次，仍失败就用默认值（公平性 unknown、立场 neutral、max_bound 取上一轮得分、TS 和 SIIO 各取 5）。

每轮约 35 次 LLM 调用：对手模型 1、公平性 1、立场 1、线性规划参数 1、模拟卖家 25、自评 5、生成回复 1。

## 3. 实验

- **设置**：Simple_Env，first-128 × 4 = 512 局 / 组。卖家是中性的 Qwen3-30B-A3B（温度 0.7）。设置与 E1、读话模块实验相同。
- **组别**：`og_narrator`、`boulware_llm`、`zs_bayes`、`astra_price`、`bpgF_dt`（E1 时的 BPG）、`bpgF_dt_reader`（加读话模块，现为默认）。
- **运行**：用户 10-11 指定用 GPU 4–6。这几张是 A800 40GB，单卡放不下 57 GB 的模型，张量并行卡数又必须能整除注意力头数（不能是 3），所以用 GPU 4+5 跑一个双卡服务（`runs/classical_launcher.sh`），GPU 6 空闲。最早在 GPU 4 单卡上的尝试因显存不足失败，日志在 `runs/bpg/classical_baselines/failed_gpu4_oom_20261011/`。`tools/classical_baselines_run.py` 跑完后自动关闭服务。
- **分析**：`tools/classical_baselines_analyze.py`。

## 4. 预设判据

- **主判据**（三条，各自按商品配对，bootstrap 95% CI 下界 > 0 即为成立）：
  1. `bpgF_dt_reader − og_narrator` > 0：比单纯锁价 + 固定让步曲线更好；
  2. `bpgF_dt_reader − zs_bayes` > 0：比经典贝叶斯底价 belief + 让步更好；
  3. `bpgF_dt_reader − astra_price` > 0：比 ASTRA（LLM 对手模型 + 线性规划 + LLM 选报价）更好。
- **次要**：
  - `bpgF_dt_reader − boulware_llm`；
  - `bpgF_dt` 对四个 baseline 的差；
  - ASTRA 选用各回合策略的次数；
  - baseline 之间的差；
  - 成交率、卖家走人率、成交价占预算比例、平均轮数、narrator 回退率。
- **事先写下的预期**（不预测幅度）：
  - BPG 高于四个 baseline。
  - ASTRA 的规则里有“卖家连续 3 次同价就走人”“最后一轮报价超预算就走人”，而 Simple_Env 的卖家常常守住同一个价，所以 ASTRA 的买家走人率可能明显高于其他组。
  - OG-Narrator 最后一轮出到预算，成交率应当最高，但成交价也最高。
  - Boulware 前几轮几乎不让步，卖家走人率应当最高。
  - ZS 的底价估计只看卖家报价，而卖家在长局里报价相对底价的加价更高（训练日志：第 1 次报价中位 +53%，第 4 次 +96%）。因此 ZS 可能高估底价、出价偏高。

## 5. 不做的事

- 不在测试集上调任何 baseline 参数。参数全部取自原文，或从训练商品估计。
- 本次只做单卖家。多卖家版（1 个买家对 3 个卖家）是第 2 步，另写设计。

## 6. 补跑（10-11 修订，第一批结果出来后、补跑运行前写定）

第一批结果见 `2026-10-11_经典baseline补充_结果_CN.md`。其中暴露了两个实现问题，用户同意补跑。

**改动**
1. **话术解析**（`_v2` 版本）：除 `Sentences: "..."` 外，也接受只有一行、带引号的回复。第一批中约 62% 的出价轮因为缺前缀而用了兜底句。价格策略、接受规则都不变。
2. **ASTRA + BPG belief**（`astra_price_bpgbelief`，探索性）：ĉ 改为 `bpgF_dt_reader` 所用 belief（完整 + 读话模块）的中位数 × 预算，其余与 `astra_price` 完全相同。
   - 与 `astra_price` 比，分开的是对手模型的作用。
   - 与 `bpgF_dt_reader` 比，分开的是规划方式。
   - 同一批代码另修了一处：max_bound 上限改用未取整的得分（原来四舍五入后可能让出价比上一轮低几美分），两个 ASTRA 版本都受影响，影响可忽略。

**组别**：`og_narrator_v2`、`boulware_llm_v2`、`zs_bayes_v2`、`astra_price_bpgbelief`、`bpgF_dt_reader`，每组 first-128 × 4 = 512 局，设置与第一批相同。GPU 4+5，输出在 `runs/bpg/classical_baselines/rerun/`。

**判据**
- **经典 baseline 的正式结果改用 `_v2`**，第一批结果一并报告。主判据 1、2 换成：`bpgF_dt_reader − og_narrator_v2` > 0，`bpgF_dt_reader − zs_bayes_v2` > 0（按商品配对，95% CI 下界 > 0）。
- **主判据 3 仍以第一批的 `astra_price` 为准**（已成立），不因补跑改动。
- **探索性比较**（不作为判据，双侧报告）：
  - `astra_price_bpgbelief − astra_price`：跨批次，按商品配对；
  - `bpgF_dt_reader − astra_price_bpgbelief`。
- **事先写下的预期**：
  - `_v2` 与第一批差别不大，因为措辞对整局影响小。
  - `astra_price_bpgbelief` 明显高于 `astra_price`，因为 ĉ 不再被截在 0.95 × 预算。
  - 它与 BPG 的差距方向不预测。
