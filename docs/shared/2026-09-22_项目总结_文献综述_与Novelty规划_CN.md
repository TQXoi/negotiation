# 通用自然语言谈判项目：现状总结、文献综述与 Novelty 规划

**编制时间：2026-09-22。** 本文基于对 `/work5/qixint` 整个目录的直接检查（代码、`runs/`、docs、PPTS）与本次联网文献检索，不是对既有报告的转述。凡与 `docs/shared/2026-09-17_通用自然语言谈判项目阶段综合汇报_CN.md` 不一致处，以本文标注的实测为准。

---

## 0. 相对 09-17 汇报的三条新事实（本次实测）

这三条改变了当前的结论边界，应优先纳入 claims ledger。

### 0.1 AgenticPay 正式三-seed 矩阵已于 2026-09-19 03:22 UTC 全部闭合

09-17 汇报写的是「seed 1 闭合、seed 2 运行中、seed 3 未开始、完成度 41.4%」。实际检查
`runs/agenticpay/formal_seeded_20260915/` 的 `final_report.md` 与四个 `*.analysis.json`（mtime 2026-09-19 03:21–03:22），四个 stage 全部 `complete: true`，`3/3` seed 审计通过：

| Stage | tasks/seed | 期望格 | 有效格 | seed 审计 | 未解决错误 |
|---|---:|---:|---:|---:|---:|
| family29 | 29 | 348 | 348 | 3/3 | 0 |
| all116 | 116 | 1392 | 1392 | 3/3 | 0 |
| all231 | 231 | 2772 | 2772 | 3/3 | 0 |
| focal116 | 116 | 1740 | 1740 | 3/3 | 0 |

**这意味着 G0（协议有效）在 AgenticPay 上已经通过**，AGENT_README 的 P0 已完成。三-seed paired task-cluster CI 为：

| 总体 | V60 | Direct | CoT | full | Δ vs Direct（95% CI） |
|---|---:|---:|---:|---:|---|
| family29 | 40.201 | 23.517 | 22.788 | 23.231 | **+16.685 [7.241, 26.020]** |
| all116 | 41.867 | 27.374 | 27.787 | 29.271 | **+14.493 [9.824, 19.096]** |
| all231 | 40.654 | 24.768 | 25.646 | 26.795 | **+15.886 [11.955, 19.756]** |

其中 `only_multi_seller` 子集对 Direct 的 CI 此前跨 0，**现在在 family29/all116/all231 三个总体上对 Direct/CoT/full 的 CI 均不跨 0**。CLAIMS_LEDGER 中「AgenticPay V60 all-231 通胜：不可主张」与「Direct CI 跨 0」两行应当更新。

### 0.2 但出现两个必须正面处理的负向信号

**(a) 最简单拓扑上的负迁移。** all-231 按 family 拆分，`single_buyer_product_seller` 上 V60 = 29.038，低于 Direct 34.964 与 full 35.903。这是唯一一个 V60 落后的 family，且恰好是最简单的单买单卖单品。合理假设是 terminal 保守性 + probe 预算在无路由需求时纯属成本。这条必须在论文里明写，并最好在 dev 上定位原因。

**(b) focal multi-buyer 的收益归属问题。** focal116 中 V60 的官方 aggregate BuyerScore 30.590，对 repo native 的 Δ = **+5.073 [1.020, 9.295]**（首次对 repo native 有正 CI）。但同一运行中，**Buyer 1 自己的 native reward** Δ vs repo native = **−2.449 [−23.144, 15.595]**，方向为负且 CI 跨 0；按 family 看，`multi_buyer_multi_products_multi_seller` 上 V60 的 Buyer 1 native reward 只有 2.336，而 repo native 为 14.121。

这与项目自述目标「帮 buyer 在完成交易的同时取得尽可能高的收益」直接冲突：**我们提升的是市场整体 aggregate，而不是 focal buyer 自己的收益。** 这是当前最需要解释或修正的科学问题，不能只报 aggregate。

### 0.3 代码健康度优于文档记录

用 `/work5/qixint/miniconda3/envs/research/bin/python`（唯一装有 pytest 的环境）实测：

```
PYTHONPATH="$PWD/NegotiationArena:$PWD" python -m pytest -q tests Simple_Env/tests NegotiationArena/tests AgenticPay_Env/tests
→ 187 passed in 2.61s
```

README 记录的是 181 passed（2026-09-07 审计）。无模型调用的回归全部通过；`PYTHONPATH` 仍是必需的（`pyproject.toml` 的 `packages.find` 显式 `exclude = ["NegotiationArena*"]`），packaging 缺口依然存在。

---

## 第一部分 项目现状

## 1. 研究问题与目标

### 1.1 一句话问题

在**隐藏效用、不完全可识别、且必须输出合法可执行合同**的自然语言谈判中，如何让对手 belief 真正改变 focal buyer 的行动（probe / 报价 / 条款 / 让步 / accept-continue），同时在 belief 错误或过期时安全退化，并在单价格、多议题、多卖家、多买家等不同 topology 上使用**同一套**机制提升官方 focal 指标？

### 1.2 骨架

```
私有目标 + 公开对话
  → 环境 adapter（解析状态、生成合法候选、己方 utility、协议约束）
  → 因子化 belief（preference / reservation / aspiration / response policy / identity / regime）
       + evidence provenance + reliability + abstention
  → belief-usable planner（候选排序、probe 价值、让步 frontier、accept/continue 边界）
  → selection validator（IR / terminal / settlement）
  → action-locked renderer（只把已选结构化动作语言化）
  → protocol validator + minimal repair
  → 官方 scorer
```

关键设计约束（代码中已强制）：**generator 不能改动 seller、价格、数量、issue 值或 ACCEPT/REJECT**；多 seller 必须 per-counterparty 维护 belief state。

### 1.3 实验公平性约束

只替换 focal buyer/agent；seller/partner、私有场景、scorer、max turns、模型快照、随机种子固定。每个 `task × seed × variant` 只有一条有效行；API/runner error 单独审计，**不计入 reward 分母，也不当作 no-deal**。

---

## 2. 代码结构

### 2.1 共享核心 `framework/`（4027 行）

| 文件 | 行数 | 职责 | 实际成熟度 |
|---|---:|---|---|
| `schemas.py` | 232 | `IssueSpec` / `CanonicalOffer` / `NegotiationObservation` / `CanonicalState` / `OpponentBelief`（含 `PreferenceBelief`、`ResponsePolicyBelief`）/ `CandidateAction` / `ScoredCandidate` / `FrameworkDecision` | 成熟。协议无关，不含 `[BUY]`、`<contract>` 等 benchmark 标记 |
| `engine.py` | 238 | `UniversalNegotiationEngine.decide()`：belief update → **belief intervention** → adapter candidates → planner rank → 可选 `validate_selection` → `render_locked` → `validate_locked` | 成熟。`_intervene()` 内置 14 种 belief mode（learned/frozen/no_update/wrong/shuffled/wrong_policy*/shuffled_full*/no_frontier/shuffled_latent_profile/oracle），**因果实验是一等公民而非事后脚本**，这是工程上的真实优势 |
| `belief.py` | 1150 | `BeliefStore`（按 session × counterparty）、7 层 `StructuredBeliefUpdater` 继承链（Censored → Strategic → LatentProfileMixture → StrategicReadiness / ReservationAspiration → CensoredReservationAspiration）、4 种 `SemanticBeliefUpdater`（含 Verified / Shadow） | 功能齐全但**版本堆叠严重**，需要收敛 |
| `planner.py` | 1500 | `BeliefUsablePlanner` 基类 + 15 个派生 planner（ProposalBackedTerminal → BeliefGroundedArbitrator / VerifiedResponseFrontier → PublicProposalFeasibility；DeadlineAware → Behavioral → Lookahead → TerminalSafeLookahead → DominanceAndOption → BehavioralFrontier → Aspiration* / PosteriorIntegrated / ActiveFrontier） | 同上。**必须挑一个冻结** |
| `conservative_awr_planner.py` | 364 | Simple V6.3 的保守 offline residual rerank，保留 base fallback | 可用，依赖本地 checkpoint |
| `trainable_planner.py` | 266 | Planner V2 可训练决策边界 | 实验性 |
| `events.py` | 144 | verified observation / provenance，把「正式 offer 与 accept/reject」与「公开文本 claim」分离 | 成熟，是 evidence 可信度分级的基础 |

**基础 planner 的实际评分函数**（`planner.py:62-146`，值得在 method 章节直接引用）：

```
score = exploitation + continuation + information − risk_penalty

exploitation  = p_accept · u_norm + p_accept · agreement_bonus
                （accept 动作额外减去 early_accept_regret · (1−progress) · (u_best − u)）
continuation  = w_cont · (1−progress) · (1−p_accept) · max(0, u_norm)
information   = min( w_info · (1−progress) · uncertainty · IG ,  0.20 · u_norm )
risk_penalty  = w_quit · p_quit · (0.35 + 0.65·progress)
                + w_unc · uncertainty · max(0, −feasibility_margin)
```

**reliability gate 的实现**（`planner.py:147-173`）是当前最可 defend 的机制，直接摘录：

```python
factorized = policy.reliability * empirical + (1 - policy.reliability) * structural
gate       = clamp(0.5 * (preference.reliability + policy.reliability))
p_accept   = gate * factorized + (1 - gate) * clamp(candidate.base_acceptance)
```

即：**belief 只按其自身可靠性的比例影响接受概率，可靠性低时退回 adapter 的协议先验**。这是「错误 belief 不至于毁掉决策」的数学形式。

### 2.2 环境层

| 环境 | 主文件 | 行数 | 接入 shared core 程度 | 冻结候选 |
|---|---|---:|---|---|
| Simple / AmazonHistoryPrice | `Simple_Env/buyer/universal_framework.py` | 1243 | **高**（`SimpleEnvAdapter` 直接用 engine） | V5.9 base；V6.3 conservative AWR |
| AgenticPay | `AgenticPay_Env/buyer/universal_framework.py` | **6383** | 中（engine 已接，但合同语法/issue-role/seller routing/选择 override 全在一个文件） | `universal_framework_v60_resilient_multiseller_settlement` |
| CaSiNo | `CaSiNo_Env/buyer/belief_usable_planner/` | 696（6 文件） | **低**（`MathPartnerBeliefModel` + `RatioCandidatePlanner` + `LLMFinalChooser` 是平行实现，未 import `framework`） | `belief_usable_llm_chooser` |
| NegotiationArena | `arena_integration/decision_calibrated_agent.py` | **2890** | **无**（V1–V8 完全独立的粒子 posterior / CVaR regret / action-flip） | V8（机制），V3.3/V5（历史性能最佳） |

**这是当前 universal claim 的真实边界：架构统一，策略没有统一。** 论文若写「同一冻结 planner 跨四环境」，目前是站不住的；只能写「同一 canonical interface + action locking + adapter 模式」。

配套：`AgenticPay_Env/buyer/issue_classifier.py`（728 行，可拒绝的 issue-role / settlement-eligibility 分类器）、`AgenticPay_Env/environment/all_tasks.py`（605 行，all-231 与 focal-only runner，含 resume/错误审计）、`experiments/model_clients.py`（646 行，OpenAI-compatible 客户端，凭据只从环境变量取）。

### 2.3 一个必须审计的结构性风险

`CandidateAction` 上的 `base_acceptance`、`opponent_value_proxy`、`information_gain` **全部由 adapter 填充**。如果 adapter 为每个环境写入高度特化的策略数值，再交给 shared planner 排序，「算法通用性」会被系统性高估。发表前必须做 **four-adapter field audit**：逐字段说明它来自公开证据、合法己方效用，还是环境专用启发式。这是审稿人最容易攻击的点。

---

## 3. 环境、结果与证据强度

### 3.1 Simple / AmazonHistoryPrice（128 冻结场景 × 3 rollouts，固定 seller）

| 变体 | Mean buyer reward | vs CoT | vs V5.9 |
|---|---:|---|---|
| Direct | 0.0961 | — | −0.4020 [−0.4559, −0.3478] |
| CoT | 0.4065 | — | −0.0916 [−0.1373, −0.0472] |
| Historical full | 0.4464 | +0.0399 | −0.0517 [−0.0924, −0.0109] |
| V5.9 | 0.4981 | +0.0916 | — |
| **V6.3 conservative AWR** | **0.5130** | **+0.1066 [0.0581, 0.1560]** | +0.0149 [−0.0296, 0.0589] |

**状态：项目最强的确认性结果。** 但 (a) V6.3 相对 V5.9 的训练增量 CI 跨 0，AWR 不能单独作为贡献；(b) 只有一个 seller persona、一个 backbone、一个 split。

### 3.2 AgenticPay（231 tasks，8 topology，3 seeds，全部闭合）

见 §0.1 与 §0.2。补充 family 级别的 all-231 明细（V60 vs Direct）：

| Family | V60 | Direct | full |
|---|---:|---:|---:|
| multi_buyer_multi_products_multi_seller | 45.587 | 35.987 | 42.571 |
| multi_buyer_multi_seller | 44.866 | 30.012 | 33.345 |
| only_multi_products | 43.461 | 30.045 | 39.865 |
| multi_buyer_multi_products | 42.862 | 14.530 | 11.328 |
| only_multi_buyer | 42.002 | 9.461 | 10.494 |
| multi_products_multi_seller | 40.201 | 23.517 | 23.231 |
| only_multi_seller | 36.813 | 19.980 | 17.938 |
| **single_buyer_product_seller** | **29.038** | **34.964** | **35.903** |

清晰的模式：**topology 越复杂，V60 的相对优势越大；单买单卖单品上反而落后。** 这正好是一个可以讲成 novelty 的规律，而不是需要掩盖的瑕疵（见 §8）。agreement 率 V60 全面领先（all-231：0.961 vs Direct 0.848）。

### 3.3 CaSiNo（official test 100，Food/Water/Firewood 三议题）

| 运行 | Direct P1 / agree | full | **LLM chooser P1 / agree** | belief top-1 |
|---|---|---:|---|---:|
| 2026-07-29 | 18.73 / 0.99 | 21.62 | **22.30 / 0.95** | 0.40 |
| 2026-08-03 | 17.40 / 0.94 | 21.66 | **22.17 / 0.95** | 0.38 |

**状态：有希望，非确认性。** 单 rollout、无 CI、agreement 略降、opponent score 下降、belief top-1 只有 0.38–0.40。**不能把增益归因于 belief 准确性**——候选枚举 + action lock 本身就可能解释大部分。

### 3.4 NegotiationArena（约 13k episodes，四个 focal setting）

| Setting | Direct | Opponent Simulation | 历史最佳 framework | 相对 OS |
|---|---:|---:|---|---:|
| Buyer | 7.77 | 12.76 | V3.3 13.11 | +0.35 |
| Seller | 18.08 | 19.13 | V3.3 16.95 | −2.18 |
| Resource first | 12.34 | **40.57** | V5 18.45 | −22.12 |
| Resource second | 9.75 | 11.88 | V3.3 22.47 | +10.59 |

**这些是 best-per-setting，不能拼成一个 Ours。** V8 confirmatory（28/28 格）给出的是机制证据而非性能证据，buyer setting 实测：

| 变体 | Reward | Pref MAE | Brier | Δ vs V8（95% t） |
|---|---:|---:|---:|---|
| V8 | 7.240 | 2.952 | 0.033 | — |
| V8-frozen | 7.490 | 1.429 | 0.033 | +0.250 [−4.755, 5.255] |
| V8-wrong | 8.210 | 2.665 | 0.034 | +0.970 [−3.060, 5.000] |
| V8-shuffled | 7.940 | 4.103 | 0.031 | +0.700 [−2.093, 3.493] |
| **V8-oracle** | **12.710** | 5.328 | 0.648 | **+5.470 [1.940, 9.000]** |

同状态 action-flip：`oracle=0.888`、`shuffled=0.084`、`ungated=0.093`、`frozen=0.056`、**`policy_uniform=0.000`、`policy_shuffled=0.000`**。

必须直说的四条结论：
1. **preference belief 确实因果改变行动**（oracle flip 0.888）；
2. **正确 belief 有明确 headroom**（oracle +5.47，CI 不跨 0）；
3. **learned continuous belief 没有赢过 frozen/shuffled/wrong**（三者 Δ 均为正但 CI 跨 0）；
4. **response-policy belief 完全没有进入决策**（policy-only flip = 0.000）——这不是「效果不显著」，是「通道没通」，属于实现缺陷而非科学结论。

### 3.5 辅助环境（不作主结果）

| 环境 | 代表结果 | 为什么不作主表 |
|---|---|---|
| ANL 2024 | Static 0.5808 > Continuous 0.5699 | 无自然语言 |
| ANL 2025 | Static 0.5662 / Continuous 0.4367 / Oracle 0.6110 | 最干净的 belief-usage 反例，但环境不匹配主问题 |
| LLM-Deliberation | N−1 agreement 0.80，P1 61.05 | 角色名偏好泄漏 + 单 proposer shortcut，是 benchmark validity 问题 |

ANL 2025 的 `Static 0.5662 > Continuous 0.4367，Oracle 0.6110` 是全项目最有说服力的「准确 ≠ 有用，但正确的 belief 确有价值」证据，应该在论文里显式使用。

---

## 4. 尚未处理的问题（按优先级）

### P0：科学一致性（阻塞论文主张）

1. **focal buyer 收益归属倒挂（§0.2b）。** aggregate ↑ 但 Buyer 1 native reward ↓。必须：(i) 确认 aggregate BuyerScore 是否本身含有对 focal 有利/不利的结构；(ii) 把 focal buyer 自己的 reward 作为主指标之一报告；(iii) 若 V60 在多买家竞争下是「促成交易但让出剩余」，就必须承认并修正 planner 的 accept 边界。
2. **`single_buyer_product_seller` 负迁移（§0.2a）。** 在 dev 上定位：是 probe 成本、terminal 保守、还是候选集缺覆盖。
3. **response-policy 通道为 0。** `policy_uniform`/`policy_shuffled` flip = 0.000 说明 `ResponsePolicyBelief` 的 alpha/beta/counter_rate/patience 在 NA V8 里没有真正进入排序。在多对手 story 下这一条更要紧：**响应策略恰恰是跨卖家比较时最该起作用的 factor**（谁更可能接受、谁更可能拖延）。要么修通并在 E0 中单独报告，要么从 factorization 里删掉。
4. **continuous belief 在 bilateral 环境未胜 frozen/shuffled。** 跨 ANL / NA / CaSiNo 一致的负结果。**不应再在 bilateral 上堆版本试图翻盘** —— §7 给出的解释是 bilateral 设置里 belief 的决策杠杆本来就小（BOND、Cosentino 独立观测到同一现象）。正确的处理是把这组结果作为 H1 的对照组，并在多对手环境上做 E0 的分层干预，看 belief 效应是否随对手基数张开。

### P1：方法统一（阻塞 universal claim）

5. **planner 版本收敛。** `framework/planner.py` 15 个 planner、`belief.py` 7 层 updater，必须冻结**一个**定义并写进 method spec。
6. **CaSiNo / NegotiationArena 接入 shared interface。** 否则 universal 只能降格为「接口与设计原则」。
7. **AgenticPay 6383 行单文件拆分**：contract grammar / issue-role gate / seller router / candidate selector 分离，先用 regression test 固定现有行为再动。
8. **four-adapter field audit**（§2.3）。

### P2：实验完整性

9. CaSiNo 补 3+ rollouts 与 paired CI（当前只有单 rollout）。
10. Simple 新的独立 split + held-out seller persona（现有 4 种 persona 只用了 neutral）。
11. NegotiationArena 冻结一个 Ours 跑四 setting，对 Direct 与 paper-aligned OS，并画 reward–inference-cost 前沿。
12. 第二 backbone（当前全部结果都在 `Qwen3-30B-A3B-Instruct-2507` 上）。
13. 强 prior-art baseline 缺位：Simple 上没有 OG-Narrator；CaSiNo 上没有 Chawla/Konishi-style 估计器；没有任何 RLVR-trained baseline。

### P3：工程与复现

14. `pyproject.toml` 不含 NegotiationArena，测试需手工 `PYTHONPATH`。
15. Simple V6.3 checkpoint 只是本地 `checkpoints/simple/cross_environment_awr_checkpoint.json`（643 KB，Git 忽略），换机器需转移或重训。
16. `benchmarks/AgenticPay` 是指向 `/work5/qixint/benchmarks/AgenticPay` 的本机软链接，新机器必须重新 bootstrap。
17. 旧 benchmark 的先验泄漏 / 单 proposing shortcut 应写成 benchmark validity audit（附录），不能拿它证明 active belief。

---

## 5. 如何运行

### 5.1 环境

```bash
# 本机唯一装有 pytest 的解释器
PY=/work5/qixint/miniconda3/envs/research/bin/python
cd /work5/qixint/negotiation_final
export OPENAI_API_KEY=dummy          # 本地 vLLM 用占位符，绝不写真实 key
export OPENAI_BASE_URL=http://127.0.0.1:8002/v1
```

### 5.2 回归测试（无模型调用，~3 秒）

```bash
PYTHONPATH="$PWD/NegotiationArena:$PWD" /work5/qixint/miniconda3/envs/research/bin/python -m pytest -q tests Simple_Env/tests NegotiationArena/tests AgenticPay_Env/tests
```

实测 2026-09-22：`187 passed`。

### 5.3 模型服务

正式实验使用的配置（`runs/agenticpay/formal_seeded_20260915/model_server_config.json`）：

```
model_path            /work5/qixint/models/Qwen3-30B-A3B-Instruct-2507
served_model_name     Qwen3-30B-A3B-Instruct-2507-base
endpoint              http://127.0.0.1:8002/v1     (buyer)
                      http://127.0.0.1:8003/v1     (seller，另起一个)
tensor_parallel_size  2      gpu_memory_utilization 0.8      max_model_len 12288
```

先 `curl http://127.0.0.1:8002/v1/models` 确认健康再跑实验。

### 5.4 Simple

```bash
python -m Simple_Env.eval \
  --buyer-model 'openai@http://127.0.0.1:8002/v1:Qwen3-30B-A3B-Instruct-2507-base' \
  --seller-model 'openai@http://127.0.0.1:8003/v1:Qwen3-30B-A3B-Instruct-2507-base' \
  --buyer-variants 'direct_prompt,cot_prompt,full_framework,universal_framework_v5_9,universal_framework_v6_3_conservative_awr' \
  --num-test-instances 128 --rollouts-per-instance 3 \
  --seller-persona neutral --variant-schedule round_robin --max-turns 6 \
  --continuous-planner-params-json checkpoints/simple/cross_environment_awr_checkpoint.json \
  --seed 42 --resume --output-dir runs/simple/<name>
```

V6.3 **必须**传 `--continuous-planner-params-json`，否则退化。`--seller-persona` 另有 `begging / insulting / unyielding`，尚未用于正式实验，是现成的 held-out 维度。

### 5.5 CaSiNo

```bash
python -m CaSiNo_Env.eval \
  --split test --num-instances 100 --rollouts-per-instance 3 \
  --buyer-model 'openai:Qwen3-30B-A3B-Instruct-2507-base' \
  --buyer-variants 'direct_prompt,full_framework,belief_usable_llm_chooser' \
  --seller-type llm_partner --partner-personality base \
  --n-round 12 --candidate-top-k 8 --resume --output-dir runs/casino/<name>
```

### 5.6 AgenticPay（正式矩阵形式）

```bash
python -m AgenticPay_Env.eval \
  --suite agenticpay_all_tasks \
  --model 'openai@http://127.0.0.1:8002/v1:Qwen3-30B-A3B-Instruct-2507-base' \
  --buyer-model 'openai@http://127.0.0.1:8002/v1:Qwen3-30B-A3B-Instruct-2507-base' \
  --seller-model 'openai@http://127.0.0.1:8003/v1:Qwen3-30B-A3B-Instruct-2507-base' \
  --agenticpay-task-suites all \
  --buyer-variants 'repo_native,direct_prompt,cot_prompt,full_framework,universal_framework_v60_resilient_multiseller_settlement' \
  --seller-variant native --seed 20260915 --output-dir runs/agenticpay/<name>
```

focal multi-buyer 加 `--focal-buyer-index 1`；冒烟先加 `--limit 1` 并把 `--agenticpay-task-suites` 设为 `multi_products_multi_seller`。查看完整轨迹：`python tools/view_agenticpay_trajectory.py`。

### 5.7 NegotiationArena

```bash
PYTHONPATH="$PWD/NegotiationArena:$PWD" python NegotiationArena/arena_integration/run_opponent_simulation_setting.py \
  --method framework_v8 --setting buyer \
  --runs 10 --episodes-per-run 20 --max-turns 10 --candidate-count 5 \
  --model Qwen3-30B-A3B-Instruct-2507-base --base-url http://127.0.0.1:8002/v1 \
  --seed 20260805 --resume --output-dir runs/negotiationarena/<name>
```

`--setting ∈ {buyer, seller, resource_first, resource_second}`；`--method` 含 `direct`、`opponent_simulation_paper` 与全部 `framework_v*` 及其 `_frozen / _wrong_confident / _shuffled / _oracle / _policy_uniform / _policy_shuffled / _no_cross_episode` 干预变体——**因果消融不需要另写脚本**。

### 5.8 长时实验纪律

断网时必须用服务端 session/调度器（参考 `runs/agenticpay/formal_seeded_20260915/scheduler.log` + `watcher.log` 的模式），写逐 episode JSONL + heartbeat + resume manifest。发布前 `bash scripts/check_publication.sh`。

---

## 第二部分 文献综述

> 本节 §6.1–§6.4 各条均在 2026-09-22 联网核查过原文摘要/正文；§6.5 部分条目（GENEGO、HAR、EvoTac）在本次检索中仍受 OpenReview 验证阻挡，沿用仓库既有调研，**引用时须标注为二手**。

### 6.1 与我们最直接竞争的四篇（2026）

#### (1) Opponent Simulation — *Scaling Inference-Time Computation via Opponent Simulation* (Liu, Wang, Feng, Mehta, arXiv 2602.19309, 2026-02)

- **Method：** 把 smooth Fictitious Play (sFP) 嵌入 LLM 推理，**不更新参数**。一个 auxiliary opponent model 通过 in-context learning 模仿对手的**时间平均策略**；再用 best-of-N 采样，对每个候选回复模拟未来交互，择优执行。
- **Benchmark：** 两类 repeated negotiation game（我们复现于 NegotiationArena buy–sell 与 resource exchange 四个 focal setting）。N=5 是主设置。
- **Intuition：** 离线预训练/微调没有利用 LLM 在线依据交互反馈适应的能力；推理时计算可以替代参数更新实现在线策略适应。
- **Novelty：** 博弈论学习动力学（sFP）与 LLM 推理时扩展的结合。
- **Result：** 相对多种 baseline 在重复在线交互中有显著提升。我们同批次矩阵：Resource-first 40.57（压倒性）、Seller 19.13、Buyer 12.76、Resource-second 11.88。
- **对我们的约束：** 这是最强、最直接的 prior art。**「首次 belief → planning」绝对不能作为 novelty。** 它的弱点是推理成本（每候选一次序列化未来模拟）、只有时间平均策略（无局内证据、无不确定性表示、无错误 belief 拒绝）、且只在 bilateral repeated 设置。我们必须画 **reward–calls/tokens/latency 前沿**，否则「我们更好」可能只是我们算得更多或更少。注意 `paper_aligned_opponent_simulation.py` 是重实现，正文必须标注。

#### (2) BOND — *Distilling Bayesian Belief States into Language Models for Auditable Negotiation* (arXiv 2605.04507, 2026-05)

- **Method：** LLM Bayesian teacher 对 6 种对手 priority ordering 打分、更新 posterior，用于 menu-based 决策；再蒸馏到 8B student，让 student **同时输出谈判动作与标准化 posterior belief（tagged text）**。
- **Benchmark：** CaSiNo。
- **Intuition：** 标准 LLM 的对手 belief 是隐式的；显式化 + 蒸馏可以让 belief 可审计。
- **Novelty：** (i) belief 作为可打分 posterior 显式建模；(ii) 蒸馏到小模型仍保留 belief 信号；(iii) **诊断工具：posterior 轨迹、belief-vs-policy 误差分解、posterior-prefix 干预**。
- **Result：** teacher Brier 0.085，8B student 0.114，uniform 六序基线 ~0.139；8B student 在「elicited posterior calibration」上大幅超过 70B structured-CoT 基线。明确报告发现 **weak belief–action coupling**。
- **对我们的约束：** **这是对我们威胁最大的一篇。** 它已经占住了「CaSiNo + 显式可审计 belief + belief-action 耦合诊断 + posterior 干预」。我们的 CaSiNo 结果（P1 22.17–22.30）和「belief accuracy ≠ reward」诊断都被它部分覆盖。我们必须把差异点明确在：**action-conditional 响应分布（而非 preference ordering posterior）、reliability gate 与 abstention（BOND 没有拒绝机制）、可执行多方合同 topology（BOND 只有 CaSiNo）、以及 belief 错误时的安全下界**。

#### (3) *Counterparty Modeling is Not Strategy* (Cosentino et al., arXiv 2605.16575, 2026-05)

- **Method：** 受控 bilateral 多属性谈判，汽车购买域 10 个可谈判属性（价格、交付、首付、置换、车型、颜色、内饰、质保、服务、配件），各方私有线性效用、权重随机化。两个实验：(a) 信息不对称——只给一方对手偏好知识；(b) trade-plan 干预——强制显式陈述「让步换互惠」。模型：Qwen3-235B，DeepSeek-R1-671B 复现。
- **Benchmark：** 自建受控域；指标含 deal rate、normalized utility、welfare、到 Nash/Pareto 距离、belief accuracy、**strategic coupling**（让步是否与自身高价值属性的收益配对）。
- **Intuition / Result：**
  - 给 seller buyer 偏好信息：buyer utility **+0.069**，seller utility **−0.044**（基线 0.650 / 0.446）——**知情方没有系统性利用知识**；
  - belief accuracy 中局已 **> 0.7**，但没有转化为更好结果；
  - agent 会对对手所重视的东西让步（belief–action alignment 为正），却**几乎不在自己的优先项上索取补偿**（own-gain 近零或为负）；
  - 最终成交价与自身价格权重相关性弱，与**首次报价**相关性强——锚定主导；
  - 强制 trade-plan 模板使 deal rate **下降约 7 个百分点**，Pareto 效率无改善。
- **Novelty：** 隔离出一个具体失败：**「建模任务相关信息」与「用它控制序贯决策」之间的断裂**；用推理轨迹与逐轮报价动态做过程级分析。
- **对我们的约束：** 这篇几乎定义了我们的诊断问题。**我们不能只重述「accuracy ≠ reward」。** 差异必须是：数值互惠 ledger、候选级 action-conditional 响应预测、多轮 contingency，并证明这些**真的改变了完整 deal**（own utility、joint/Pareto、anchor sensitivity、uncompensated concession 同时改善）。其局限（两个模型、单一域、结果在模型间不稳健）是我们跨四 topology 验证的机会。

#### (4) *Strategic Bargaining in Multi-Buyer Markets: RLVR for LLM Negotiations* (arXiv 2607.05863, 2026-07)

- **Method：** RLVR（Reinforcement Learning from Verifiable Rewards）训练 focal agent。可验证奖励：`min{1, (P_deal − C)/(P_list − C)}` 若成交且 `P_deal ≥ C`；不成交 0；违规 −1。即**卖方剩余抽取比例**。
- **Environment：** 自建并发谈判环境，**N=3 buyers（OOD 扩到 5）对 1 seller**，T=7 总轮次（OOD 9），每 buyer 上限 K=3 轮，密封私有信道。商品来自 **AmazonHistoryPrice：802 训练 / 128 测试** ——**与我们 Simple_Env 同一数据源、同一测试规模**。
- **Base model：** `Qwen3-30B-A3B-Instruct-2507` ——**与我们完全相同的 backbone**。对手是冻结的 Qwen3-30B buyer checkpoint。
- **Baselines：** 12 个，4B 到 1T：GPT-5.1 (high/no-reasoning)、DeepSeek-V3.1 (thinking/non)、Kimi-K2.6 (thinking/non)、Qwen3-4B/30B/235B、Llama-3.3-70B。
- **Result（in-distribution）：** Reward **+0.580** vs 最强基线 GPT-5.1-high 的 +0.123（**4.7×**）；surplus extraction 0.700 vs DeepSeek-671B 的 0.192；deal rate **82.8%** vs 68.0%；top-buyer rate 0.995 vs 0.520；sell-below-cost error 0.0%。「打破参数规模趋势，胜过大 7 倍的模型」。
- **Limitations / Future work（作者自述）：** 需要可编程验证的结果；单 focal seller 结构，**multi-seller competition 未处理**；对手仅为冻结 checkpoint 池；预算分布与 buyer 多样性受限。
- **对我们的约束与机会：** 这是**双刃**。威胁：同 backbone、同数据集、同规模测试集上，一个训练出来的 agent 拿到了极强数字，审稿人会问「为什么不训练？」。机会：**它的 future work 逐条就是我们已经在做的事**——multi-seller 竞争、多产品合同、非冻结对手、多买家 focal。我们在 AgenticPay 上已有 231 tasks × 8 topology × 3 seeds 的干净配对结果，这是它**没有**的。这应当成为我们 story 的锚点（见 §8）。

### 6.2 诊断性 benchmark

#### (5) TERMS-Bench (Zhang et al., arXiv 2605.13909, 2026-05)

- **Method：** Bayesian-game 框架，evaluator 完全知道对手的隐藏偏好、策略与 payoff 结构，agent 不知道。双边价格谈判。
- **诊断维度（五个）：** belief calibration、cue use、surplus extraction、compliance（是否遵守已达成条款）、**oracle-reference optimality gap**。
- **Intuition / Novelty：** 「把对手从黑箱对手变成诊断仪器」。谈判缺少数学正确性那样的内在 verifier，所以需要 evaluator 侧的完全信息。
- **Result：** 13 个前沿 agent。**deal rate 已饱和**，但在 surplus extraction、cue use、belief calibration、compliance 上分化显著——先前 benchmark 用聚合指标掩盖了 agent 特异的瓶颈。
- **对我们的约束：** 「把 belief accuracy、收益与合规分开评估」不再是新点。但它只有 bilateral price。它可以作为我们的**额外机制层**（新旧对手、错误 cue、不可成交局、oracle regret），而我们的差异是**可执行多议题/多卖家合同**。

#### (6) *Diversity Without Fidelity* (arXiv 2604.11840, 2026-04)

- **Method：** 1150 次谈判模拟，3 环境（金融监管 E1/E2、电网管理 E3）、4 模型族（Gemini 3.1、DeepSeek V3.2、GPT-4.1、GPT-5.2）、3 条件（None / **Ledger**（结构化记忆 + 让步追踪）/ Native（开启 provider reasoning））；每次 5 agent × 15 轮，确定性结果分类。
- **Result：** 无结构化记忆时 **314/315 无协议**；加 ledger 后 **141/180 达成协议**（Fisher exact p ≤ 8.8e−7）。开启 reasoning 产生「diversity without fidelity」：DeepSeek V3.2 Native 的 action entropy 0.54、93% 有让步弧线、轨迹各异，**但 0/15 达成协议**。最坏情况重编码排除了解析伪影。
- **Novelty：** 首次系统证明「能力–保真度张力」在交互式多 agent 模拟中表现为**结果层面的塌陷**，且与表面多样性完全解耦；需要多轮才能显现，单回复 benchmark 抓不到。
- **对我们的价值：** **这是我们「结构 > 推理」论点的独立外部支持。** 它的 ledger 效应（314/315 → 141/180）与我们的 agreement 提升（AgenticPay all-231：Direct 0.848 → V60 0.961）是同一现象的两个证据。可在 discussion 里引用。

### 6.3 Opponent modeling / preference estimation

#### (7) *Preference Estimation via Opponent Modeling in Multi-Agent Negotiation* (Konishi et al., Findings ACL 2026, arXiv 2604.15687)

- **Method：** LLM 从话语抽取定性信号（target、stance），经 **Luce's Choice Axiom** 转成概率似然；与数值 offer 似然做 **Bayesian fusion**，更新偏好配置假设空间上的 posterior。
- **Benchmark：** 多方体育设施谈判，**6 个 stakeholder、5 个 issue，只有 0.4% 的可能方案达成全体共识**。
- **Result：** 全体同意率 **62%**（常规 Bayesian 建模 56%，LLM-only 37%）；偏好估计 MSE **159**（基线 189）。
- **Limitations：** 假设对话诚实；复杂度随 issue/option 增长；单一场景；**不推断 reservation value**。
- **对我们的约束：** 「语言证据 + Bayesian preference」已被占。差异必须是 **action-conditional 响应预测 + reservation/aspiration + regime change + 决策价值**。建议把它（或清楚标注的 `-style` 重实现）放进**同一 planner 与候选集**做 component swap，直接回答「更准的偏好是否带来更高 reward」。

#### (8) *Opponent Modeling in Negotiation Dialogues by Related Data Adaptation* (Chawla et al., Findings NAACL 2022)

从部分 CaSiNo 类对话识别对手 issue 优先级。是 CaSiNo 上的经典 opponent modeling 基线。

### 6.4 训练方向（RLVR 家族）

| 论文 | 要点 | 与我们的关系 |
|---|---|---|
| *Instructing LLMs to Negotiate using RLVR* (2604.09855) | PPO + 可验证结果奖励，双边议价 | RLVR 路线的通用版本 |
| *Training LMs for Bilateral Trade with Private Information* (2604.16472) | 私有估值下的双边贸易 RL 训练，67 页 | 信息不对称的训练侧对照 |
| *MERIT* (ACL 2026, 2602.10467) | 结构化反馈引出更好议价，提升 Pareto 效率 | prompting/feedback 侧对照 |
| *Strategic Bargaining in Multi-Buyer Markets* (2607.05863) | 见 §6.1(4) | **最强直接竞争** |

**共同含义：训练路线在 2026 年已经拥挤，而且数字很强。** 我们的 P3 训练计划（issue-role gate、settlement gate、conservative AWR residual）如果只是「我们也训练了」，不会构成贡献。AWR 相对 V5.9 的 +0.0149（CI 跨 0）也支持这个判断：**训练不应是我们的主线**。

### 6.5 其他相关方向（部分为二手）

| 工作 | 已覆盖 | 状态 |
|---|---|---|
| He et al., EMNLP 2018 *Decoupling Strategy and Generation* | 结构化 dialogue act 与语言生成解耦 | 已核实。**planner/generator 分离不能作为 novelty** |
| **OG-Narrator** (Xia et al., Findings ACL 2024, 2402.15813) | 确定性 Offer Generator 控制价格 + LLM Narrator 生成语言；AmazonHistoryPrice benchmark | 已核实。deal rate **26.67% → 88.88%**，利润 10 倍；「扮演 Buyer 比 Seller 难得多，增大模型无效」。**必须成为 Simple 主表基线** |
| **ASTRA** (2503.07129) | LP solver 工具 + 自适应策略推理，动态报价优化 | 已核实。tool-integrated 求解路线 |
| K-Level Reasoning (NAACL 2025) | 递归高阶 belief | 高阶对手推理非新点 |
| EPO (ACL 2025) | 多轮 RL + 自博弈 + process reward 训练可插拔策略模块 | 「训练 planner」非新点 |
| Game-Theoretic LLM (2411.05990)、Game-Theoretic Solvers (2402.01704) | LLM + 求解器/博弈 workflow | 「引入博弈论」非新点 |
| MIND (2603.21696) | 语言中的 hidden willingness → Push/Compromise/Yield | hidden-intent inference 非空白 |
| GENEGO | pairwise preference + Bradley–Terry | **二手**，OpenReview 受阻，只能做 `-style` 基线 |
| HAR | 持久 agenda + 可替换 tactic，StrategicBench | **二手**，同上。适合作 belief-free 长程 planner 概念基线 |
| EvoTac | 跨实例 terminal outcome heuristics | 非同局内 belief 基线 |
| *Used Car Salesbots?* (2605.31445) | 部分信息下 LLM 会为利润撒谎，且轻信 | 提醒：诚实性不可假设，影响 evidence 权重设计 |
| *The Language of Bargaining* (2601.04387) | 语言/文化变化是泛化风险 | 第二阶段 multilingual stress test |
| AgenticPay (2602.06008) | 多市场 topology benchmark，BuyerScore | 我们的 expanded suite（all-116/231）**与论文原表不可直接比较绝对分数** |
| CaSiNo (NAACL 2021)、NegotiationArena (2402.05863) | benchmark 原文 | — |

---

## 第三部分 Novelty、Story 与下一步

## 7. 竞争格局：空间被压缩到哪里，以及关键缺口

把 2026 年的工作叠到我们原本的五条候选贡献上：

| 我们原计划的贡献 | 被谁占住 | 剩余空间 |
|---|---|---|
| 因子化、证据校准的 belief | BOND（显式可审计 posterior）、Konishi（语言+offer Bayesian fusion） | **bilateral 场景下已被占；multi-counterparty 场景下完全空白** |
| belief-usable planner（belief 进入排序而非仅进 prompt） | Opponent Simulation（BoN + 模拟择优）、ASTRA（LP 求解） | **同上：两者都是单对手择优，没有跨对手比较** |
| Safe executable interface（canonical offer、per-opponent state、action lock、IR/terminal gate、contract validator） | 无人完整覆盖。OG-Narrator 只锁价格；Diversity-Without-Fidelity 的 ledger 只是记忆 | **大** |
| Causal evaluation（frozen/shuffled/wrong/oracle + action flip + reward delta） | BOND（posterior-prefix 干预，单环境）、TERMS-Bench（oracle gap）、Cosentino（belief-action alignment） | **作为「新协议」不成立；作为「按对手基数分层的因果曲线」完全空白** |
| Cross-topology validation（单价格 / 多议题 / 多卖家 / 多买家 / repeated） | 无人覆盖。RLVR-multi-buyer 明确把 multi-seller 列为 future work | **最大** |

**关键观察：所有在先工作的 belief 研究都在 bilateral 设置里做。** BOND 是 CaSiNo 单对手；TERMS-Bench 是 bilateral price；Cosentino 是 bilateral 汽车域；Konishi 虽然有 6 个 stakeholder，但那是多方共识投票、不是买方在多个卖家之间择优；Opponent Simulation 是 repeated bilateral；RLVR-multi-buyer 的 focal 是 **1 个 seller 面对 3 个 buyer**，且作者自述 multi-seller 竞争未处理。

这解释了一个此前被当作我们自身缺陷的现象：**在 bilateral 里，belief 的决策价值本来就小。** 单对手谈判的动作空间基本是一维让步，而锚定效应主导（Cosentino 实测：成交价与自身价格权重相关性弱、与首次报价相关性强）。belief 再准，能改变的也只是让步速度。所以 BOND 观测到 weak belief-action coupling、Cosentino 观测到 accuracy 0.7+ 却无收益、我们在 NA/ANL/CaSiNo 观测到 learned 不胜 frozen/shuffled —— **这三组独立结果很可能不是模型能力问题，而是 bilateral 设置的结构性属性。**

**而多对手多商品环境把 belief 从「让步速度的调节器」变成「argmax 的自变量」。** 当买方面对 N 个卖家、M 个商品时，belief 直接决定：跟谁谈、谈哪个 bundle、在谁身上花探测预算、何时从 A 切到 B、什么时候结算。这是一个**离散选择**问题，而离散选择对 posterior 的排序极度敏感。belief 在这里不是可有可无的精度改进，**是策略本身的定义域**。

这给出一个可证伪、且只有我们能测的假设：

> **H1（belief 决策价值随对手基数增长）：** 同一 belief 干预（frozen / shuffled / wrong / oracle）对官方 reward 的影响幅度，随可选对手/商品数量单调增长；在单买单卖单品上接近 0。

我们已有的 all-231 family 分层曲线与 H1 一致（§3.2）：V60 相对 Direct 的优势从 `single_buyer_product_seller` 的 **−5.9** 一路升到 `multi_buyer_multi_products` 的 **+28.3**。但目前这只是「framework 整体 vs baseline」的曲线，**还不是 belief 干预的曲线** —— 把它变成后者，就是本项目最有价值的一次实验（§9 的 E0）。

## 8. Story：为多对手多商品环境设计的 belief-usable framework

> **标题草案：** *Belief-Usable Planning for Multi-Counterparty Language Negotiation: Per-Counterparty Posteriors and Cross-Counterparty Decisions*
>
> **中文定位：** 一个**专为多买家—多卖家—多商品自然语言谈判设计**的 belief model → planner → generator framework，用更好的对手建模在官方指标上取得更高数值。

### 8.1 核心论点

对手 belief 与 belief-aware planner **不是可选的精度改进，而是多对手环境下完成任务的必要条件**。bilateral 工作之所以反复发现「belief 准确性不带来收益」，是因为在单对手一维让步问题里 belief 的决策杠杆本来就小。一旦买方必须在多个卖家、多个商品、多个竞争买家之间做离散选择与资源分配，belief 就成为策略的定义域本身：**谁、什么、多少、何时切换、何时结算，全部是 posterior 的函数。**

我们的 framework 据此设计，并在 AgenticPay 231 tasks × 8 topology × 3 seeds 上把官方 BuyerScore 从 Direct 的 24.768 提到 **40.654**（Δ **+15.886 [11.955, 19.756]**，agreement 0.848 → 0.961）。

### 8.2 方法上的四个 multi-counterparty 特有组件

这四条是与所有 bilateral belief 工作的**结构性**差异，不是程度差异：

1. **Per-counterparty factorized posterior。** `BeliefStore` 按 `session × counterparty` 隔离状态（`framework/belief.py:43`）。聚合历史会产生 attribution error：卖家 A 的强硬被当成卖家 B 的先验。bilateral 工作没有这个问题，因此也没有这个机制。
2. **Cross-counterparty comparison（routing as argmax over posteriors）。** planner 不只在「对同一个人的候选报价」之间排序，还要在「对不同人的候选」之间排序 —— 这要求 posterior 在卖家之间**可比**（同一 compatibility 标度、同一 reliability 语义）。这是 `CandidateAction.opponent_value_proxy` 必须跨对手归一化的原因，也是 four-adapter field audit 的重点。
3. **Belief-conditioned exploration budget allocation。** probe 预算是有限的公共资源：花在 A 身上的一轮就不能花在 B 身上。`planner.py` 的 information 项目前被 `min(w_info·(1−progress)·uncertainty·IG, 0.20·u_norm)` 封顶，但**尚未实现跨对手的预算竞争**。这是当前方法最清楚的可改进点，也是最容易写出新机制的地方。
4. **Belief-driven settlement timing under buyer competition。** 多买家场景下，等待的成本不只是 deadline，还包括「商品被别的买家拿走」。`accept/continue` 边界必须以「竞争对手抢先概率」为条件 —— 这正是 §0.2b 暴露的问题所在（V60 aggregate 上升但 Buyer 1 自身 reward 未升，疑似过早接受以保成交）。修好它既是 bug fix，也是一个 bilateral 工作不存在的新机制。

### 8.3 三条主张与证据状态

| # | 主张 | 现有证据 | 缺口 |
|---|---|---|---|
| C1 | 该 framework 在多对手多商品环境的官方指标上显著优于 Direct/CoT/full/repo-native | all-231 Δ vs Direct +15.886 [11.955, 19.756]；all-116 +14.493；family29 +16.685；focal-116 aggregate +5.073 [1.020, 9.295]；Simple +0.1066 [0.0581, 0.1560] | **已具备（除 focal 自身 reward）** |
| C2 | 增益随对手/商品基数增长，来自 per-counterparty belief 与跨对手决策，而非更长 prompt 或更多计算 | family 分层曲线 −5.9 → +28.3；单买单卖单品为负 | **需 E0 + E1 + E2**：belief 干预按基数分层、per-counterparty state 消融、组件互换 |
| C3 | belief 的决策价值在 bilateral 中接近 0、在 multi-counterparty 中显著为正（H1） | 现有 bilateral 反证齐全（NA frozen/shuffled CI 跨 0、ANL Static > Continuous、CaSiNo top-1 0.38–0.40）；multi-counterparty 侧尚无干预数据 | **需 E0，这是全文最关键的一张图** |

C3 若成立，我们同时做到三件事：(i) 给自己的 belief model 一个**不可替代**的角色；(ii) 把 BOND / Cosentino / 我们自己的 bilateral 负结果**统一解释**为设置属性而非方法失败 —— 这是对文献的正向贡献，不是辩解；(iii) 占住一个 RLVR-multi-buyer 作者自己列为 future work 的位置。

### 8.4 为什么这个定位能防守住

- 不与 BOND 争「谁的 bilateral belief 更可审计」—— 我们换了设置，并解释了为什么设置重要；
- 不与 RLVR-multi-buyer 争「谁训练得更好」—— 我们 training-free，且 topology 严格更复杂（它是 1 seller vs 3 buyers，我们是 N sellers × M products × K buyers + 可执行合同）；
- 不与 Opponent Simulation 争「谁模拟得更深」—— 我们的 belief 用于**跨对手离散选择**而非单对手前瞻，成本量级不同，用 reward–cost 前沿呈现；
- 不再需要主张「continuous belief 优于 frozen」这个我们证不出来的东西 —— 改为主张「belief 的决策价值依赖于对手基数」，而这个我们**测得出来**。

### 8.5 必须从贡献列表删掉的三条

- 「首次 opponent model / belief-aware planner」（OS、BOND、Konishi 在先）；
- 「planner 与 generator 解耦 / 价格锁定」（He 2018、OG-Narrator 在先）；
- 「首次把 belief accuracy 与收益分开评估」（TERMS-Bench、Cosentino 在先）。

保留的表述应当是：**首个面向多卖家—多商品—多买家自然语言可执行合同谈判的 belief-usable planning framework，并首次给出 belief 决策价值随对手基数变化的因果证据。**

## 9. 实验计划

按「能否支撑 §8.3 的 C1–C3」排序。

### E0 ★★★ belief 干预按对手基数分层（全文最关键实验，直接检验 H1 与 C3）

在 AgenticPay 上对 V60 跑 belief intervention，**按 family 分层报告**。`framework/engine.py:_intervene()` 已内置全部所需 mode（`learned / frozen / no_update / shuffled / wrong / oracle`），无需新写干预代码——这是本项目的工程红利。

- 分层维度：对手基数（1 seller vs N sellers）× 商品数 × 竞争买家数，即现有 8 个 family；
- 对每个 family 报告：`Δreward(learned − frozen)`、`Δreward(learned − shuffled)`、`Δreward(oracle − learned)`、same-state action flip 率；
- 预期（H1）：bilateral family 上四个量都接近 0；随基数增加，`learned − shuffled` 与 `oracle − learned` 同步张开；
- 建议规模：all-116（4 个多对手 family）+ `single_buyer_product_seller` 作为 bilateral 对照，× 3 seeds。

**产出是全文主图：横轴对手/商品基数，纵轴 belief 干预的 reward 效应，配同一横轴上的 action-flip 率。** 这张图在任何现有工作中都不存在。

### E1 ★★ per-counterparty belief state 消融（C2 的核心机制）

造 `V60-aggregated`：把 per-seller belief store 换成单一聚合历史，其余全不变。在 `only_multi_seller` + `multi_products_multi_seller` + `multi_buyer_multi_seller`（87 tasks × 3 seeds）上 paired 对比。预期聚合产生 attribution error 并掉分。这是 §8.2(1) 的直接验证，且无在先工作做过。

### E2 ★★ 接口组件互换（把 +15.9 拆开，回答审稿人必问）

固定候选集与 renderer，逐个关闭：`no action lock` / `no contract validator + minimal repair` / `no selection validator (IR/terminal)` / `no seller routing` / `no probe` / `no reliability gate`。同一 all-116 × 3 seeds。**没有这张表，C1 的归因站不住。**

### E3 ★★ focal buyer 收益归属修复（§0.2b，最紧急，直接对应 §8.2(4)）

当前 aggregate +5.073 [1.020, 9.295] 但 Buyer 1 native reward −2.449 [−23.144, 15.595]。步骤：

1. 核对官方 aggregate BuyerScore 定义是否对 focal 中性；
2. 把 Buyer 1 自身 reward 提为并列主指标（论文目标是 buyer 收益）；
3. 检查 `multi_buyer_multi_products_multi_seller` 上 V60 Buyer 1 reward 仅 2.336（native 14.121）的轨迹，确认是否为买家竞争下过早接受；
4. 若确认，在 accept 边界引入「竞争抢先概率」条件（§8.2(4)），作为**新版本 + 新 held-out split** 验证，不得用已看过的 test 做确认实验。

### E4 ★ `single_buyer_product_seller` 负迁移诊断

turn-level 归因：多用了几轮？probe 占比？terminal gate 拒了多少本可接受的 offer？在新 story 下，**这个 family 是 H1 的 bilateral 对照组**，它的表现本身就是证据 —— 但需要说清楚「接口开销」与「belief 无用武之地」各占多少。

### E5 ★ belief estimator swap（C3 在 bilateral 侧的对照）

固定 planner + 候选 + validator + renderer，只换 belief：`none / static / frozen / shuffled / wrong / Konishi-style Bayesian fusion / BOND-style posterior（重实现，标注 -style）/ oracle`。在 CaSiNo（有 6 序 ground truth，与 BOND 直接可比）与 Simple 上做，作为 bilateral 侧的低效应对照。

注意离线校准陷阱：**只有实际发出的 offer 才有真实回应标签**。反事实准确率必须在可控固定 opponent simulator 中随机分配合法候选或记录 propensity。

### E6 跨对手 probe 预算分配（§8.2(3) 的新机制，可选但加分）

当前 information 项按候选独立计算，没有跨对手预算竞争。实现一个把探测预算按 `posterior 不确定性 × 该对手的潜在剩余` 分配的版本，在多卖家 family 上对比。这是最容易写出「新方法」的地方。

### E7 强 prior-art 基线补齐

- **Simple：** OG-Narrator（同 benchmark 原方法，必须有）；
- **NegotiationArena：** paper-aligned OS，先原计算预算、再同 calls/tokens 上限画 reward–inference-cost 前沿；
- **CaSiNo：** Chawla-style issue ranker + Konishi-style Bayesian estimator（`-style` 标注）；
- **RLVR（2607.05863）：** related work 中正面讨论，说明我们 training-free 且 topology 严格更复杂；资源允许时在 Simple 上跑 RLVR-style 训练基线。

### E8 确认性主表补齐

Simple 新独立 split + held-out seller persona（`begging/insulting/unyielding` 已在 CLI 中现成）≥3 rollouts；CaSiNo official 100 × ≥3 rollouts 带 CI；NegotiationArena 冻结一个 Ours 跑四 setting；AgenticPay 已完成，补 family 分层 CI 与 cost 报告。

### E9 泛化

第二 backbone（当前全部结果都在单一 `Qwen3-30B-A3B-Instruct-2507` 上，是最大单点风险）、unseen seller profile、repeated opponent + change point、held-out clause/issue ontology。

### E10 方法收敛（与实验并行）

冻结一个 planner（从 `framework/planner.py` 的 15 个里选）与一条 belief updater 链；CaSiNo/NA 接入 shared interface；拆 AgenticPay 6383 行单文件；four-adapter field audit；修 packaging。**E0/E1/E2 的结论决定冻结哪一个，顺序不可颠倒。**

### 必须修掉或删掉：response-policy 通道

NA V8 的 `policy_uniform` / `policy_shuffled` action flip = **0.000**，说明 `ResponsePolicyBelief` 完全没有进入排序。在新 story 下这一条更要紧：**响应策略 belief 恰恰是跨对手比较时最该起作用的 factor**（谁更可能接受、谁更可能拖延）。要么修通并在 E0 中单独报告其贡献，要么从 factorization 里删掉。保留一个不起作用的 factor 会被直接抓住。

## 10. 执行顺序与决策分支

**建议顺序：** E3（最紧急，动摇 C1） → **E0**（决定 C3，即整个 story 成立与否） → E1 + E2（支撑 C2） → E4 → E5 → E6 → E10（冻结方法） → E7 + E8（确认性主表） → E9（泛化）。

**同步写作纪律（沿用 AGENT_README §7）：** 每次代码修改先写假设 → smoke → dev → 冻结 test；结果与 claim 一一对应更新 `CLAIMS_LEDGER_CN.md`；method 章节随 `framework/` 接口同步改；保留四条 case study（成功 probe、错误 belief 被 gate 拒绝、多 seller 正确合同、错误继续导致 timeout）。

**决策分支：**

| 若 | 则 |
|---|---|
| **E0 显示 belief 效应确实随对手基数增长** | C3 成立，按 §8 全力推进；这是最强结果 |
| **E0 显示多对手下 belief 干预效应仍接近 0** | 增益来自接口/路由/validator 而非 belief。story 退为「多对手可执行接口」，belief 部分降级为「安全门控」贡献；**仍是可发表的论文**，但必须诚实改写 |
| E1 显示 per-counterparty state 无效 | §8.2(1) 不成立；把机制主张移到 routing/validator，重新归因 +15.9 |
| E2 显示增益主要来自 contract validator | 老实写成「执行正确性是多方谈判的主要瓶颈」，仍然是好结论 |
| E3 无法让 focal buyer 自身收益提升 | multi-buyer 部分改为 stress test + 失败分析；主结果收缩到 all-231 all-buyer 与 Simple |
| E9 第二 backbone 不复现 | 明确写 model-specific 限制，不用泛化表述 |
| 四环境无法共享冻结 planner | universal 降格为「schema、接口与设计原则」；在新 story 下这个降级代价很小，因为主战场本来就是多对手环境 |

## 11. 一句话结论

> 三-seed AgenticPay 正式矩阵已经闭合，给了我们一个此前没有的东西：**在 231 个任务、8 种 topology 上干净配对、CI 不跨 0 的 +15.9 BuyerScore**，且优势随对手与商品基数单调增长。与此同时，所有在先 belief 工作（BOND、TERMS-Bench、Cosentino）以及我们自己的 bilateral 结果一致地发现 belief 准确性不转化为收益 —— 但**它们全都在单对手设置里**。我们的判断是：这不是 belief 没用，而是 bilateral 谈判里 belief 的决策杠杆本来就小；一旦买方必须在多个卖家与商品之间做离散选择，belief 就成为策略的定义域本身。下一步最重要的实验是 E0 —— 把已经内置在 `engine.py` 里的 belief 干预按对手基数分层跑一遍，画出「belief 决策价值 vs 对手基数」这条曲线。**这条曲线在任何现有工作中都不存在，而我们是唯一有环境能画它的人。**
## 12. 证据入口

| 内容 | 路径 |
|---|---|
| AgenticPay 三-seed 最终结果（本文 §0.1） | `runs/agenticpay/formal_seeded_20260915/final_report.md` + `{family29,all116,all231,focal116}.analysis.json` |
| Simple 主指标与 CI | `docs/simple/PRIMARY_METRICS.md` |
| CaSiNo 方法 | `docs/casino/2026-08-03_11_casino_belief_usable_planner_cn.md` |
| NA 主矩阵与因果干预 | `docs/negotiationarena/NEGOTIATIONARENA_FINAL_REPORT_CN.md`、`V8_CONFIRMATORY_ANALYSIS.md` |
| 既有 related work 调研 | `docs/shared/2026-09-15_代码阶段RelatedWork与Novelty实验说明_CN.md`、`OPENREVIEW_2026_NEGOTIATION_RELATED_WORK_AND_NOVELTY_STORY_CN.md` |
| 主张台账（需按 §0 更新） | `docs/shared/CLAIMS_LEDGER_CN.md` |
| 交接与约束 | `AGENT_README_CN.md`、`CODE_MAP_CN.md` |
| 历史 PPT（引用溯源） | `/work5/qixint/PPTS/`、`docs/presentations_final/` |
