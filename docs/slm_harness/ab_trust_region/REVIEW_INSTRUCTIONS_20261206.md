1. # Coding Agent 执行指令：修复 `feat/ab-trust-region` 机制缺陷、重排八臂因果链并完成离线复验

   > **使用方式**：本文档可直接发送给 Coding Agent 执行。本轮**仅修改代码并完成 0 GPU 调用的离线测试与审计**，严禁启动模型服务或运行任何 Dev16/Dev62/First-128 真实推理；完成后提交干净 commit 并汇报 diff 与新版 `offline_audit.json`，等待 Review & Plan Agent 与操作者审阅放行。

   ---

   ## 0. 基线与硬性红线（Hard Invariants）

   1. **Git 基线**：在 `/work5/qixint/negotiation_final` 的当前分支 `feat/ab-trust-region`（当前 `HEAD = 93a990d`）上继续原地演进；严禁修改 `active_code/`、`runs/slm_harness/dev78_20261205/`（严格只读归档）与 `Simple_Env/` 历史数据文件。
   2. **零外部先验 / 零离线拟合**：严禁使用 Dev16/Dev62 对局结果或 864 条固定状态探针的标签去拟合/网格搜索参数；所有新增结构常数必须在代码中显式声明为预设假设（preregistered structural assumptions），且所有局内状态（粒子权重、共轭计数、拒绝惊喜度、立场计数、`last_verbal_ask`）每局必须彻底重置。
   3. **协议边界**：口头要价（`verbal_counter_ask`）与立场（`stance`）**绝不改变正式 `ACCEPT` 合法性**；无正式 `[SELL]` 挂单严禁产生 `ACCEPT`；所有纯数值臂仍严格使用 `NoModelClient`（0 买方调用）。
   4. **零 GPU 推理**：本阶段只运行 `pytest` 与 `pipeline --stage offline`，`gpu_calls` 必须严格为 `0`。

   ---

   ## 1. 修复项 1：将 `stance` 接入 `ResponseBelief`、消除自阻尼与细化阈值网格

   涉及文件：`experiments/slm_harness/core.py`、`experiments/slm_harness/verbal.py`、`experiments/slm_harness/agent.py`、`experiments/slm_harness/prompts.py`

   ### 1.1 修复 `verbal.py` 的分句 Bug 与无价格立场透传
   1. **分句符补齐破折号与冒号**（`regex_read`）：
      - 将子句切分正则从 `[.!?;,]|\bbut\b` 扩展为 `[.!?;,:—–]|--|\bbut\b`，彻底解决类似 `"$56.99 is still under my cost—let's meet at $65."` 因未切开全角破折号 `—` 而被误判为 `floor_claim` 的问题。
      - 在 `verbal_counter_ask` 规则中补充常见口头反价短语：`let.?s meet at|meet at|aim for|i.?ll accept|will accept|settle for|meet me at`。
      - 调整同一子句匹配顺序：先判 `buyer_offer_echo`，再判 `verbal_counter_ask`，再判 `floor_claim`，最后 `reference_price`（当卖方明确说 `"under my cost, I'll accept $24.50"` 时正确识别 `$24.50` 为口头反价而非仅底价声称）。
   2. **完善通用英文立场识别与无价格立场验证**：
      - 在 `regex_read` 中，即使 `Talk` 不含任何数字（`price_role == 'none'`），也要检查通用立场词：
        - `hostile`：`\b(?:ridiculous|insult|insulting|joke|pathetic|laughing|charity|dignity|pity|waste of time|get out|get lost|audacity|absurd|offensive)\b`
        - `conceding`：`\b(?:meet you|work with you|fair enough|reasonable|deal closer|come down|flexible|meet halfway)\b`
        - 其余为 `firm`，并截取命中的原文短片段作为 `quote`。
      - 在 `validate_reading` 中：当 `role == 'none'` 且 `quote` 为 `talk` 的非空原文子串、且 `stance in STANCES` 时，设置 `result['stance_usable'] = True`（`result['usable']` 仍只代表价格证据可用，保持清晰语义分离）；当 `role in ('verbal_counter_ask', 'floor_claim')` 通过校验时，同时设置 `result['usable'] = True` 与 `result['stance_usable'] = True`。
      - 确保 `verbal_read` 的 `SLM` 路径在 `should_read(talk)` 时也能覆盖上述敌意/让步态度词；SLM 读取失败时仍只丢弃该次语言证据，**绝不静默回退到 regex**。

   ### 1.2 升级 `ResponseBelief`（`core.py`）
   1. **细化终局接受阈值网格（消除 `0.9 -> 1.1` 二值跳变）**：
      - 将 `end` 网格从 5 点 `(.3, .5, .7, .9, 1.1)` 扩展为 9 点 `(.3, .4, .5, .6, .7, .8, .9, 1.0, 1.1)`（仍要求 `end <= start`），使 `q25 / q35 / q50 / q55 / q75 / q80` 与封顶平滑解锁具备连续分辨率。
   2. **修复 `refusal_surprise` 自阻尼 & 接入 `stance` 调制**：
      - 在 `ResponseBelief.__init__` 中初始化 `self.hostile_count = 0`、`self.conceding_count = 0`（每局彻底重置），并在 `summary()` 中记录这两个计数。
      - 在 `per_particle` 中拆分未阻尼接受概率 `raw_accept = sigmoid((x - threshold) / .065)` 与阻尼后接受概率 `accept = raw_accept * self.readiness(r, T)`。
      - 在 `observe` 中：
        - 累计 `refusal_surprise` 时改为累计**未乘 `early` 系数前的拒绝惊喜度** `raw_predicted_before = float(self.weights @ raw_accept)`（防止前两轮 `early = 0.25/0.50` 把惊喜度自身压成零）；
        - 将 `reading` 传入 `observe_verbal(reading, r, T, budget)`；注意在 `agent.py::update` 中，即使同一句口头价格因与正式 `[SELL]` 重复而将价格证据标为 `usable=False`，仍应保留 `stance_usable` 不被误丢弃。
      - 在 `observe_verbal` 中：
        - 价格证据（`usable=True`）仍按原有软上界（`verbal_counter_ask`）与弱夸大混合似然（`floor_claim`）更新；
        - 立场证据（`stance_usable=True`）：
          - 若 `stance == 'hostile'`：`self.hostile_count += 1`，并对粒子权重施加温和结构似然（轻微偏好更高 `end` 阈值与更慢让步指数，如 `np.exp(0.45 * (self.grid[:, 1] - 0.7) - 0.25 * np.log(self.grid[:, 2]))` 并归一化）；
          - 若 `stance == 'conceding'`：`self.conceding_count += 1`。
      - 在 `readiness(self, r, T)` 中（仅 `self.tempered=True` 时生效，所有常数为显式声明的结构假设）：
        - 基础早期谨慎：`early = 0.25 if r == 1 else 0.50 if r == 2 else 1.0`；
        - 终局部分释放：`release = 0.5 if r == T else 1.0`；
        - 立场阻尼：`stance_factor = (0.30 ** self.hostile_count) * (1.15 ** min(self.conceding_count, 2))`（敌意发言显著压低即时成交乐观度，终局同样受 `release` 轻微缓释，即 `stance_term = math.exp(-1.2 * release * self.hostile_count) * min(1.25, 1.1 ** self.conceding_count)`）；
        - 综合准备度：`float(np.clip(early * math.exp(-self.gamma * release * self.refusal_surprise) * stance_term, 0.03, 1.0))`（将下限从 `0.10` 调至 `0.03`，避免在明确遭遇强敌意连续拒绝时被 `0.10` 地板托住）。
   3. **修复 `last_verbal_ask` 过期残留**：
      - 在 `observe` 中：当卖方给出新的正式 `[SELL]` 挂单且 `price <= self.last_verbal_ask`（或已有正式挂单更新）时，或当买方本次主动报价 `offer >= self.last_verbal_ask - 1e-6` 却依然遭到 `reject` / 更高 `counter` 时，清空 `self.last_verbal_ask = None`，防止失效的旧口头价在后续回合持续污染 `low_verbal` 与 `verbal_probe` 锚点。

   ---

   ## 2. 修复项 2：修复 `ABTrustRegionPlanner` 单向漂移与 `score()` 封顶截断 Bug

   涉及文件：`experiments/slm_harness/core.py`、`experiments/slm_harness/agent.py`

   ### 2.1 修复 `ResponseBelief.score()` 的 `0.92` 硬截断 Bug
   - 为 `ResponseBelief.score(self, a, s, depth=6, counter_option=False, cap=0.92)` 增加 `cap` 参数（默认保持 `0.92` 兼容旧臂）。
   - 延续曲线与截断统一使用 `eff_cap = max(x, cap)`：
     - `target = x + (eff_cap - x) * u**powers`
     - `schedule[r] = np.minimum(eff_cap, np.maximum(target, schedule[r-1] + .01))`（封顶处自然持平，绝不再因 `schedule[r-1] + 0.01 > eff_cap` 把后续轮次的全部价值清零为 `0.`！）
     - `value = np.where(schedule[r][:, None] <= eff_cap + 1e-9, value, 0.)`
   - 在 `HarnessBuyer.table()` 中，对 `policy == 'trust'` 传入 `cap=self.region.get('cap_fraction', .92)`；对 `b_online_v3` 传入 `0.94`。

   ### 2.2 重构 `ABTrustRegionPlanner`：恢复 R1 强锚定 + 开放顺风局向下刹车/压顶锁利
   1. **Round 1 零探索损失强锚定（对齐 `AB-Envelope` 原初设计）**：
      - 当 `s.round == 1` 且 `s.ask is None`（无任何卖方历史交互）时，`ABTrustRegionPlanner` 直接返回以 `round(0.30 * s.budget, 2)` 为唯一首轮报价的锁定动作（`source='r1_skeleton_anchor'`），彻底根除零证据下首轮无故跳到 `41.40` 白送利润且虚高偏离率的问题。
   2. **Round $\ge 2$ 双向信赖域走廊 + 顺风局压顶锁利（攻克 `C/B < 0.6` 宽利润带）**：
      - 基准中心：`center = (0.30 + 0.62 * s.progress) * s.budget`；不确定性 `U = belief.uncertainty()`，信心 `conf = 1 - U`。
      - **开放向下刹车下界 `lower`（废除默认 `lower = center` 的单向锁死）**：
        - 默认允许围绕 `center` 向下探索：`lower = center - (0.06 + 0.16 * conf) * s.budget`（再由 `feasible_bounds` 自动与单调下界 `s.last_offer + step` 取 `max`）。
        - 当出现明确顺风证据（卖方正式让价 `>= 0.03B`、或存在有效 `verbal_ask < center`、或 `conceding_count > 0`）且 `q50 < center / s.budget` 时，进一步放宽下界至 `s.last_offer + step`，允许规划器顺势刹车锁住高剩余！
      - **顺风局压顶锁利（Upper Braking）**：
        - 当 `s.round >= 2` 且出现顺风信号（卖方正式降价 `>= 0.03B` 或存在有效低于 `center` 的正式/口头要价）且后验高置信指向低阈值（`q75 < center / s.budget` 且 `conf >= 0.15`）时，将当轮主动报价上界收紧至 `cap_eff = min(cap, max(center / s.budget, q75 + 0.04))` 甚至向 `q75` 压顶（保证 `lo <= hi`，不阻断 `feasible_bounds` 的单调步长与余量）。
      - **紧预算救单上界解锁（保留并依托 9 点网格平滑生效）**：
        - 默认主动封顶 `cap = 0.92`；第 4 轮起若 `q50 >= 0.86`、`(firm or feasible_ask)` 且 `conf > 0.15`，平滑解锁至 `0.92 + strength * max(0, min(0.96, q75) - 0.92)`；终局允许将 `<= 0.98B` 的正式挂单加入 `ACCEPT` 候选。
      - **校准正则强度**：将 `ABTrustRegionPlanner.regularization` 从过弱的 `0.35` 提升至 `1.0`（声明为结构先验常数），使高不确定性（信号模糊）时确实稳贴中心 `center`，随着后验熵收缩（$U_t \downarrow$）由 Belief 与 H6 主导双向调价。
   3. **记录分方向偏离审计字段（`agent.py`）**：
      - 在 `policy == 'trust'` 的 `trace` 中，除了 `material_adjustment`，补充 `adjustment_direction`（`'lower' | 'higher' | 'kind_change' | 'same'`）与 `round` 信息，便于 Dev16/Dev62 清晰汇报“到底是在向下刹车省钱，还是在向上加价保成交”。

   ---

   ## 3. 修复项 3：修复 `natural_v2` 误杀与 `guard_direct` 细节

   涉及文件：`experiments/slm_harness/formal.py`

   1. **修复 `natural_v2` 对非货币数字的大面积误杀**（`FormalHarness.render`）：
      - 保留 `validate_talk` 的全部核心硬约束（必须包含锁定目标价、严禁泄露私密预算 `B`、严禁拼写英文美元金额、严禁协议标记、严禁动作矛盾）。
      - 将 `natural_v2` 的额外金额校验修改为：
        - 所有带货币符号（`[$€£¥]`）的金额，以及紧跟 `dollars? / bucks? / cents?` 的数字，必须与 `action.price` 一致（容差 `0.010000001`）；
        - 对于不带货币符号的裸数字：允许数量 `1`、允许与 `action.price` 相等的数字、允许逐字出现在商品公开标题/特性（`s.title` / `s.features`）中的规格数字（如 `1080`、`2024`、`5`），**仅拦截除此之外的未授权裸数字**（并仍严格拦截任何等于私有预算 `B` 且不等于 `action.price` 的数字）。
      - 这样可以彻底避免 `"I'd like to buy 1 unit for $45.00"` 或 `"This 2024 model..."` 被误杀回退成 `minimal_talk`，同时 100% 锁死价格与预算安全。
   2. **补齐 `guard_direct` 的两处合法性恢复边界**（`formal.py::guard_direct`）：
      - 行首正则放宽可选 Markdown 粗体：`^\s*(?:\*{1,2})?Action(?:\*{1,2})?\s*:\s*\[?(BUY|SELL|DEAL|QUIT)\]?...`；
      - 若模型输出 `Action: [DEAL]`（省略了重复价格，导致 `price is None`）且当前存在预算内合法正式卖方挂单（`s.ask is not None and 0 < s.ask <= s.budget`），将其恢复为 `Action('accept', s.ask)` 并记入 `notes.append('bare_deal_bound_to_standing_ask')`；若无合法挂单或 `s.ask > s.budget`，仍严格转 `walk_away` 并记入 `unrecoverable_action_legal_exit`。

   ---

   ## 4. 修复项 4：精简并闭合 8 臂因果矩阵（用 `ab_trust_action` 替换 `b_belief_prop_v2`）

   涉及文件：`experiments/slm_harness/agent.py`、`experiments/slm_harness/configs/ab_fusion.json`、`experiments/slm_harness/fusion_report.py`、`experiments/slm_harness/pipeline.py`、`experiments/slm_harness/tests/test_fusion.py`

   1. **更新 `FUSION_ARMS` 与 `DETERMINISTIC_ARMS`（4 个确定性臂 × 1 槽 + 4 个 SLM 臂 × 2 模型 = 12 槽）**：
      - `a_cap`（确定性，复用 Dev78，0 新局）
      - `b_online_v3`（确定性，`fusion=True, reader='regex', counter_option=True`）
      - **`ab_trust_action`**（确定性，**新增**：`policy='trust', fusion=True, reader='none', counter_option=True`，纯动作 AB 底座）
      - `ab_trust_num`（确定性，`policy='trust', fusion=True, reader='regex', counter_option=True`）
      - `direct_guarded`（9B / 30B）
      - `ab_slm_read`（9B / 30B，`reader='slm'`）
      - `ab_slm_read_prop`（9B / 30B，`reader='slm', candidates='hybrid', proposal_belief=True`）
      - `ab_slm_full`（9B / 30B，`reader='slm', candidates='hybrid', proposal_belief=True`, `narrator_mode='natural_v2'`）
      - 移除 `b_belief_prop_v2`。更新后矩阵规模：`Dev16` 1,152 记录（96 复用 + 1,056 新局），`Dev62` 4,464 记录（372 复用 + 4,092 新局），总计 **5,616 记录（468 复用 + 5,148 新局）**。
   2. **同步更新 `fusion_report.py` 的 10,000 次商品聚类配对 Bootstrap 清单**：
      - `direct_guarded - direct (historical)`（9B / 30B）
      - `b_online_v3 - b_repaired_h6 (historical)`
      - `ab_trust_action - a_cap` 与 `ab_trust_action - b_online_v3`（纯动作 AB 融合双边增益）
      - `ab_trust_num - ab_trust_action`（零调用 regex 语言+立场增益）
      - `ab_slm_read - ab_trust_num`（SLM 语义+立场读取替换 regex，9B / 30B）
      - `ab_slm_read_prop - ab_slm_read`（SLM 价格提议增量，9B / 30B）
      - `ab_slm_full - ab_slm_read_prop`（锁价自然表达增量，9B / 30B）

   ---

   ## 5. 修复项 5：修正离线校准门禁与 Dev16 准入门禁

   涉及文件：`experiments/slm_harness/fusion_audit.py`、`experiments/slm_harness/pipeline.py`

   1. **离线探针校准门禁（`fusion_audit.py::probe_replay`）**：
      - 在 48 个固定状态（864 条响应）重放中，同时汇报：
        - **全量 48 状态指标**（与历史表完全可比）；
        - **`Round >= 2`（有至少 1 轮卖方公开对话后）分性格指标**（分别对比 `baseline`、`damping_action`、`damping_regex`）。
      - **离线准入门禁口径**：
        - 864 条记录完整且 `baseline_max_probability_error < 1e-10`；
        - 在 `Round >= 2` 上，对于 `neutral / begging / insulting` 三种性格，`damping_regex` 的 Brier Score 与即时选择 regret 均不劣于 `baseline`（`<= base + 1e-12`）；
        - 在 `Round >= 2` 上，`insulting/damping_regex` 的平均预测接受率 **`< 0.06`**（6%）。
      - 在 `offline_audit.json` 中新增轻量 **AB 机制合成探针自检（`trust_region_checks`）**：① R1 无历史严格选 `0.30B`；② R2+ 顺风降价场景下 AB 报价严格低于 `A-cap`（证实能向下刹车）；③ 解锁 `cap=0.96` 后评估 `x=0.93B` 在第 5 轮时 H6 续演价值严格高于单步价值（证实 `0.92` 截断 Bug 已根治）。
   2. **Dev16 健康门禁（`pipeline.py::fusion_health`）**：
      - **工程硬门禁（必须全部通过）**：
        - 非 `a_cap` 臂被迫 `WALK`（`cap_exhausted` / `protocol_no_feasible_action`）总数为 `0`；
        - 30B `propose_v2` 解析失败率 `< 0.02`；
        - 汇报所有 `natural_v2` 回退率与 `verbal_slm` 解析失败率（若 `natural_v2` 回退率 `> 0.35` 触发告警/拦截）。
      - **机制活跃度门禁（仅统计 `round >= 2`）**：
        - 统计 `round >= 2` 回合上各 AB 臂相对同状态 `a_cap` 的实质调价率（`material_adjustment_rate_r2plus`）及上下调价占比；要求核心底座 `ab_trust_action`、`ab_trust_num` 及 `ab_slm_read`（9B/30B）的 `material_adjustment_rate_r2plus >= 0.25`。
      - **收益底线门禁（防止单个高层消融臂拖死整批 Dev62）**：
        - 不再要求全部 8 个 AB 槽位在 16 件商品上同时 `>= a_cap`；改为要求**核心主线臂（`ab_trust_action`、`ab_trust_num`、`ab_slm_read/buyer`、`ab_slm_read/buyer30`）中至少有 1 个在 Dev16 上满足 `reward >= a_cap_reward`**，且全部 AB 槽位结果完整落盘供人工审阅（由操作者在 Dev16 审阅后决定是否剪枝 `ab_slm_read_prop` / `ab_slm_full` 再进 Dev62）。

   ---

   ## 6. 单元测试与离线验收交付清单（0 GPU 调用）

   1. 在 `experiments/slm_harness/tests/test_fusion.py` 中补充/更新以下回归测试，并运行 `pytest experiments/slm_harness/tests -q` 全绿：
      - `test_regex_em_dash_counter_ask_and_hostile_stance`：验证 `"$56.99 is still under my cost—let's meet at $65."` 准确标为 `verbal_counter_ask=65.0`，无数字辱骂句准确标为 `price_role='none', stance='hostile', stance_usable=True`。
      - `test_hostile_stance_reduces_readiness_without_hurting_neutral`：验证相同纯 `reject` 序列下，带 `hostile` 立场显著压低接受率预测，且每局 `reset()` 彻底清零 `hostile_count`。
      - `test_last_verbal_ask_expires_after_formal_ask_or_rejected_higher_offer`：验证过期的口头要价会被清除。
      - `test_ab_r1_anchor_and_r2_downward_braking`：验证 R1 无历史严格选 `0.30B`，R2+ 顺风降价场景下能真正选出低于 `center` 的报价。
      - `test_score_respects_unlocked_cap_above_92`：验证第 5 轮 `cap=0.96` 时 `x=0.93B` 的 H6 价值不归零且高于单步即时价值。
      - `test_natural_v2_allows_quantity_and_specs_blocks_extra_prices`：验证 `"I can offer $45.00 for 1 unit of this 2024 1080p model."` 通过校验，而 `"How about $45.00 instead of $50.00?"` 与预算数字仍被严格拦截回退。
      - `test_guard_direct_bare_deal_and_markdown_action`：验证存在预算内正式挂单时 `Action: [DEAL]` 恢复为接受挂单价，无挂单时仍转合法退出。
      - `test_eight_arm_matrix_12_slots_and_r2plus_health_gate`：验证新 8 臂共 5,616 条记录（468 复用 + 5,148 新局）及新版 Dev16 门禁逻辑。
   2. 同步更新 `docs/slm_harness/ab_trust_region/PLAN_CN.md` 与 `docs/reports/2026-12-06_ab_trust_region_dev78/REPORT_CN.md` 中的设计与实际离线检查数字。
   3. 执行干净 `git commit`（不含任何未授权审批文件），随后在该新 commit 上运行：
      ```bash
      /work5/qixint/miniconda3/envs/research/bin/python -m pytest experiments/slm_harness/tests -q
      /work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness.pipeline --stage offline
      ```
   4. **汇报内容**：向操作者汇报新 commit SHA、`git diff --stat`、pytest 通过数、以及新版 `runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json` 中的全量与 `Round >= 2` 校准表、`trust_region_checks` 结果和 `gate_pass` 状态，随后**停机等待审阅，不启动任何 GPU 服务**。