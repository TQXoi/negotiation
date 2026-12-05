# Task: 引入 Git 版本控制重构 SLM Harness：完成 P0 原地修复、AB 分支裁剪增强与 Dev62/78 扩充评测

## 0. 全局工程与版本控制规范（第一步必须先执行 Git 建档与瘦身）
不再通过新建带日期后缀的副本文件（如 `*_20261205.py`、`*_v2.py`）来保留旧代码！统一使用 Git 仓库 `github.com/TQXoi/negotiation` 管理全部代码演进，直接在原模块上干净地原地重构。

### Step 0：Git 归档基线与仓库清理
1. **保护历史实验数据**：校验 `runs/slm_harness/rlvr_20261204/manifest.json` 的 SHA256 严格等于 `c11c05728d37e13ca03d259abae07a99931faa803bb864b4e66d084501fb89a0`。本地磁盘上的 `runs/` 历史实验记录保持只读，不修改、不删除。
2. **配置 `.gitignore` 与安全检查**：检查 `git status` 与 `git remote -v`（确认远端指向 `github.com/TQXoi/negotiation`）。确保 `.gitignore` 严格忽略 `runs/`、`checkpoints/`、`*.sqlite`、`*.pkl`、`*.npz`、`__pycache__/`、`.env` 及任何密钥或大体积日志，绝不把大文件或凭证提交进 Git。
3. **打 Tag 冻结 Dev16 精确源码快照**：将当前与 Dev16 运行一致的工作区源码完整提交，并打上不可变标签 `git tag -a archive/dev16-rlvr-20261204 -m "Exact source snapshot for Dev16 report (manifest c11c0572)"`（如需推送远端，可在本地校验无误后同步）。
4. **切新分支并清理冗余历史代码**：
   - 创建并切换到开发分支：`git checkout -b feat/slm-harness-p0-dev78`
   - 清理工作区中的历史冗余包袱（如 `past_code/` 以及不再被主线引用的一次性带日期旧脚本），单独提交一次清理 commit（`chore: remove legacy snapshots preserved in git history`）。
   - 后续所有 P0 修复与 AB 新分支开发，**直接原地修改 `experiments/slm_harness/{core.py, agent.py, formal.py}`**，每完成一个 Milestone 做一次清晰的原子 `git commit`，并将当前 `git rev-parse HEAD` 写入新实验的 `manifest.json` 和请求缓存命名空间中（防止命中旧逻辑缓存）。

### 实验硬红线（Hard Invariants）
- **零目标卖方离线拟合 / 零外部强模型底价先验**：严禁使用 Dev16 或探针数据拟合参数再塞回主方法；所有在线状态（粒子权重、共轭计数）仅使用当前对局公开历史，每局初始化时彻底清零。
- **信息隔离**：买方任何模块严禁读取 `seller_cost` 或卖方隐藏 `Thought`；仅 `RegulatedLLMSeller` 与评估器使用真实成本，且同时记录卖方监管前（raw）与监管后（regulated）事件。
- **独立服务**：仅使用我们自己托管的 `Qwen3.5-9B`（关闭 thinking）与 `Qwen3-30B-A3B-Instruct-2507` 买方服务及独立 `Qwen3-30B-A3B-Instruct-2507` 卖方服务。驱动脚本必须提供 `--stage` 参数支持分步推进与断点续跑。

---

## 1. Phase 1（P0）：原地修复共享 Narrator 与在线响应模型 + 门禁验证

### 1.1 原地重构共享 Narrator（消除 9B 50.8% 假性回退，锁定统一话术模式）
在 `experiments/slm_harness/` 的话术生成与解析逻辑中直接修复：
1. **宽容提取 + 严格动作锁校验**：
   - 先剥离可能混入的前置/后置 `Thought:` 或 `Action:` 行，兼容 `Sentences:`、单数 `Sentence:`、`Talk:`、`{"talk": "..."}` 以及未加引号的 1–2 句自然语言文本；
   - **保留严格一致性与安全拦截**：`OFFER`/`ACCEPT` 必须包含锁定目标价（容差 `$0.01`），严禁出现未公开的非目标金额，严禁泄露买方预算 `B`，严禁残留 `[BUY]/[SELL]/[DEAL]/[QUIT]/[REJECT]` 等协议标记；违者回退至最短模板并记录细分原因。
2. **离线缓存重放验证（0 GPU 调用）**：
   - 读取 `runs/slm_harness/rlvr_20261204/requests.sqlite` 重放全部共享 Narrator 原始输出，验证 9B 的 `parse_failure` 从 ~35% 降至 `< 2%` 且预算/非法金额放行率为 `0`。
3. **话术风格微消融（锁定后续唯一共享话术配置）**：
   - 支持三种干净模式：`natural_t10`（1.0 温度原风格）、`firm_t03`（0.3 温度、1–2 句冷静坚定无恳求提示）、`minimal`（纯模板 `"I can offer $X.XX."`）。在 `Dev16` 上固定 `a_base (x0=0.3, beta=1.0)` 跑这 3 个模式，选定解析最稳、跨 `9B/30B` 无混杂失真的单一模式（优先检验 `firm_t03` vs `natural_t10`，以 `minimal` 作诊断参照），锁定为后续全部方法的统一 Narrator。

### 1.2 原地重构 `core.py` 在线响应模型与多步延续空间
直接修复 `experiments/slm_harness/core.py` 与 `agent.py` 中的三处结构缺陷：
1. **可在线学习的 `counter` vs `reject` 比例（根治 `85:15` 死锁）**：
   - 移除硬编码的 `0.85 : 0.15` 拆分。在局内 Belief 中维护共轭参数 $\rho \sim \text{Beta}(\alpha, \beta)$，每局初始化为 $\alpha_0 = 1.5, \beta_0 = 1.5$（即初始 50:50）。每观测到卖方公开 `counter` 则 $\alpha \leftarrow \alpha + 1$，纯 `reject` 则 $\beta \leftarrow \beta + 1$，用 $\hat{\rho} = \frac{\alpha}{\alpha + \beta}$ 动态分配非接受/非退出的概率。
   - 强化纯 `reject` 的似然区分度：当卖方纯拒绝而不给新报价时，除更新阈值下界证据外，同步抑制快让步粒子权重（向固执型/高终局阈值粒子倾斜）。
2. **修正开局先验与退出风险（Walk Hazard）**：
   - 利用公开参考价比例 $L/B$ 温和锚定起始阈值先验中心（避免首轮低报价的接受率被高估至 ~24%）；
   - 引入随轮次 $u_t = (t-1)/(T-1)$ 及买方微小步长（`step < 0.01B`）上升的退出风险函数 `walk_prob(offer, round, prev_offer)`，并在卖方未退出时在线更新耐心后验。
3. **统一单调不降价约束 + 打通 `0.30B -> 0.92B` 多步延续评估**：
   - 对所有候选源（结构化库、LLM 提议）统一施加单调约束 `offer >= prev_buyer_offer + min_step`（首轮下界 `0.30B`，主动报价封顶 `0.94B`）；
   - 移除原 `B5` 写死的 `0.5 + 0.47u` 延续下界！在数值规划器中，对每个候选首报价 $x_t$ 向量化评估从 $x_t$ 单调推进至末轮上限 `0.92B` 的延续轨迹簇，并支持开关 `horizon`（`1` vs `6`）和 `counter_option`（`True` vs `False`）。

### 1.3 P0 门禁检查（跑通后再进入 Phase 2 大规模扩测）
1. **`pytest` 单元测试**：覆盖跨局状态清零、连续 4 次 `[REJECT]` 后 $\hat{\rho} \le 0.22$、候选单调不降价、金额/预算锁拦截。
2. **32 冻结公开状态反事实探针（~576 次卖方调用）**：从 Dev16 确定性抽取 32 个公开中间状态（`neutral` 16、`unyielding` 16，覆盖早/中/晚轮次且 `B > C`），每状态固定相同的 6 个单调候选配最短合法话术，各采样 3 次卖方响应，验证新响应模型消除强硬卖方下 `counter/reject` 倒挂并显著降低 4 分类 Brier Score 与选择后悔。
3. **Dev16 单因素快速核验**：在 Dev16 上验证 `H1` vs `H6(无 counter_option)` vs `H6(有 counter_option)` 拆分，确认多步延续与还价期权的各自贡献。

---

## 2. Phase 2：裁剪冗余分支并实现 10 臂精简探索矩阵

在 `formal.py` / `agent.py` 中移除已证伪或重复的旧分支（`rlvr_untrained`、`cot_novalidator`、`boulware_rlvr_shared`、`os5_full`、`a_x5_b5`、`a_x5_b10`、`a_x5_b20`、`a_x3_b5`、`a_x3_b20`、旧单步 `b_bank/b_llm/b_hybrid/b_bank_delta/b_bank_frozen`），构建以下 **10 个干净、正交的评测臂**（除 `direct` 外全部共用 Phase 1 锁定的统一 Narrator）：

1. **`direct`**：标准 Direct 提示基线。
2. **`og`**：`x0=0.50 -> 1.00, beta=1.0` 经典线性让步骨架。
3. **`a_base`**：`x0=0.30 -> 1.00, beta=1.0` 静态低起价骨架（原 `A2`）。
4. **`a_cap`（A 路线修补：末轮报价封顶 + 独立接受）**：主动报价曲线为 $s_t = 0.30 + (0.92 - 0.30)u_t$（末轮主动报价封顶 `0.92B`，绝不报 `1.00B` 零收益价）；第 $T$ 轮仅当存在卖方挂单 `ask <= 0.97B` 时 `ACCEPT`。
5. **`a_feedback`（A 路线增强：公开动作有界反馈）**：在 `a_cap` 基础上加入纯动作残差 $p_t = \text{clip}(s_t + \Delta_t, p_{t-1} + 0.01B, 0.92B)$：
   - 若卖方上轮降价幅度 $(c_{t-1} - c_t)/B \ge 0.03$，则 $\Delta_t = -0.05B$（顺势刹车保利润）；
   - 若 $u_t \ge 0.5$ 且卖方纯拒绝或要价停滞（$< 0.005B$）：若当前存在卖方要价 `ask <= 0.88B` 且卖方已连续两轮不让步则提前 `ACCEPT` 防退场，否则令 $\Delta_t = +0.04B$ 适度提速。
6. **`b_repaired_h6`（B 路线修补核心：纯数值多步在线规划）**：$K=6$ 单调结构化候选库（覆盖 `0.30B` 低起点至 `min(0.94B, ask-0.01)` + 合法 `ACCEPT`）+ Phase 1 修复版在线响应模型 + 多步延续价值评估（开启在 Phase 1 验证有效的 `counter_option` 配置），选预期价值最高动作（0 额外 LLM 调用）。
7. **`b_repaired_frozen`（B 路线严格冻结对照）**：与 `b_repaired_h6` 共享完全相同的候选库、多步延续深度与期权计算，仅关闭局内粒子后验与 $\rho$ 更新（保持初始先验），严格隔离“在线更新响应模型”的因果净效应。
8. **`b_hybrid_monotone`（B 路线探索：动态混合候选提议 + 在线响应打分）**：保留 4 个结构化单调候选 + 由买方 SLM 根据当前公开对话提议 **2 个战术报价候选**（温度 0.7，经代码强制投影/去重确保满足 `prev_offer + 0.01B <= offer <= min(0.94B, ask - 0.01)`，不足则由结构化候选补齐），6 个候选统一由 `b_repaired_h6` 的多步在线响应模型打分择优。
9. **`b_llm_arbitrator`（B 路线探索：响应模型辅助预测 + LLM Planner 拍板）**：生成与 `b_repaired_h6` 相同的合法候选集，由在线响应模型算出每个候选的 `P(accept_now)`、`P(counter)`、`P(reject)`、`P(walk)` 与多步 `E[saving]` 填入结构化评分表，连同公开对话交由买方 SLM（`temperature=0.0`，JSON 返回 `{"choice_id": int, "reason": "..."}`）决定最终动作；代码层仅做合法性兜底（禁止选被支配的 `WALK`；解析失败时回退至数值最高分候选并记录计数）。
10. **`ab_residual`（AB 融合探索：封顶骨架保底 + 在线响应残差覆盖）**：以 `a_cap` 作为每轮默认基准动作；从第 2 轮（观测到至少 1 次卖方响应）起，用 `b_repaired_h6` 同步评估候选池（含 `a_cap` 当前动作），**仅当 B 选出的最优候选相对 `a_cap` 动作的多步预期价值优势 $\ge 0.03$ 时**才覆盖执行 B 的动作，否则保持 `a_cap`。

完成上述实现并通过单元测试后，执行一次干净的 `git commit` 冻结评测代码，再启动 Phase 3。

---

## 3. Phase 3：引入 `Dev62 / Dev78` 前瞻扩充评测

### 3.1 数据集切分与防选择偏差准则
- 沿用 802 来源池中 `md5(item_id) % 10 == 0` 的全部 **78 件开发商品**（严禁触碰 `First-128` 终局测试集！）：
  - **`Dev16`（前 16 件）**：作为新话术接口下的工程回归子集；
  - **`Dev62`（其余未参与第一轮挑参的 62 件商品）**：作为**主架构选型的无偏前瞻判据（Primary Selection Split）**；
  - **`Dev78`（全部 78 件合并）**：提供最大样本量的总体估计与分品类/分成本带（低成本 `C/B < 0.6`、中成本 `0.6–0.85`、高紧缩 `0.85–1.0`、无解 `C > B`）诊断。
- **评测矩阵规模**：
  - 10 臂 × 2 买方基座（`Qwen3.5-9B`、`Qwen3-30B-A3B-Instruct-2507`）× 2 卖方性格（`neutral`、`unyielding`）× 78 商品 × `2 rollouts`（使用不同确定性派生子种子压降生成方差；支持 `--rollouts` 分轮运行，先跑完第 1 个 rollout 产出中期校验，无异常再跑完第 2 个 rollout，总计 `6,240` 局）。

### 3.2 统计分析与最终交付报告
所有输出保存至 `runs/slm_harness/dev78_20261205/`（不进 Git），并在文档目录生成完整图文报告（Markdown + PDF 校验）：
1. **P0 修复前后核验专章**：Narrator 回退率修复表、话术模式微消融表、32 冻结状态上新旧响应模型 4 分类预测 vs 经验频率对比图、Dev16 上 `H1/H6/counter_option` 拆分表。
2. **`Dev62`（主判据）与 `Dev78`（全集）完整结果表**：分买方模型 × 卖方性格及双性格等权汇总，汇报 Reward、成交率、成交条件均分、首轮平均报价、原始低价报价/接受率、监管后亏本率、话术回退率、每局逻辑调用数与输出 token。
3. **商品聚类配对 Bootstrap 95% 置信区间（10,000 次重采样，先在商品内平均 rollouts 与性格，再按独立商品重采样）**：
   - 重点报告 6 组核心机制对比：`a_base - og`、`a_cap - a_base`、`a_feedback - a_cap`、`b_repaired_h6 - b_repaired_frozen`、`b_hybrid_monotone - b_repaired_h6`、`b_llm_arbitrator - b_repaired_h6` 以及 `ab_residual` 对比最优单一路线（`a_*` 与 `b_*`）。
4. **终局冻结建议**：严格依据 `Dev62` 前瞻表现与配对置信区间，给出最终进入 `First-128` 正式大考的唯一主架构（及对应消融对照）建议。