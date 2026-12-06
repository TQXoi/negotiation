# Task: SLM Harness 下一阶段研发 —— 接口缺陷清零、口头反价信号解锁与 AB 信念信赖域深度融合（AB-TrustRegion）

## 0. 代码基线锚定与硬性工程纪律（Hard Invariants）

当前工作目录为 `/work5/qixint/negotiation_final`，冻结基线 commit 为 `3741d8fe0b55e888eea05ef75e99bbd06e444b1c`（对应完整结果目录 `runs/slm_harness/dev78_20261205/`）。

执行全过程必须严格遵守以下纪律：

1. **Git 版本管理与历史只读**：
   - 先核验当前 `HEAD` 为 `3741d8fe0b55e888eea05ef75e99bbd06e444b1c`，打上归档标签 `git tag -a archive/dev78-20261206 -m "Frozen Dev78 11-arm benchmark"`，再切出新开发分支 `git checkout -b feat/ab-trust-region`。
   - `runs/slm_harness/dev78_20261205/` 下所有文件严格只读（可用于离线解析重放、864 次固定状态响应校准核验及确定性基线对账，严禁覆盖或回写）。
   - 直接在 `experiments/slm_harness/{core.py, agent.py, formal.py, prompts.py, pipeline.py}` 上原地演进，不堆叠带日期后缀的副本文件；新实验输出至 `runs/slm_harness/ab_fusion_20261206/`，请求缓存键必须包含新版本标识与 commit 指纹。
2. **严守零外部先验与环境协议边界**：
   - **零离线拟合 / 零教师底价先验**：严禁利用 Dev16/Dev62 或固定状态探针的真值去拟合回归权重再塞回主模型；所有 Belief 粒子、共轭参数与接受率阻尼系数必须在每局开始时彻底重置，仅靠本局公开交互更新。
   - **口头报价不改变环境合法性协议**：从卖方 `Action: [REJECT]` 的 `Talk` 中提取出的口头要价仅作为买方 Belief 的软似然证据与下一轮主动 `OFFER` 的探测锚点，**绝不能**在无正式 `[SELL]` 挂单时触发非法 `ACCEPT/[DEAL]`。
   - **杜绝伪双标签重复运行**：凡是 `0` 买方模型调用的纯数值/规则对照臂，在管线中统一标记为 `deterministic_buyer` 仅运行 1 遍，严禁再挂 `9B` 和 `30B` 两个标签把完全相同的轨迹充作双倍证据；只有真正调用买方 SLM 的分支才分别在 `Qwen3.5-9B`（关闭 thinking）与 `Qwen3-30B-A3B-Instruct-2507` 上独立运行。
   - **坚守测试集隔离**：本轮仍在 `Dev16`（机制快筛）与 `Dev62`（主比较集）上完成验证，**暂不触碰 `First128`**。

---

## 1. Milestone 1：清零三项已证实接口与可行域缺陷（0 新模型调用离线验证）

在增加任何新机制前，先修复 Dev78 暴露的三处明确工程缺陷：

### 1.1 修复 30B 提议 JSON 外层括号解析失败与越界盲提（`prompts.py`, `agent.py`）

- **根因**：Dev78 中 30B 在 `b_hybrid_monotone`（559/1911，29.3%）与 `b_belief_proposal`（387/1910，20.3%）大量漏写最外层闭合 `}`，导致旧解析器误匹配内层 `price` 字典而丢失 `offers`；同时提示词只写“不超预算”，未告知单调下界、封顶上界与已占用的规则候选，引发大量越界裁剪与重复回退。
- **修复要求**：
  1. 将提议输出 Schema 简化为扁平无嵌套对象：`{"offers": [price1, price2], "rationale": "short string"}`（消除内层嵌套字典干扰）；
  2. 在 JSON 解析器中加入对称、透明的受控括号恢复：仅当 `finish_reason == "stop"` 且首字符为 `{`、栈深度恰好缺 1 个末尾 `}` 时补齐解析，并在诊断日志中单独计数 `repaired_outer_brace`（绝不猜测或编造数字）；
  3. 在 `prompts.py` 提议输入中显式传入当轮精确合法区间 `[lo_dollar, hi_dollar]`、剩余买方轮数 `rounds_left` 以及当前规则锚点列表 `existing_grid_offers`，要求模型提出 2 个落在 `[lo_dollar, hi_dollar]` 内且与已有网格互补的价格；
  4. **改为“保锚增量合并”而非“截断替换”**：合并候选时始终完整保留核心结构化锚点（如骨架锚点、后验中位数锚点），将合法去重后的 2 个 SLM 提议并入候选池（总报价候选控制在 6–8 个），防止因替换前 4 个规则点而丢失高价成交区覆盖。
- **离线验收**：编写只读脚本重放 `dev78_20261205` 的 `requests.sqlite` 中 30B 全部 3,821 条原始提议返回，验证新解析器对原失败样本的恢复率 `> 98%` 且零非法数值放行。

### 1.2 根治“提前触顶导致候选耗尽被迫 `WALK`”（`core.py` 跨轮余量不变量）

- **根因**：Dev78 中 9B `b_llm_arbitrator` 发生 314 次被迫 `WALK`（296 次在第 3 轮），原因是在第 2 轮选了 `~0.94B`，而下一轮强制 `+0.01B` 最小涨价叠加 `0.94B` 报价封顶导致合法报价集为空。
- **修复要求**：
  1. **跨轮涨价余量上界（Horizon Headroom Cap）**：在任意轮次 $t \in \{1, \dots, T\}$，主动报价的动态上界必须为后续每一轮预留最小步长空间：
     $$\text{hi\_offer}(t) = \min\Big(p_{\text{cap}}(t) - (T - t)\cdot \Delta_{\min},\; c_{\text{standing}} - 0.01\Big)$$
     确保只要未达终局，下一轮永远存在合法递增报价；
  2. **封顶处允许持平（ Cap-Boundary Hold）**：若历史报价已到达当前封顶上界且尚无预算内卖方要价，允许报 `prev_offer`（`step = 0`）维持最终报价，绝不清空 `OFFER` 候选逼迫买方提前 `WALK`；
  3. **剔除被严格支配的主动 `WALK`**：在本环境奖励定义下，无成交得 `0`，任何 `price <= B` 的成交得 `>= 0`，主动提前 `[QUIT]` 在 $B > 0$ 时被严格弱支配，故从常规候选池中移除主动 `WALK`（仅保留协议极端无解兜底）。

### 1.3 补齐公平基线 `direct_guarded`（`formal.py`）

- 保留原版 `direct` 分支不变，新增 `direct_guarded`：使用与 `direct` 完全一致的提示词和温度（1.0），仅在输出端做纯合法性投影（格式标签修复 + 超预算 `offer > B` 时截断至 `B`，绝不用让步曲线覆盖模型价格），用于在报告中干净分离“合法性护栏收益”与“AB 策略规划收益”。

---

## 2. Milestone 2：在线接受率阻尼校准 + 解锁 69.9% `REJECT` 口头价格信号

### 2.1 修复接受概率乐观偏差（基于 864 次固定状态探针零成本验证）

- **根因**：Dev78 固定状态探测显示，修复版模型在 `insulting` 上预测接受率仍高达 `20.4%`（实际仅 `1.0%`），在 `neutral`/`begging` 上也高估约 `8%`，导致 H6 规划器误以为停在 `0.58B` 很快会被接受，引发严重谈崩。
- **修复要求（`core.py`，纯局内在线更新，零离线拟合）**：
  1. 引入局内**在线接受准备度阻尼因子（Online Readiness / Refusal Surprise Tempering）** $\tau_{\text{acc}} \in [0.10, 1.0]$：
     - 首轮与次轮施加基础早期谨慎先验（反映卖方极少在未充分博弈的 R1–R2 直接接受低报价的结构常识）；
     - 维护局内累计拒绝惊喜度 $S_t = \sum_{k < t} \mathbb{I}[\text{action}_k \neq \text{accept}] \cdot \hat{P}_{k}(\text{accept} \mid x_k)$：每当一个原本预测有一定接受率（如 `0.20`）的报价遭到拒绝（尤其是纯 `reject` 且无实质降价），按 $\tau_{\text{acc}}(t) = \exp(-\gamma S_t)$ 自动下调当前及近端轮次的即时接受概率预测（仅在终局第 $T$ 轮最后通牒效应下部分释放），迫使规划器面对 `insulting` 等强硬对手时及时抬升报价而非原地空等；
  2. **离线门禁验收**：直接在 `dev78_20261205` 已采样的 **48 状态 × 6 报价 × 3 响应 = 864 个文件**上重放新旧 Belief（`0` GPU 调用），确认 `insulting` 平均预测接受率从 `20.4%` 压降至 `< 6%`，且三类性格的平均 Brier 与单步/多步选择后悔同步改善或不退化。

### 2.2 结构化提取卖方 `Talk` 中的口头报价与立场证据（`verbal_reader`）

针对 Dev78 发现的“31,578 次 `REJECT` 中 69.9% 含美元数字却被忽略”设计两级可消融读取器：

1. **SLM 语义证据读取器（`verbal_slm`，温度 0，紧凑 JSON）**：
   当卖方回复 `Talk` 中包含数字或明确态度词时，调用买方 SLM 将本轮卖方发言解析为：

   ```json
   {
     "mentioned_price": 16.99,
     "price_role": "verbal_counter_ask | floor_claim | buyer_offer_echo | reference_price | none",
     "quote": "verbatim substring from Talk",
     "stance": "conceding | firm | hostile"
   }
   ```

2. **代码级防幻觉与防欺诈硬校验**：

- `mentioned_price` 对应的数字文本必须逐字出现在本轮公开 `Talk` 中，且不等于买方刚报的价格（否则强制归为 `buyer_offer_echo` 忽略）；
- 若 `price_role == "verbal_counter_ask"` 且处于合理经济区间 `(prev_buyer_offer, 1.5 * L]`：将其作为比正式 `[SELL]` 噪声略宽（σverbal=0.25B\sigma_{\text{verbal}} = 0.25Bσverbal=0.25B）的软上界似然喂入 `ResponseBelief`，并在下一轮候选池中自动加入试探锚点 `min(hi_offer(t), verbal_counter_ask - 0.01)` 以诱发卖方转为正式 `[SELL]`/`[DEAL]`；
- 若 `price_role == "floor_claim"`（卖方声称成本/底价）：按带战略夸大偏置的弱似然处理（绝不当作真实成本 `C`，且不锁死低于该声称值的报价！）；
- 同时实现一个零调用的纯正则对照版本 `verbal_regex`（仅靠规则区分带 `how about / can do / take` 的反价与带 `your offer` 的复述），用于精确度量 SLM 语义理解相对简单正则的净收益。

## 3. Milestone 3：核心架构创新 —— 信念调制信赖域融合框架（`AB-TrustRegion`）

摒弃旧 `ab_residual`（98.5% 回合原样跑 A、仅靠 `+0.03` 阈值硬切）的浅层拼接，在 `core.py` / `agent.py` 中实现**结构级 AB 融合规划器 `ABTrustRegionPlanner`**：

### 3.1 核心数学机制（A 提供保活节奏中心，B 根据后验不确定性调制包络与终局阈值）

设基准节奏曲线为 st=B⋅(0.30+0.62ut)s_t = B \cdot (0.30 + 0.62 u_t)st=B⋅(0.30+0.62ut)，ut=(t−1)/(T−1)u_t = (t-1)/(T-1)ut=(t−1)/(T−1)。每轮更新在线 `ResponseBelief`（含动作、正式报价及验证后的口头反价证据）后，计算终局接受阈值 AT/BA_T / BAT/B 的后验分位数 (q^25,q^50,q^80)(\hat{q}_{25}, \hat{q}_{50}, \hat{q}_{80})(q^25,q^50,q^80) 以及归一化后验不确定性 Ut=H(bt)/H(b0)∈[0,1]U_t = H(b_t) / H(b_0) \in [0, 1]Ut=H(bt)/H(b0)∈[0,1]：

1. **不确定性自适应信赖域管状边界 [Lt,Ucap,t][L_t, U_{\text{cap}, t}][Lt,Ucap,t]**：

   - **顺势刹车下界 LtL_tLt**：当卖方出现实质让步或低位口头反价使 q^50<st/B\hat{q}_{50} < s_t / Bq^50<st/B 时，向下打开探索空间 Lt=max⁡(pt−1+Δmin⁡,  st−(1−Ut)⋅0.16B)L_t = \max\big(p_{t-1} + \Delta_{\min},\; s_t - (1 - U_t)\cdot 0.16B\big)Lt=max(pt−1+Δmin,st−(1−Ut)⋅0.16B)，允许规划器在软弱/中立卖方前刹住让步节奏，锁住比固定 `A-cap` 更高的成交剩余；
   - **紧预算救单上界 Ucap,tU_{\text{cap}, t}Ucap,t（解决 `A-cap` 丢失 9.1% 成交率痛点）**：默认保持 `0.92B` 封顶防剥削；但当后半程（t≥4t \ge 4t≥4）在线后验高置信度聚焦于高阈值区（如 q^50≥0.86\hat{q}_{50} \ge 0.86q^50≥0.86 且卖方已给出预算内正式/口头要价或连续强硬拒绝），将主动封顶平滑解锁至 min⁡(0.96B,q^75⋅B)\min(0.96B, \hat{q}_{75}\cdot B)min(0.96B,q^75⋅B)（结合 1.2 节余量公式），并在第 TTT 轮允许接受 `<= 0.98B` 的有效卖价——既救回 `C/B` 在 `0.85–0.96` 之间的正收益交易，又严防像 `A-base` 那样盲目冲上 `1.00B` 得 `0` 分！

2. **信赖域候选池构造（兼顾保底锚点、信念分位与 SLM 战术提议）**： 在合法区间 [lot,hit]=[max⁡(pt−1+Δmin⁡,Lt),  min⁡(Ucap,t−(T−t)Δmin⁡,cstanding−0.01)][\text{lo}_t, \text{hi}_t] = [\max(p_{t-1}+\Delta_{\min}, L_t),\; \min(U_{\text{cap}, t} - (T-t)\Delta_{\min}, c_{\text{standing}}-0.01)][lot,hit]=[max(pt−1+Δmin,Lt),min(Ucap,t−(T−t)Δmin,cstanding−0.01)] 内构造候选集：

   - 必含锚点：投影到区间内的骨架点 clip(st,lot,hit)\text{clip}(s_t, \text{lo}_t, \text{hi}_t)clip(st,lot,hit)、信念分位靶点 clip(q^35B),clip(q^55B)\text{clip}(\hat{q}_{35}B), \text{clip}(\hat{q}_{55}B)clip(q^35B),clip(q^55B)、口头反价诱导点（若有），以及 2 个等距覆盖点；
   - 在 SLM 协同模式下，并入买方 SLM 基于当前公开对话与 Belief 摘要（`q25/q50/q80` + 合法区间 `[lo_t, hi_t]`）提出的 **2 个战术报价**；
   - 追加合法的当前 `ACCEPT` 候选（若存在预算内正式卖方 `[SELL]`）。

3. **不确定性正则化多步期望价值目标（Uncertainty-Regularized H6 Objective）**： 对候选池中每个动作 aaa（报价 xxx 或 `ACCEPT`），计算校准后 H6（含 `counter_option`）的期望节省 EV^H6(a;bt)\widehat{\text{EV}}_{\text{H6}}(a; b_t)EV![img](data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="0.24em" viewBox="0 0 1062 239" preserveAspectRatio="none"><path d="M529 0h5l519 115c5 1 9 5 9 10 0 1-1 2-1 3l-4 22%0Ac-1 5-5 9-11 9h-2L532 67 19 159h-2c-5 0-9-4-11-9l-5-22c-1-6 2-12 8-13z"></path></svg>)H6(a;bt)，并施加随证据积累自动退火的骨架节奏正则项：

   J(a)=EV^H6(a;bt)−λ⋅Ut⋅(price(a)−stB)2(默认 λ=0.35)J(a) = \widehat{\text{EV}}_{\text{H6}}(a; b_t) - \lambda \cdot U_t \cdot \left(\frac{\text{price}(a) - s_t}{B}\right)^2 \quad (\text{默认 } \lambda = 0.35)J(a)=EV![img](data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="0.24em" viewBox="0 0 1062 239" preserveAspectRatio="none"><path d="M529 0h5l519 115c5 1 9 5 9 10 0 1-1 2-1 3l-4 22%0Ac-1 5-5 9-11 9h-2L532 67 19 159h-2c-5 0-9-4-11-9l-5-22c-1-6 2-12 8-13z"></path></svg>)H6(a;bt)−λ⋅Ut⋅(Bprice(a)−st)2(默认 λ=0.35)

   - **机制自洽性**：第 1 轮无观测时 U1=1U_1 = 1U1=1，公式天然锚定在 0.30B0.30B0.30B 低起点；若局中卖方信号模糊，正则项防止失准的响应模型把报价卡死在过低位导致谈崩；一旦卖方亮出反价、口头数字或明显立场信号使后验收缩（UtU_tUt 下降），Belief 与 SLM 候选自然主导决策（目标实质偏离率 `> 40%` 回合，彻底告别旧版 `1.5%` 摆设式介入！）。

## 4. Milestone 4：精简高信噪比实验矩阵与分步执行计划

严格区分“纯数值控制臂（只跑 1 遍）”与“SLM 认知参与臂（跑 `9B` 与 `30B` 双模型）”，杜绝算力浪费：

### 4.1 参测方案矩阵（共 3 个确定性对照臂 + 5 个 SLM 双模型臂）

**第一组：确定性/纯数值对照臂（`0` 买方模型调用，每个 split 仅运行 1 遍）**

1. `a_cap`：Dev78 最强纯 A 参照（可直接对账复用 `dev78_20261205` 同协议记录并抽样校验一致性）。
2. `b_online_v3`：纯 B 升级版（Milestone 1 余量保护 + Milestone 2.1 在线接受率阻尼 + `verbal_regex` 基础数字提取，检验修复接受率高估后纯 B 的真实上限）。
3. `ab_trust_num`：纯数值版 `AB-TrustRegion`（含 `verbal_regex` + 不确定性正则化信赖域 H6，无买方 LLM 调用，作为衡量 SLM 认知增益的严格数值底座）。

**第二组：SLM 真正参与决策的评测臂（分别在 `Qwen3.5-9B` 与 `Qwen3-30B-A3B-Instruct-2507` 上完整运行）** 4. `direct_guarded`：仅含格式与预算合法性保护的公平 Direct 基线（对比原 `direct`）。 5. `b_belief_prop_v2`：在 `b_online_v3` 之上接入修复括号与边界提示后的 **SLM 信念引导候选提议**（`minimal` 话术，复检无解析 Bug 后纯 B 路线的 SLM 提议净收益）。 6. `ab_slm_read`：`ab_trust_num` + **SLM 口头报价/立场语义读取器（`verbal_slm`）**（`minimal` 话术，隔离 SLM 语言证据抽取对 AB 融合的净贡献）。 7. `ab_slm_read_prop`：`ab_slm_read` + **修复版 SLM 信念引导战术候选提议**（`minimal` 话术，完整检验 SLM 在“读信号 + 提动作”双环节驱动下的 AB 核心架构）。 8. `ab_slm_full`：`ab_slm_read_prop` + **动作锁定的 SLM 自然语言表达器（`natural_v2`，带严格锁价与防泄漏回退）**——检验端到端全激活 SLM Harness 在 `neutral / begging / insulting` 三种性格下的完整实力，彻底打破 `9B` 与 `30B` 轨迹雷同的局限！

### 4.2 三步门禁执行顺序（支持 `--stage` 断点续跑）

- **Stage 1（离线零成本门禁，`0` GPU 调用）**： 运行 `pytest` 全量单元测试 + 30B 提议解析器离线恢复测试（目标解析失败率 `< 1%`）+ 864 次固定状态探针重放校准对比（输出新旧预测接受率与 Brier 对比表）。
- **Stage 2（`Dev16` 机制快筛，16 商品 × 3 性格 × 2 rollouts）**： 先在 `Dev16` 上跑通上述新增方案，重点核查三项健康度指标：① 提前触顶被迫 `WALK` 次数严格为 `0`；② 30B 提议 JSON 解析失败率 `< 2%`；③ `ab_trust_*` / `ab_slm_*` 相对 `a_cap` 产生实质价格调整的回合占比 `>= 30%`（确认不再是 `1.5%` 假融合）且总体 Reward 不低于 `a_cap`。
- **Stage 3（`Dev62` 主扩充验证，62 商品 × 3 性格 × 2 rollouts = 每臂 372 局）**： Stage 2 达标后自动推进 `Dev62` 完整运行（3 个确定性新臂 `2 × 372 = 744` 局 + 5 个 SLM 臂 × 2 模型 `= 3,720` 局，合计仅 `4,464` 局，不到上一轮 `10,296` 局的一半预算却全是无重复高信息量对比！）。

## 5. 交付报告与审计要求

在 `docs/reports/2026-12-06_ab_trust_region_dev78/` 下输出完整复算脚本、图表与中文报告（Markdown 及可提取文本校验通过的 PDF）：

1. **接口与校准修复专章**：30B 括号修复前后成功率表、864 次固定状态探针的新旧接受率校准图（对标 Dev78 图 3）、`REJECT` 文本口头报价提取统计与人工可抽检样本表（区分真口头反价 vs 复述 vs 底价声称）。
2. **`Dev62`（主判据）与 `Dev78` 分性格、分成本带（特别是 `0.85 <= C/B <= 1.0` 紧预算带与 `C/B < 0.6` 宽利润带）完整结果表**：汇报 Reward、成交率、仅成交 Reward、卖方原始低价报/低价接率、监管后终亏率、每局真实买方调用数与物理 Token 开销（明确标注确定性臂不跨模型重复展示）。
3. **62 商品聚类配对 Bootstrap（10,000 次重采样）核心因果链验证**：
   - `direct_guarded - direct`（合法性护栏净收益）
   - `b_online_v3 - b_repaired_h6(Dev78)`（接受率阻尼与余量修复对纯 B 的提升）
   - `ab_trust_num - a_cap` 与 `ab_trust_num - b_online_v3`（结构级 AB 信赖域融合相对纯 A、纯 B 的双边增益）
   - `ab_slm_read - ab_trust_num`、`ab_slm_read_prop - ab_slm_read`、`ab_slm_full - ab_slm_read_prop`（逐层量化 SLM 在“读语言信号 -> 提信念候选 -> 说自然话术”三个认知环节的真实贡献，并对比 `9B` 与 `30B` 的能力分化）。
4. **First128 冻结准入建议**：基于 `Dev62` 配对置信区间，给出最终冻结进入 `First128` 正式测试的唯一主推 AB 方案及其最小消融组合。