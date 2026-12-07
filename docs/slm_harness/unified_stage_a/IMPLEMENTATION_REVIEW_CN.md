# Unified BPG 阶段 A：实现与离线审阅说明

日期：2026-12-07。分支：`feat/unified-bpg-stage-a`。基于 `37afbbf95674c1a763a17867b12de2e87c85c8b1`。

原始规格书逐字保存为本目录 `CODING_AGENT_SPEC.md`。本次只实现代码、mock 测试和离线审计，不启动 GPU 服务，不生成新谈判轨迹，不自动批准 Dev62。

## 审阅结论：代码实现完成，但活动率门禁未通过

目前 194 项测试通过（原 164 项加新增 30 项），原探针校准、公式合成检查、任务矩阵、兼容性和归档实验数据完整性检查通过。

**必须保留的失败项：** 在已封存 v2 Dev62 的 A-cap 公开状态上回放 `ab_unified_regex`，R2+ 共 1469 次决策，209 次与同状态 A-cap 存在实质差异，偏离率 **14.2274%**，低于规格书的 **15%**。其中降价 152 次、升价 2 次、动作类型变化 55 次；非法动作和触顶强制退出均为 0。

| 分组（仅评估标签，不输入买方） | R2+ 状态 | 实质偏离 | 偏离率 |
|---|---:|---:|---:|
| begging | 465 | 40 | 8.60% |
| insulting | 573 | 96 | 16.75% |
| neutral | 431 | 73 | 16.94% |
| 全部 | 1469 | 209 | 14.23% |

该结果不表示新方法 reward 较低，也不构成修改正则强度的依据：这是固定旧轨迹上的动作诊断，未观察新动作的卖方响应。没有拟合参数、筛选样本、更改分母或降低 15% 阈值。`mechanism_gate_pass=false`、`gate_pass=false`；阶段 A 的执行入口会拒绝启动。Review Agent 需要决定该经验阈值是否应阻断新公式，或提供有独立依据的规格修订；本次不自行越过它。

## 四项修改

### 1. Direct 的合法 REJECT 不再变成退出

`formal.py::guard_direct` 支持普通/Markdown 修饰的 REJECT，原始 Talk 保留；只有发生格式修复才记相应 notes。不改变超预算钳制、裸 DEAL 绑定当前挂价、真正非法动作退出的行为。

真实 `run_episode` 的 mock 集成测试确认：第一轮 REJECT 进入第二轮，随后可以成交，未提前 `buyer_quit`。这修复的是动作接口，不是事后修订旧 Direct 成绩；旧结果仍保持原样，新结果需要未来真实运行。

### 2. 独立阅读任务 `verbal_read_v2`

保留旧 `verbal_read` 指令及 `validate_reading` 不变。新增 `slm_v2` 路由，只有明确降价/折中意愿才可标 `conceding`；礼貌、诉苦而坚持报价必须是 `firm`。价格与立场仍分别验证，逐字引文、数字来源、提示注入和私有成本限制不变。

注意规格文字中的概念边界：`hostile` 仍按指定 schema 包含明确敌意、轻蔑和离场威胁；因此不能把它宣传成完全没有情绪内容的变量。此修复解决的是“困难/礼貌 = 价格让步”的混杂。新买方提示和规划规则不含性格标签；卖方配置与事后分组标签保持原实验一致。

### 3. 效用空间的熵权重正则

新增 `core.py::self_utility` 和 `UtilityTrustRegionPlanner`，以 `policy='utility_trust'` 并存。旧 `ABTrustRegionPlanner`、响应 belief、旧方法字典与旧配置保留。

实现严格遵循规格：

- `U_self = max(0, (B-P)/B)`；walk 使用传入 BATNA。
- `u_anchor = 0.70 - 0.62 × progress`；正则常数 1.0。
- 只有 offer 扣除 `uncertainty × (U_self-u_anchor)^2`；accept/walk 惩罚为 0。
- 零观测且无挂价时锁定效用锚；R2+ 使用 0.96 安全上限、后续 0.01B 预留和最多 6 个结构化报价。
- EV 仍用原 belief 的 depth=6、counter_option=True、cap=0.96。
- 不使用旧 corridor、unlock、upper_braking 等分段规则，不追加 SLM proposal。

在合成的明确低阈值后验下，R3 从 A-cap 的 $54.80 降至 $43.40；极强硬后验下 R5 可报价 $95，R6 可接受 $97。R5 为下一轮保留 $1，因此上限是 0.95B；R6 候选中包含 0.96B，但不硬性强迫 Planner 选它。8 种预算精度 × 5 个后续回合，共 40 项路径检查，无非法动作或强制退出。

这里的“熵正则信赖域”是**后验归一化熵加权的效用偏离惩罚**，不是 KL 约束优化；仍有规格指定的锚点与协议边界。价格候选适配仍是一维，CaSiNo/多卖家 BATNA 的完整接入留给阶段 B。本次不能声称已经验证跨议题通用性。

### 4. 无 proposal 的 `natural_v3`

`ab_unified_read_gen` 在同一个买方模型上阅读和表达。生成器输入仅包含商品、轮次、锁定动作和公开对话，不单独传入私有预算。

非终局禁止最后通牒；终局可以说明最终报价；accept 使用接受语气。提示固定买方身份、禁止卖方成本话术和长规格复制。复用 `validate_talk(..., natural_v2=True)`，额外金额、预算、动作标记和拼写金额继续被拦截。

`premature_ultimatum` 记录原生成文本的早期最后通牒；`premature_ultimatum_executed` 记录实际执行话术。两者仅遥测，**不因最后通牒本身触发回退**。`natural_v2` 的原提示和验证逻辑没有改动。

## 运行矩阵与报告管线

独立配置：`experiments/slm_harness/configs/ab_unified_stage_a.json`。

| 方法 | 买方槽位 | 话术 |
|---|---|---|
| direct_guarded | 9B、30B | 模型直接输出 + 修复后的守卫 |
| ab_unified_action | deterministic_buyer | minimal |
| ab_unified_regex | deterministic_buyer | minimal |
| ab_unified_read | 9B、30B | minimal |
| ab_unified_read_gen | 9B、30B | natural_v3 |

合计 8 槽 × 62 商品 × 3 性格 × 2 rollout = **2976 条新记录**。商品 ID、种子、卖方模型配置、温度与 v2 Dev62 相同。First128 在数据切分和阶段路由中继续禁止；不重复运行旧方法。

`unified_report.py` 分开显示新结果与历史参考，只在完整配对矩阵下生成 17 组商品聚类 95% CI（10,000 次 bootstrap）。包含本轮 regex−action、read−regex、read_gen−read，以及与 v2 A-cap/AB/B/Direct、dev78 原 Direct 的历史比较。历史结果不计入 2976 个新局；旧/新整体差异不宣称为单因素消融。没有真实新对局时不制造实验报告。

输出长度上限继续遵守用户此前明确要求：**保留已截断输出，按原解析器处理并单列统计，不因 length 本身停止整轮或剔除记录**。真实执行错误仍停止。本次离线无模型输出截断事件。

## 兼容性与归档说明

用户明确批准了唯一旧测试变更：将 `test_parser_v3_archives_and_matrix_are_preserved` 中“v2 可写”断言更新为“抛出只读异常”。其余旧测试文件内容与 37afbbf 完全相同；审计用 Git 原文件及 AST 检查这一点，同时检查旧 Planner、belief、字典、阅读器、自然话术守卫和环境未变。

四个历史目录全部加入应用层 `protect_archive()`。封存前后文件清单保存在新输出目录：

- `archive_inventory_before.json`：最初清单。
- `archive_seal_event.json`：旧 RLVR 仪表盘仍在后台刷新造成的两项展示文件变化。
- `archive_inventory_sealed.json`：停止后台写入后的封存清单。

旧 RLVR 的 `dashboard/index.html`、`dashboard/data.json` 在初始清单之后由已存在的 PID 147334 自动刷新；没有实验轨迹、请求、指标或源码文件变化。该事实没有隐去或伪造 mtime，旧清单保留。封存后四目录均无新增变更。旧 v2 前端替换为纯只读 HTTP 展示，原 18746 页面仍可查看完成结果，不再写归档。

所有新产物位于 `runs/slm_harness/ab_unified_stage_a_20261207`。没有启动 GPU、没有创建 live 授权文件，没有开始 Dev62 新对局。

## 复核入口与命令

```bash
python -m experiments.slm_harness.pipeline \
  --config experiments/slm_harness/configs/ab_unified_stage_a.json \
  --out runs/slm_harness/ab_unified_stage_a_20261207 \
  --stage offline
```

最终提交后会再次运行上述命令，`offline_audit.json` 绑定该 clean commit。因 14.23% 活跃度不足，当前命令**应返回退出码 1**，不可把命令完成误写为门禁全绿。`pytest.txt` 保存 194 项通过的完整测试输出。

独立查看任务矩阵（无 `--execute`，零 GPU）：

```bash
python -m experiments.slm_harness.pipeline \
  --config experiments/slm_harness/configs/ab_unified_stage_a.json \
  --out runs/slm_harness/ab_unified_stage_a_20261207 \
  --stage dev62
```

审阅顺序：本说明 → `core.py::UtilityTrustRegionPlanner` → `formal.py::guard_direct/natural_v3_prompt` → 新阅读任务 → 新单测 → `unified_audit.py` 回放分母及失败门禁 → 历史比较口径。停止在离线审阅边界；不得根据旧轮授权自动启动阶段 A。
