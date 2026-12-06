> 当前接口版本已更新为 parser_v3：参见 [接口修复与回放报告](PARSER_V3_REVIEW_CN.md)。本文下方保留 AB 机制设计；旧 `ab_fusion_20261206` 已冻结只读，新离线与重跑输出为 `runs/slm_harness/ab_fusion_v2_20261206/`。所有结构常数、八臂十二槽、商品与 rollout 设置保持不变。

# AB-TrustRegion：2026-12-06 审阅后的机制修复与八臂计划

状态：仅完成代码和零 GPU 离线复验，未启动任何模型服务或 Dev16/Dev62/First-128 推理。最新要求原文保存在 [REVIEW_INSTRUCTIONS_20261206.md](REVIEW_INSTRUCTIONS_20261206.md)，最初建议在 `USER_REQUEST.md`。本次从 `feat/ab-trust-region` 的 `93a990d` 原地修改；旧 Dev78、`active_code/` 与 SimpleEnv 历史数据保持只读。

## Story 与本轮边界

目标是零外部成本先验、零目标卖家离线拟合、每局独立适应的可参数化 SLM Harness。A 给出固定让步骨架；B 按本局公开动作/语言预测卖家响应；AB 用信念调节固定节奏和可探索区间。SLM 分别做读、提、说，需证明其增量收益值得额外调用。结构网格、标价锚点、曲线、风险项仍是人工假设，不能称没有任何先验。

历史 Dev78 支持固定 A 是强基线、在线 B 优于冻结 B，但未证明旧 AB-residual 有实质价值。当前修改修复无证据首轮加价、只能向上偏离、续演封顶清零、语义证据未生效和话术误杀。离线门禁通过不等于新 AB 整局收益已经提高。

所有新增常数均来自本次审阅指定的结构假设，未根据 864 条响应标签或开发集收益做拟合/网格搜索。信念权重、Beta 计数、拒绝惊喜、hostile/conceding 计数、`last_verbal_ask`、已处理历史索引每局重置。

## Belief：价格和立场是两类证据

`verbal.py` 按句号、逗号、冒号、破折号和 but 分句。先判买方报价复述，再判明确反价，随后底价声称和参考价；支持 meet at / aim for / accept / settle for 等常见表达。没有数字时也可提取 hostile/conceding，其他为 firm。引文必须是公开 Talk 的非空原文子串；金额必须在引文中出现且不是百分比。SLM 路径也会读取这些立场词，失败只丢弃，不切换 regex。

本轮补充审阅修正（基于8997446）：经原文与数值验证的买方报价复述和参考价，仍保留 `stance_usable=True`，价格 `usable=False`；Dev16核心槽R2+活跃度门槛按操作者要求从25%改为15%，避免稳健贴近骨架被误拦截，其他门禁保持原要求。

`usable` 只代表价格证据可用，`stance_usable` 代表立场可用。同价正式 SELL 已经更新过价格时，仅关闭 `usable`，保留立场。这避免价格重复加权，也避免把有效敌意信号一起丢弃。

终局阈值网格从 `.3/.5/.7/.9/1.1` 改为 `.3,.4,.5,.6,.7,.8,.9,1.0,1.1`，保留 `end<=start`，共 378 粒子。公开 L/B 的锚定仍是结构 prior。对固定 probe 的 baseline 从冻结 `3741d8f` 加载原预测器，并核验源码 SHA256；不能用新网格冒充历史 baseline。

未阻尼接受率为 `raw_accept=sigmoid((offer/B-threshold)/.065)`。非接受响应的惊喜度累计观察前的加权 `raw_accept`，不再被早期 readiness 自己压小。实际接受预测仍乘准备度：

```text
early = .25 (R1), .50 (R2), 1 (其余)
release = .5 (终局), 1 (其他)
stance_term = exp(-1.2 * release * hostile_count) * min(1.25, 1.1**conceding_count)
readiness = clip(early * exp(-2 * release * refusal_surprise) * stance_term, .03, 1)
```

审阅文档同时写了 `stance_factor` 和 `stance_term` 两个版本；实现采用最终综合式明确使用的 **stance_term**，没有叠乘两套阻尼。为避免无意义溢出，conceding 指数在 3 处封顶，与外层 `min(1.25,...)` 数学等价。hostile 另施加温和似然 `exp(.45*(end-.7)-.25*log(power))`；conceding 只计数。firm 且没有价格证据时，不再次归一化权重，保证与纯动作路径完全相同。

有效口头要价仍为软上界、底价声称仍为宽弱混合似然，都不是隐藏真实成本。新的正式 SELL 替代旧口头价；买方已达到旧口头价仍被拒绝时也清空旧值。新的有效语言证据可继续更新。口头要价和立场绝不制造合法 ACCEPT；没有正式挂单只能报价/退出。

## Planner：首轮锁定、之后双向调节

1. **R1 无正式要价且没有卖方历史时**，唯一候选严格为 `round(.30B,2)`，source=`r1_skeleton_anchor`。SLM 提议器不能绕过这项锁定；首轮也不计入机制偏离率。
2. R2+ 中心仍为 `(.30+.62u)B`，`U=H(w)/H(initial)` 截在 [0,1]，`conf=1-U`。默认下界为 `center-(.06+.16conf)B`，再与单调最小步长合并。正式明显让价、低口头价或 conceding 证据且 q50 低于中心时，下界开放至上一报价＋步长。
3. 明确顺风信号且 q75 低于中心、conf≥.15 时压顶：`min(cap,max(center/B,q75+.04))`。实际压顶还须至少容纳下一次单调报价和剩余回合余量；如果无法进一步压低就保留原上界，不能为制造下调而耗尽候选。本轮采用这一明确公式，没有另试“直接压到 q75”的可选更激进版本。
4. 默认封顶 .92B。R4 起 q50≥.86、有预算内挂单/口头价或连续两次拒绝、conf>.15 时，按强度 `(conf-.15)/.85` 平滑解锁至不高于 min(.96B,q75B)。终局可考虑≤.98B 的正式挂单，仍不强制成交。
5. 目标为 `EV_H6 - 1.0*U*((price-center)/B)^2`。H6 仍是三条简化 continuation，不是未来完整后验更新的精确最优解。熵收缩只代表内部信心，不保证预测正确。
6. `score(..., cap=...)` 接收当前 trust 上界；纯 B-v3 用 .94，默认兼容参数 .92。所有后续报价封到 `eff_cap=max(first_price/B, cap)`，到顶后持平，未来价值不再因额外最小步长越界而被清零。

非首轮六个结构化锚点保留，SLM 最多追加两个合法不同价格。窄区间可以少于六个；无非法填充。trace 记录 round、同状态 A-cap、material_adjustment、lower/higher/kind_change/same、压顶和解锁信息。

## Generator 与 Direct 护栏

`natural_v2` 继续禁止隐藏预算、协议标记、动作矛盾和英文拼写金额，并要求包含锁定价格。所有货币符号金额、dollars/bucks/cents 金额均受锁价约束；裸数字仅允许数量 1、锁定价格或逐字出现在公开 title/features 中的规格。即使规格数字等于私有预算，若不等于目标价也禁止。`1080p`、`2024`、`1 unit` 不再仅因有数字而被误杀。该检查在原 `validate_talk` 内按模式执行，避免先被旧通用数值规则回退、再做允许规格检查的无效修补。

`guard_direct` 仍保持原 Direct 提示和生成参数，只修输出合法性。支持 Markdown Action 标签；裸 `[DEAL]` 只有在存在预算内正式挂单时绑定其价格并记录 `bare_deal_bound_to_standing_ask`。没有挂单或要价超预算仍合法退出，不发明价格、不加入 A 曲线。

## 新八臂与因果链

|方案|买方调用|对照含义|
|---|---|---|
|a_cap|0，复用|固定控制参照，控制器不变|
|b_online_v3|0|细网格、readiness、余量/续演修复和 regex 的纯 B 组合|
|ab_trust_action|0|纯动作 AB 底座，reader=none|
|ab_trust_num|0|在同一 AB 底座上增加 regex 价格＋立场|
|direct_guarded|9B/30B|原 Direct 的输出合法性护栏|
|ab_slm_read|9B/30B|SLM 替换 regex 读取价格＋立场|
|ab_slm_read_prop|9B/30B|再增加 belief 条件价格提议|
|ab_slm_full|9B/30B|再增加 natural_v2 锁价表达|

移除 `b_belief_prop_v2`。确定性臂全部使用 `NoModelClient`；四个数值槽＋四个 SLM 方案各两模型＝12 槽。每个商品三性格（neutral/begging/insulting）、两 rollout。

|阶段|记录|A-cap 复用|新局|
|---|---:|---:|---:|
|Dev16|1,152|96|1,056|
|Dev62|4,464|372|4,092|
|合计|5,616|468|5,148|

商品仍为 802 侧确定性开发池中的 16＋62，彼此不交叉，First-128 只做 ID 隔离。模型、完整公开上下文、6轮、输出上限4000、Direct/表达1.0、卖家/提议.7、读取0、现有 reward 和监管规则均保留。截断保留并单列，不加额重试。配置新增 `mechanism_revision=review_20261206_stance_bidirectional_v2`；请求命名空间同时含完整配置和 commit。

配对 Bootstrap 仍为10,000次、按商品聚类：guarded−旧Direct；B-v3−旧B；AB-action−A-cap；AB-action−B-v3；AB-num−AB-action；SLM-read−AB-num；read-prop−read；full−read-prop。历史对照明确标记，未做多重比较校正。

**因果边界：AB-action 不读 regex，B-v3 读 regex，所以两者不只是规划变化。** 此对照按要求保留但标成组合架构差异；AB-num−AB-action 才隔离 regex 价格与立场的合并增量。B-v3 相比旧 B 同时含多项修复，也不能单独归因于阻尼。读、提、说逐层增加计算量，仍需看成本。

## 离线与未来 Dev16 门禁

离线同时报告完整48状态和有卖方公开历史的R2+ 38状态（neutral13、begging14、insulting11）。864条响应必须完整且无重复；历史概率最大误差<1e-10。R2+ 中每种性格的 damping_regex Brier 与即时 regret 均须不劣于 baseline，且 insulting 预测接受率<6%。三项合成机制检查必须通过：R1=.30B、顺风下调低于A、.96封顶时R5报价.93B的H6价值高于H1。

当前同版源码离线结果：历史最大误差0；R2+ insulting预测4.0585%，实际1.5152%，Brier .670159→.566604，即时regret .006186不变；neutral/begging的Brier同样降低、regret不变。**离线 gate_pass=true**。这不意味着已完全校准，更不证明整局收益变好；三次/动作探针不足以估计多步regret。完整双口径三模型表见配套 REPORT_CN.md 与最新 offline_audit.json。

未来 Dev16：非A-cap被迫退出为0；30B提议解析失败率<2%；报告 natural_v2 与 verbal_slm 失败率，任一自然表达槽回退率>35%即拦截。R2+ 上四个核心槽（AB-action、AB-num、SLM-read9B/30B）各自实质偏离率≥15%，并报告上下调与动作类型变化占比。四个核心槽至少一个reward≥A-cap即可通过收益底线；全部12槽必须有相同任务键且完整完成。高层proposal/full单臂低分不会单独拖死门禁，但不能隐藏或自动剪枝。

Dev16完成后停下，操作者审阅实际结果再单独批准Dev62；即使旧审批文件同时列了两阶段，pipeline也不自动串行推进，不生成替代人工决策的effective_review。真正剪枝会改变配置和审计条件，需另一次明确审阅，本轮不替用户选。

## 代码阅读与本轮验收

`core.py` 看分布、准备度、可行域与信赖域；`verbal.py` 看引用校验与语义角色；`agent.py` 看组装、首轮跳过提议和分方向trace；`formal.py` 看信息隔离、话术与Direct恢复；`fusion_audit.py` 看固定旧预测器、双口径探针、合成机制与归档检查；`pipeline.py` 看R2+健康门禁；`fusion_report.py` 看配对比较及因果边界。

本轮只执行以下CPU验收，不启动服务、不读取当前GPU利用率来推断授权：

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m pytest experiments/slm_harness/tests -q
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness.pipeline --stage offline
```

最终干净commit的SHA、源码哈希、测试状态、`gpu_calls=0`与门禁以 `runs/slm_harness/ab_fusion_20261206/offline/offline_audit.json` 为准。报告正文数值先由同版源码复验生成，提交后在干净commit上复跑，避免文档嵌入自身commit形成循环。旧审计副本保留在 `local_artifacts/ab_trust_region/review_20261206/offline_audit_before.json`。

旧Dev78目录仍严格只读：15,675文件大小和纳秒mtime核对；这不是全目录内容哈希，A-cap复用另有逐文件SHA。新的结果只写 `runs/slm_harness/ab_fusion_20261206/`。本次不签署任何批准文件、不推送、不运行新对局，完成后等待review agent与操作者审核。
