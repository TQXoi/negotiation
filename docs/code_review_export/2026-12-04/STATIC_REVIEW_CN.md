谈判项目源码静态核查报告（2026-12-03 UTC / 2026-12-04 中国时间）
01. 本报告服务于逐行源码审阅，不把历史设计、已有实现和已经运行的结果混写。
02. 本次只读取、解析、导出源码；没有启动卖家服务、模型推理或付费调用。
03. 用户已明确选择：仍为四个 TXT，完整性优先，允许每卷超过原 400 KB 上限。
04. 所有源码块保留原始字节；大文件也全文收录，不用 AST 摘要替代实现。
05. AST 大纲、源文件索引、依赖边、版本别名和完整源码目录树是报告后的附录。
06. 目录树较长，独立放在附录；本置顶核查正文控制在 150–200 行。
07. 审计覆盖当前根目录、active_code、past_code、runs 源码快照和 checkpoints 冻结源码。
08. checkpoints 不能整体当成权重目录跳过：里面确有历史项目源码和上游环境源码。
09. 同一逻辑路径的不同内容版本分别保留；字节相同的副本列路径和哈希对应关系。
10. 目录树列出 Python、Shell、TOML 代码及本次选用的文档/配置；不列数据集、权重和缓存。
11. active_code 是发布镜像，不意味着其每个文件都比根目录新；按内容哈希核对。
12. past_code/2026-12-03/files 保存归档实现，snapshots 保存整理前注册表等原件。
13. root 和 active_code 的 SimpleEnv factory 都全文保留，即使某版本内容相同。
14. 历史 factory 也收录：当前 factory 已删去部分历史入口，不能用它反推历史方法不存在。
15. 本地根目录没有 ACTIVE_CODE_CN.md；收录的是既有发布 checkout 的该文件并标明来源。
16. 外部依赖、历史绝对路径和缺失模型产物如实保留；TXT 是审阅材料，不是可运行安装包。
17. 不导出 .env、认证文件、私钥、原始实验轨迹、模型权重或大 JSON/JSONL 数据集。
18. 小 JSON 仅限显式选定的划分/运行/冻结配置与源码清单；它们不是逐条实验数据。
19. 本报告的“动态”必须拆开解释：状态更新、预测变化、模型参数训练是三件不同的事。
20. 多候选也不等于任意策略搜索：固定日程库、动态价格网格和 LLM 提案的空间不同。

框架背景与审阅路径
21. 任务是在轮数与预算约束下，与具有私有成本/偏好及行为策略的对手达成高收益协议。
22. SimpleEnv 是单商品价格谈判；AgenticPay 加入任务和多主体交互；Arena 包含多种谈判游戏。
23. CaSiNo 是多议题资源分配；ANL 是效用/保留值谈判；Marketplace 是平台工具交互。
24. AgoraBench 使用自己的自然语言协议和指标，不能把其分数直接等同 SimpleEnv reward。
25. B（Belief）编码对手隐状态及不确定性；P（Planner）用这些信息选择行动；G（Generator）表达。
26. 典型数据流：公开历史→观察解析→belief/response prediction→候选→评分→锁定 action→Talk。
27. 环境执行卖家响应后，下一轮再观察并重规划；这个闭环不自动意味着在线训练网络参数。
28. G 的锁定和协议后处理也会影响动作，不能只看 planner.choose 的返回值评判完整策略。
29. 阅读顺序建议：本卷协议→第 2 卷代理/候选/响应→第 3 卷拟合→第 4 卷跨环境适配。
30. 几百字节的 buyer 文件通常只是转发；真实实现常在 experiments 或 framework 的大型文件里。
31. 本次先做 AST/import 审计，再写提取脚本；所有导出的自有 Python 修订版均纳入全文覆盖。
32. import 闭包之外，额外收录动态注册、子进程入口、嵌入 Python、提示词和固定配置。
33. AST 注册表附录保留赋值和 CLI 源表达式；动态循环注册不靠执行模块来枚举。
34. 表中路径为逻辑路径；如根目录已归档，以文件头和版本索引的实际物理路径为准。

候选—响应—选择实现盘点（按机制分组，不把每个参数 variant 算成独立架构）
族 | CLI/注册入口示例 | 真实底层实现 | 候选来源 | 隐状态与更新 | 选择方式
RLVR full / typed / CF | full_framework, planner_generator, typed_evidence_belief, counterfactual_offer_model | experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py；rlvr_counterfactual_offer_model.py；experiments/agenticpay_framework/components.py | 基础计划与周边候选报价；CF 逐候选预测 | 对话驱动 LLM belief/反事实 accept-counter-walk 预测；typed 证据校准 | rerank_full_framework_plan 或 typed 决策；并非统一持久贝叶斯更新
Bayesian full | bayesian_belief_full_framework | Simple_Env/buyer/bayesian_belief_full_framework.py；continuous_solver/belief_model 和 update | 保留原 full_framework 规划 | 持久 reservation posterior，按新增历史更新，混合规则与 LLM | 原 full_framework P/G，替换 B
Continuous EV | continuous_rule_ev、continuous_hybrid_ev 等；完整名见历史 factory | Simple_Env/buyer/continuous_solver/pipeline.py、planner/* | 价格网格/动态边界；parametric/contextual 可加载离线参数 | reservation 网格 posterior；rule/LLM/hybrid likelihood 更新 | EV、保守 EV、延续价值与风险评分
Continuous LLM candidates | bayesian_belief_llm_planner | continuous_solver/planner/bayesian_candidate_planner.py；generator/strict_candidate_generator.py | LLM 提出多候选，含失败回退 | 共享持久数值 posterior | 数值后验下比较 EV，锁定最优候选再表达
Continuous identifiable | identifiable_buyer.py 的注册分支，见历史 factory | continuous_solver/identifiable/{adaptive,profiles,regime,probe}.py | 诊断 probe/适应性候选与冻结参数规划 | 对手类型/可识别性状态随证据更新 | 机制辨别与收益折中；oracle 是单独诊断路径
Universal | Simple/AP universal variant 注册表 | framework/{engine,belief,planner,schemas,trainable_planner,conservative_awr_planner}.py | 环境 adapter 动态生成候选 | 偏好、reservation、response、patience 等状态；结构化和可选语义更新 | planner.rank→可选适配器校验→locked render
Historical response / DP | response_buyer、cost_dp_buyer、belief_search_buyer 等 | framework/{response_planner,feasibility_willingness_belief,step_response_surface,cost_dp_planner,belief_dp_planner}.py | 网格/动态规划/探测候选 | 成本与 willingness/行为状态；具体公式依分支 | 响应预测、延续价值、风险或 belief-space DP
L3 numeric BPG | bpgF_dt_rc_full / reader / cal / reader_cal | framework/bpg/{agent,belief,seller_model,planner,generator}.py | 候选让步日程及 counter/accept 选项 | cost 网格后验按公开行动/语言更新；seller_model 参数推理期固定 | DecisionPlanner 积分未来响应及收益，执行最优日程第一步
Online episode BPG | bpg_online_episode | framework/bpg_online.py；Simple_Env/buyer/bpg_online_buyer.py | 数值网格与在线规划 | 每轮 LLM 输出 cost_mass、响应张量和 counter_mass | 数值期望收益搜索；不另乘上一轮 posterior
Online consistent | bpg_online_consistent | framework/bpg_online_search.py::ConsistentOnlinePlanner | 上述网格，约束假想 counter 一致性 | 同类在线 LLM 预测 | 数值重规划；约束不是额外学习出的参数
Online schedules | bpg_online_schedules | framework/bpg_online_search.py；Simple_Env/buyer/bpg_online_search_buyer.py | 六类预定义 schedule，每轮适配已报价格 | LLM 对每条路径预测首次成交质量/概率 | 对 deal_mass 加权收益择优；不是 LLM 自由生成策略
Threshold BPG | bpgT_dt、bpgT2_dt 及 costfloor/walk 变体 | framework/bpg/threshold_seller_20261123.py；walk_hazard*.py | 日程候选 | 接受阈值 posterior 随公开历史更新，部分变体加 costfloor/hazard | 阈值模型下评估候选日程并重规划
LLM-led / ladder | bpgLLM_led；相关入口见 threshold 注册表 | framework/bpg/{llm_led_20261123,ladder_20261123}.py | LLM 决策或限定阶梯动作 | 读取阈值/公开证据，具体状态依实现 | LLM/阶梯选择；不能一概称为数值响应搜索
Z3 / F3 控制器 | bpgCZ3 / bpgCF3 | framework/bpg/{concession_controller_20261124,concession_v3_20261125}.py | 时间曲线、反馈、边界与风险规则 | threshold belief、reader、成本 prior、walk risk | 规则控制器；不是上述自由多候选响应优化的等价实现
OS baseline | opponent_simulation | Simple_Env/buyer/opponent_simulation.py；Arena paper_aligned_opponent_simulation.py | LLM 多候选及假想对手回复 | 每轮从历史重模拟；通常没有持久数值 posterior | 按模拟结果选候选；计算与 token 成本需单列
ASTRA price | 见 Simple_Env/buyer/astra_price.py 的 ASTRA_VARIANTS | astra_price.py::ASTRAPriceBuyer | LLM/数值候选报价与 TS/SIIO 模拟、自评 | 当前对话估计 seller minimum；BPG-belief 子类另换 B | 接受可能性与 self-assessment 加权排名，不是通用 scipy 优化器
AP bounded online | uniform_online 及 information experiment configs | framework/ap_belief_adaptive_20261111.py；ap_information_ablation_20261119.py | OG/slow/fast/meet-ask/hold/分位数路径；共享候选库 | cost×rate×行为类型网格，根据最近公开交互似然更新 | 预期任务收益、fallback 与干预阈值；部分诊断只改变第一步
AP universal | AgenticPay_Env/buyer/variants.py 中 framework 系列 | AgenticPay_Env/buyer/universal_framework.py；framework/engine.py | 价格/接受/任务适配候选 | 通用 belief 加 AP 特定响应状态；含多种历史分支 | 共享 planner 与 adapter fallback，必须按 variant 精确判读
Arena numeric / OS+BPG | bpg、bpg_transfer、os_bpg 等入口 | NegotiationArena/arena_integration/{bpg_arena,belief}.py | 数值 BPG 或 OS 生成候选 | 相应 belief/response 模型；R/S 记忆条件分开 | BPG 数值评分或对 OS 候选重排
Arena decision-calibrated | framework、framework_v2…v8 等，见 runner 注册 | NegotiationArena/arena_integration/decision_calibrated_agent.py | exploit/safe/probe/reciprocal/fallback 候选 | 保留值/资源偏好及行为因素；多种可靠性门控更新 | 预期效用、反报价延续、风险和信息价值；Brier/NLL 记录不等于在线再训练
CaSiNo BUP | belief_usable_planner 等，见 CaSiNo factory | CaSiNo_Env/buyer/belief_usable_planner/*.py | 资源分配组合/ratio 候选 | issue 偏好信念随可见交互更新 | RatioCandidatePlanner，可选 LLMFinalChooser，再锁定表达
ANL | anl2024/anl2025 runner 的 variants | ANL_Env/belief_planner_anl/*；framework/anl_*.py | bid/utility 候选 | 对手偏好、保留值与继续谈判估计 | 期望收益/continuation 规划；无自然语言 G
Marketplace | BPG v0/v1 等，见 marketplace runner | framework/marketplace/{bpg_v0,bpg_v1_nocost,action_envelopes_20261116}.py | inquire/propose/pay 等工具动作及平台菜单 | 当前菜单、历史响应和任务状态；no-cost 版本不构建成本 posterior | 工具动作与可行方案选择，不能套用单商品报价网格定义
多方 Deliberation（归档） | belief_planner_generator、v2、v3、auto | supplementary/LLM_Deliberation_integration/framework/* | 枚举议题方案→top-k，V2/V3 联盟/否决候选 | option logits、threshold、flexibility；从公开 propose/support/oppose 更新 | 自身收益+联盟接受+信息项；V3 对否决安全和支持缺口重排
Agora 适配 | og_ab / og / bpg | tools/run_agorabench_bpg_20261124.py | og 固定曲线；bpg 复用 AP uniform_online | AP 的公开历史在线模型 | 本地决策锁定后借 Agora 消息格式表达；不是新的独立 response family
Frontier smoke | direct / bpg，见 run_frontier_smoke_20261128.py | framework/bpg/frontier_smoke_20261128.py | 模型直接产出结构化 B/P/G，受短上下文与调用上限约束 | LLM 形成当前局信念，不读取外部 elicited prior | LLM Plan；不能由固定状态 smoke 推断完整对局收益

35. 表中的机制族存在继承和复用关系；“数量”随是否合并 variant 而变，不宣称互相独立的算法数。
36. 简单 direct/CoT/OG/Boulware 没有完整的显式候选—响应—择优链，作为对照而非硬归入该范式。
37. 旧 full_framework 并不自动等于现在 L3，也不等于 Z3；同名 B/P/G 在不同阶段含义不同。
38. F3 是 public-fit 控制器路线；bpgF_dt_reader_cal 的字母 F 不应被误读为 F3。
39. L3 的 SellerResponseModel.fit/load 和 belief.update 分离：离线拟合参数，在线更新隐变量分布。
40. 在线 LLM 响应预测会随历史变化，但通常不在当前对局里更新模型权重。
41. Bayesian posterior 的 likelihood 规则可能是手工给定；数值贝叶斯形式不保证统计模型正确。
42. 固定 schedule 库仍允许每轮换最优路径，但库之外的策略无法被发现。
43. 共享候选库的消融才能隔离响应信息影响；若 belief 同时改候选与评分，差异是联合效应。
44. 旧 frozen/no-action 开关必须看具体读写链，不可只按名字称“移除了 B”。

信息边界、动作后处理与监管器
45. framework/bpg/dialogue.py::episode_from_simple_history(..., hide_truth=True)，当前源码约 167–177 行。
46. hide_truth 做场景浅拷贝，并将 sc['seller_cost']=None，再构造 Episode；作用范围是这个适配入口。
47. 同文件 _episode_from_simple 仍支持保留 truth，供离线数据/评价；Episode.seller_reservation 字段因此存在。
48. Simple_Env/buyer/bpg_buyer.py 的实时调用使用隐藏 truth 的路径；不因此推断全仓买家隔离正确。
49. framework/bpg/dialogue.py::public_talk，约 28 行开始：先 strip_private_reasoning，再提取 Talk 区段。
50. public_talk 主要截取 Talk 到 Action 前；无匹配时剔除 Action 行并返回剩余可见文字。
51. framework/private_reasoning.py 保存具体 Thought/<think> 清理实现，需与所有调用点一起审阅。
52. bpg_online_buyer.py::public_state 使用字段白名单，仅公开商品、预算、参考价、轮数和净化历史。
53. 这些是局部 API 边界；历史 agent 的 scenario 对象仍可能携带真值，必须继续跟踪读取位置。
54. 历史 RLVRBuyer._typed_formal_offer_accept_plan 存在真实成本读取，见共享 RLVR 大文件约 1082–1132 行。
55. 该函数以 max(1, abs(B-scenario.seller_cost)) 作收益分母，并以 reward>=0.55 判断报价吸引力。
56. 因此这一路径的接受决策可能受私有成本影响；不能把它只当作事后记录指标。
57. 此问题定位于历史 typed 分支，不据此声称最新 bpgCZ3 或 L3 存在相同泄漏；本次原样导出未修算法。
58. Universal/identifiable 的 oracle 分支是显式诊断对照，需与正常非 oracle 路径区分。
59. framework/bpg/planner.py::enforce，约 89–117 行，实际包含协议修复及策略规则。
60. 未知动作→OFFER；没有预算内 standing ask 的 ACCEPT→OFFER；OFFER 缺价取 last 或 0.6B。
61. 报价高于预算时压到 B；低于自己上次报价时抬到 last；价格最终保留两位小数。
62. 若报价达到预算内卖家 standing ask，则主动转 ACCEPT；ACCEPT 价格固定为 ask；WALK 无价格。
63. enforce 还根据行动/轮次导出 tactic；本函数没有独立的普遍 price>=0 检查，不应凭名字补写保证。
64. 价格单调性与主动接受具有策略含义；把 enforce 作为共享“中性”层会污染 without-Planner。
65. Simple_Env/seller/default.py→seller/base.py→共享 RLVR RegulatedLLMSeller；不能只看 default.py。
66. 卖家监管逻辑位于 experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py::RegulatedLLMSeller.act。
67. 当前源码约 1472–1543 行：先让 LLM 回答并 parse_action，再检查非法动作、接受和报价。
68. 非法/不支持动作被改成 SELL；缺失价/无买家报价/接受价不匹配也被改成 SELL。
69. 接受价 <= C+1e-9 被拒绝改写；OFFER 价 < C-1e-9 被改写，两个阈值并不完全相同。
70. 接受价与买家上一报价的容差为 1e-6；合格 reject/walk 不被强制变成成交。
71. 改写报价 F=max(C, seller_concession_price(scenario, round_id, max_turns))。
72. seller_concession_price 在同文件约 2056–2059 行：u=clip((r-1)/max(1,T-1),0,1)。
73. spread=max(reference_price,C)-C；F=max(C, C+spread*(0.82-0.36u))。
74. 监管器同时重新生成 Talk/Action，返回的是改写后的 parsed 与 raw，而非原始 LLM 回复。
75. 因此观测到的卖家策略是“LLM+确定性成本 guard”；响应模型可能学到 guard 的形状。
76. 真实成本用于卖家约束、评价是合理角色信息；给买家决策直接读取则是另一类边界问题。
77. SimpleEnv reward 为成交时 clip((B-P)/abs(B-C),-1,1)；分母近零另有处理；不成交为零。
78. 无效动作/预算等罚分由 episode/共享评测器决定；完整源码优于用一句收益公式替代协议。
79. 本次没有执行隐私非干预测试；上述结论为静态路径定位，附录给出全文和精确 AST 行号。

离线拟合、跨环境迁移与实验解释
80. 第 3 卷收录 public_fit_20261124.py 及 fit_public、v2/v3、fit_walk_v3 等真实训练入口。
81. F3 使用公开对话拟合控制器/响应相关参数；Z3 的 zero-fit 不等于没有手工假设或外部 prior。
82. CEM 脚本改变候选评分/策略参数，离线代理目标不天然等于真实对话环境最终得分。
83. train_universal_planner_cem、train_cem_planner、contextual CEM 的完整训练与评估逻辑均保留。
84. train_verified_belief_calibrator、train_decision_boundary_planner_v2 和事件采集脚本均全文收录。
85. 事件采集、验证标签和测试划分需联合阅读，防止把训练真值误当在线可见信息。
86. price_policy_v03 的 schema、policy_model、buyer、verifier_generator 一起收录，不只给 verifier。
87. checkpoints 的冻结源码与权重是不同对象；本次保留源码差异，不导出训练权重/大数据。
88. 第 4 卷 AP universal_framework 全文约 300 KB，先给 AST 大纲，无函数或提示词删节。
89. AP 候选生成、validate/fallback 和共享 planner 都会影响动作，不能只抽 candidates 一段。
90. AP information 消融具有共享候选、干预门槛、OG 回退等机制；freeze 不等价于删除显式 belief。
91. AP cost×rate×behavior 网格与 SimpleEnv cost posterior 不完全同构，跨环境不能只比较同名类。
92. Arena decision_calibrated_agent 全文与类/函数范围一并收录；各继承子类的 override 也保留。
93. Arena _record_response_calibration 的 Brier/NLL 是误差记录；需查更新调用才能声称参数被校准。
94. CaSiNo belief_usable_planner 实有五个实现文件加 __init__.py，共六个；本次六个全部收录。
95. CaSiNo/ANL 的 latent preference 不等于价格谈判的 seller cost；可比的是模块结构而非数值定义。
96. Deliberation 的支持/否决概率由公开行为启发式更新，不是已验证正确的联盟响应概率模型。
97. Marketplace 动作受平台状态与工具 schema 约束，不能把动作包络的合法性判断当收益规划。
98. Agora bpg 复用 AP uniform_online，og_ab 与本地 OG 的实现边界在 adapter 注释和代码中明确。
99. Agora 同时报 native 与 valid-only；后者将低于成本成交按 no-deal 计，不能合并成一个指标。
100. 当前找到的是 Agora 适配、评分与运行脚本；未发现独立训练的 MERIT 核心算法实现。
101. prompt 方法中的 ICL-AIF 或文献中的 MERIT 名称，不构成“本仓复现了完整 MERIT”的证据。
102. 外部 Agora 上游源码通过路径/固定提交加载；不假装它位于本仓自有源码中。
103. 已随 active_code 携带的 AP/Marketplace 上游代码另行标注为第三方依赖，许可证一并保留。
104. 旧快照引用的外部环境版本也在目录清单中；其完整历史上游副本不作为新的自有算法重复输出。

学长问题与 11 月 29 日消融设计
105. 问题一：强模型预先估计 prior 与手工让步策略可能主导收益，需要分别测量其贡献。
106. 问题二：强模型直接承担 B/P/G 能否在短上下文和严格预算内取得收益，应作为独立实现验证。
107. 旧 frozen_belief 仍保留初始化分布、prior、hazard 与控制器反馈，不是 without Belief。
108. 旧 no_action_signal 只关一条控制器反馈，belief 仍可读动作，不是 action-blind。
109. 旧 no_schedule 仍有 bounds/风险/接受规则；旧模板 G 仍含 tactic 话术，都不是模块删除。
110. 因而冻结/去反馈更高可提示模型错配或硬边界不良，但旧小样本不足以证明 B/P/G 无用。
111. 11 月 29 日 DESIGN_CN.md 明确是重新设计方案；本次不把它写成已完成的新实验。
112. 主组为 Full、−B observation-only、−P BG-joint、−G BP-minimal、Direct；公开输入 O 相同。
113. −B 保留原始公开历史，移除显式模型输出；LLM P 内部仍可能推断对手，不能声称完全无 belief。
114. −P 把动作与话术联合输出，测显式规划分离；不能暗中调用原 planner 给建议价。
115. −G 使用固定中性句加锁定 action，不传 tactic 条件模板；测自适应表达的作用。
116. 对 Z3，−P 同时是手工控制器→LLM 的替换；需 B→P_LLM→G 桥接组分离此混杂。
117. prior-on/off 是独立因素；统一无 elicited prior 的 Full 不等于历史 bpgCZ3 原样配置。
118. 在线/冻结 posterior × 有/无 posterior 硬边界 的 2×2 是机制诊断，不冠以 without-B。
119. 相同真实请求跨组复用卖家响应，轨迹分叉后分别采样；item+turn 不是合法的完整缓存键。
120. 报告配对收益差、成交、无效动作、调用/token、回退与基础设施错误；不能只看成交局均值。
121. Frontier 历史授权最多 24 次；设计文档记载已用 21 次，本次不新增调用或重置计数。
122. 固定状态小测只说明局部输出/协议，不能当整局胜率，更不能跨不同卖家直接排优劣。
123. 新模块实验需要代码边界验证、共享请求控制与多商品多 seed；当前导出不代替这些验证。

完整性说明
124. 每卷内给出文件路径、字节数、行数及 SHA-256；源码头严格使用用户指定格式。
125. 导出器记录源码块的字节偏移，重新读回 TXT 后逐块比对原文件字节与哈希。
126. 对 Python 文件再次解析 AST，检查所有类/函数范围位于完整块内；不做摘要式函数替换。
127. 第 2 卷沿自有 import 图收录传递依赖；其他卷也闭包展开，因此不同卷允许重复核心文件。
128. 历史同名修订版全部单独标识；完全相同的副本可由 alias 附录定位，避免误认新算法。
129. 程序化 import 图只保证静态可解析的依赖；动态外部导入、运行期路径和模型产物另列边界。
130. 为补足动态入口遗漏风险，本次也收录审计到的自有 Python/Shell 实现和测试/运行辅助代码。
131. 目录树、源码索引和注册表达式比手写方法名列表更完整，审阅时请同时使用。
132. 导出清单与验证结果保存在 docs/code_review_export/2026-12-04/，四个 TXT 目录内不另放打包文件。
133. 本次不修改谈判算法，不清理旧轨迹，不上传账号或配置秘密，不执行已有实验脚本。
134. 本报告指出的机制差异与边界问题供后续审阅验证，不将静态推断冒充实验测得的因果结论。
