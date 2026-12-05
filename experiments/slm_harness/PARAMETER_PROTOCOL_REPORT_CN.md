# AmazonHistoryPrice 参数协议调研与本轮选择

核查日期：2026-12-04（北京时间）。这是协议报告，不是实验结果。用户决定：本轮先采用项目现有 RLVR 对齐环境测试 baseline，再公平比较 A/B；其他协议作为后续稳健性研究。

## 1. 结论

AmazonHistoryPrice 是商品数据集；温度、输出长度、卖方、监管器与收益聚合不是数据集强制规定。使用相同商品不等于使用相同实验协议。既不应未经验证把所有方法改成短上下文，也不应把 RLVR 的 1.0/4000 宣称为唯一合法设置。

本轮保留 RLVR 对齐设置的理由是用户选择、历史衔接和控制变量。A/B 的效果必须在同一卖方、信息集、商品、回合、采样及评分环境下比较；多模块调用增加的计算量另行完整计量。

## 2. 论文与官方实现核查

| 工作 | 数据及对手 | 关键设置 | 可比性边界 |
|---|---|---|---|
| OG-Narrator，Findings ACL 2024 | 930 商品；买方评测对手为 gpt-3.5-turbo-1106；多种旧代开源模型 | 论文 §4.1 温度 0；官方 runner 默认 6 回合；预算系数 0.8；保留公开对话 | 不是 RLVR 的 802/128 训练测试协议。原结果允许经济上不理性的成交，收益不截成 [-1,1] |
| RLVR，arXiv:2604.09855v1 | 802 训练、128 测试；Qwen3-30B-A3B-Instruct-2507 监管卖方 | 买方 1.0、卖方 0.7；评测每响应 4000 token，6 回合、4 rollouts；完整合法历史 | 精确测试商品和训练权重还需对齐；本地 First-128 不自动等于作者 split |
| The Stackelberg Speaker，ACL 2026，附录 G | AmazonHistoryPrice；Gemini-2.5-Flash 买卖方；ReAct 卖方 | 用 800 自博弈谈判日志生成 3000 训练实例训练 Refiner；比较 ReAct/ReCon/MADeN | 属于训练方法。附录没有明确交代该谈判评测的独立测试商品数、解码上限与温度，不能自行补成 RLVR 设置 |
| TERMS-Bench，arXiv:2605.13909v2，§3.3/H | Amazon 数据派生目录为 831 商品、14 类；历史响应式随机程序对手 | 10 回合；温度 0；输出上限 16000；历史窗口 6 回合；每个 seeded episode 一次运行 | 重新构造保留价、紧迫度及 no-deal 情景；是另一环境。语言层不能改变程序决定的价格、接受或退出 |

原始资料：[OG 论文](https://aclanthology.org/2024.findings-acl.213.pdf)、[RLVR](https://arxiv.org/html/2604.09855v1)、[Stackelberg Speaker](https://aclanthology.org/2026.acl-long.250.pdf)、[TERMS-Bench](https://arxiv.org/html/2605.13909v2)。以上是本次确认使用该数据的代表性工作，不声称穷尽全部相关论文。

### OG-Narrator：论文、发布代码、本地移植要分开

官方仓库锁定 commit `834ad9066d0627f0332504d5fa6d236706f2402b`。

- [`api_setting.py`](https://github.com/TianXiaSJTU/AmazonPriceHistory/blob/834ad9066d0627f0332504d5fa6d236706f2402b/api_setting.py)：普通本地 vLLM 调用默认温度 0、300 token；普通 OpenAI 调用没有在该包装层统一指定输出上限。
- [`BuyerAgent.py`](https://github.com/TianXiaSJTU/AmazonPriceHistory/blob/834ad9066d0627f0332504d5fa6d236706f2402b/BuyerAgent.py)：OG 调用 Narrator 时显式指定温度 0.3，与论文“所有温度 0”的表述存在差异。
- [`utils/ActionNarrator.py`](https://github.com/TianXiaSJTU/AmazonPriceHistory/blob/834ad9066d0627f0332504d5fa6d236706f2402b/utils/ActionNarrator.py)：默认上限 500，传入完整累积 Talk/Action；其 GPT 分支还硬编码了 gpt-3.5-turbo-1106。因此不能把所有分支视为任意模型可替换的完全相同实现。
- [`product.py`](https://github.com/TianXiaSJTU/AmazonPriceHistory/blob/834ad9066d0627f0332504d5fa6d236706f2402b/product.py)：挂牌价实际取 max(highest_price, list_price)，成本取 lowest_price；不是把原始 list_price 字段直接作为挂牌价。原论文文字简写为历史最高价。
- [`session.py`](https://github.com/TianXiaSJTU/AmazonPriceHistory/blob/834ad9066d0627f0332504d5fa6d236706f2402b/session.py) 与 `utils/Strategy.py`：默认 6 回合，从 0.5B 到 B 线性出价；OG 记忆历史卖方报价并比较最优报价。不能用只有线性公式相同就声称严格复现全部细节。

本地 `Simple_Env/buyer/classical_baselines.py` 的旧 OG 移植内部实际使用 **温度 0.7、160 token**，构造器没有应用入口传来的温度和 token 参数；另有最后一轮接受与解析回退规则。因此旧 config 中的 1.0/4000 不能证明 OG 内部实际如此。历史结果仍是相应版本的有效数据，但新的统一参数 OG 必须另命名、另跑，不能覆盖旧结果。

## 3. 哪些差异最影响我们的结论

1. **卖方与守卫改变策略收益。** 原 OG 环境的卖方可能接受低于成本的价格；监管环境会改写该输出。高收益可能来自策略，也可能来自对手犯错。不能跨环境直接排列 reward 大小。
2. **评分改变排序。** OG 的 SNP 是归一化收益之和，且有效对局口径与 RLVR 不同。RLVR 对违规、超预算的惩罚不能被买方修复器悄悄抹掉。必须明确区分原生无修复 prompt baseline、带修复的旧方法和代码控制合法动作的 Harness。
3. **信息删减改变任务。** 去商品描述、截断早期话术会影响理解和对手建模；短上下文只能作为独立条件。TERMS 使用历史窗口不证明窗口对我们无影响。
4. **输出上限是上限而非实际用量。** 4000 不代表每次生成 4000。普通短句 Narrator 可自然提前结束；推理、候选模拟更容易被 160/300/500 截断。必须记录 finish_reason 和实际 token。
5. **重复调用不是公平预算。** A 每回合一次话术调用，B 多次候选/信念/话术调用，OS 多候选多模拟。主表可比较方法能力，但必须同时给出调用量、token 和时间，后续再做等预算条件。

## 4. 本轮冻结的主协议

| 项 | 本轮设置 |
|---|---|
| 环境 | 项目现有 RLVR regulated seller 与原 reward，不宣称完整复现作者私有实现 |
| 商品 | 开发先使用已固定的 78 个 dev 商品的嵌套子集；测试保持 First-128，4 rollouts；结构选择不用测试收益 |
| 公开信息 | 完整标题、描述、features、公开 Talk/Action 历史；隐藏对方 Thought/成本；各方可保留自己的推理 |
| 回合 | 6 个买方回合；预算与成本直接读冻结场景 |
| 模型 | Qwen3.5-9B non-thinking 与 Qwen3-30B-A3B-Instruct-2507；专属 30B 卖方 |
| 对外生成 | 买方温度 1.0，卖方 0.7，top_p=1，每响应最多 4000 |
| 内部调用 | B/P JSON 默认温度 0；候选提议 1.0；原 OS 模拟保留 0.2。上限统一放宽到 4000，实际输出按 schema 保持简洁；全部计量 |
| 主方法对照 | 原 RLVR untrained 无修复 prompt、Direct/CoT 无修复、统一参数 OG、Boulware、原 OS-5 移植；再比较 A 曲线族与 B 候选/在线响应/规划族 |
| A/B 话术 | 共享完整公开状态、同一受控 Narrator、同一生成温度/上限和一致的动作合法性定义 |
| 首批顺序 | baseline smoke → baseline dev16 → A/B smoke → A/B dev16；通过完整性核验再扩大，不直接展开万局矩阵 |
| 失败处理 | 基础设施失败单列，不算收益 0；输出截断单列。超预算/格式错误按环境记分，不能当基础设施失败筛掉 |

这里的 baseline 分两类：原论文 prompt 无修复版本用于测模型本身；旧 OS 的 validator 明确保留并标注；本轮 CoT 使用无修复版本。A/B 核心公平性使用统一 Narrator 和合法动作域。统一参数 OG 是 OG 方法在本项目协议下的适配，不是 2024 原始分数复现。

## 5. 实时与每小时监控口径

- 每分钟采集 GPU 型号、显存、利用率、专属进程和当前 stage/job；每小时生成北京时间报告，全部完成或异常停机时另生成报告。
- reward：已完成对局平均环境 reward；deal rate：成交数 / 已完成对局；同时报告完成数、计划数、基础设施失败数。
- **卖方亏本成交率：最终成交价 < 隐藏成本的成交数 / 成交数**；无成交时为 N/A。另报告亏本成交数 / 已完成对局，避免分母含混。
- 监管环境的最终亏本成交率应为 0。这只是守卫有效性，不足以证明模型不会亏本；同步记录 **守卫前卖方亏本接受提议率**（亏本 accept / 原始 accept）与亏本报价、守卫改写率。
- 部分进度表标为 provisional；比较时展示共同完成商品×rollout 的配对结果，避免不同商品难度造成伪排名。不同买方、persona、stage 分表。
- 不把历史数据混入实时主表；仅在模型/数据/实际采样/prompt/guard/解析器核查一致时复用。

## 6. 后续协议扩展

结构冻结后，可对 Direct、OG、A*、B* 分别增加温度 0、输出上限缩减及历史压缩的单因素检查。TERMS 的程序对手可作为信念与规划诊断辅场，不能替代对真实 LLM 卖方的话术效果评测。Stackelberg 的训练 Refiner 适合作为后续训练方法参照，不列作零训练 baseline。

当前 First-128 仍可作为用户确认未训练过的固定测试基准；说明重复评测历史和类别覆盖即可，不能据“重复评测”直接判为无效，也不能据“未训练”声称是从未用于开发决策的全新测试。

## 7. 执行清单与监控限制

首批队列为 baseline_smoke 48、baseline_dev16 384、ab_smoke 96、ab_dev16 768，共 1296 个逻辑对局；smoke 是 dev16 子集，相同请求复用缓存，不能把重复 smoke 算成额外独立样本。A 为 6 条 x0×β 曲线；B 为结构/SLM/混合候选、语义变化、6 步 continuation、冻结响应模型共 6 臂。本批不是所有架构的最终上限结论；A 的有界反馈和更多 B 组合在首批结果后继续探索。

本轮运行入口 `python -m experiments.slm_harness.campaign --config experiments/slm_harness/configs/rlvr_full_20261204.json --out runs/slm_harness/rlvr_20261204`。停止派发可在输出目录创建 `STOP`，在途对局结束后停止，正常最终退出会验证 PID/start time 后释放专属服务。

当前已提供工具没有创建定时聊天消息的能力。服务器端 `monitor.py --watch` 每分钟更新 `monitor/latest.md` 与 JSON，每小时保存独立报告；这不等于已经配置成功的聊天推送。监控不发邮件、不调用前沿模型、不占用此前 24 次订阅小测额度。

## 2026-12-04 输出上限处理修正

原调度器将任意一次 `finish_reason=length` 设为全队列停机条件，导致 13:50 在 219 局后提前停止。现按用户要求修正：保持输出上限 4000，使用服务器实际返回的截断文本，沿用各方法已有解析、校验和评分；不因为触顶追加预算或重试。内容为空但结束原因为 length 也属于模型输出结果，而不是基础设施故障；其他空响应仍报错。各方法原有 fallback 保持不变。

每局新增 `output_budget` 明细，监控和前端分别报告截断调用数与受影响完整对局数。这些对局保留在主统计中，不通过删除差结果改善指标。基础设施故障、卖家亏本不变量和用户 STOP 仍可停止实验，并记录具体原因。28 项回归测试通过，其中实际执行调度器验证了触顶后继续派发、真实错误仍停止。

已有 219 局和请求缓存保留，原 manifest、触发记录及旧源码保存在 `runs/slm_harness/rlvr_20261204/audit_truncation_fix_20261204/`；新 manifest 仅更新本次修改源码的哈希，配置、样本、种子、输出预算与既有分数不变。

恢复监督器 `tools/resume_rlvr_campaign.py` 等待 GPU 0、2、3 均空闲后启动专属服务并从缺失任务续跑；等待期间不占用 GPU、不连接其他服务。看板区分“等待空闲 GPU”和“正在运行”，也支持用输出目录的 STOP 文件取消等待。
