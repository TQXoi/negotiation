# BPG 组件消融与前沿模型小测

日期：2026-11-28（北京时间）。这是对已有框架认知报告的后续实验，不替代历史主表。

## 研究问题与可检验结论

1. Z3 的效果究竟来自 belief 更新，还是强模型预先给出的成本估计、手工让步曲线及风险规则？固定其余部分，逐项移除，并首先做 cost prior × 时间曲线的 2×2 实验。
2. 去掉外部 prior 与数值控制器后，让同一个前沿模型分别完成 Belief、Planner、Generator，能否改善决策？必须对照同模型直接决策，才能排除仅仅更换强模型带来的收益。

这里的“无 prior”指不读取外部 elicited cost prior，不表示模型没有预训练知识，也不表示原 Z3 的潜变量分布没有初始化。纯 LLM BPG 是三阶段语言模型推断，不是原 Z3 数值 Bayesian posterior 与规则控制器的同一实现。

## 组件干预

所有新配置独立注册，原 bpgCZ3、历史模型及结果文件均未改动。

| 配置 | 精确定义 |
|---|---|
| z3_full | 原 Z3 的完整组件，用于复现与对照 |
| z3_no_prior | 不加载成本 prior；同时移除成本对开价、边界 floor、hazard 特征三处影响；默认开价仍为 0.37B |
| z3_no_schedule | 将随轮数增长的 skeleton 换为固定开价锚点；其余反馈仍可让步，不能称为“完全无手工策略” |
| z3_no_prior_no_schedule | 同时移除以上两项，检验交互效应 |
| z3_no_language | 关闭语言 reader 的调用与信号 |
| z3_no_action_signal | 去掉价格动作变化的直接让步信号；belief 仍可观察动作 |
| z3_frozen_belief | 不用对局回复更新 posterior；时间与上一报价仍进入固定风险特征；其他反馈保留 |
| z3_no_risk | 关闭 risk 信号、walk cap 及依赖风险的 early accept，属于一组相关风险机制的联合消融 |
| z3_no_early_accept | 仅关闭提前接受机制 |
| z3_no_min_step | 关闭每轮最小上涨幅度 |
| z3_no_belief_bounds | 关闭 posterior 分位数与成本 floor 形成的价格边界；预算、单调性及其他风险规则仍保留 |
| z3_no_terminal_accept | 关闭最后轮无条件接受预算内 standing ask；一般协议转换仍可接受 |
| z3_template_generator | 数值决策不变，以已有固定模板替代 LLM 生成公开话术 |
| z3_skeleton_only | 移除语言、动作反馈、posterior 更新、风险、提前接受、最小步长和 belief bounds；保留开价 prior、时间曲线、末轮接受及协议限制 |
| og_narrator_v2 | 现有 OG 对照，与新组件共用本次运行条件 |

正式评估的主要指标应为每个商品的平均归一化 reward、成交率、成交条件下的收益、轮数、invalid/overbudget、模型调用与 token。固定状态的报价变化只证明干预确实影响决策，不能作为反事实收益。成本与时间曲线的交互项定义为 R(full) − R(no_prior) − R(no_schedule) + R(no_both)。

## 本轮评估范围

### 离线检查

新增与原有相关测试共 22 项通过，涵盖原 Z3 决策一致性、所有 prior 路径移除、字段白名单、卖家 Thought 隔离、非法价格拒绝、持久化调用上限及失败后停止。另对五个历史状态重放 14 个组件配置，共 70 次决策；full 配置与保存的原始 Z3 动作、价格全部一致。语言 reader 使用历史已保存输出，无新模型调用。

### 整局组件 pilot

使用本项目独立启动的 Qwen3-30B-A3B-Instruct-2507，GPU 3，端口 8068，独立 PID 与日志；完成后关闭自己的服务并释放锁。没有向其他人的 Qwen3.5-9B 发送生成请求，早期只读取过其模型列表。

预先固定测试集前 4 个商品，每个配置 1 个 rollout，neutral / unyielding 两种 persona，共 15×4×2=120 局；最多 6 轮。买家温度 1.0，卖家 0.7，seed=20260929，并发 8。本次卖家最大输出 1024 tokens，历史主表是 4000；本次各组共用相同设置，不与历史主表直接拼接。商品均来自 automotive，样本很小，没有显著性结论。相同全局 seed 不保证不同动作轨迹有逐次配对的相同随机噪声。

### 前沿模型固定状态 smoke

通过本机登录的 ChatGPT 账户，以 `gpt-6.1-sol`、low reasoning 请求。B、P、G 各一次独立调用；direct 每状态一次。B 接收公开证据，P 接收同一公开状态与 B 的输出，G 接收公开状态与所选 plan。没有将源代码、历史研究对话、成本 prior、未来对话或卖家私有字段放入上下文。每段话术至多保留 360 字符，产品说明和特征也有固定上限，保留全部动作和价格。

选择 neutral 与 unyielding 日志中按 item_id/rollout 排序、具备第 5 轮的首条轨迹；neutral 的第 1、3、5 轮及 unyielding 的第 3、5 轮，共五个不同公开状态。都属于 automotive_0001，属于按对话长度筛选的窄样本。第 1 轮公开信息相同，因此只评估一次。每个动作是对已有历史的独立决策，不能串成一条新对局。

共 20 次成功推理，另有 1 次 CLI 配置校验失败，合计占用 21/24 个尝试名额。初次失败发生在请求发出前，错误是内置 provider 不允许覆盖；检查空事件日志后更名为独立 provider、保留官方登录认证并关闭请求和流重试。没有清零计数，也没有替换模型。CLI 提示本地缺少 gpt-6.1-sol 元数据、使用 fallback metadata；请求 model 字段仍为指定模型，事件未提供独立的返回 model 字段。保留全部配置、提示词、输出、usage 和事件以供审计。

每次请求的实验 prompt 硬上限为 12,000 UTF-8 bytes，独立临时目录、无会话续接、自定义简短系统指令，禁用工具、插件、技能发现等。CLI 还会附加少量运行上下文，因此另检查实际 input tokens；超过 8,000 input / 4,000 output tokens 则停止后续调用。这个检查是生成后的审计，不是服务端输出硬限额；每次客户端超时 120 秒，超时立即终止并停止后续实验。订阅接口不能保证已发送请求的服务端即时取消。

[官方订阅接口限制](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)不支持 `max_output_tokens`；用户据此将本轮授权改为订阅额度最多 24 次。费用只报告 [gpt-6.1-sol 官方 API 价格](https://developers.openai.com/api/docs/models/gpt-6.1-sol)的等值估算，不当作实际美元账单。provider 认证与重试配置见[官方认证](https://learn.chatgpt.com/docs/auth)和[配置参考](https://learn.chatgpt.com/docs/config-file/config-reference)。

此外使用独立 30B 卖家，对已保存的前沿模型 OFFER 做一次即时回应探测。不会增加订阅调用，也不会把未继续的状态计作整局 no-deal。卖家的原始输出及环境修正同时记录。

## 后续正式验证

先检查本次 pilot 的格式错误、fallback、完整率与各项干预是否生效。然后在固定 128 商品、多个 rollout 上验证四组 factorial 和关键组件，按商品配对、对商品 bootstrap，报告区间及收益分解。prior 影响必须同时审计开价、边界、hazard，不能只改一条路径。

前沿模型的完整对局测试需要新的调用预算：一条最长六轮 BPG 对局最多 18 次，加同模型 direct 最多 6 次，已经占满 24 次。本轮剩余 3 个名额不适合宣称完成一对完整对照，因此未用完额度。正式比较还需预算匹配的 direct/self-refine 对照，以区分结构收益与多三倍调用带来的收益。

## 入口与证据

- 组件实现：`framework/bpg/component_ablation_20261128.py`
- SimpleEnv 注册：`Simple_Env/buyer/component_ablation_20261128.py`
- 独立服务与 pilot：`tools/launch_component_pilot_20261128.py`
- 离线重放：`tools/replay_component_ablation_20261128.py`
- 前沿调用与 buyer：`framework/bpg/frontier_smoke_20261128.py`
- 小测：`tools/run_frontier_smoke_20261128.py`（默认只打印计划，`--execute` 才使用额度）
- 即时回应：`tools/probe_frontier_seller_20261128.py`
- 测试：`tests/test_frontier_components_20261128.py`
- 原始结果：`runs/component_ablation_20261128/`、`runs/frontier_smoke_20261128/`

不要删除 ledger 或创建新目录来继续同一授权的小测。重新运行默认跳过已完成决策，失败状态停止；本次所有尝试仍受同一计数约束。
