# Marketplace：询问成本消融与冻结跨域验证

状态：needs_attention；北京时间：2026-11-14T03:42:38.996080+08:00。

## 诊断与有限计划

恢复 r0 已在官方买方输出连续三次达到 1800 token 上限后停止，不能按低效用计分；卖方此前已能正常回复。新 r1 对所有方法、卖方与 reader 统一使用 4096 token 上限和简短 JSON 格式提示，并保存解析前每次 HTTP completion（不含请求头）。尚未证明能解决截断；先复验故障 seed。此前结果不并入新控制组。
旧 pilot_r1 在第二个 seed 的卖方结构化输出连续解析失败后中断，后续消融和 contractors 均未开始。首个 seed 的官方/固定询问/BPG 平均效用为 21.14/21.26/7.79，满足需求为 3/3、3/3、2/3。仅 1 seed、3 客户，不能视为完整对比。原现场和所有冻结源文件保留。本轮沿用 v1_nocost：只去掉 v0 规划中的 0.02×客户价值这一人工询问成本，其余 belief 假设、reader、消息模板、动作预算均不变。
动机来自代码级诊断：五个未知条件按 0.5 独立相乘，满足概率为 0.03125。对参考总价 36.47 的示例，即使没有已有方案，v0 的询问净收益仍为 -0.319，可能直接放弃。v1 消除此停止原因；并不保证预测或收益一定更好。
开发消融用 mexican_3_9 与 2026111311/12/13 三个新 seed；统一增加已用预算和被拦截消息反馈后，重新运行 official、fixed_batch、bpg_v0、bpg_nocost 四组，共 36 个客户任务。原 pilot_r1 保留作诊断，不能替代这轮重新对齐的控制组。三客户规模只做诊断，不做显著性结论。
预定扩展门槛：v1 的总效用和需求满足数均不低于 official 与 fixed_batch，且运行通过审计、无失败 LLM 调用。未通过则保留结果并结束本轮有限实验。门槛不是统计优越性或等效性证据。
通过后冻结迁移到官方 contractors/contractors_10_30：10 客户、30 商家，official / fixed_batch / bpg_nocost × 3 新 seed（2026111321/22/23），90 个客户任务。保持原配置、最多 3 个联系商家；不看测试分数再调整版本。
恢复措施：全部方法的卖方共用格式提示，要求无效分支为 null；仅丢弃未选择分支的占位对象，真正空的有效订单仍拒绝。4 项 schema 测试通过，真实模型修复效果尚需复验。原日志没有保存失败原始响应，不能确认错误究竟位于被选中还是未选中分支。先以出错 seed 2026111302 做官方基线回归（3 客户）；通过后才运行四组对齐开发比较。本队列最多新增 129 个客户任务；失败/负结果不按收益重跑。等待空闲 GPU 最多 24 小时，每个市场运行最多 30 分钟。仅使用空闲 GPU，排除 GPU4。

## 信息与比较限制

每个完成或中断的市场保存 diagnosis.json：逐客户效用、需求满足、是否零询问退出、预算拦截、最后候选及公开 belief；同时统计包括解析重试在内的原始 token、截断次数和调用类型。下一版只根据开发场景轨迹提出，跨域结果不用于反复调参。
全部运行不读取离线训练 prior；概率/价格不确定性仍是人工假设。搜索仅取公开字段、reader 仅取收到的消息。价格协商不是本次任务；保留上游定价规则与评分。统一修复提案计数器、采用同步回复调度，不称原论文异步结果复现。
相同交互上限不等于相同实际推理开销，保留 buyer/seller/reader token 日志。v1 胜过 official 也不自动说明动态 belief 优于简单批量询问，必须同时看 fixed_batch。

| 阶段/方法 | 完整市场 | 客户任务 | 平均效用 | 满足需求 | 购买 | LLM 失败 |
|---|---:|---:|---:|---:|---:|---:|
| 原冻结小场景/bpg | 1 | 3 | 7.790 | 2 | 2 | 0 |
| 原冻结小场景/official | 1 | 3 | 21.143 | 3 | 3 | 0 |
| 原冻结小场景/fixed_batch | 1 | 3 | 21.260 | 3 | 3 | 0 |
| 格式回归/official | 1 | 3 | 21.260 | 3 | 3 | 0 |
| 成本消融/bpg_v0 | 3 | 9 | 7.790 | 6 | 6 | 0 |
| 成本消融/bpg_nocost | 3 | 9 | 21.260 | 9 | 9 | 0 |
| 成本消融/fixed_batch | 3 | 9 | 21.260 | 9 | 9 | 0 |
| 成本消融/official | 3 | 9 | 21.232 | 9 | 9 | 0 |
| 服务领域迁移/official | 1 | 10 | 503.436 | 9 | 9 | 0 |
| 服务领域迁移/bpg_nocost | 1 | 10 | 609.983 | 9 | 9 | 0 |
| 服务领域迁移/fixed_batch | 1 | 10 | 609.983 | 9 | 9 | 0 |

## development_analysis

```json
{
  "official": {
    "mean_delta": 0.027777777777777776,
    "paired_episodes": 9,
    "per_customer_mean_delta": {
      "customer_0001": 0.08333333333333333,
      "customer_0002": 0.0,
      "customer_0003": 0.0
    },
    "needs_met_delta": 0,
    "caveat": "Descriptive; small, shared market fixture. No statistical superiority claim."
  },
  "fixed_batch": {
    "mean_delta": 0.0,
    "paired_episodes": 9,
    "per_customer_mean_delta": {
      "customer_0001": 0.0,
      "customer_0002": 0.0,
      "customer_0003": 0.0
    },
    "needs_met_delta": 0,
    "caveat": "Descriptive; small, shared market fixture. No statistical superiority claim."
  },
  "bpg_v0": {
    "mean_delta": 13.47,
    "paired_episodes": 9,
    "per_customer_mean_delta": {
      "customer_0001": 0.0,
      "customer_0002": 0.34999999999999964,
      "customer_0003": 40.06
    },
    "needs_met_delta": 3,
    "caveat": "Descriptive; small, shared market fixture. No statistical superiority claim."
  }
}
```

## gate

```json
{
  "passed": true,
  "primary_variant": "bpg_nocost",
  "comparisons": {
    "official": {
      "mean_delta": 0.027777777777777776,
      "paired_episodes": 9,
      "per_customer_mean_delta": {
        "customer_0001": 0.08333333333333333,
        "customer_0002": 0.0,
        "customer_0003": 0.0
      },
      "needs_met_delta": 0,
      "caveat": "Descriptive; small, shared market fixture. No statistical superiority claim."
    },
    "fixed_batch": {
      "mean_delta": 0.0,
      "paired_episodes": 9,
      "per_customer_mean_delta": {
        "customer_0001": 0.0,
        "customer_0002": 0.0,
        "customer_0003": 0.0
      },
      "needs_met_delta": 0,
      "caveat": "Descriptive; small, shared market fixture. No statistical superiority claim."
    },
    "bpg_v0": {
      "mean_delta": 13.47,
      "paired_episodes": 9,
      "per_customer_mean_delta": {
        "customer_0001": 0.0,
        "customer_0002": 0.34999999999999964,
        "customer_0003": 40.06
      },
      "needs_met_delta": 3,
      "caveat": "Descriptive; small, shared market fixture. No statistical superiority claim."
    }
  }
}
```

原始记录与版本快照：/work5/qixint/negotiation_final/runs/magentic_migration_20261113/recovery_20261114_r1

```json
{
  "error": "Traceback (most recent call last):\n  File \"/work5/qixint/negotiation_final/tools/marketplace/recover_20261114_r1.py\", line 192, in main\n    run_one('transfer',arm,seed,'contractors/contractors_10_30')\n  File \"/work5/qixint/negotiation_final/tools/marketplace/recover_20261114_r1.py\", line 126, in run_one\n    assert rc==0,str(dest)\n           ^^^^^\nAssertionError: /work5/qixint/negotiation_final/runs/magentic_migration_20261113/recovery_20261114_r1/transfer/official_2026111322\n"
}
```
