# SLM Harness 实验跑场

这是第一步结构探索的独立入口：**SimpleEnv 主场 + CaSiNo 多议题结构检查**。默认运行 synthetic mock；只有显式指定 `--backend live` 并提供本项目独立服务 manifest，才会发起本地模型调用。不会调用云端账户，不会自动下载权重或接入别人的 9B。

新增模型入口见 [模型配置指南](MODEL_SETUP_CN.md)：Qwen3.5-9B 权重已下载，GPT-6.1-Sol 当前账户已完成连通检查；DeepSeek 暂不准备。

**本轮按用户指定采用 RLVR 设置：完整公开上下文、买方 1.0、卖方 0.7、响应上限 4000。新入口为 `campaign.py`（baseline 先行）和 `formal.py`；旧 compact runner 不用于本轮主表。参见 [参数协议报告](PARAMETER_PROTOCOL_REPORT_CN.md)。**

本轮配置：`configs/rlvr_full_20261204.json`；实时监控：`runs/slm_harness/rlvr_20261204/monitor/latest.md`。`monitor.py --watch` 每分钟采集、每小时保存报告，不调用 LLM，也不自动向聊天发送消息。

最新排期以 [零先验 A/B 两路线第一阶段计划](PHASE1_STORY_ALIGNED_PLAN_CN.md) 为准：明确模型、显卡分配、baseline 复用、嵌套数据集及代码缺口；它是研究计划，尚未执行新谈判实验。

先读 [方向评审](STORY_REVIEW_CN.md)，再读 [原始跑场配置说明](PHASE1_PLAN_CN.md)。前者解释为什么要修正 story、baseline/模型/benchmark 怎么选；后者列出每个 stage、单因素比较、样本量、预算与晋级条件。

## 本轮 RLVR 完整协议入口

- `formal.py`：完整公开状态、逐请求参数审计、原 prompt baseline、共享 Narrator 的 A/B，以及卖方守卫前后审计。
- `campaign.py`：baseline 先行、模型独立队列、不可变 manifest、失败停止；首批 1296 个逻辑对局含可缓存的 smoke 子集。
- `monitor.py`：每分钟 GPU/进度/指标采集，每小时保存报告；收益表同时给出共同完成商品的配对口径。
- `configs/rlvr_full_20261204.json`：三台专属服务、32768 上下文、4000 输出上限、固定实验与总预算。

本轮服务和队列已启动，**不要重复执行启动命令**。只读刷新报告：

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness.monitor --out runs/slm_harness/rlvr_20261204
```

GPU 查询需要能访问主机 NVIDIA 设备的执行环境；无访问权限时报告会明确记录查询失败，不据此判断 GPU 空闲。`monitor/latest.md` 与 `monitor/latest.json` 是实时快照；`report_*.md` 为启动、每小时、结束/异常报告。`audit_attempt0/` 是双模型队列启动调度修复前的审计记录，不计入正式样本。当前没有配置聊天定时推送。

## 文件怎么读、怎么改

```text
experiments/slm_harness/
├── README_CN.md                 # 本指南
├── STORY_REVIEW_CN.md            # 代码与网络证据支持的方向评审
├── PHASE1_PLAN_CN.md             # 第一阶段实验协议
├── configs/
│   ├── phase1.json              # 30B 买方 + 独立 30B 卖方
│   └── phase1_4b_engineering.json# 4B 工程对照 + 30B 卖方
├── core.py                      # 公共状态、动作、候选、响应后验与 continuation 估值
├── agent.py                     # Arm 因素表、B/P/G 组合、旧 Z3 参考 adapter
├── prompts.py                   # 全部提示词
├── transport.py                 # localhost 客户端、请求缓存、SQLite 预算预占
├── runner.py                    # paired jobs、隐私边界、续跑、错误停止
├── data.py                      # 嵌套开发子集、不可变 manifest 与源码哈希
├── metrics.py                   # 配对商品 bootstrap、收益与校准统计
├── replay.py                    # 同一已执行动作上的 next-response 校准
├── casino.py                    # 64 分配公共候选、多议题 buyer/seller adapter
├── serve.py                     # 独立 vLLM 服务生命周期与 GPU 占用检查
├── mock.py                      # 合成回包，仅工程检查
├── __main__.py                  # CLI
├── tests/test_arena.py           # 隐私、协议、预算、并发、校准时序等检查
└── evidence/                    # 数据/硬件/输入文档指纹、验证记录
```

阅读顺序建议：`core.PublicState` → `core.Action` → `agent.ARMS` → `HarnessBuyer.decide` → `ResponseBelief.observe/score` → `runner.execute_job` → `transport.Ledger`。

- 改候选族：`core.structured_candidates/merge_proposals`。候选函数不接收 posterior，避免 B 消融偷偷改变可用动作。
- 改对手模型：`ResponseBelief.per_particle/observe`。保证四种结果概率归一，标清额外假设。
- 改规划：`ResponseBelief.score` 与 `HarnessBuyer.choose`。当前是固定 continuation schedule 的 rollout，不是最优 POMDP。
- 增加因素：在 `Arm` 增字段、`ARMS` 新增明确名称、stage 配置添加该名称；不要修改旧结果的同名方法定义后继续写原输出目录。
- 改表达：`prompts.generate`、`HarnessBuyer.render/guarded_talk`。美元数字与预算关键词检查是启发式，不能保证发现所有英文拼写金额或间接泄露；结构化 action 本身由代码固定。
- 改环境：保留 typed public view；禁止把完整 scenario / raw episode 直接序列化给买方。

复用的旧源码包括 `experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py` 的环境、reward、regulated seller，以及 `framework/bpg/concession_*` 的 Z3 参考。CaSiNo 复用环境、数据和偏好启发式。本目录是仓库内跑场，**不是脱离原仓库即可运行的独立包**。

## 1. 环境与零调用检查

在仓库根目录运行。已有 research 环境通过本地导入检查；新增工具主要使用标准库和 NumPy。模型服务使用独立 vLLM 环境。

```bash
cd /work5/qixint/negotiation_final
/work5/qixint/miniconda3/envs/research/bin/python -m unittest discover -s experiments/slm_harness/tests -v
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness plan --stage architecture --backend live --out runs/slm_harness/plan_architecture
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness preflight --out runs/slm_harness/preflight
```

`plan` 只生成 manifest，不调用模型。`preflight` 只读 GPU/权重/磁盘。若在隐藏 `/dev/nvidia*` 的 sandbox 中运行，GPU 查询可能报错；不能据此判断机器没有 GPU。已保存的只读主机快照见 `evidence/hardware_20261204.json`。

## 2. 先跑合成流程

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness run --stage smoke --backend mock --out runs/slm_harness/mock_smoke
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness summarize --out runs/slm_harness/mock_smoke
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness casino --backend mock --items 2 --out runs/slm_harness/mock_casino
```

mock 结果带 `MOCK_NOT_RESEARCH` 或 `SYNTHETIC_PIPELINE_CHECK_NOT_RESEARCH` 标记。它们用于验证数据流与存档，不可写进模型效果表。

## 3. 独立服务启动（终端 A）

先确认机器调度允许使用目标卡。启动器会再次检查 GPU 2/0 是否空闲、端口是否可绑定、权重是否本地存在；不复用占用端口，不停止别人的进程。

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness serve \
  --config experiments/slm_harness/configs/phase1.json \
  --gpus 2,0 \
  --vllm-python /work5/qixint/venvs/vllm-cu124/bin/python \
  --out runs/slm_harness/services_30b
```

看到 `READY .../servers.json` 后再开始实验。服务在前台，终端 A 的 Ctrl-C 会停止它自己创建的两个服务。默认 localhost 18741 是买方、18742 是卖方；使用 GPU UUID 绑定，避免设备编号映射歧义。日志为 `buyer.log` / `seller.log`。

`servers.json` 记录 PID、进程启动标识、模型路径、vLLM 版本参与的 fingerprint；fingerprint 使用 config 内容及权重文件大小/mtime，不是完整权重内容哈希。结果中保存该 identity。严格发布复现时可额外记录下载 revision 和权重 SHA256。

若换 4B 工程配置，启动服务和运行实验两边必须都传 `phase1_4b_engineering.json`，并使用新的服务/结果目录。当前启动器仍按两张空闲 80GB 卡检查，这是默认实验安排，不是声称 4B 必须用 80GB。

## 4. 真模型 smoke 与架构筛选（终端 B）

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness run \
  --stage smoke --backend live \
  --server-manifest runs/slm_harness/services_30b/servers.json \
  --out runs/slm_harness/live_smoke_30b
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness summarize --out runs/slm_harness/live_smoke_30b
```

检查 smoke 的错误、实际 context/token、格式与 fallback、耗时及服务显存后，再执行：

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness run \
  --stage architecture --backend live \
  --server-manifest runs/slm_harness/services_30b/servers.json \
  --out runs/slm_harness/architecture_30b
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness summarize \
  --reference og_shared --out runs/slm_harness/architecture_30b
```

架构筛选为 128 局，未扣缓存的最坏总调用数 2,688；输入+输出保守预留上界 22,947,840 token，输出 cap 总和 927,744。**这是上界，不是预计实际用量。** 默认预算 4,000 calls / 26M total reservation / 2.5M output reservation。后续 response/planning 等模板超出此预算，程序在开始前拒绝；应先按筛选结果删减方法，再显式另存预算配置。

输出文件：

| 文件 | 含义 |
|---|---|
| `manifest.json` | 配置、源码指纹、固定商品、配对 jobs、因素表、最坏预算；不可变 |
| `server_identity.json` | live 时实际服务身份；mock 没有 |
| `requests.sqlite` | 请求体/原始回包/种子/预留 token/状态/耗时；包含卖方私有输入，只供本地审计 |
| `episodes/<job_id>.json` | 完整评估记录、公共 B/P/G trace、买卖方调用和卖方守卫改写统计 |
| `run_status.json` | 完成/停止、物理调用与服务报告 token |
| `summary.json` | 各方法收益、persona 分项、逻辑成本、商品聚类配对 CI、缺失/错误 |

同配置、同源码、同服务 identity 时可重复原命令续跑未完成 jobs；成功记录跳过，成功请求命中缓存。遇到已有 error 不自动重试。代码变了或换服务 PID 后应使用新目录：先保留错误记录，再建立注明原因的修正批次，不能无记录地“重跑直到成功”。方法逻辑成本包含 cache hit，物理成本由 ledger 单列；启用缓存时 episode 墙钟时间不宜直接用于跨方法速度结论，延迟比较需各方法独立新目录测量。

## 5. 共同轨迹上的响应校准

将相同的 RLVR 格式轨迹文件分别用于以下模式。`REPLAY_FILE` 是已有轨迹路径，**不是**商品 split JSONL：

```bash
REPLAY_FILE=/absolute/path/to/logged_episodes.jsonl
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness replay \
  --input "$REPLAY_FILE" --arm numeric --out runs/slm_harness/replay_numeric
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness replay \
  --input "$REPLAY_FILE" --arm frozen --out runs/slm_harness/replay_frozen
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness replay \
  --input "$REPLAY_FILE" --arm delta --backend live \
  --server-manifest runs/slm_harness/services_30b/servers.json --out runs/slm_harness/replay_delta
```

还支持 `level`、`forecast`。默认仅允许固定 78 个开发商品；输出 `skipped` 与实际事件 n。numeric/frozen 没有模型调用，其他模式会消耗买方预算。只评估已执行 offer，不输出伪造的候选反事实 reward。当前统一 horizon 为配置中的 6；别把其他 horizon 的旧轨迹混入。

## 6. CaSiNo 多议题结构检查

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness casino \
  --backend live --items 8 \
  --server-manifest runs/slm_harness/services_30b/servers.json \
  --out runs/slm_harness/casino_30b
```

5 个方法为 direct、EV、action-only、frozen、LLM chooser；后三种机制臂与 EV 共享 64 个可行 offer + accept/walk。读取既有 validation split，不下载数据。这里的 seller 是新写的紧凑 P2 JSON 接口，提供自身偏好值；不是旧长 prompt 的逐字复现。输入和偏好值隔离有测试，概率模型仍是启发式，需如实描述。

CaSiNo 生成/接受动作采用严格整数与可行性检查。seller 协议异常中止并保存错误；buyer direct 解析错误保留 `parse_error`，单列 buyer_invalid 统计，不把它当有策略意义的主动退出。

## 当前已完成与尚未执行

已完成代码、配置、源码/数据指纹、19 项单元验证和两环境合成端到端检查；原证据见 `evidence/validation.json`。新增模型准备记录见 `evidence/model_setup_20261204.json`：Qwen3.5-9B 与独立 30B 卖方均已实际加载，各通过一次短 JSON 请求，检查后已释放 GPU；GPT-6.1-Sol 当前账户也通过一次连通检查，计入原有 24 次总预算。尚未发起真实谈判对局，模型连通不代表 Harness 效果已验证。
