# 运行、修改与验证

返回 [总指南](README_CN.md)。所有命令从源码根目录执行；发布后为 `cd active_code`。

## 1. 安装与外部依赖

基本 Python 版本 >=3.10；Marketplace 上游要求 >=3.11。建议分别为基础/ANL、Marketplace 建环境；具体历史软件版本见 `validation.json`，不是所有历史实验共同的一份 lockfile。

```bash
python -m pip install -e '.[dev,train]'
python tools/maintenance/fetch_upstreams.py
```

第二条只列出固定上游，不联网。发布包已包含 AgenticPay/Marketplace 的 MIT 源码子集；若需完整 git checkout（如 Marketplace runner 要读取 commit 和数据），可在另一个空目录按清单 clone，或移开随包源码后通过脚本获取：

```bash
python tools/maintenance/fetch_upstreams.py --fetch anl-agents anl-2025-platform anl-platform-current negmas
python tools/maintenance/fetch_upstreams.py --fetch agora
```

脚本遇到已有目录会停止，不覆盖任何工作副本。按上游说明安装依赖后使用环境变量指定位置：

| 变量 | 指向 |
|---|---|
| `BPG_AGENTICPAY_ROOT` | 含 `agenticpay/` 的固定官方 snapshot |
| `BPG_ANL_ROOT` | 含 `official/anl-agents`、`official/anl-2025-platform` 等的目录 |
| `BPG_MARKETPLACE_ROOT` | 完整 Marketplace checkout，含 data 和 git 元信息 |
| `BPG_AGORA_ROOT` | 固定 AgoraBench checkout |
| `BPG_COST_PRIOR` | 与 `LLMQuantilePrior` 格式兼容的数值 JSONL |
| `NEGOTIATION_BPG_MODEL` | BPG 内部 reader/generator 使用的 model spec |
| `NEGOTIATION_BPG_CACHE` | BPG 请求缓存路径；新条件不要复用不兼容缓存 |

模型 endpoint 必须明确指向本项目获准使用的服务。历史脚本可能仍带有本机端口默认值，不代表该端口现在归本项目所有；本次整理不启动模型、不自动执行旧 launcher。

## 2. 首次运行先检查接口

```bash
python tools/simple_baselines_eval_20261126.py --help
python tools/arena_repeated_compare.py --help
python tools/agenticpay_baseline_repro.py --help
```

SimpleEnv 示例（替换三个占位变量后才会真实运行）：

```bash
export NEGOTIATION_BPG_MODEL="$BUYER_SPEC"
python tools/simple_baselines_eval_20261126.py \
  --buyer-model "$BUYER_SPEC" --seller-model "$SELLER_SPEC" \
  --buyer-variants bpgCZ3,bpgCF3,bpgF_dt_reader,og_narrator_v2 \
  --scenarios-jsonl "$SCENARIOS_JSONL" --require-scenarios-jsonl \
  --num-test-instances 2 --rollouts-per-instance 1 --concurrency 1 \
  --max-turns 6 --seed 0 --output-dir runs/my_comparison
```

这是调用形式示例，默认不开跑。实际比较还要固定 seller 条件、max tokens、temperature、重试策略、训练/测试 item 划分和调用缓存。只改 `--buyer-model` 可能没有同步 BPG 内部模型，故显式设置 `NEGOTIATION_BPG_MODEL`。

AP information wrapper 需要 `AP_ADAPTIVE_CONFIG` 和 `AP_RESPONSE_CACHE`。建议先读 `run_ap_information_20261119.py` 生成的配置结构，再选单一 task，以 `--workers 1 --limit 1 --dry-run` 检查任务筛选。不要把整批研究 controller 当成通用轻量 smoke；它们可能包含旧输出路径和服务假设。

## 3. 要修改什么，就从哪里开始

| 目标 | 首先修改 | 必须同时核对 |
|---|---|---|
| Z3 成本 prior | `assets/priors/` 或 `BPG_COST_PRIOR` | opening、walk 特征等所有消费者；训练/测试信息边界 |
| Z3/F3 belief 更新 | `threshold_seller_20261123.py`、`walk_hazard_v3_20261125.py` | B 的输出语义和控制器风险输入保持一致 |
| Z3/F3 让步策略 | `concession_controller_20261124.py`、`concession_v3_20261125.py` | F3 checkpoint 中 controller 值会覆盖默认值 |
| L3 seller model/信念 | `seller_model.py`、`belief.py` | 训练用 truth 与在线 public state 隔离 |
| L3 规划目标 | `planner.py::DecisionPlanner/default_utility` | 环境真实奖励、未成交与违法成交定义 |
| SimpleEnv G | `generator.py` 与 prompt 文件 | 禁止改变 P 选定的价格/动作，保留 consistency check |
| AP B/P/G | [AP 对照表](ENVIRONMENTS_CN.md) 中的 belief/information/narrator | install 链、角色路由、确认成交协议 |
| CaSiNo 候选 | `buyer/belief_usable_planner/planner.py` | 总物品数、己方 utility、对方 preference belief |
| ANL continuation | `framework/anl_continuation_20261104.py`、`anl_fitted_20261104.py` | 联合 center 效用、未达成协议的 continuation |
| 新 baseline | 对应环境 factory/registry + eval wrapper | 相同输入、模型、预算和协议修复 |
| 评价指标 | 环境 scorer 与汇总脚本 | 无效/失败任务分母；不要只过滤成功局 |

新方法应使用新 variant 名和新输出目录，避免同名结果混合。修改 checkpoint schema 后更新其 metadata 和加载检查。不要在公开日志里记录对手私有 truth 后又将整个日志喂给买家。

## 4. 离线验证

基础核心测试可用：

```bash
python -m pytest --import-mode=importlib -q \
  tests/test_concession_20261124.py tests/test_concession_v2_20261125.py \
  tests/test_concession_v3_20261125.py tests/test_threshold_20261123.py \
  tests/test_walk_hazard_20261124.py tests/test_frontier_components_20261128.py \
  tests/test_prompt_method_baselines_20261126.py
```

这些测试覆盖部分 B/P/G 不变量、当前 Z3 对照一致性、先验切断、合法计划、quota ledger 与 baseline 接口；它们不能验证真实 LLM 谈判效果。其他环境测试应在对应依赖环境中单独运行，尤其 Marketplace 的 OpenAI SDK 与旧 research 环境不同。

本机上层目录另有同名 `Simple_Env`；使用 `--import-mode=importlib`，并按环境拆开测试，避免收集过程提前导入错误副本。验证发布包时应从独立临时目录执行，不能让本地原目录提供缺失 import。具体已完成项、未完成项和错误原因写入 [validation.json](validation.json)。

## 5. 产物与数据的实际范围

发布包含 Z/F 家族小型拟合产物、L3 reader/cal、Arena refit 和所需默认 BPG 小产物；以 `SOURCE_MANIFEST.json` 的逐文件清单为准。`bpg_buyer.py` 仍有研究用旧 variant、persona/RL/SFT 分支定义，它们对应的大模型、LoRA 或未选择 checkpoint 不随包分发，不能宣称所有注册名开箱即用。

SimpleEnv 的完整原始场景与训练对话不在发布包，需从原工作目录提供 `--scenarios-jsonl`；核心拟合脚本还需 train802/test128 划分及训练日志。模型权重、API key、订阅账号和原始调用 trace 都不在包内。CaSiNo 已有可发布数据连同许可证保留。ANL fitted 产物和 Marketplace 完整数据/commit 信息按各 runner 要求另外提供。

## 6. 更新发布副本

在本地开发根目录修改代码后：

```bash
python tools/maintenance/build_active_bundle.py --output active_code
```

默认只创建新目录。若已有输出，请先指定另一个空目录进行对比，不会自动删掉可能被手工修改的副本。输出目录可直接放入 GitHub 仓库；不要上传 `past_code` 的原始历史调用结果、密钥或模型缓存。
