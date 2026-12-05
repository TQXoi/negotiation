# 模型准备与使用入口（2026-12-04）

本次范围为 **Qwen3.5-9B + 当前 ChatGPT 账户的 GPT-6.1-Sol**。DeepSeek 按用户后续指示暂不下载、不配置。原有 30B 权重继续作为独立卖方。

## First-128 的定位修正

根据用户澄清，First-128 始终未用于训练，继续作为训练之外的固定测试基准。反复评测本身不构成训练泄漏，也不会自动使基准失效。计划和新 manifest 标签已修正，配置新增 `test128` stage；`legacy_replication` 仅保留作旧名称兼容。过去生成的不可变 manifest、结果和数据文件未改写。

## 模型配置

| 项目 | 本机配置 |
|---|---|
| Qwen 官方仓库 | `Qwen/Qwen3.5-9B` |
| 固定 revision | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| 权重目录 | `/work5/qixint/models/Qwen3.5-9B` |
| 下载校验 | 15 个文件，共 19,329,392,091 bytes；逐文件 SHA256，LFS 文件与远端 SHA256 对齐 |
| 买方独立运行时 | `/work5/qixint/venvs/negotiation-qwen35-cu128/bin/python` |
| 买方服务 | `http://127.0.0.1:18743/v1`，模型 ID `harness-buyer-qwen35-9b` |
| 生成模式 | text-only，`chat_template_kwargs.enable_thinking=false`，eager；上下文 10240，4 sequences，显存比例 0.60 |
| 卖方服务 | `http://127.0.0.1:18742/v1`，模型 ID `harness-seller-30b`，独立现有 CUDA 12.4 运行时 |
| 场景配置 | `configs/phase1_qwen35_9b.json` |
| 模型注册表 | `configs/model_registry.json` |

本机驱动为 550.144.03，原 `vllm-qwen3` 环境的 PyTorch 使用 CUDA 13.0，实测无法初始化 GPU。新增运行时使用 **vLLM 0.18.0 / Transformers 4.57.6 / PyTorch 2.10.0 CUDA 12.8**；vLLM 自带 Qwen3.5 config/model 支持。系统驱动和原有运行时未修改。

官方依据：[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-9B)、[vLLM 0.18.0 Qwen3.5 配置实现](https://github.com/vllm-project/vllm/blob/v0.18.0/vllm/transformers_utils/configs/qwen3_5.py)、[NVIDIA CUDA 小版本兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。实际验证已通过：两端各 1 次请求均返回 `{"status":"ready"}`，总计 66 个输入 token、12 个输出 token、0 错误、0 谈判对局。9B 首次请求耗时约 70 秒（冷启动，不据此推断稳态吞吐）；卖方约 0.50 秒。服务随后停止，GPU 0、2 均恢复至 4 MiB。最终记录为 `runs/model_setup_20261204/local_verification_attempt3/verification.json`；前两次启动失败及日志保留，分别修复了日志开关和 GPU UUID 参数兼容性。

## 启动项目专属服务

```bash
cd /work5/qixint/negotiation_final
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness serve \
  --config experiments/slm_harness/configs/phase1_qwen35_9b.json \
  --gpus 2,0 --out runs/slm_harness/services_qwen35_9b
```

GPU 2 用于新买方，GPU 0 用于 30B 卖方。启动前会复核卡和端口，拒绝占用中的资源；不调用其他人的 9B。等待 `READY .../servers.json` 后才能运行实验。Ctrl-C 只清理本启动器创建的服务。

另一终端的 smoke 命令如下；本次模型准备只做连通检查，不自动执行这组谈判实验：

```bash
/work5/qixint/miniconda3/envs/research/bin/python -m experiments.slm_harness run \
  --config experiments/slm_harness/configs/phase1_qwen35_9b.json \
  --stage smoke --backend live \
  --server-manifest runs/slm_harness/services_qwen35_9b/servers.json \
  --out runs/slm_harness/smoke_qwen35_9b
```

## GPT-6.1-Sol 当前账户

使用已登录的 **ChatGPT 账户与 Codex CLI**，保留精确型号 `gpt-6.1-sol`，没有 API key、凭据拷贝、模型替换或全局默认模型修改。

已完成一次最短 JSON 连通检查，返回 `{"status":"ready"}`。这次检查记入原有 24 次订阅调用总账：**已预占 22 次，剩余 2 次**（以实时账本为准）。该额度不会因为换目录或改配置而自动重置。

账户只读检查可执行 `python tools/model_setup/frontier_account.py`，不会发起模型请求，也不会覆盖已保存的连通证明；重复使用 `--smoke` 会被拒绝，避免误耗剩余额度。

后续程序调用复用 `framework.bpg.frontier_smoke_20261128.SubscriptionClient`，账本目录固定为 `/work5/qixint/negotiation_final/runs/frontier_smoke_20261128`。每次新短上下文、prompt 最多 12000 bytes、120 秒超时、无自动重试、禁用工具和外部文件上下文。现有订阅入口没有服务端输出 token 硬上限，因此沿用调用预算和响应后 token 审计，不能把它等同于 API 美元账单限额。**尚未将该订阅入口接入可批跑几千次调用的本地 runner**。

登录配置与可用性的依据见 [OpenAI Docs：认证](https://learn.chatgpt.com/docs/auth) 和 [GPT-6.1 Sol 官方目录](https://developers.openai.com/api/docs/models/gpt-6.1-sol)；账户实际可用性由本次连通回包确认。

## 审计与复现文件

- `/work5/qixint/models/Qwen3.5-9B/model_provenance.json`：revision、逐文件 SHA256、大小及来源。
- `runs/model_setup_20261204/Qwen3.5-9B.json`：下载校验记录。
- `runs/model_setup_20261204/qwen_runtime_freeze.txt`：独立环境依赖版本。
- `runs/model_setup_20261204/gpt_6_1_sol_status.json`：不含凭据的账户连通状态。
- `runs/model_setup_20261204/local_verification_attempt3/verification.json`：通过的本地启动及短响应检查。
- `runs/model_setup_20261204/status.json` / `evidence/model_setup_20261204.json`：最终状态与全部证据入口。
- `tools/model_setup/download_models.py`：固定 revision 下载、空间预留、SHA256 校验。
- `tools/model_setup/install_qwen_runtime.sh`：新建独立环境，不修改共享环境。
- `tools/model_setup/verify_local_models.py`：独立加载两端、最多两次短响应检查，然后停止自建服务。

权重和 Python 环境均在仓库外；不会随源码上传。
