# 本地目录整理、变更边界与恢复

返回 [总指南](README_CN.md)。2026-12-03 已将 **400 个文件**移入 `past_code/2026-12-03/files/`，保持原相对路径：其中 397 个是 Python/shell 代码，3 个是重复阅读快照的说明/校验文件。当前保留 398 个代码文件（含本次维护脚本与收回的 ANL adapter）。

| 原目录 | 归档文件数 | 说明 |
|---|---:|---|
| tools | 181 | 不在选定运行链上的旧批量实验、恢复/排队、旧报告生成等 |
| Simple_Env | 46 | 被当前 registry 替代的旧 buyer、训练/分析脚本及旧测试 |
| supplementary | 40 | 老 ANL/ASTRA 等参考代码；当前 ANL 项目 adapter 已独立收回 |
| NegotiationArena | 34 | 未被当前 R/S 对比入口使用的旧试验代码 |
| tests | 34 | 对应旧分支的测试 |
| bpg_latest_clean | 33 | 过时阅读副本（含说明和旧哈希） |
| framework | 19 | 不在当前保留调用链中的旧模块 |
| experiments | 8 | 旧训练或分析入口 |
| scripts | 5 | 旧批量运行、监控和本机服务启动脚本 |

## 归档依据与边界

选择依据是显式当前入口与保守传递依赖闭包，而不是“文件名较旧”。原路径、SHA-256、归档原因保存在本地 `past_code/2026-12-03/manifest.json`；公开的 `curation_plan.json` 保留同一份审阅记录。全部移出文件已逐一检查原路径消失、归档哈希一致。

`runs/`、原始数据、`checkpoints/`、报告和 PPT 没有归档或重命名。仍有消费者的历史共享代码继续留在主目录。这次不把旧 shell 调度器自动搬到新环境后启动，也不改变已有研究结果。

## 除移动外的源码变更

1. `Simple_Env/buyer/factory.py` 收敛到当前 BPG/online、classical、ASTRA、OS、RLVR-untrained 和基础 prompt 对照；旧 universal/continuous 等顶层注册项不再作为日常可选方法。相关共享实现若仍有依赖则保留。
2. `Simple_Env/eval.py` 默认方法不再包含已移出的 `full_framework` 注册项；指定当前方法的命令不受此默认值调整影响。
3. Z3/F3 prior 默认路径改为纯数值导出的 `assets/priors/cost_quantiles.jsonl`，可用 `BPG_COST_PRIOR` 覆盖。导出前后 `LLMQuantilePrior.q` 做了完全一致检查。
4. AP/ANL/Agora/Marketplace 当前入口增加外部路径环境变量；本机仍可回退到原有外部目录。ANL setup 优先读取收回的本项目 `ANL_Env` adapter。
5. 新增指南、维护脚本、来源清单和根目录导航；ANL adapter 按字节复制到项目内。

上述被编辑的原文件已在 `snapshots/` 备份，原始哈希在 `snapshots_manifest.json`。没有为整洁而改变 B/P/G 算法、拟合产物或奖励定义。

## 恢复

在本地开发根目录执行：

```bash
python tools/maintenance/curate_code.py --restore
```

恢复工具先检查目标位置没有新文件、归档 SHA-256 一致，再按原路径恢复。若存在冲突会停止，不覆盖你的新修改。它不自动用旧 registry 或旧 README 覆盖当前文件；若要回到完整旧界面，请对比 `snapshots/Simple_Env/buyer/factory.py` 等快照后手动恢复。

发布的 `active_code/` 不含本地历史归档。因此下载者不能在没有 `past_code` 的情况下执行恢复。`curate_code.py` 是本地维护工具；恢复并非运行当前方法的前置条件。

## 之后如何保持整洁

新增真实入口时更新 `tools/maintenance/active_seeds.json`。新一轮归档使用新的日期目录，并先生成/审阅清单、检查动态 import 和 shell 引用、运行相应离线测试。现有脚本拒绝覆盖已应用的同日归档 manifest。

有计划但尚未实现的严格 −B/−P/−G 消融不要放进“当前已完成方法”列表；临时试验使用独立 variant 和输出目录，达到可保留状态后再进入入口清单。
