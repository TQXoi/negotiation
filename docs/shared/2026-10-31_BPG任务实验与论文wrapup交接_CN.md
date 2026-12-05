# BPG 任务实验与论文 wrapup 交接报告

交接日期：2026 年 10 月 31 日，日期与用户沟通采用北京时间。接手者应先读本文，再读取下述代码和原始记录。**当前不是从头探索项目，而是收束已有工作、补完 OS 公平比较并形成可与导师讨论的论文证据。实验目前中断，不能假定后台仍在运行。**

## 1 用户目标及本次交接范围

用户研究 LLM negotiation，长期希望形成自然语言谈判框架：belief model → planner → language generator，在多买家、多卖家、多商品环境中预测对手，并用预测提高买方收益。

与学长讨论后，用户认为已有工作可以进入 wrapup / 发布阶段，最关键的是公平比较 Opponent Simulation（OS），说明我们究竟提升在哪里。用户已授权设计并运行以下两项实验，完成后写中文报告供导师与学长讨论：

1. OS 本地复现是否稳定，是否覆盖同一对手连续20局的设定，哪些条件能对齐原论文。
2. 冻结 BPG 后，在不同卖家上是否仍然优于 OS。

本轮不是要求立即投稿、公开发布、联系导师或新增一大批方法。优先完成已定实验、审核证据、收紧论文主张。候选覆盖与评估器的机制拆分是可讨论的最小后续实验，不应无边界扩张。

项目根目录 `/work5/qixint/negotiation_final`。主目录还有模型、Python环境和旧项目，旧代码不应与当前 BPG 混为同一实现。Git工作区有大量既有修改；不要reset、覆盖或把所有变化一并提交。

## 2 最新运行状态 必须先处理

2026-10-31实际核查发现：原supervisor PID 1880238和30B服务PID 1760846均不存在；全机进程查询未发现`os_confirmatory`或对应vLLM API服务。最后模型日志写入于 **北京时间10月30日02:15:52**，cunning阶段日志最后写入于02:05:25。没有从检查过的日志末尾找到退出原因，不能认定为OOM或其他具体原因。

旧`status.json`停留在`seller_shift_q30_cunning`，属于陈旧状态，现已保留原状态并更新为`interrupted`。详细核查记录：

- [状态核查快照](/work5/qixint/negotiation_final/runs/os_confirmatory_20261029/handoff_status_20261031.json)
- [当前状态](/work5/qixint/negotiation_final/runs/os_confirmatory_20261029/status.json)

| 阶段 | 计划局数 | 完整序列内局数 | partial局数 | 状态 |
|---|---:|---:|---:|---|
| 本地OS复现 | 600 | 600 | 0 | 完成 |
| 30B brainstorming卖家 | 800 | 800 | 0 | 完成 |
| 30B fairness卖家 | 800 | 800 | 0 | 完成 |
| 30B cunning卖家 | 800 | 320 | 230 | 中断 |
| 4B brainstorming卖家 | 800 | 0 | 0 | 尚未开始 |
| 合计 | 3800 | **2520** | **230** | **完整完成率66.3%** |

cunning完整序列：BPG R为run 1–8，BPG S为run 1–7，OS S只有run 7；OS R没有完整序列。其余partial文件保留，**不能拿这些不平衡局数比较方法均值**。剩余需要获得的完整序列为480局cunning加800局4B，共1280局；230局partial是其中未完成的部分，不是额外有效样本，恢复时会重放整个未完成序列。

此次核查GPU0约占40GB且利用率100%，已经不是先前空闲状态。GPU1及2–3也有其他作业；4–7当时空闲但每卡40GB。不要终止他人进程、复用旧PID或未经资源核查自动启动旧命令。原运行仅使用GPU0；若它仍被占用，记录资源阻塞，协调合法可用资源后恢复。此交接没有重新启动实验。

## 3 当前实验设计 已预注册 不按中途结果改变

设计文件：

- [中文预注册设计](/work5/qixint/negotiation_final/docs/shared/2026-10-29_OS复现与跨卖家对比_预注册设计_CN.md)
- [机器可读设计](/work5/qixint/negotiation_final/runs/os_confirmatory_20261029/design.json)

### 实验一 复现稳定性

Arena买方后手、成本43、估值63、10 turns，每个独立序列连续20局且保留历史。双方Qwen3-30B-A3B-Instruct-2507；10个seed序列；zero-shot、单次brainstorming（代码名direct）、OS三组。OS有5个候选，每候选1次rollout。

主比较OS减zero-shot；OS减direct用于区分提示与模拟搜索。跨局进步单独看后5局减前5局。注意direct不是zero-shot。调用现有作者prompt对齐的实现；zero-shot的social prompt为空。

**本地协议对齐不等于原论文数值完全复现。** 原论文使用Gemini对手的主要设置未执行；不能把本地结果直接与论文Qwen行的+10.04±2.03作等效判断。

### 实验二 跨卖家

买方始终30B，完整BPG固定使用`checkpoints/bpg/arena_refit_v1`，本轮未重拟合。卖家依次为30B brainstorming、同模型加作者fairness prompt、同模型加cunning prompt、4B非thinking brainstorming。4B只能证明同模型族规模变化，不能称跨模型家族。

每条件OS与BPG各跑R/S：R为双方保留历史的20局；S为每局重置。每条件10个成本/seed序列，成本22、26、30、33、37、41、45、48、52、56，买方估值63。成本不直接给买方，但卖家可以在发言中披露。每条件800局。

统计以完整20局序列为cluster，不将200局视为200个独立样本。10000次配对bootstrap与sign-flip检验。四个R条件做Holm校正；只有所有条件方向为正且通过校正才支持“本矩阵内稳定胜出”。S是次要分析。不得按显著性追加样本或选择checkpoint。

协议失败保留为零收益；基础设施失败不当作模型失败，重放完整序列。冒烟数据不纳入正式结果。

## 4 已完成阶段的结果

以下为完整阶段的结果；cunning与4B完成之前，四条件整体结论以及Holm比较尚未成立。

### 本地复现600局

| 方法 | 平均买方收益 ZUP | 后5局减前5局 |
|---|---:|---:|
| Zero-shot | 6.995 | −0.920 |
| 单次brainstorming | 8.425 | −0.280 |
| OS | 10.415 | +0.660 |

- OS − zero-shot：**+3.420 [2.350, 4.520]**，sign-flip p=0.001953。
- OS − brainstorming：+1.990 [−1.000, 5.055]，p=0.25，未建立显著优势。
- OS后5局减前5局：+0.660，bootstrap区间实际约[0,1.40]，sign-flip p=0.1484。**不能宣称跨局学习稳定复现。**

重要分析细节：JSON中最后一个区间下界是3.55e−16，属于浮点近零。分析器最终报告用`lo > 0`判通过，会错误把它当成严格正值。接手者须在最终报告中作数值容差处理或用精确/稳定数值计算确认，说明这是边界数值修正，不是改判据；同时保留原始JSON和两种统计结果，不能用p值替换已预注册的bootstrap判据而不说明。

### 已完成的两个卖家条件

| 卖家 | 设置 | OS | BPG | BPG−OS及95% CI |
|---|---|---:|---:|---|
| 30B brainstorming | R | 18.920 | 21.900 | **+2.980 [1.525,4.675]** |
| 30B brainstorming | S | 15.135 | 18.705 | +3.570 [−0.430,9.445] |
| 30B fairness | R | 15.600 | 21.890 | **+6.290 [3.780,9.120]** |
| 30B fairness | S | 13.715 | 16.980 | +3.265 [−3.655,10.350] |

两个R条件的未校正sign-flip p均为0.001953。S虽为正点估计，区间都跨零。完整矩阵未完成，不挑选已完成的优势条件当最终泛化结论。

## 5 接手首先阅读哪些文件

| 文件或目录 | 用途 |
|---|---|
| `tools/os_confirmatory_20261029.py` | 本轮驱动：按完整序列落盘，继承Arena协议，切换卖家模型、人设与记忆 |
| `tools/os_confirmatory_pipeline_20261029.py` | 顺序执行阶段、启动4B服务、保存源码快照、调用分析、清理服务 |
| `tools/os_confirmatory_analyze_20261029.py` | 完整性检查、配对bootstrap、sign-flip、Holm、中文自动报告与图 |
| `tools/arena_repeated_compare.py` | 底层对局、角色和记忆处理，基础设施错误与协议失败区分 |
| `NegotiationArena/arena_integration/paper_aligned_opponent_simulation.py` | 当前OS候选生成与逐候选模拟实现；不是旧的联合生成近似版 |
| `NegotiationArena/arena_integration/repeated_agents.py` | LLM agent、跨局历史、调用记录与协议修复 |
| `NegotiationArena/arena_integration/run_opponent_simulation_setting.py` | 作者prompt、原论文设置、评分/失败记录 |
| `NegotiationArena/arena_integration/bpg_arena.py` | BPG适配、cost posterior、Arena DT效用与动作锁 |
| `framework/bpg/` | 当前BPG主线：belief、seller model、planner、generator |
| `Simple_Env/buyer/bpg_buyer.py` | 变体与模型组件配置 |
| `checkpoints/bpg/arena_refit_v1/` | 冻结模型文件，本轮不能用新测试调参 |

上述相对路径均以 `/work5/qixint/negotiation_final` 为根。

数据根目录 [runs/os_confirmatory_20261029](/work5/qixint/negotiation_final/runs/os_confirmatory_20261029) 中：

- 各阶段`config.json`保留设置与checkpoint/driver哈希。
- `os_R_01.jsonl`等每文件20局，只有完整文件参与主分析。
- `.partial.jsonl`保留中断前记录；恢复脚本不会接续丢失的内存状态，而是从第1局重放。
- `arena_logs/`提供对话与游戏状态；`bpg_cache.jsonl`为BPG证据/语言调用缓存。
- `source_manifest.json`与`source_snapshot/`提供源码溯源。**10月31日核查，当前列入manifest的源码与记录全部一致。**
- `analysis.json`、`results.png`已按2520局完整序列重新生成，`complete=false`。不平衡的cunning行只能作进度，不作结论。
- 原自动报告已加明确中断提示：[实验报告](/work5/qixint/negotiation_final/docs/shared/2026-10-29_OS复现与跨卖家对比_实验报告_CN.md)。

## 6 恢复执行 注意先保留原始证据

不要把“改完分析脚本”与“直接重启原pipeline”混在一起。pipeline启动会覆盖source_manifest和source_snapshot；驱动会验证config完全一致，worker数、路径、driver哈希改变均可能触发不一致。先将原manifest、snapshot、状态、analysis和报告做带日期的备份，再记录恢复会话。

推荐先用未改动的driver恢复剩余阶段，单独版本化分析修正。新的模型服务PID必须重新读取，**不要复用1760846**。当前pipeline只验证端口健康，恢复时还应核对`/v1/models`的模型名、端口服务归属及GPU占用，避免误连他人的服务。

Python：`/work5/qixint/miniconda3/envs/research/bin/python`。vLLM：`/work5/qixint/venvs/vllm-cu124/bin/python`，原版本0.8.5.post1。30B模型：`/work5/qixint/models/Qwen3-30B-A3B-Instruct-2507`，4B模型：`/work5/qixint/models/Qwen3-4B`。

以下命令均在项目根目录执行，前提是资源已确认且同一阶段没有存活进程。

原30B服务设置（不要在当前已占用的GPU0上直接执行）：

```bash
CUDA_VISIBLE_DEVICES=0 /work5/qixint/venvs/vllm-cu124/bin/python -m vllm.entrypoints.openai.api_server \
  --model /work5/qixint/models/Qwen3-30B-A3B-Instruct-2507 \
  --served-model-name Qwen3-30B-A3B-Instruct-2507-base \
  --host 127.0.0.1 --port 8017 --tensor-parallel-size 1 \
  --max-model-len 32768 --gpu-memory-utilization 0.80 --max-num-seqs 64
```

恢复cunning：

```bash
/work5/qixint/miniconda3/envs/research/bin/python tools/os_confirmatory_20261029.py \
  --phase seller_shift --profile q30_cunning \
  --out runs/os_confirmatory_20261029/seller_shift_q30_cunning
```

已经完整落盘的16个cunning序列会跳过，未完成序列从第一局重放。先备份partial文件以保留中断轨迹。不要拼接不同执行会话的重复episode。

4B服务原计划与30B共用GPU0，累计显存利用率设置0.96、max-model-len16384、max-num-seqs24、enforce-eager，使用`runs/os_confirmatory_20261029/qwen4_no_thinking.jinja`。该共存方案尚未实际验证，若无法容纳应记录基础设施调整；不通过改变卖家模型或方法来“解决”显存问题。

4B端点就绪后，先执行原定技术冒烟，再正式运行：

```bash
/work5/qixint/miniconda3/envs/research/bin/python tools/os_confirmatory_20261029.py \
  --phase seller_shift --profile q4_brainstorm \
  --seller-url http://127.0.0.1:8018/v1 --seller-model Qwen3-4B-no-thinking \
  --smoke --seed 202610280 --workers 6 --out runs/os_confirmatory_20261029/smoke_q4

/work5/qixint/miniconda3/envs/research/bin/python tools/os_confirmatory_20261029.py \
  --phase seller_shift --profile q4_brainstorm \
  --seller-url http://127.0.0.1:8018/v1 --seller-model Qwen3-4B-no-thinking \
  --out runs/os_confirmatory_20261029/seller_shift_q4_brainstorm
```

当前分析命令：

```bash
MPLCONFIGDIR=/tmp/bpg-matplotlib /work5/qixint/miniconda3/envs/research/bin/python \
  tools/os_confirmatory_analyze_20261029.py
```

长任务应放在确实能跨会话持续运行的进程管理机制中，并验证进程存活；旧执行会话不构成永久存活保证。本次中断原因未知。没有配置聊天自动通知，不要承诺无人值守时一定主动发消息。保留状态心跳/日志，完成或失败都核验并清理自己启动的服务。

## 7 最终分析仍需人工审核

1. 修复前述CI零边界判定。保留原始统计，记录报告更正，不改变方法和样本量。
2. 全部完成条件应为19个分组、每组10个完整20局序列，共3800局。验证run/episode唯一性、范围、错误以及不混入smoke。
3. 四个R条件齐全后才计算Holm；当前nan表示未计算，非统计失败。S单列，不挑选R/S中更好的一边。
4. 对协议失败数量按双方和阶段报告。失败记录是字典，计数要转bool；先前已修复该类型问题。
5. `focal_model_calls`来自Arena agent计数，而BPG的LLM调用走另一路runner，不能把该字段直接拿来宣称BPG零调用或精确加速。检查缓存命中、抽取/生成调用与token记录是否完整；若不完整就不作精确成本主张。
6. 记录成本披露率和成交价，解释是否是成本推断还是已知成本后的决策。不要用只在成交局上的低价代替包含失败的平均收益。
7. 当前“完整结果文件”没有记录充分的候选反事实比较；收益优势不自动证明belief更准确。OS相对brainstorming不显著是实质结果，不能仅强调zero-shot比较。
8. BPG使用旧Arena训练数据，OS依赖在线模拟；报告训练数据成本与适配条件。4B卖家是较小的同族模型，不支持跨强模型家族泛化。
9. 更新自动报告时不要抹去中断/恢复溯源。最终中文报告应人工整理为导师易读的结论、表格、局限与下一步，而不是只交自动生成表格。

## 8 此前证据及论文表述边界

### 与OS的旧对照

Simple：OS R/S为0.153/0.144，OS+BPG对手模块为0.142/0.114，完整BPG为0.554/0.590。替换模块差为−0.011和−0.031，后者显著负；完整BPG显著超过OS。模块替换包含posterior、response model和模板语言，不是posterior-only。

Arena旧对照：重拟合BPG相对OS R/S为+2.32/+1.35 ZUP，均显著；直接迁移版没有显著胜出。Arena的OS+BPG替换还改变买方后续规划，不能称纯对手模型消融。旧报告“替换至少不差”“优势几乎全部归于planner”等表述需收紧。

参考：[Simple OS结果](/work5/qixint/negotiation_final/docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md)、[Arena OS结果](/work5/qixint/negotiation_final/docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_结果_CN.md)。

### belief与多卖家

Simple固定planner的后续E1：full−frozen +0.046 [0.011,0.082]；reader有正收益。不能混淆早期同样约+0.046但不显著的不同批次。

AgenticPay共享belief：56任务×4组×2次，joint−joint_indep为−0.35 [−2.78,2.08]，总体贡献未成立。换30B卖家：BPG−native +38.5，但更新−冻结−1.5 [−5.2,2.3]。这些迁移测试不能替代跨卖家OS对照。

内部Simple多卖家：独立0.2756、联合0.3914、CANO式固定上限0.4561。联合比独立强，但简单固定报价更强；响应模型失配与探索价值是待拆分解释。

整合阅读：[核心实验更新与benchmark比较](/work5/qixint/negotiation_final/docs/shared/2026-10-26_核心实验更新与多卖家Benchmark比较_CN.md)。外部benchmark调研已做，但当前wrapup不要求全部接入。AgenticPay之外的ANL2025、E-CommerceBench、Magentic、SCML分别检验不同能力，不能把结构化环境称为原生自然语言评测。

### 建议的论文主张

“结构化对手模型与决策论规划结合，可以在指定谈判设置中提高收益；单纯替换对手模型并不保证提升，预测必须与行动空间和后续策略结合。”

不要宣称已经实现任意多买家、多卖家、多商品上的统一最优策略；不要宣称belief普遍优于OS；不要宣称我们比OS更善于跨局学习；不要将本地协议对齐写成原论文数值完全复现。

若需要最小归因补充，考虑共同候选池下OS/BPG评估器比较，再单独加入DT候选，控制候选数、后续策略及预算。该实验此前列为E5，尚没有找到完整结果；先完成本轮两项任务再与用户确定是否纳入。

## 9 报告和展示交付

用户选择的底稿是 **`/work5/qixint/2026-09-30_16_bpg_progress_report_editable_en_new.pptx`**，注意必须带`_new`。不要换回未带new的15页原稿，也不要自行改用另一个绿底设计。

已修改的20页英文PPT：
[2026-10-27_BPG_progress_report_based_on_0930_new_EN.pptx](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-10-27_BPG_progress_report_based_on_0930_new_EN.pptx)。

配套：[中文讲述要点](/work5/qixint/negotiation_final/docs/shared/2026-10-27_基于0930_new_PPT讲述要点_CN.md)。生成脚本`tools/update_bpg_september_deck_20261027.py`。该PPT尚未包含本轮10月29日确认实验；后续应在当前结构内更新，保留旧版。已做结构/边界检查，未做PowerPoint真实渲染检查。

本轮最终交付应包括：

1. 完整实验结果与可复核的配置、原始序列、统计代码、失败/恢复记录。
2. 中文导师讨论报告，明确回答“OS复现到什么程度”“在哪些seller上胜出”“还不能解释的机制”。
3. 一张论文主表：OS、BPG与必要基线；训练数据和在线计算条件明确。
4. 20局学习曲线及各seller配对差值图，不能只给平均排名。
5. 支持/不支持的claims清单，并把新结果嵌入所选英文PPT及中文讲稿。

## 10 建议直接发给新 agent 的指令

请接手 `/work5/qixint/negotiation_final` 的论文wrapup。先阅读本交接报告与10月29日预注册设计。实验已中断，完整数据2520/3800局，待补cunning剩余完整序列及4B条件；不要把旧status当作进程仍存活。检查当前资源、保留原始哈希和partial证据，恢复未改动的实验配置，不根据已有收益调参。全部完成后审核统计边界及调用计数，写供导师和学长讨论的中文报告，说明OS复现程度、跨卖家优势范围和机制归因限制，再更新用户选定的0930_new结构英文PPT。不要未经用户指令投稿、公开发布或联系他人。
