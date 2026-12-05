# 主要可编辑汇报 PPT（按日期）

**2026-11-10 当前导师汇报版本：** [英文可编辑 PPT（29页）](/work5/qixint/negotiation_final/docs/presentations_final/cross_environment/2026-11-10_BPG_Wrapup_Supervisor_Update_EN.pptx)、[中文完整报告](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_Wrapup_导师汇报更新_CN.md)、[中文逐页讲稿](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG_Wrapup_PPT中文讲稿_CN.md)。保留原有框架与story，新增两轮未稳定战胜OG的结果、机制限制和正在进行的候选/评估器流水线。报告与PPT是有截止时间的快照；[新实验实时进度](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG响应概率与恢复候选_流水线_CN.md)单独维护。

配套PDF为同源排版预览，不是PowerPoint渲染。下方早期“最新/推荐”描述仅代表当时阶段，以本段的新版本为准。

所有 PPTX 均为可编辑文件；表格不是截图。文件按环境/主题置于子目录，时间顺序如下：

| 日期 | 文件 | 分类 | 适合读什么 |
|---|---|---|---|
| 2026-07-27 | `casino/2026-07-27_08_continuous_planner_belief_update_editable_en.pptx` | CaSiNo/早期 belief | continuous update 与 belief-usable planner 初始设计 |
| 2026-07-29 | `agenticpay/2026-07-29_09_agenticpay_multiissue_outlook_editable_en.pptx` | AgenticPay | multi-issue 迁移目标和早期限制 |
| 2026-08-07 | `shared/2026-08-07_10_benchmark_novelty_plan_editable_en.pptx` | benchmark/story | 相关工作、benchmark 选择和 novelty 讨论 |
| 2026-08-14 | `shared/2026-08-14_11_universal_framework_results_plan_editable_en.pptx` | universal method | NegotiationArena → Simple/AgenticPay 迁移设计 |
| 2026-08-17 | `cross_environment/2026-08-17_12_reward_first_framework_results_plan_editable_en.pptx` | 跨环境 reward-first | 结果指标、framework 和下一步计划 |
| 2026-09-16 | `agenticpay/2026-09-16_13_agenticpay_formal_stage_results_editable_cn.pptx` | AgenticPay 正式实验阶段结果 | seed 20260915 all-231 闭合、focal 运行中；明确标注为非最终结果 |
| 2026-09-16 | `cross_environment/2026-09-16_14_universal_negotiation_project_progress_editable_cn.pptx` | **项目级阶段综合汇报** | 目标、统一框架、全部 benchmark 进展、Novelty、阶段门槛、后续实验与预期成果 |
| 2026-09-17 | `cross_environment/2026-09-17_15_universal_negotiation_project_progress_editable_cn.pptx` | 项目级综合汇报（BPG 转向前） | seed 1 all-231 与 focal 均闭合、seed 2 all-116 运行中；同步完整项目进展与路线图 |
| 2026-09-30 | `cross_environment/2026-09-30_16_bpg_progress_report_editable_en.pptx` | **最新：BPG 框架阶段汇报（英文）** | 15 页（10-02 更新）：任务与框架、三个主张；4 页结果（belief、planner、Simple_Env、AgenticPay）；OS 在 Simple_Env 上的复现对比；4 页问题（与 OS 重合、AgenticPay 的合同处理、是否只针对一个卖家、重复对局）；下一步。配套的中文全程报告为 `../shared/2026-10-02_BPG实验全程报告_CN.md`。由 `tools/build_bpg_progress_deck_en.py` 生成，数字来自上述全程报告 |

这些 PPT 是当时的阶段性汇报，**不是 2026-09-15 的最终结果**。AgenticPay V55/V60 的后续数据与 all-231 bug 状态应以 `../agenticpay/` 和 `../shared/NEGOTIATION_BELIEF_PLANNER_PROJECT_COMPLETE_SUMMARY_AND_PUBLICATION_ROADMAP_CN.md` 为准。更早的 7 份 PPT 在 `../../../negotiation_past/historical_documents/previous_public_repo_docs/presentations/`。

2026-09-16 的第 13 份 PPT 是正式三-seed矩阵尚在运行时冻结的阶段快照，数据截止时间、有效格和限制均写在封面与正文。完整矩阵闭合后应以自动生成的最终汇报替换它。

第 15 份 PPT 是当前推荐的完整项目汇报；AgenticPay 只是其中一部分。其配套详细报告为 `../shared/2026-09-17_通用自然语言谈判项目阶段综合汇报_CN.md`。第 14 份保留为前一日阶段快照。
