"""Build the project-wide Chinese progress report and editable presentation."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

from tools.build_agenticpay_final_briefing import (
    BLUE, GOLD, GREY, LIGHT, NAVY, PPT_H, PPT_W, TEAL, WHITE,
    _box, _ci, _fmt, _ppt_table, _textbox,
)
from tools.analyze_agenticpay_formal_matrix import STAGES, analyze
from tools.build_agenticpay_stage_briefing import (
    PLANNED_SEEDS, SEED, _copy_complete_jsonl, collect, freeze,
)
from tools.report_agenticpay_formal_matrix import LABELS


OURS = "universal_framework_v60_resilient_multiseller_settlement"
RED = RGBColor(181, 67, 58)
GREEN = RGBColor(39, 132, 94)


def freeze_project(live_root: Path, snapshot: Path) -> dict:
    """Freeze seed 1 plus any later-seed rows and active-stage manifests."""
    meta = freeze(live_root, snapshot)
    records = list(meta["jsonl_files"])
    for seed in PLANNED_SEEDS[1:]:
        for population in ("all_buyers", "focal_buyer1"):
            source = live_root / f"seed_{seed}" / population
            if not source.exists():
                continue
            target = snapshot / f"seed_{seed}" / population
            target.mkdir(parents=True, exist_ok=True)
            results_path = source / "task_results.jsonl"
            if results_path.exists():
                records.append(_copy_complete_jsonl(results_path, target / "task_results.jsonl"))
            history_path = source / "stage_history.jsonl"
            events = []
            if history_path.exists():
                records.append(_copy_complete_jsonl(history_path, target / "stage_history.jsonl"))
                events = [json.loads(line) for line in (target / "stage_history.jsonl").read_text(encoding="utf-8").splitlines() if line]
            for manifest in source.glob("*.manifest.json"):
                shutil.copy2(manifest, target / manifest.name)
            current = source / "agenticpay_all_tasks_config.json"
            if current.exists():
                shutil.copy2(current, target / current.name)
                if events and events[-1].get("status") == "start_or_resume":
                    active = str(events[-1]["stage"])
                    active_manifest = target / f"{active}.manifest.json"
                    if not active_manifest.exists():
                        shutil.copy2(current, active_manifest)
    meta["cutoff_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    meta["jsonl_files"] = records
    (snapshot / "snapshot_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def collect_progress(snapshot: Path) -> dict:
    planned = {stage: analyze(snapshot, list(PLANNED_SEEDS), stage) for stage in STAGES}
    physical_valid = 0
    populations = {}
    error_rows = 0
    completed = {stage: 0 for stage in STAGES}
    for seed in PLANNED_SEEDS:
        for population in ("all_buyers", "focal_buyer1"):
            run_dir = snapshot / f"seed_{seed}" / population
            result_path = run_dir / "task_results.jsonl"
            variant_counts: dict[str, int] = {}
            if result_path.exists():
                for line in result_path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row.get("status") == "error" or row.get("error"):
                        error_rows += 1
                        continue
                    if not isinstance(row.get("buyer_score"), (int, float)):
                        continue
                    physical_valid += 1
                    name = LABELS.get(row.get("buyer_variant"), str(row.get("buyer_variant")))
                    variant_counts[name] = variant_counts.get(name, 0) + 1
            populations[f"seed_{seed}/{population}"] = variant_counts
            history = run_dir / "stage_history.jsonl"
            if history.exists():
                for line in history.read_text(encoding="utf-8").splitlines():
                    event = json.loads(line)
                    stage = event.get("stage")
                    if event.get("status") == "complete" and stage in completed:
                        completed[stage] += 1
    return {"stages": planned, "completed_seeds": completed,
            "physical_valid": physical_valid,
            "physical_expected": (231 * 4 + 116 * 5) * len(PLANNED_SEEDS),
            "populations": populations, "historical_error_rows": error_rows}


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
            + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def _ap_means(result: dict) -> dict[str, dict]:
    return {LABELS.get(k, k): v for k, v in result.get("mean_by_variant", {}).items()}


def render_report(ap: dict, diag: dict, progress: dict, meta: dict, snapshot: Path) -> str:
    cutoff = meta["cutoff_utc"]
    ap231 = _ap_means(ap["all231"])
    focal = _ap_means(ap["focal116"])
    physical = progress["physical_valid"]
    planned = progress["physical_expected"]
    focal_rows = []
    for name in ("repo native", "Direct", "CoT", "full", "V60"):
        entry = focal.get(name, {})
        focal_rows.append([name, f"{entry.get('n', 0)}/116", _fmt(entry.get("official_buyer_score")),
                           _fmt(entry.get("buyer1_native_reward")),
                           _fmt(entry.get("buyer1_selected_rate"))])
    ap_rows = [[name, str(entry["n"]), _fmt(entry["official_buyer_score"]),
                _fmt(entry["agreement_rate"]), str(entry["product_macro_score_rows"])]
               for name, entry in ap231.items()]
    lines = [
        "# 通用自然语言谈判 Belief–Planner–Generator 项目阶段综合汇报", "",
        f"**编制时间：{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}。** "
        f"AgenticPay 在线实验数据冻结于 `{cutoff}`；其余结果采用仓库中已经审计的冻结报告。", "",
        "> 本报告汇报整个项目，而非单一 AgenticPay 实验。它区分已确认结果、阶段信号和待验证主张；"
        "各 benchmark 指标量纲不同，不能直接跨环境求平均。", "",
        "## 1. 执行摘要", "",
        "项目目标是构建一套跨自然语言谈判 benchmark 的 **belief model → planner → generator** 方法："
        "从可验证证据形成带不确定性的对手 belief，由 planner 在合法候选上决定 probe、报价、条款、"
        "让步和 accept/continue，再由 generator 表达被锁定的动作；adapter 与 validator 保证环境协议、"
        "合同完整性和失败时的安全退化。最终优化各环境官方 focal reward，而不是内部 belief 分数。", "",
        "当前最重要的科学认识是：**更准确的 opponent model 不会自动带来更高谈判收益。**"
        "真正缺失的是从 evidence 到 posterior、从 posterior 到 action、再从 action 到 official reward 的"
        "可审计因果链。ANL、NegotiationArena 和 CaSiNo 都提供了“belief 看似更准但收益没有稳定提高”的反例。", "",
        "当前进展可以概括为：", "",
        "- **共享执行骨架已形成。** canonical state/offer、证据化 belief、候选动作、planner、selection validator、"
        "action lock 和 protocol validator 已有代码；Simple 与 AgenticPay 接入较深。",
        "- **Simple 是目前最强确认性结果。** 128 个冻结场景 × 3 rollouts 中，V6.3 reward 0.5130，"
        "显著高于 CoT 0.4065 和 historical full 0.4464；但 V6.3 相对 V5.9 的训练增量尚未证实。",
        "- **CaSiNo 显示 multi-issue focal 收益提升。** chooser P1 22.17–22.30，高于 Direct 约 3.6–4.8，"
        "但单 rollout、agreement 略降、belief top-1 仅 0.38–0.40。",
        "- **AgenticPay 已解决旧 instrumentation 无效行。** 正式 seed 1 的 all-231 与 focal-116 均已闭合；"
        f"V60 all-231 task-level score {ap231['V60']['official_buyer_score']:.3f}。seed 2 正在跑 all-116，"
        f"正式矩阵实际不重复 rollout 进度 {physical}/{planned}（{100*physical/planned:.1f}%）。",
        "- **NegotiationArena 给出因果机制证据，也暴露角色依赖。** preference belief 会改变动作，oracle 有"
        "明显 headroom，reliability gate 能限制错误 belief 风险；learned continuous belief 尚未在四个角色稳定获益。",
        "- **因此目前可称为通用接口与通用设计原则，尚不能称一个冻结策略在所有环境通胜。**", "",
        "## 2. 希望最终实现什么", "",
        "### 2.1 科学目标", "",
        "回答自然语言谈判中的核心问题：什么对手信息可识别、如何表示不确定性、belief 何时应影响行动、"
        "错误 belief 如何被拒绝，以及这种机制能否跨单价格、多议题、多 seller、多 buyer 和 repeated setting 成立。", "",
        "### 2.2 方法目标", "",
        "最终冻结一套共享的 belief factor、candidate feature、response prediction、planner objective 和 reliability gate。"
        "环境 adapter 只负责状态解析、合法动作、己方 utility、协议与语言实现，不能暗中承担主策略。", "",
        "### 2.3 实验目标", "",
        "在 Simple/AmazonHistoryPrice、CaSiNo、AgenticPay、NegotiationArena 四个主环境中，使用相同 focal-agent"
        "替换原则、强 baseline、配对 task/seed、官方指标和基础设施错误审计；用 frozen/shuffled/wrong/oracle"
        " belief 将预测变化、action flip 与最终 reward 连起来。", "",
        "### 2.4 最终产物", "",
        "一篇以 **Decision-Calibrated Belief-Usable Planning for Executable Language Negotiation** 为主线的论文，"
        "以及可复现实验包：冻结代码/方法规范、prompts、manifests、checkpoint 获取或重训说明、raw-row audit、"
        "统计脚本、成本报告和脱敏案例。", "",
        "## 3. 统一框架", "",
        "```mermaid", "flowchart LR",
        "    A[Private objective + public dialogue] --> B[Environment adapter]",
        "    B --> C[Canonical state / offer / verified events]",
        "    C --> D[Factorized belief + provenance + reliability]",
        "    D --> E[Legal candidate frontier]",
        "    E --> F[Belief-usable planner]",
        "    F --> G[Selection / IR / terminal validator]",
        "    G --> H[Action-locked renderer]",
        "    H --> I[Protocol validator + minimal repair]",
        "    I --> J[Official benchmark scorer]", "```", "",
        "### 3.1 Belief model", "",
        "belief 不应是一段自由文本画像，而应至少分解为 preference、reservation/aspiration、response policy、"
        "counterparty identity 和 regime/change point。每条更新带来源、轮次、置信度和可识别性：正式 offer 与"
        "accept/reject 证据权重高，明确陈述中等，理由/情绪/角色先验低或拒绝。低可靠性时 abstain，退化到强基线。", "",
        "### 3.2 Planner", "",
        "planner 只在 adapter 给出的合法候选集合上决策。建议冻结的候选目标为：", "",
        "$$Q(a)=\\mathbb E[R_{proxy}\\mid a,b]-\\lambda_r\\,Downside(a,b)-"
        "\\lambda_t\\,TimeoutRisk(a)+\\lambda_{IG}\\,DecisionRelevantIG(a,b).$$", "",
        "其中 $R_{proxy}$ 只能使用合法可得的己方效用和校准的响应预测，不能读取对手隐藏 utility。"
        "belief 应影响 candidate rank、probe value、concession frontier 和 accept/continue 边界；若排序对 belief"
        "不稳定且证据不足，选择 safe/fallback candidate。", "",
        "### 3.3 Generator、adapter 与 validator", "",
        "generator 只将结构化动作语言化，不能改变 seller、价格、数量、issue 值或 ACCEPT/REJECT。adapter 负责"
        "环境专用合同语法、合法动作、utility、parser 和路由；validator 在选择前检查 IR/terminal/settlement，"
        "渲染后检查 action lock 与协议一致，只允许可审计的 minimal repair。多 seller 必须维护 per-counterparty state。", "",
        "### 3.4 代码落点", "",
    ]
    lines += _md_table(["层", "主要代码", "当前状态"], [
        ["共享 schema/engine", "`framework/schemas.py`, `framework/engine.py`", "canonical objects 与 decide 链已成形"],
        ["belief/events", "`framework/belief.py`, `framework/events.py`", "证据、posterior、intervention 已有多版实现"],
        ["planner", "`framework/planner.py`, `conservative_awr_planner.py`", "frontier、terminal-safe、residual；需收束为一个版本"],
        ["Simple", "`Simple_Env/buyer/universal_framework.py`", "shared core 接入高"],
        ["AgenticPay", "`AgenticPay_Env/buyer/universal_framework.py`", "shared core 接入中；合同/路由仍较重"],
        ["CaSiNo", "`CaSiNo_Env/buyer/belief_usable_planner/`", "候选/action lock 完整，但共享接口接入低"],
        ["NegotiationArena", "`NegotiationArena/arena_integration/decision_calibrated_agent.py`", "因果机制丰富，仍是专用 planner"],
    ])
    lines += ["", "当前的真实边界是：**architecture 已统一，policy 尚未完全统一。** 发表前必须冻结一个"
                   " shared planner/gate 定义，或把 universal claim 限定为接口和设计原则。", "",
                   "## 4. 各环境进展与证据", "",
                   "### 4.1 总览", ""]
    lines += _md_table(["环境", "已完成证据", "当前结论", "主要缺口"], [
        ["Simple", "128 场景 × 3 rollouts；paired cluster bootstrap", "V6.3 对 CoT/full 为可信正结果", "独立 split、第二 seller/backbone"],
        ["CaSiNo", "official test 100；两次运行", "P1 point gain；候选/action lock 有效", "3+ rollouts、joint/agreement CI、belief 因果"],
        ["AgenticPay", "only_multi_seller 3 seeds；正式 seed 1 all-231 与 focal 闭合", "复杂 topology 上有强阶段信号", "seed 2/3 与正式三 seed CI"],
        ["NegotiationArena", "约 13k episodes；OS 主矩阵；V8 interventions", "作用依赖角色；preference 通道存在", "冻结一个 Ours；连续更新/response policy 未证实"],
        ["ANL/LLM-Deliberation", "结构化机制与多方 pilot", "重要负结果/benchmark audit", "不作为自然语言主结果"],
    ])
    lines += ["", "### 4.2 Simple / AmazonHistoryPrice", "",
              "设计为固定 seller、128 个冻结场景、每场景 3 rollouts，按 scenario 聚类 bootstrap。", ""]
    lines += _md_table(["变体", "Mean buyer reward", "关键比较"], [
        ["Direct", "0.0961", "—"], ["CoT", "0.4065", "—"],
        ["Historical full", "0.4464", "+0.0399 vs CoT"],
        ["V5.9", "0.4981", "+0.0916 vs CoT"],
        ["V6.3 conservative AWR", "**0.5130**", "+0.1066 vs CoT；+0.0666 vs full"],
    ])
    lines += ["", "V6.3 − CoT 的 95% CI 为 `[0.0581, 0.1560]`，V6.3 − full 为"
                   " `[0.0203, 0.1118]`。V6.3 − V5.9 为 `+0.0149 [-0.0296, 0.0589]`，"
                   "所以训练增量尚未独立证实。证据来源：`docs/simple/PRIMARY_METRICS.md`。", "",
                   "### 4.3 CaSiNo", "",
                   "CaSiNo 为 Food/Water/Firewood 三议题分配。planner 枚举 allocation，计算己方 utility、"
                   "估计对方 utility/acceptance，再由 deterministic 或受限 LLM chooser 选择 candidate；"
                   "generator 只能表达锁定 allocation。", ""]
    lines += _md_table(["运行", "Direct P1 / agree", "Historical full", "LLM chooser P1 / agree", "belief top-1"], [
        ["2026-07-29", "18.73 / 0.99", "21.62", "**22.30 / 0.95**", "0.40"],
        ["2026-08-03", "17.40 / 0.94", "21.66", "**22.17 / 0.95**", "0.38"],
    ])
    lines += ["", "这表明候选结构和 chooser 能提高 focal P1 point estimate，但 opponent score 下降、agreement"
                   "略降，belief top-1 也不高；不能把收益全部归因于 continuous belief。", "",
                   "### 4.4 AgenticPay", "",
                   "AgenticPay 当前扩展版含 231 tasks、8 个 topology，覆盖单/多 buyer、单/多 product、单/多 seller。"
                   "旧 all-231 的 25 个 instrumentation error 已定位并修复；新正式运行要求每个"
                   " task×seed×variant 只有一条有效行，错误行只留审计。", "",
                   "**历史三-seed子集：** `only_multi_seller` 29 tasks × 3 seeds 中，V60 BuyerScore 30.7184，"
                   "高于 CoT 16.8316、full 17.0819、Direct 22.6749。V60−CoT 和 V60−full 的 CI 全正；"
                   "V60−Direct 为 `+8.0436 [-1.3824, 17.2570]`，尚未排除 0。", "",
                   f"**当前正式矩阵（截止 {cutoff}）：** seed `{SEED}` 的 family-29、all-116、all-231、"
                   "focal-116 均严格闭合；seed `20260916` 的 family-29 已闭合，all-116 正在运行；"
                   "seed `20260917` 尚未开始。三-seed计划完成度为：", ""]
    stage_progress_rows = []
    for stage in ("family29", "all116", "all231", "focal116"):
        entry = progress["stages"][stage]
        stage_progress_rows.append([
            {"family29": "family-29", "all116": "all-116", "all231": "all-231", "focal116": "focal-116"}[stage],
            f"{entry.get('unique_valid_cells', 0)}/{entry.get('expected_cells', '—')}",
            f"{progress['completed_seeds'][stage]}/3",
            "运行中" if entry.get("unique_valid_cells", 0) != entry.get("expected_cells") else "完成",
        ])
    lines += _md_table(["分析总体", "有效格/三-seed预期", "闭合 seeds", "状态"], stage_progress_rows)
    seed2_counts = progress["populations"].get("seed_20260916/all_buyers", {})
    lines += ["", "seed 20260916 当前 all-buyer 变体覆盖：" +
              "、".join(f"{name} {count}" for name, count in seed2_counts.items()) + "。", "",
              "以下 all-231 总体表仍是已经闭合的 seed 20260915 结果：", ""]
    lines += _md_table(["变体", "n", "task-level score", "agreement", "macro fallback 格"], ap_rows)
    paired = ap["all231"]["paired_v60_minus_baseline"]
    paired_rows = []
    for baseline, entry in paired.items():
        paired_rows.append([LABELS.get(baseline, baseline), _fmt(entry["official_buyer_score_delta"]),
                            _ci(entry["official_buyer_score_cluster_bootstrap_95ci"])])
    lines += ["", "单 seed 的 task-cluster bootstrap 仅作阶段诊断：", ""]
    lines += _md_table(["V60 − baseline", "Δ", "95% CI"], paired_rows)
    lines += ["", f"all-231 有 {ap['all231']['product_macro_score_cells']} 个格因官方缺少 top-level"
                   " BuyerScore，使用原生 per-product BuyerScore 的 task macro fallback；因此这里不称纯"
                   " top-level aggregate。按 family 看，V60 在多数多买家/多商品/多卖家 topology 较强，"
                   "但 `single_buyer_product_seller` 低于 Direct 与 full，是明确的负迁移点。", "",
                   "focal multi-buyer 只替换 Buyer 1；seed 20260915 已完成 580/580，读数为：", ""]
    lines += _md_table(["变体", "有效 n/116", "官方 aggregate BuyerScore", "Buyer 1 native reward", "Buyer 1 被选中率"], focal_rows)
    lines += ["", "focal 的 official aggregate、Buyer 1 native reward 和 selected rate 均直接抄取官方摘要；"
                   "不构造 focal BuyerScore。这里是单 seed 完整结果，三 seed 配对结论仍需等待。", "",
                   f"错误审计：当前快照保留 {progress['historical_error_rows']} 条历史错误，全部是修复前"
                   " summary task 名称误报；新增 seed 2 运行目前 0 error，all-231 0 未解决错误。"
                   "旧错误均不进入 reward 分母。", "",
                   "### 4.5 NegotiationArena", "",
                   "NegotiationArena 包含 buyer/seller 价格谈判与 resource exchange，采用 repeated protocol。"
                   "最直接 baseline 是 paper-aligned Opponent Simulation（OS）。历史同批次矩阵显示：", ""]
    lines += _md_table(["Setting", "Direct", "OS", "历史 best framework", "相对 OS"], [
        ["Buyer", "7.77", "12.76", "V3.3 13.11", "+0.35"],
        ["Seller", "18.08", "19.13", "V3.3 16.95", "−2.18"],
        ["Resource first", "12.34", "40.57", "V5 18.45", "−22.12"],
        ["Resource second", "9.75", "11.88", "V3.3 22.47", "+10.59"],
    ])
    lines += ["", "这些是不同 setting 的历史最佳版本，不能拼成单一 Ours。V8 因果矩阵进一步发现："
                   "oracle 在 Buyer/Seller 有明显 headroom，preference intervention 会造成 action flip，"
                   "Resource-first 正常 belief 高于 shuffled point estimate，reliability gate 限制了 wrong-confident"
                   " downside；但 frozen/shuffled 在部分 setting 不弱于 learned，policy-only action flip 接近 0，"
                   "continuous cross-episode update 尚未稳定有效。", "",
                   "### 4.6 辅助实验", ""]
    lines += _md_table(["环境", "代表结果", "研究价值", "为何不作主表"], [
        ["ANL 2024", "Static 0.5808 > Continuous 0.5699", "belief/planner 结构化诊断", "无自然语言；continuous 未胜"],
        ["ANL 2025", "Static global 0.5662；continuous global 0.4367；oracle 0.6110", "最清楚的 belief-usage 反例", "环境与论文主问题不同"],
        ["LLM-Deliberation", "N−1 agreement 0.80；P1 61.05", "多方 protocol 与 benchmark audit", "角色偏好泄漏、proposer shortcut"],
    ])
    lines += ["", "## 5. 跨环境学到什么", "",
              "### 5.1 已比较可靠", "",
              "1. action lock、合法候选和 protocol validator 是所有环境的必要基础，而非装饰性工程。",
              "2. belief 必须带 evidence provenance、identity、time 和 reliability；不可识别时应 abstain。",
              "3. belief 只有进入 candidate rank、probe、concession、accept/continue 才可能产生决策价值。",
              "4. terminal safety、正确接受和 timeout 控制常比更深的搜索更重要。",
              "5. multi-seller 必须有 per-counterparty state；聚合历史会制造 attribution error。",
              "6. offline training 应是 legal candidate 上的 conservative residual，保留 base fallback。",
              "7. 官方 reward、agreement、invalid/timeout 和基础设施错误必须同时报告。", "",
              "### 5.2 尚未证明或已经失败", "",
              "- continuous belief 并未稳定优于 static/frozen；calibration 改善也不等于 reward 改善。",
              "- 仅把 belief JSON 放进 prompt、增加 search/CEM、让同一 LLM 生成并评价候选，不能构成可信机制。",
              "- AgenticPay 的历史大幅提升混合了 adapter、validator、routing 与 terminal policy，必须用组件互换消融分离。",
              "- 不能按环境挑各自最优历史 variant 后称为统一方法。",
              "- 不能将 API/runner error 当 agent timeout/no-deal，不能把不同 benchmark 的分数直接平均。", "",
              "## 6. Related work 与 novelty", "",
              "Opponent Simulation 已实现 belief formation → rollout → best response；GENEGO 已做 pairwise preference"
              "与 Bradley–Terry；MIND 已做 hidden willingness；HAR 已做长期 agenda/tactic；K-level 与 game-theoretic"
              " LLM 已覆盖战略推理；EPO 覆盖策略训练。因而 novelty 不能是‘首次 opponent model’或‘首次 belief-aware planner’。", ""]
    lines += _md_table(["已有工作", "已覆盖", "本项目必须体现的差异"], [
        ["Opponent Simulation", "黑盒对手模拟 + BoN best response", "显式 uncertainty/reliability、低成本候选评分、复杂合同、causal interventions"],
        ["GENEGO / preference estimation", "相对偏好与结构化估计", "action-conditional response、reservation、change point、decision value"],
        ["MIND", "语言中的 hidden willingness", "自然 evidence、无 truth fallback、可执行合同"],
        ["HAR", "长程 agenda/tactic", "belief-conditioned candidate/contingency 与安全 gate"],
        ["Counterparty Modeling is Not Strategy", "证明‘猜对’不等于‘会谈’", "数值互惠、action flip、最终 reward 因果链"],
    ])
    lines += ["", "可防守的候选贡献是：", "",
              "1. **Evidence-calibrated factorized belief：** preference、reservation、response policy、identity、regime 分离；证据可追溯且允许拒绝。",
              "2. **Belief-usable planner：** belief 改变候选排序、探测价值、让步 frontier 与终局边界，而不是只改变语言。",
              "3. **Safe executable interface：** canonical offer、per-opponent state、IR/terminal gate、action lock、contract validator 与 minimal repair。",
              "4. **Causal evaluation：** frozen/shuffled/wrong/oracle、same-state action flip、opponent switch 与 reward delta。",
              "5. **Cross-topology validation：** 同一接口覆盖单价格、multi-issue、multi-seller/multi-buyer 和 repeated roles。", "",
              "上述 1–4 必须由实验支持；否则论文应缩为‘可执行跨环境系统 + belief usefulness 负结果/benchmark audit’。", "",
              "## 7. Baseline、实验和统计设计", ""]
    lines += _md_table(["层", "方法", "回答的问题"], [
        ["Prompting", "native、Direct、CoT、historical full、belief-in-prompt-only", "收益是否来自更长 prompt"],
        ["强 prior art", "NA 的 OS；Simple 的 OG-Narrator/style；CaSiNo preference estimator；HAR-style", "是否超过最接近工作"],
        ["组件互换", "同候选换 belief；同 belief 换 planner/gate；同动作换 renderer/validator", "收益来自哪一环"],
        ["因果消融", "no/static/frozen/shuffled/wrong/oracle；no probe/gate/validator/AWR", "belief 是否真正影响行动与收益"],
    ])
    lines += ["", "公平性要求：只替换 focal agent；固定 opponent/seller、task/profile、scorer、max turns、模型快照、"
                   "随机种子和 context policy。每个 task×seed×variant 只有一条有效行；按 task/scenario 聚类 paired"
                   " bootstrap。报告 reward、agreement、invalid、timeout、API/runner errors、calls/tokens/latency。"
                   "OS 还需画 payoff–inference-cost frontier，避免用不等计算预算作结论。", "",
                   "## 8. 当前所处阶段", ""]
    lines += _md_table(["Gate", "含义", "当前状态", "通过条件"], [
        ["G0 协议有效", "结果可执行、分母干净", "Simple/NA 稳定；AgenticPay seed 1 all-231+focal通过，seed2/3进行中", "四环境 0 unresolved infrastructure error"],
        ["G1 预测有效", "response/belief 优于固定 prior", "仅局部 calibration/top-1；不稳定", "Brier/NLL/ECE/coverage 分层优于 prior"],
        ["G2 决策有效", "belief 造成正确 action flip", "NA preference 通道已存在；跨环境不足", "same-state rank/action 有方向性"],
        ["G3 收益有效", "action change 提高官方 reward", "Simple 强；CaSiNo/AgenticPay有信号；NA混合", "paired CI + 风险不恶化"],
        ["G4 泛化有效", "同一冻结算法跨 topology/backbone", "尚未通过", "四环境、第二 backbone、unseen seller/profile"],
    ])
    lines += ["", "项目当前处于 **G0 收尾、G1/G2 方法统一之前**。最优顺序是先完成 AgenticPay 正式矩阵，"
                   "同时写 frozen method spec 和 adapter field audit；随后再进行 shared planner 接线与确认实验。", "",
                   "## 9. 接下来要做什么", "",
                   "### P0：完成当前 AgenticPay 正式矩阵", "",
                   "- 完成 seed 20260916 的 all-116/all-231/focal，再跑 seed 20260917。",
                   "- 生成 family-29、all-116、all-231、focal-116 的三 seed paired task-cluster CI。",
                   "- focal 同时报告官方 aggregate BuyerScore、Buyer 1 native reward、被选中率；不造新指标。",
                   "- 输出 0 unresolved error、post-repair API/runner error、每次 resume 与 reward denominator 审计。", "",
                   "### P1：冻结共同方法", "",
                   "- 定义共享 `CandidateFeature`、`ResponsePrediction`、belief provenance/reliability 与 score breakdown。",
                   "- 从 AgenticPay planner 中拆出合同语法、issue-role、seller router；它们留在 adapter。",
                   "- 将 CaSiNo allocation 与 NegotiationArena roles 接入 shared interface；保留专用实现作为机制对照。",
                   "- 在 dev split 选择少量全局参数和预定义 role/topology normalization，随后冻结。", "",
                   "### P2：确认性跨环境主实验", "",
                   "- Simple：新独立 split、held-out seller style、至少 3 rollouts。",
                   "- CaSiNo：official 100 × 3+ rollouts，P1/joint/agreement/invalid 与 CI。",
                   "- NegotiationArena：一个冻结 Ours 跑四 setting，对 Direct 与 paper-aligned OS。",
                   "- AgenticPay：三 seed 全 topology；按 family 分层；报告 score/agree/timeout/repair/cost。", "",
                   "### P3：belief usefulness 因果实验", "",
                   "- common candidate 下做 no/static/frozen/shuffled/wrong/oracle。",
                   "- 分别消融 probe、reliability gate、validator/action lock 和 AWR residual。",
                   "- 记录 evidence → posterior → score/rank → action flip → deal → official reward。",
                   "- 增加 repeated opponent、opponent switch/change point、held-out issue ontology、模糊合同条款。", "",
                   "### P4：训练、泛化和复现", "",
                   "- 用 verified trajectory 训练可拒绝的 issue-role/settlement gate 与 calibrated response predictor。",
                   "- conservative AWR 仅作 legal candidates 上的 residual rerank，不覆盖安全 base。",
                   "- 至少第二 backbone、unseen seller/profile、英文/中文语言 shift。",
                   "- 固化 checkpoint、匿名 artifact、manifest、prompts、分析脚本和成本记录。", "",
                   "## 10. 希望达到的最终结果", "",
                   "### 最低可发表目标", "",
                   "一个可复现的跨环境 executable negotiation interface；Simple 的确认性收益；AgenticPay 复杂 topology 的"
                   "干净 stress test；NegotiationArena 的因果 intervention；并诚实报告 continuous belief 的负结果。", "",
                   "### 目标结果", "",
                   "一个冻结的 shared planner/gate 在四主环境相对 Direct/CoT/full 保持正向或安全不退化，至少在两个"
                   "结构不同的环境有 paired CI 支持的收益；wrong belief 被 gate 限制，oracle 与 learned 之间的 gap 可解释。", "",
                   "### 强结果", "",
                   "在第二 backbone 和 unseen seller/profile 上复现；相对 OS 给出有竞争力的 reward–cost frontier；"
                   "belief intervention 形成跨环境一致的 action-flip → reward 曲线；公开完整复现包。", "",
                   "### 决策分支", "",
                   "- 若 AgenticPay 三 seed 不超过 Direct：将其定位为复杂 topology stress test 与失败/安全退化分析。",
                   "- 若 learned belief 不胜 frozen/shuffled：不宣称动态 belief 增益，保留可执行 planner/validator 贡献。",
                   "- 若四环境无法共享冻结 planner：将 universal 限定为 schema、接口和设计原则。",
                   "- 若第二 backbone 不复现：明确 model-specific 限制，避免泛化表述。", "",
                   "## 11. 汇报时的一句话结论", "",
                   "> 我们已经把自然语言谈判从“让 LLM 自由回复”推进到一个可审计的 belief—candidate—decision—"
                   "execution 闭环，并在 Simple 获得确认性收益、在 AgenticPay 复杂 topology 获得强阶段信号、"
                   "在 NegotiationArena 得到 belief usefulness 的正负因果证据；下一步不是继续堆版本，而是完成"
                   "正式矩阵、冻结共享 planner，并证明同一 belief-to-action 机制能跨环境和模型工作。", "",
                   "## 12. 主要证据入口", "",
                   "- `AGENT_README_CN.md`、`CODE_MAP_CN.md`：当前目标、代码入口与约束。",
                   "- `docs/simple/PRIMARY_METRICS.md`：Simple 主要指标与 CI。",
                   "- `docs/casino/2026-08-03_11_casino_belief_usable_planner_cn.md`：CaSiNo 方法。",
                   "- `docs/negotiationarena/NEGOTIATIONARENA_FINAL_REPORT_CN.md`、`V8_CONFIRMATORY_ANALYSIS.md`：NA 主矩阵与机制实验。",
                   "- `docs/shared/2026-09-15_代码阶段RelatedWork与Novelty实验说明_CN.md`：related work、novelty 与实验设计。",
                   f"- `{snapshot}`：本报告使用的 AgenticPay 运行中冻结快照。", ""]
    return "\n".join(lines) + "\n"


def _slide(prs, title: str, page: int, section: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, Inches(.11), TEAL)
    _textbox(slide, Inches(.62), Inches(.33), Inches(10.9), Inches(.67), title, 27, NAVY, True)
    _textbox(slide, Inches(.65), Inches(7.10), Inches(11.45), Inches(.25),
             "通用自然语言谈判项目阶段综合汇报  |  " + section, 10, GREY)
    _textbox(slide, Inches(12.25), Inches(7.08), Inches(.48), Inches(.25), str(page), 10, GREY,
             align=PP_ALIGN.RIGHT)
    return slide


def _note_boxes(slide, notes: list[str], start=1.25, gap=1.02, colors=None, size=15):
    for i, note in enumerate(notes):
        color = colors[i] if colors else NAVY
        y = Inches(start + i * gap)
        _box(slide, Inches(.68), y, Inches(11.95), Inches(.76), LIGHT, radius=True)
        _textbox(slide, Inches(.94), y + Inches(.14), Inches(11.42), Inches(.48), note, size, color,
                 color in (TEAL, GOLD, RED, GREEN))


def _metric_card(slide, x, y, w, title, value, note, color=TEAL):
    _box(slide, x, y, w, Inches(1.35), LIGHT, radius=True)
    _textbox(slide, x+Inches(.18), y+Inches(.16), w-Inches(.36), Inches(.28), title, 12, GREY, True)
    _textbox(slide, x+Inches(.18), y+Inches(.48), w-Inches(.36), Inches(.45), value, 24, color, True)
    _textbox(slide, x+Inches(.18), y+Inches(.98), w-Inches(.36), Inches(.25), note, 10, GREY)


def build_ppt(ap: dict, diag: dict, progress: dict, meta: dict, snapshot: Path, output: Path) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = PPT_W, PPT_H
    ap231 = _ap_means(ap["all231"])
    focal = _ap_means(ap["focal116"])
    physical = progress["physical_valid"]
    planned = progress["physical_expected"]
    # 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, PPT_H, NAVY)
    _box(slide, 0, 0, Inches(.20), PPT_H, TEAL)
    _textbox(slide, Inches(.92), Inches(.82), Inches(11.5), Inches(1.30),
             "通用自然语言谈判框架", 38, WHITE, True)
    _textbox(slide, Inches(.94), Inches(2.20), Inches(11.3), Inches(1.28),
             "Belief Model · Planner · Generator\n项目阶段综合汇报", 25, WHITE)
    _textbox(slide, Inches(.95), Inches(4.30), Inches(11.0), Inches(.80),
             "框架｜四环境进展｜Novelty｜下一步｜目标", 18, RGBColor(158, 222, 214))
    _textbox(slide, Inches(.95), Inches(6.12), Inches(11.0), Inches(.42),
             "2026-09-16 · AgenticPay 数据截止 " + meta["cutoff_utc"], 12, WHITE)
    page = 2
    # 2
    slide = _slide(prs, "执行摘要", page, "Overview")
    _note_boxes(slide, [
        "框架：canonical state → evidence-calibrated belief → legal candidates → planner → locked execution。",
        "结果：Simple 有确认性提升；CaSiNo 有 point gain；AgenticPay 有强单-seed阶段信号；NA 角色依赖。",
        "认识：belief accuracy 不等于 decision value，continuous update 也未稳定胜过 static/frozen。",
        "阶段：shared architecture 已成形，shared frozen policy 尚未完成；当前优先闭合 AgenticPay 三 seed。",
        "论文：贡献应是安全、可执行、可因果验证的 belief-to-action interface。",
    ], start=1.24, gap=1.04, colors=[TEAL, GREEN, GOLD, RED, NAVY], size=15)
    page += 1
    # 3
    slide = _slide(prs, "希望解决的核心问题", page, "Research goal")
    _metric_card(slide, Inches(.66), Inches(1.35), Inches(3.78), "识别", "What can we know?", "自然语言证据与不确定性", BLUE)
    _metric_card(slide, Inches(4.78), Inches(1.35), Inches(3.78), "决策", "How does belief act?", "probe / offer / accept / concede", TEAL)
    _metric_card(slide, Inches(8.90), Inches(1.35), Inches(3.78), "安全", "When should it abstain?", "错误 belief 与 fallback", GOLD)
    _box(slide, Inches(.66), Inches(3.25), Inches(12.02), Inches(2.65), LIGHT, radius=True)
    _textbox(slide, Inches(.98), Inches(3.57), Inches(11.42), Inches(.48),
             "最终目标", 17, TEAL, True)
    _textbox(slide, Inches(.98), Inches(4.08), Inches(11.40), Inches(1.45),
             "冻结同一 belief factor、candidate feature、response prediction、planner objective 与 reliability gate；"
             "跨 Simple、CaSiNo、AgenticPay、NegotiationArena 优化各自官方 focal reward，并用因果干预解释收益。", 19)
    page += 1
    # 4
    slide = _slide(prs, "项目的关键认识", page, "Scientific thesis")
    _textbox(slide, Inches(.75), Inches(1.32), Inches(11.8), Inches(.58),
             "Belief accuracy  ≠  Action quality  ≠  Official reward", 27, RED, True, PP_ALIGN.CENTER)
    _note_boxes(slide, [
        "ANL：continuous preference estimate 更好，center utility 反而低于 static。",
        "CaSiNo：P1 score 提升，但 belief top-1 只有约 0.38–0.40。",
        "NegotiationArena：oracle 有 headroom，learned/frozen/shuffled 的次序依角色变化。",
        "AgenticPay：大幅收益同时来自合同、路由、terminal 与 timeout 修复，不能全归因于 belief。",
    ], start=2.20, gap=1.05, colors=[GOLD, GOLD, GOLD, GOLD], size=15)
    page += 1
    # 5 architecture
    slide = _slide(prs, "统一执行链", page, "Framework")
    labels = ["Adapter", "Canonical\nstate/events", "Belief +\nreliability", "Candidate\nfrontier",
              "Planner", "Selection\nvalidator", "Locked\nrenderer", "Official\nscorer"]
    x0, width, gap = .38, 1.38, .20
    for i, label in enumerate(labels):
        x = Inches(x0 + i*(width+gap))
        fill = TEAL if i in (2,4) else BLUE if i in (0,1,3) else GOLD if i in (5,6) else NAVY
        _box(slide, x, Inches(2.12), Inches(width), Inches(1.28), fill, radius=True)
        _textbox(slide, x+Inches(.06), Inches(2.43), Inches(width-.12), Inches(.64), label, 13, WHITE, True, PP_ALIGN.CENTER)
        if i < len(labels)-1:
            _textbox(slide, x+Inches(width), Inches(2.48), Inches(gap), Inches(.38), "→", 17, GREY, True, PP_ALIGN.CENTER)
    _box(slide, Inches(.75), Inches(4.36), Inches(11.84), Inches(1.28), LIGHT, radius=True)
    _textbox(slide, Inches(1.00), Inches(4.64), Inches(11.32), Inches(.77),
             "LLM 负责开放语言抽取与表达；算法层负责证据、候选、utility、风险、选择和动作一致性。", 18, NAVY, True, PP_ALIGN.CENTER)
    page += 1
    # 6 belief
    slide = _slide(prs, "Belief：有来源、可拒绝、按对手分开", page, "Framework")
    _ppt_table(slide, ["Factor", "表示内容", "证据/控制"], [
        ["Preference", "issue ranking / weights", "offer delta、明确陈述"],
        ["Reservation / aspiration", "interval / posterior", "accept/reject、边界证据"],
        ["Response policy", "accept / counter / reject / exit", "候选条件响应"],
        ["Identity", "per-counterparty state", "seller/buyer 路由"],
        ["Regime", "stationary / change point", "旧/新 evidence mixture"],
        ["Reliability", "trust / abstention", "grounding、time、coverage"],
    ], Inches(.60), Inches(1.25), Inches(12.15), Inches(4.94), widths=[.22,.37,.41], font_size=14)
    _textbox(slide, Inches(.75), Inches(6.41), Inches(11.7), Inches(.34),
             "低可靠性时不强行利用 belief：退化到 safe candidate / frozen strong baseline。", 14, GOLD, True)
    page += 1
    # 7 planner
    slide = _slide(prs, "Planner：belief 必须改变结构化决策", page, "Framework")
    _textbox(slide, Inches(.70), Inches(1.26), Inches(11.9), Inches(.62),
             "Q(a) = E[reward proxy | a,b] − risk − timeout + decision-relevant information gain", 22, TEAL, True, PP_ALIGN.CENTER)
    _ppt_table(slide, ["候选类型", "作用", "关键约束"], [
        ["Exploit", "高 own utility + 足够 accept prob", "IR / legality"],
        ["Probe", "区分会改变后续最优动作的 belief", "即时成本与退出风险"],
        ["Reciprocal", "让步绑定自身高价值回报", "uncompensated concession budget"],
        ["Safe", "belief 不确定时控制 downside", "CVaR / robust floor"],
        ["Fallback", "deadline / terminal 安全", "强基线、可执行"],
    ], Inches(.68), Inches(2.13), Inches(11.95), Inches(3.78), widths=[.19,.45,.36], font_size=14)
    _textbox(slide, Inches(.76), Inches(6.30), Inches(11.6), Inches(.40),
             "主指标始终是 benchmark official reward；belief calibration 只是机制诊断。", 14, RED, True)
    page += 1
    # 8 execution safety
    slide = _slide(prs, "Generator / Adapter / Validator：策略与语言解耦", page, "Framework")
    _note_boxes(slide, [
        "Adapter：解析状态、枚举合法动作、计算己方 utility、处理合同语法与路由。",
        "Selection validator：检查 IR、settlement eligibility、terminal/accept 边界。",
        "Action lock：先锁定 seller / price / quantity / issues / ACCEPT，再生成语言。",
        "Protocol validator：检查 parser 可读性与语义一致，只做 minimal repair。",
        "多 seller：每个 counterparty 单独 belief/state；禁止混合归因。",
    ], start=1.25, gap=1.02, colors=[BLUE, GOLD, TEAL, GOLD, BLUE], size=15)
    page += 1
    # 9 maturity
    slide = _slide(prs, "当前实现成熟度", page, "Code status")
    _ppt_table(slide, ["环境", "Shared core 接入", "当前成熟点", "仍需统一"], [
        ["Simple", "高", "frontier / residual / action lock", "新 split、第二 seller"],
        ["AgenticPay", "中", "contract / per-seller / validator", "拆语法、role gate、router"],
        ["CaSiNo", "较低", "allocation candidates / chooser", "shared belief/planner"],
        ["NegotiationArena", "较低", "factorized belief / interventions", "一个 frozen Ours"],
    ], Inches(.55), Inches(1.35), Inches(12.25), Inches(3.83), widths=[.16,.17,.38,.29], font_size=14)
    _box(slide, Inches(.65), Inches(5.55), Inches(12.0), Inches(.90), LIGHT, radius=True)
    _textbox(slide, Inches(.95), Inches(5.78), Inches(11.42), Inches(.46),
             "真实边界：architecture 已统一，policy 尚未完全统一。", 19, RED, True, PP_ALIGN.CENTER)
    page += 1
    # 10 dashboard
    slide = _slide(prs, "四主环境进展总览", page, "Results")
    _ppt_table(slide, ["环境", "当前证据", "状态", "缺口"], [
        ["Simple", "128×3；V6.3=0.5130", "确认性正结果", "external held-out"],
        ["CaSiNo", "official 100；P1=22.17–22.30", "有希望", "multi-rollout CI"],
        ["AgenticPay", f"seed1 all231+focal；{physical}/{planned}", "正式矩阵运行中", "seed2/3"],
        ["NegotiationArena", "~13k episodes；OS+V8因果矩阵", "混合/角色依赖", "一个 frozen Ours"],
    ], Inches(.51), Inches(1.25), Inches(12.32), Inches(4.15), widths=[.17,.35,.22,.26], font_size=14)
    _textbox(slide, Inches(.72), Inches(5.80), Inches(11.8), Inches(.48),
             "各环境指标量纲不同：只能做环境内 paired comparison，不能跨行平均。", 15, GOLD, True, PP_ALIGN.CENTER)
    page += 1
    # 11 Simple
    slide = _slide(prs, "Simple：目前最清楚的 end-to-end 正结果", page, "Results")
    _ppt_table(slide, ["Variant", "Mean reward", "相对 CoT", "相对 full"], [
        ["Direct", "0.0961", "−0.3104", "−0.3503"],
        ["CoT", "0.4065", "—", "−0.0399"],
        ["Historical full", "0.4464", "+0.0399", "—"],
        ["V5.9", "0.4981", "+0.0916", "+0.0517"],
        ["V6.3 conservative AWR", "0.5130", "+0.1066", "+0.0666"],
    ], Inches(.64), Inches(1.27), Inches(12.0), Inches(3.87), widths=[.34,.20,.23,.23], font_size=15)
    _note_boxes(slide, [
        "V6.3−CoT 95% CI [0.0581, 0.1560]；V6.3−full [0.0203, 0.1118]。",
        "V6.3−V5.9 CI 跨 0：AWR training 的独立增量尚未证实。",
    ], start=5.44, gap=.72, colors=[GREEN, GOLD], size=13)
    page += 1
    # 12 casino
    slide = _slide(prs, "CaSiNo：multi-issue 候选规划有收益信号", page, "Results")
    _ppt_table(slide, ["Run", "Direct P1 / agree", "Full", "Chooser P1 / agree", "Belief top-1"], [
        ["07-29", "18.73 / .99", "21.62", "22.30 / .95", ".40"],
        ["08-03", "17.40 / .94", "21.66", "22.17 / .95", ".38"],
    ], Inches(.54), Inches(1.35), Inches(12.28), Inches(2.25), widths=[.13,.23,.17,.28,.19], font_size=15)
    _note_boxes(slide, [
        "有效机制：枚举 allocation + exact own utility + candidate-ID chooser + action lock。",
        "限制：单 rollout；agreement 略降；对手得分下降；belief top-1 不高。",
        "下一步：official 100 × 3+ rollouts，paired P1/joint/agreement CI 与 belief interventions。",
    ], start=4.02, gap=.90, colors=[TEAL, GOLD, NAVY], size=14)
    page += 1
    # 13 AgenticPay
    slide = _slide(prs, "AgenticPay：seed 1 all-231 与 focal 已闭合", page, "Results")
    _metric_card(slide, Inches(.63), Inches(1.30), Inches(3.82), "正式 seed 1", "1504 / 1504", "all-231 + focal；0 unresolved", GREEN)
    _metric_card(slide, Inches(4.75), Inches(1.30), Inches(3.82), "V60 task score", _fmt(ap231["V60"]["official_buyer_score"],2), "single-seed阶段值", TEAL)
    _metric_card(slide, Inches(8.87), Inches(1.30), Inches(3.82), "实际 rollout 进度", f"{100*physical/planned:.1f}%", f"{physical}/{planned}", GOLD)
    rows = [[name, _fmt(entry["official_buyer_score"],2), _fmt(entry["agreement_rate"],3)]
            for name, entry in ap231.items()]
    _ppt_table(slide, ["Buyer", "task-level score", "agreement"], rows,
               Inches(.69), Inches(3.24), Inches(5.45), Inches(2.75), widths=[.40,.34,.26], font_size=14)
    _box(slide, Inches(6.47), Inches(3.24), Inches(6.20), Inches(2.75), LIGHT, radius=True)
    _textbox(slide, Inches(6.75), Inches(3.53), Inches(5.65), Inches(1.95),
             "历史 only_multi_seller 29×3：\nV60 30.7184；显著高于 CoT/full；\n相对 Direct CI 跨 0。\n\nseed 2 的 family-29 已完成，all-116 正在运行。", 15)
    page += 1
    # 14 topology + focal
    slide = _slide(prs, "AgenticPay：拓扑异质性与 focal Buyer 1", page, "Results")
    v60_families = ap["all231"]["mean_by_variant"][OURS]["by_task_family"]
    baseline_keys = ["direct_prompt", "cot_prompt", "full_framework"]
    topology_rows = []
    for family, entry in v60_families.items():
        best = max(ap["all231"]["mean_by_variant"][key]["by_task_family"][family]["official_buyer_score"]
                   for key in baseline_keys)
        topology_rows.append([family, _fmt(entry["official_buyer_score"],1), _fmt(best,1),
                              _fmt(entry["official_buyer_score"]-best,1)])
    _ppt_table(slide, ["Family", "V60", "best base", "Δ"], topology_rows,
               Inches(.42), Inches(1.18), Inches(7.45), Inches(5.62), widths=[.57,.14,.16,.13], font_size=10)
    focal_rows = [[name, f"{entry.get('n',0)}/116", _fmt(entry.get("official_buyer_score"),2),
                   _fmt(entry.get("buyer1_native_reward"),2), _fmt(entry.get("buyer1_selected_rate"),2)]
                  for name, entry in focal.items()]
    _ppt_table(slide, ["Focal", "n", "official", "B1 reward", "selected"], focal_rows,
               Inches(8.05), Inches(1.18), Inches(4.88), Inches(3.50),
               widths=[.25,.14,.20,.23,.18], font_size=10)
    _box(slide, Inches(8.05), Inches(5.04), Inches(4.88), Inches(1.50), LIGHT, radius=True)
    _textbox(slide, Inches(8.28), Inches(5.28), Inches(4.42), Inches(1.05),
             "single_buyer_product_seller 是负迁移点。\nfocal seed 1 已完整；不自造 focal BuyerScore，等待三 seed CI。", 13, GOLD, True)
    page += 1
    # 15 NA
    slide = _slide(prs, "NegotiationArena：有因果证据，但强烈角色依赖", page, "Results")
    _ppt_table(slide, ["Setting", "Direct", "OS", "历史 best", "Δ vs OS"], [
        ["Buyer", "7.77", "12.76", "V3.3 13.11", "+0.35"],
        ["Seller", "18.08", "19.13", "V3.3 16.95", "−2.18"],
        ["Resource first", "12.34", "40.57", "V5 18.45", "−22.12"],
        ["Resource second", "9.75", "11.88", "V3.3 22.47", "+10.59"],
    ], Inches(.55), Inches(1.22), Inches(12.28), Inches(3.38), widths=[.27,.15,.15,.25,.18], font_size=14)
    _note_boxes(slide, [
        "Preference belief 会造成 same-state action flip；oracle 在 Buyer/Seller 有明显 headroom。",
        "Frozen/shuffled 有时不弱于 learned；response-policy action flip 接近 0。",
        "历史 best-per-setting 不能拼成统一 Ours；必须冻结一个版本重跑四设置。",
    ], start=4.95, gap=.68, colors=[GREEN, GOLD, RED], size=12)
    page += 1
    # 16 auxiliary
    slide = _slide(prs, "辅助实验：负结果也是核心证据", page, "Mechanism")
    _ppt_table(slide, ["Track", "代表结果", "说明"], [
        ["ANL 2024", "Static .5808 > Continuous .5699", "continuous 不自动优于 static"],
        ["ANL 2025", "Static .5662 > Continuous .4367；Oracle .6110", "belief 有潜力，但 coupling 失败"],
        ["LLM-Deliberation", "N−1 agree .80；21 parse errors", "多方 pilot；角色泄漏/shortcut"],
    ], Inches(.55), Inches(1.42), Inches(12.25), Inches(3.20), widths=[.20,.35,.45], font_size=15)
    _box(slide, Inches(.67), Inches(5.05), Inches(11.98), Inches(1.25), LIGHT, radius=True)
    _textbox(slide, Inches(.97), Inches(5.31), Inches(11.40), Inches(.80),
             "结论：先验证 belief 是否改变正确行动，再训练更深 belief；不能用 prediction accuracy 替代 negotiation utility。", 17, RED, True, PP_ALIGN.CENTER)
    page += 1
    # 17 lessons
    slide = _slide(prs, "跨环境：什么已经有效，什么反复失败", page, "Lessons")
    _ppt_table(slide, ["较可靠", "反复失败/未证实"], [
        ["legal candidates + action lock", "belief JSON 直接拼 prompt"],
        ["evidence provenance + abstention", "continuous 一定优于 static/frozen"],
        ["terminal / accept / timeout safety", "更深搜索自动提高 reward"],
        ["per-counterparty state", "multi-seller 历史合并"],
        ["conservative residual", "offline policy 覆盖安全 base"],
        ["official reward + error audit", "用 surrogate/错误行解释性能"],
    ], Inches(.60), Inches(1.25), Inches(12.15), Inches(5.12), widths=[.50,.50], font_size=15)
    page += 1
    # 18 novelty
    slide = _slide(prs, "Related work 之后，Novelty 在哪里", page, "Novelty")
    _ppt_table(slide, ["Prior art", "已覆盖", "我们必须多做"], [
        ["Opponent Simulation", "simulator + BoN best response", "显式 reliability、复杂合同、causal audit"],
        ["GENEGO / pref. estimation", "结构化偏好估计", "action-conditional response + decision value"],
        ["MIND", "hidden willingness", "自然 evidence、无 truth fallback"],
        ["HAR", "agenda / tactic", "belief-conditioned contingency + safety"],
        ["Counterparty Modeling…", "猜对不等于战略", "互惠 ledger + action→reward 证据"],
    ], Inches(.50), Inches(1.18), Inches(12.36), Inches(4.50), widths=[.23,.32,.45], font_size=13)
    _textbox(slide, Inches(.67), Inches(5.95), Inches(12.0), Inches(.58),
             "候选贡献：factorized evidence belief + belief-usable planner + safe executable interface + causal evaluation。", 16, TEAL, True, PP_ALIGN.CENTER)
    page += 1
    # 19 baselines
    slide = _slide(prs, "最终实验矩阵：不只比弱 Prompt", page, "Evaluation")
    _ppt_table(slide, ["层", "Baseline / Ablation", "目的"], [
        ["Prompting", "native / Direct / CoT / historical full", "控制 prompt 与 history"],
        ["Prior art", "OS / OG-Narrator-style / preference estimator / HAR-style", "直接竞争"],
        ["Belief", "no / static / frozen / shuffled / wrong / oracle", "识别 belief 因果贡献"],
        ["Planner", "no probe / no contingency / no reciprocity", "识别决策机制"],
        ["Safety", "no gate / no validator / no action lock", "识别协议工程贡献"],
        ["Training", "no AWR residual", "识别训练增量"],
    ], Inches(.49), Inches(1.20), Inches(12.38), Inches(4.98), widths=[.16,.51,.33], font_size=13)
    _textbox(slide, Inches(.70), Inches(6.40), Inches(11.8), Inches(.31),
             "固定 focal agent 之外的一切；按 task/scenario 聚类 paired CI；基础设施错误单列。", 13, GOLD, True, PP_ALIGN.CENTER)
    page += 1
    # 20 gates
    slide = _slide(prs, "当前阶段：G0 收尾，G1/G2 统一之前", page, "Stage gates")
    _ppt_table(slide, ["Gate", "问题", "当前状态", "下一门槛"], [
        ["G0", "协议有效？", "AgenticPay seed1 all231+focal通过；seed2进行中", "0 unresolved errors"],
        ["G1", "预测有效？", "局部、不稳定", "优于 fixed prior"],
        ["G2", "决策有效？", "NA preference 通道存在", "跨环境 action flip"],
        ["G3", "收益有效？", "Simple 强；其余混合/阶段性", "paired official reward"],
        ["G4", "泛化有效？", "未通过", "四环境 + 第二 backbone"],
    ], Inches(.55), Inches(1.25), Inches(12.25), Inches(4.65), widths=[.10,.23,.40,.27], font_size=14)
    _textbox(slide, Inches(.74), Inches(6.20), Inches(11.75), Inches(.45),
             "顺序：先把数据变得可信，再证明预测，再证明行动，最后证明收益与泛化。", 15, RED, True, PP_ALIGN.CENTER)
    page += 1
    # 21 roadmap
    slide = _slide(prs, "接下来：五个工作包", page, "Roadmap")
    _ppt_table(slide, ["优先级", "工作", "完成标准"], [
        ["P0", "AgenticPay seed2/3", "三 seed CI；0 unresolved；错误/resume 审计"],
        ["P1", "冻结 shared method", "CandidateFeature / ResponsePrediction / gate spec"],
        ["P2", "四环境确认实验", "official reward + paired CI + cost"],
        ["P3", "belief causal controls", "posterior→rank→action→reward 链"],
        ["P4", "训练、第二 backbone、复现", "unseen seller/profile；artifact 与 release"],
    ], Inches(.55), Inches(1.28), Inches(12.25), Inches(4.72), widths=[.12,.37,.51], font_size=14)
    _textbox(slide, Inches(.74), Inches(6.27), Inches(11.75), Inches(.42),
             "先冻结方法，再进入 confirmatory test；看过 test trajectory 的改动必须用新 split。", 14, GOLD, True, PP_ALIGN.CENTER)
    page += 1
    # 22 goals
    slide = _slide(prs, "希望达成的最终结果", page, "Target outcomes")
    _metric_card(slide, Inches(.62), Inches(1.25), Inches(3.86), "最低可发表", "Executable + auditable", "Simple正结果 + 复杂stress test", BLUE)
    _metric_card(slide, Inches(4.74), Inches(1.25), Inches(3.86), "目标", "Frozen cross-env method", "两类环境 paired CI + safe fallback", TEAL)
    _metric_card(slide, Inches(8.86), Inches(1.25), Inches(3.86), "强结果", "Generalization", "第二backbone + unseen opponent", GREEN)
    _note_boxes(slide, [
        "论文：Decision-Calibrated Belief-Usable Planning for Executable Language Negotiation。",
        "系统：一套 shared interface + benchmark adapters + validators + reproducible manifests。",
        "证据：official reward、causal interventions、cost frontier、失败和负结果同时可审计。",
    ], start=3.25, gap=1.00, colors=[TEAL, BLUE, GOLD], size=15)
    page += 1
    # 23 decision branches
    slide = _slide(prs, "保持结论诚实：预先定义决策分支", page, "Research discipline")
    _ppt_table(slide, ["如果发生", "论文如何调整"], [
        ["AgenticPay 三 seed 不超过 Direct", "复杂 topology stress test + 安全退化，不称 universal winner"],
        ["learned 不胜 frozen/shuffled", "不宣称动态 belief；保留 planner/validator 贡献"],
        ["四环境不能共用 frozen planner", "universal 限定为 schema/interface/design principles"],
        ["第二 backbone 不复现", "明确 model-specific 限制"],
    ], Inches(.58), Inches(1.34), Inches(12.18), Inches(3.78), widths=[.37,.63], font_size=15)
    _box(slide, Inches(.70), Inches(5.52), Inches(11.92), Inches(.94), LIGHT, radius=True)
    _textbox(slide, Inches(.97), Inches(5.73), Inches(11.35), Inches(.50),
             "目标不是让每张表都赢，而是知道 belief 何时有用、何时应被拒绝，以及为什么。", 18, NAVY, True, PP_ALIGN.CENTER)
    page += 1
    # 24 close
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, PPT_H, NAVY)
    _textbox(slide, Inches(.85), Inches(1.00), Inches(11.6), Inches(1.20),
             "当前结论", 36, WHITE, True, PP_ALIGN.CENTER)
    _textbox(slide, Inches(1.08), Inches(2.36), Inches(11.18), Inches(2.25),
             "我们已经建立可审计的 belief—candidate—decision—execution 闭环，\n"
             "并获得跨环境的正结果与关键负证据。\n\n"
             "下一步：完成正式矩阵，冻结共同 planner，证明同一机制真正跨环境工作。",
             23, WHITE, False, PP_ALIGN.CENTER)
    _textbox(slide, Inches(.94), Inches(6.38), Inches(11.4), Inches(.31),
             "AgenticPay snapshot: " + str(snapshot), 9, RGBColor(186, 199, 211), False, PP_ALIGN.CENTER)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agenticpay_root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ppt", type=Path, required=True)
    args = parser.parse_args()
    root = args.agenticpay_root.resolve()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot = root / f"project_briefing_snapshot_{stamp}"
    snapshot.mkdir(parents=True, exist_ok=False)
    meta = freeze_project(root, snapshot)
    ap, diagnostics = collect(snapshot)
    progress = collect_progress(snapshot)
    report_path, ppt_path = args.report.resolve(), args.ppt.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(ap, diagnostics, progress, meta, snapshot), encoding="utf-8")
    build_ppt(ap, diagnostics, progress, meta, snapshot, ppt_path)
    status = {
        "status": "project_progress_briefing", "cutoff_utc": meta["cutoff_utc"],
        "snapshot": str(snapshot), "report": str(report_path), "ppt": str(ppt_path),
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "ppt_sha256": hashlib.sha256(ppt_path.read_bytes()).hexdigest(),
        "agenticpay_valid": {stage: result.get("unique_valid_cells", 0) for stage, result in ap.items()},
        "agenticpay_plan_progress": {
            stage: {"valid": result.get("unique_valid_cells", 0), "expected": result.get("expected_cells")}
            for stage, result in progress["stages"].items()
        },
        "physical_valid": progress["physical_valid"],
        "physical_expected": progress["physical_expected"],
    }
    (snapshot / "project_briefing_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
