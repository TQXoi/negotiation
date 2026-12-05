"""Build a Chinese final research report and editable PPT after the formal matrix closes.

The default command refuses partial or dirty data. Run with the research Python:
    python -m tools.build_agenticpay_final_briefing RUN_ROOT
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from tools.analyze_agenticpay_formal_matrix import STAGES, analyze
from tools.report_agenticpay_formal_matrix import LABELS, post_repair_error_counts
from tools.audit_agenticpay_formal import is_api_failure


SEEDS = (20260915, 20260916, 20260917)
STAGE_LABEL = {
    "family29": "多商品×多卖家 29",
    "all116": "四拓扑 all-116",
    "all231": "八拓扑 all-231",
    "focal116": "多买家 Buyer 1 focal-116",
}
FONT = "Microsoft YaHei"
NAVY = RGBColor(18, 35, 57)
BLUE = RGBColor(27, 91, 139)
TEAL = RGBColor(0, 125, 121)
GOLD = RGBColor(204, 135, 38)
GREY = RGBColor(92, 106, 119)
LIGHT = RGBColor(236, 243, 248)
WHITE = RGBColor(255, 255, 255)
PPT_W, PPT_H = Inches(13.333), Inches(7.5)


def _lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt(value: object, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _ci(value: object) -> str:
    return "—" if value is None else f"[{_fmt(value[0])}, {_fmt(value[1])}]"


def _signal(delta: object, ci: object) -> str:
    if delta is None or ci is None:
        return "无法判定"
    low, high = ci
    if low > 0:
        return "区间全正"
    if high < 0:
        return "区间全负"
    return "区间跨 0"


def _verify(root: Path, seeds: tuple[int, ...]) -> tuple[dict, dict, dict]:
    """Require every task cell, stage marker, frozen protocol, and post-repair runner integrity."""
    results = {stage: analyze(root, list(seeds), stage) for stage in STAGES}
    for stage, result in results.items():
        if not result.get("complete"):
            raise ValueError(f"{stage} incomplete: {result.get('unique_valid_cells')}/{result.get('expected_cells')}")
        for entry in result["audits"]:
            if not entry.get("clean") or entry.get("unresolved_error_rows"):
                raise ValueError(f"{stage} seed {entry.get('seed')} strict audit failed")
    frozen = None
    histories: dict[str, list[dict]] = {}
    for seed in seeds:
        for population, required in (
            ("all_buyers", {"smoke_task5", "family29", "all116", "all231"}),
            ("focal_buyer1", {"focal116"}),
        ):
            run_dir = root / f"seed_{seed}" / population
            events = _lines(run_dir / "stage_history.jsonl")
            completed = {e.get("stage") for e in events if e.get("status") == "complete"}
            if not required.issubset(completed):
                raise ValueError(f"Missing completed stage markers: seed {seed}, {population}")
            histories[f"seed_{seed}/{population}"] = events
            for stage in required:
                manifest = json.loads((run_dir / f"{stage}.manifest.json").read_text(encoding="utf-8"))
                config = manifest["config"]
                fingerprint = (config["buyer_model"], config["seller_model"], config["seller_variant"],
                               config["context_policy"], config["planner_checkpoint"])
                if frozen is None:
                    frozen = fingerprint
                elif fingerprint != frozen:
                    raise ValueError(f"Frozen buyer/seller/context/checkpoint mismatch: {run_dir}/{stage}")
                if config.get("request_seed_base") != seed:
                    raise ValueError(f"Request seed mismatch: {run_dir}/{stage}")
    post = post_repair_error_counts(root, list(seeds))
    if post["pending"] or post["adapter_or_runner_error_rows"]:
        raise ValueError(f"Post-repair adapter/runner errors or unknown boundary: {post}")
    # The all-116 cells are a subset of all-231; only physical JSONL lines are
    # counted here, so an error is not reported twice merely through two audits.
    raw = []
    for seed in seeds:
        for population in ("all_buyers", "focal_buyer1"):
            raw.extend(_lines(root / f"seed_{seed}" / population / "task_results.jsonl"))
    errors = [r for r in raw if r.get("status") == "error" or r.get("error")]
    diagnostics = {
        "raw_rows": len(raw), "historical_error_rows": len(errors),
        "historical_api_rows": sum(is_api_failure(r) for r in errors),
        "historical_runner_rows": sum(not is_api_failure(r) for r in errors),
        "post_repair": post,
        "histories": histories,
        "checkpoint_sha256": (root / "checkpoint.sha256").read_text(encoding="utf-8").split()[0],
        "code_commit": (root / "code_commit.txt").read_text(encoding="utf-8").strip(),
        "model_server": json.loads((root / "model_server_config.json").read_text(encoding="utf-8")),
        "protocol_events": _lines(root / "protocol_events.jsonl"),
        "frozen": frozen,
    }
    return results, diagnostics, {"seeds": seeds, "root": str(root)}


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
            + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def render_report(results: dict, diag: dict, protocol: dict) -> str:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    seeds = protocol["seeds"]
    lines = [
        "# AgenticPay 修复后正式配对实验：完成汇报总结",
        "",
        f"生成时间：{now}。正式 run root：`{protocol['root']}`。",
        "",
        "## 执行摘要",
        "",
        "本次完成 Direct、CoT、full framework、V60 的同 task×seed 配对比较："
        "多商品×多卖家 29、四拓扑 all-116、八拓扑 all-231，以及只替换 Buyer 1 的多买家 focal-116。"
        "所有阶段、所有种子严格审计闭合；错误行只保留审计，不进入任何 reward 或 agreement 分母。",
        "",
    ]
    lines += _table(
        ["阶段", "任务/seed", "种子", "唯一有效格/预期", "未解决错误"],
        [[STAGE_LABEL[s], str(r["tasks"]), str(len(seeds)),
          f"{r['unique_valid_cells']}/{r['expected_cells']}",
          str(sum(int(a.get("unresolved_error_rows") or 0) for a in r["audits"]))]
         for s, r in results.items()])
    lines += ["", "family-29 是 all-116 的子集，all-116 又包含在 all-231 内；"
                   "三列覆盖率表示三种预先定义的分析总体，不能相加当成独立 episode。"
                   "focal-116 是另一个 Buyer 1 干预总体。", ""]
    lines += [
        "## 固定协议和可复现性", "",
        f"种子：{', '.join(map(str, seeds))}；Buyer/Seller 模型："
        f"`{diag['frozen'][0]}` / `{diag['frozen'][1]}`；seller policy：`{diag['frozen'][2]}`。",
        f"V60 planner checkpoint：`{diag['frozen'][4]}`，SHA256 `{diag['checkpoint_sha256']}`。"
        f"代码 commit `{diag['code_commit']}`；正式 run root 同时保留 runner patch、源码 SHA、"
        "服务启动配置和协议事件记录。",
        f"统一 context policy：`{json.dumps(diag['frozen'][3], ensure_ascii=False, sort_keys=True)}`。"
        "各变体共用 task manifest、seller 模型与 policy、task seed、request seed 基数；"
        "请求 seed 由完整请求内容确定，所以谈判分叉后的 seller 回复可以不同。",
        "",
        "## 四个总体的原生结果", "",
    ]
    for stage, r in results.items():
        focal = stage == "focal116"
        macro = stage == "all231"
        lines += [f"### {STAGE_LABEL[stage]}", ""]
        if macro:
            lines += [f"`only_multi_products` 无 top-level BuyerScore 的任务中，runner 用原生 per-product"
                      f" BuyerScore 算术平均作 task macro；本总体标记 {r['product_macro_score_cells']}"
                      " 个有效格。因此下表该列是 task-level score，含明确标注的 macro fallback，"
                      "不称为纯官方 top-level aggregate。", ""]
        if focal:
            lines += ["focal BuyerScore 直接抄取官方 aggregate summary；Buyer 1 native reward 和被选中率"
                      "另外独立报告。无成交的 `selected_buyer=null` 算未被选中；不自造 focal BuyerScore。", ""]
        headers = ["变体", "有效 n", "task-level score" if macro else
                   ("官方 aggregate BuyerScore" if focal else "官方 BuyerScore"), "agreement"]
        if focal:
            headers += ["Buyer 1 native reward", "Buyer 1 被选中率"]
        elif macro:
            headers += ["macro fallback 格"]
        rows = []
        for variant, entry in r["mean_by_variant"].items():
            row = [LABELS.get(variant, variant), str(entry["n"]),
                   _fmt(entry["official_buyer_score"]), _fmt(entry["agreement_rate"])]
            if focal:
                row += [_fmt(entry["buyer1_native_reward"]), _fmt(entry["buyer1_selected_rate"])]
            elif macro:
                row += [str(entry["product_macro_score_rows"])]
            rows.append(row)
        lines += _table(headers, rows) + [""]
        lines += ["分 task family：", ""]
        family_rows = []
        for variant, entry in r["mean_by_variant"].items():
            for family, family_entry in entry["by_task_family"].items():
                row = [family, LABELS.get(variant, variant), str(family_entry["n"]),
                       _fmt(family_entry["official_buyer_score"]),
                       _fmt(family_entry["agreement_rate"])]
                if focal:
                    row += [_fmt(family_entry["buyer1_native_reward"]),
                            _fmt(family_entry["buyer1_selected_rate"])]
                elif macro:
                    row += [str(family_entry["product_macro_score_rows"])]
                family_rows.append(row)
        family_headers = ["task family", "变体", "n", "score", "agreement"]
        if focal:
            family_headers += ["Buyer 1 reward", "Buyer 1 selected"]
        elif macro:
            family_headers += ["macro 格"]
        lines += _table(family_headers, family_rows) + [""]
        paired_rows = []
        for baseline, entry in r["paired_v60_minus_baseline"].items():
            delta, ci = entry["official_buyer_score_delta"], entry["official_buyer_score_cluster_bootstrap_95ci"]
            paired_rows.append([LABELS.get(baseline, baseline), str(entry["task_clusters"]),
                                _fmt(delta), _ci(ci), _signal(delta, ci)])
        lines += _table(["V60 − 对照", "task 聚类", "score Δ", "task-cluster bootstrap 95% CI", "区间"],
                        paired_rows) + [""]
        if focal:
            focal_rows = []
            for baseline, entry in r["paired_v60_minus_baseline"].items():
                delta, ci = entry["buyer1_native_reward_delta"], entry["buyer1_native_reward_cluster_bootstrap_95ci"]
                focal_rows.append([LABELS.get(baseline, baseline), _fmt(delta), _ci(ci), _signal(delta, ci)])
            lines += _table(["V60 − 对照", "Buyer 1 native reward Δ", "95% CI", "区间"], focal_rows) + [""]
    lines += [
        "## 错误、续跑与分母审计", "",
        f"最终原始 JSONL 共有 {diag['raw_rows']} 行，其中历史错误 {diag['historical_error_rows']} 行"
        f"（API {diag['historical_api_rows']}，adapter/runner {diag['historical_runner_rows']}）。"
        f"修复边界之后 API 错误 {diag['post_repair']['api_failure_rows']} 行、"
        f"adapter/runner 错误 {diag['post_repair']['adapter_or_runner_error_rows']} 行。"
        "全部历史错误保留原文和 attempt，均被有效格回填或留在非分母审计；"
        "最终每个 task×seed×variant 恰有一条有效行，0 未解决错误、0 有效重复。",
        "",
        "先前 40 条错误来自过严的官方 task 摘要命名校验，而不是策略失败；"
        "runner 修复后同 seed、manifest、seller、模型配置 resume，40 格回填。"
        "前期诊断 run 与正式总体隔离。协议事件与修复前后源码 SHA 保留在正式 run root。",
        "",
    ]
    resume_rows = []
    for key, events in diag["histories"].items():
        starts = [e for e in events if e.get("status") == "start_or_resume"]
        completes = [e for e in events if e.get("status") == "complete"]
        attempts = "; ".join(f"{e['stage']}#{e.get('attempt',1)}: prior {e.get('prior_raw_rows',0)}"
                              for e in starts)
        resume_rows.append([key, str(len(completes)), str(len(starts)), attempts])
    lines += _table(["seed/population", "完成阶段", "start/resume 事件", "阶段#attempt: 续跑前 raw 行"], resume_rows)
    lines += ["", "## 解释边界与后续实验", "",
              "paired Δ 定义为同 task、同 seed 的 V60 score 减对照 score，先对三 seed 求 task 均值，"
              "再以 task 为聚类 bootstrap（4000 次）。区间全正/全负仅说明本协议下的聚类区间位置；"
              "不代表跨模型、跨 seller 或跨 benchmark 的普适因果结论。",
              "all-231 的 product-macro fallback 与纯官方 top-level 分数应分别观察；"
              "focal aggregate 同时受其他原生 buyer 影响，Buyer 1 native reward/selection 才提供被替换个体的直接读数。",
              "建议依次：按 family 和典型 task 复核收益/失利机制；增加 seller/model swap 和 seed；"
              "做 belief、planner、generator 与 adapter/validator 消融；将统一协议迁移到 CaSiNo、"
              "NegotiationArena、AmazonHistory，并保留各 benchmark 原生评分，避免跨环境直接平均。",
              "", "## 复核入口", "",
              "各阶段 `{stage}.manifest.json`、`{stage}.audit.json`、`{stage}.analysis.json`、"
              "`stage_history.jsonl`、`task_results.jsonl`、`context_audit.jsonl` 在正式 run root。"
              "`tools/audit_agenticpay_formal.py` 和 `tools/analyze_agenticpay_formal_matrix.py`"
              " 可重算格有效性、均值和 task-cluster 区间。", ""]
    return "\n".join(lines) + "\n"


def _textbox(slide, x, y, w, h, text: str, size: int = 18,
             color= NAVY, bold=False, align=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(x, y, w, h)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.04)
    frame.margin_right = Inches(0.04)
    frame.margin_top = Inches(0.02)
    frame.margin_bottom = Inches(0.02)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return shape


def _box(slide, x, y, w, h, fill=LIGHT, line=None, radius=False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background() if line is None else None
    if line is not None:
        shape.line.color.rgb = line
    return shape


def _new_slide(prs, title: str, tag: str, page: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, Inches(0.11), TEAL)
    _textbox(slide, Inches(0.62), Inches(0.34), Inches(10.9), Inches(0.68), title, 28, NAVY, True)
    _textbox(slide, Inches(0.65), Inches(7.12), Inches(11.5), Inches(0.24),
             f"AgenticPay 正式配对实验  |  {tag}", 10, GREY)
    _textbox(slide, Inches(12.25), Inches(7.09), Inches(0.5), Inches(0.25), str(page), 10, GREY,
             align=PP_ALIGN.RIGHT)
    return slide


def _ppt_table(slide, headers: list[str], rows: list[list[str]], x, y, w, h,
               widths: list[float] | None = None, font_size=13):
    table = slide.shapes.add_table(len(rows)+1, len(headers), x, y, w, h).table
    table.first_row = True
    if widths:
        for col, fraction in zip(table.columns, widths):
            col.width = int(w * fraction)
    for r, cells in enumerate([headers] + rows):
        for c, value in enumerate(cells):
            cell = table.cell(r, c)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BLUE if r == 0 else (WHITE if r % 2 else LIGHT)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.05)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.name = FONT
                    run.font.size = Pt(font_size)
                    run.font.bold = r == 0
                    run.font.color.rgb = WHITE if r == 0 else NAVY
    return table


def _metric_slide(prs, stage: str, r: dict, page: int):
    slide = _new_slide(prs, STAGE_LABEL[stage] + "：变体均值", "原生评分", page)
    focal = stage == "focal116"
    macro = stage == "all231"
    headers = ["Buyer", "有效 n", "BuyerScore" if not macro else "task score", "成交率"]
    if focal:
        headers += ["Buyer 1 reward", "Buyer 1 选中率"]
    elif macro:
        headers += ["macro 格"]
    rows = []
    for variant, entry in r["mean_by_variant"].items():
        row = [LABELS.get(variant, variant), str(entry["n"]), _fmt(entry["official_buyer_score"], 2),
               _fmt(entry["agreement_rate"], 3)]
        if focal:
            row += [_fmt(entry["buyer1_native_reward"], 2), _fmt(entry["buyer1_selected_rate"], 3)]
        elif macro:
            row += [str(entry["product_macro_score_rows"])]
        rows.append(row)
    _ppt_table(slide, headers, rows, Inches(0.65), Inches(1.28), Inches(12.0), Inches(3.58),
               widths=([.20,.12,.17,.15,.20,.16] if focal else [.24,.14,.23,.20,.19] if macro else [.31,.18,.28,.23]),
               font_size=13)
    score_note = ("官方 aggregate BuyerScore；Buyer 1 reward/选中率是原生个体指标，无自造 focal 分数。"
                  if focal else
                  f"task-level score 含 {r['product_macro_score_cells']} 格 per-product 原生 BuyerScore 宏平均 fallback。"
                  if macro else "BuyerScore 直接来自官方 task summary；全部格为有效原生 episode。")
    _box(slide, Inches(0.65), Inches(5.20), Inches(12.0), Inches(1.15), LIGHT, radius=True)
    _textbox(slide, Inches(0.90), Inches(5.46), Inches(11.5), Inches(0.72), score_note, 16, NAVY)
    return slide


def _paired_slide(prs, results: dict, page: int):
    slide = _new_slide(prs, "V60 与 Direct / CoT / full：配对任务差值", "task-cluster CI", page)
    rows = []
    for stage, r in results.items():
        for baseline, entry in r["paired_v60_minus_baseline"].items():
            delta, ci = entry["official_buyer_score_delta"], entry["official_buyer_score_cluster_bootstrap_95ci"]
            rows.append([STAGE_LABEL[stage], LABELS.get(baseline, baseline), str(entry["task_clusters"]),
                         _fmt(delta,2), _ci(ci), _signal(delta,ci)])
    _ppt_table(slide, ["总体", "对照", "任务", "Δ", "95% CI", "区间"], rows,
               Inches(0.54), Inches(1.20), Inches(12.25), Inches(5.45),
               widths=[.22,.13,.09,.11,.27,.18], font_size=11)
    _textbox(slide, Inches(0.70), Inches(6.77), Inches(11.3), Inches(0.27),
             "Δ = V60 − 对照；同 task 三 seed 均值，按 task 聚类 bootstrap 4000 次。", 11, GREY)
    return slide


def build_ppt(results: dict, diag: dict, protocol: dict, output: Path) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = PPT_W, PPT_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, PPT_H, NAVY)
    _box(slide, Inches(0.0), Inches(0.0), Inches(0.20), PPT_H, TEAL)
    _textbox(slide, Inches(0.90), Inches(1.07), Inches(11.2), Inches(1.3),
             "AgenticPay 修复后正式配对实验", 36, WHITE, True)
    _textbox(slide, Inches(0.93), Inches(2.52), Inches(11.5), Inches(1.40),
             "Direct · CoT · full · V60\n29 / all-116 / all-231 / focal Buyer 1", 24, WHITE)
    _textbox(slide, Inches(0.94), Inches(5.98), Inches(10.9), Inches(0.75),
             f"三 seed：{', '.join(map(str, protocol['seeds']))}   |   完成后的严格审计数据", 16, WHITE)
    page = 2
    slide = _new_slide(prs, "实验协议：同任务、同卖家、同模型", "协议", page)
    _ppt_table(slide, ["维度", "冻结内容"], [
        ["任务覆盖", "29 ⊂ all-116 ⊂ all-231；focal-116 独立 Buyer 1 干预"],
        ["Buyer 条件", "Direct、CoT、full、V60；focal 加 repo native"],
        ["模型 / seller", "Qwen3-30B-A3B-Instruct-2507-base；原生 seller"],
        ["随机控制", "20260915 / 20260916 / 20260917；task RNG + request seed"],
        ["上下文", "12288 window；2048 output；2048 safety margin"],
    ], Inches(.65), Inches(1.28), Inches(12.0), Inches(4.85), widths=[.20,.80], font_size=15)
    _textbox(slide, Inches(.76), Inches(6.38), Inches(11.6), Inches(.40),
             "V60 checkpoint SHA256: " + diag["checkpoint_sha256"][:32] + "…", 12, GREY)
    page += 1
    slide = _new_slide(prs, "数据闭合与 reward 分母", "审计", page)
    _ppt_table(slide, ["阶段", "任务/seed", "有效/预期", "状态"],
               [[STAGE_LABEL[s], str(r["tasks"]), f"{r['unique_valid_cells']}/{r['expected_cells']}", "严格审计通过"]
                for s,r in results.items()],
               Inches(.68), Inches(1.35), Inches(11.9), Inches(3.38),
               widths=[.43,.17,.22,.18], font_size=15)
    _box(slide, Inches(.68), Inches(5.18), Inches(11.9), Inches(1.05), LIGHT, radius=True)
    _textbox(slide, Inches(.94), Inches(5.43), Inches(11.4), Inches(.60),
             "每 task×seed×variant 恰一条有效行；错误行保留审计，不算 no-deal，也不进入均值。", 16)
    page += 1
    for stage in STAGES:
        _metric_slide(prs, stage, results[stage], page)
        page += 1
    _paired_slide(prs, results, page)
    page += 1
    slide = _new_slide(prs, "多买家 focal：Buyer 1 个体读数", "个体指标", page)
    focal = results["focal116"]
    rows = []
    for baseline, entry in focal["paired_v60_minus_baseline"].items():
        delta, ci = entry["buyer1_native_reward_delta"], entry["buyer1_native_reward_cluster_bootstrap_95ci"]
        rows.append([LABELS.get(baseline, baseline), _fmt(delta,2), _ci(ci), _signal(delta,ci)])
    _ppt_table(slide, ["V60 − 对照", "Buyer 1 reward Δ", "task-cluster 95% CI", "区间"], rows,
               Inches(.66), Inches(1.28), Inches(12.0), Inches(3.20),
               widths=[.20,.22,.38,.20], font_size=14)
    _box(slide, Inches(.66), Inches(4.92), Inches(12.0), Inches(1.46), LIGHT, radius=True)
    _textbox(slide, Inches(.94), Inches(5.17), Inches(11.45), Inches(1.05),
             "主 score 是官方 aggregate BuyerScore；Buyer 1 native reward 与被选中率另列。"
             "选中为空值的无成交任务算未选中；只替换一个 BuyerAgent。", 16)
    page += 1
    slide = _new_slide(prs, "错误与续跑：保留原始审计，闭合有效格", "诊断", page)
    stats = [
        ["原始 JSONL", str(diag["raw_rows"]) + " 行"],
        ["历史错误", str(diag["historical_error_rows"]) + " 行；API " +
         str(diag["historical_api_rows"]) + "，runner " + str(diag["historical_runner_rows"])],
        ["修复后", "API " + str(diag["post_repair"]["api_failure_rows"]) +
         "，adapter/runner " + str(diag["post_repair"]["adapter_or_runner_error_rows"])],
        ["最终", "0 未解决错误；0 有效重复；每格唯一有效"],
    ]
    _ppt_table(slide, ["项目", "审计记录"], stats, Inches(.64), Inches(1.28), Inches(12.0), Inches(3.72),
               widths=[.25,.75], font_size=16)
    retry_count = sum(1 for events in diag["histories"].values() for e in events
                      if e.get("status") == "start_or_resume" and int(e.get("attempt",1)) > 1)
    _box(slide, Inches(.64), Inches(5.35), Inches(12.0), Inches(1.10), LIGHT, radius=True)
    _textbox(slide, Inches(.94), Inches(5.60), Inches(11.45), Inches(.70),
             f"正式 stage_history 记录 {retry_count} 次重试；修复前 40 条摘要命名误报回填，旧行只供审计。", 16)
    page += 1
    slide = _new_slide(prs, "如何解释这些结果", "边界", page)
    notes = [
        "分层看拓扑与 task family：aggregate 均值可能掩盖某些任务失利。",
        "all-231 含 per-product score 宏平均 fallback；须与纯 top-level score 区分。",
        "focal aggregate 受其他原生 buyer 影响；个体 reward/选中率是另一层读数。",
        "配对区间只覆盖当前模型、seller、manifest、seed；不能直接外推到不同 benchmark。",
    ]
    for i, note in enumerate(notes):
        y = Inches(1.40 + i * 1.24)
        _box(slide, Inches(.68), y, Inches(11.92), Inches(.93), LIGHT, radius=True)
        _textbox(slide, Inches(.97), y + Inches(.20), Inches(11.31), Inches(.58), note, 16)
    page += 1
    slide = _new_slide(prs, "后续科研实验", "下一步", page)
    plans = [
        ("01", "按 family 和典型任务复核 V60 的成功与失利机制"),
        ("02", "更换 seller/model，增加 seed，验证鲁棒性"),
        ("03", "belief / planner / generator 与 adapter / validator 消融"),
        ("04", "迁移 CaSiNo、NegotiationArena、AmazonHistory；各用原生评分"),
    ]
    for i, (number, note) in enumerate(plans):
        y = Inches(1.32 + i*1.30)
        _box(slide, Inches(.68), y, Inches(11.93), Inches(.99), LIGHT, radius=True)
        _textbox(slide, Inches(.98), y+Inches(.15), Inches(.72), Inches(.50), number, 23, TEAL, True)
        _textbox(slide, Inches(1.91), y+Inches(.24), Inches(10.42), Inches(.52), note, 17)
    page += 1
    slide = _new_slide(prs, "复核入口与原始材料", "复现", page)
    _textbox(slide, Inches(.75), Inches(1.37), Inches(11.8), Inches(4.70),
             "• 每阶段 manifest / audit / analysis JSON\n"
             "• task_results.jsonl、stage_history.jsonl、context_audit.jsonl\n"
             "• checkpoint.sha256、runner_worktree.patch、model_server_config.json\n"
             "• tools/audit_agenticpay_formal.py\n"
             "• tools/analyze_agenticpay_formal_matrix.py", 19)
    _textbox(slide, Inches(.76), Inches(6.34), Inches(11.7), Inches(.52),
             protocol["root"], 11, GREY)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ppt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    seeds = tuple(int(x) for x in args.seeds.split(","))
    results, diagnostics, protocol = _verify(root, seeds)
    report_path = args.report or root / "final_briefing_CN.md"
    ppt_path = args.ppt or root / "final_briefing_CN.pptx"
    report = render_report(results, diagnostics, protocol)
    # Render the PPT first so no finished-looking report exists if slide creation fails.
    build_ppt(results, diagnostics, protocol, ppt_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    status = {"status": "complete", "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "report": str(report_path), "ppt": str(ppt_path),
              "ppt_sha256": hashlib.sha256(ppt_path.read_bytes()).hexdigest(),
              "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
              "stages": {s: {"valid": r["unique_valid_cells"], "expected": r["expected_cells"]}
                         for s, r in results.items()},
              "post_repair_errors": diagnostics["post_repair"]}
    (root / "final_briefing_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2)+"\n",
                                                       encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
