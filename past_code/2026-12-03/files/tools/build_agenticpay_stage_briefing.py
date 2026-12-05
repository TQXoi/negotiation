"""Freeze the running AgenticPay matrix and build a clearly partial CN report/PPT."""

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

from tools.analyze_agenticpay_formal_matrix import STAGES, analyze
from tools.audit_agenticpay_formal import audit, is_api_failure
from tools.build_agenticpay_final_briefing import (
    BLUE, GOLD, GREY, LIGHT, NAVY, PPT_H, PPT_W, TEAL, WHITE,
    STAGE_LABEL, _box, _ci, _fmt, _ppt_table, _signal, _textbox,
)
from tools.report_agenticpay_formal_matrix import LABELS


SEED = 20260915
PLANNED_SEEDS = (20260915, 20260916, 20260917)
OURS = "universal_framework_v60_resilient_multiseller_settlement"


def _copy_complete_jsonl(source: Path, target: Path) -> dict:
    """Copy only newline-terminated records while the source may still be appended."""
    data = source.read_bytes()
    stop = data.rfind(b"\n") + 1
    complete = data[:stop]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(complete)
    return {
        "source": str(source), "snapshot": str(target), "bytes": len(complete),
        "lines": complete.count(b"\n"), "sha256": hashlib.sha256(complete).hexdigest(),
    }


def freeze(live_root: Path, snapshot: Path) -> dict:
    records = []
    for population in ("all_buyers", "focal_buyer1"):
        src = live_root / f"seed_{SEED}" / population
        dst = snapshot / f"seed_{SEED}" / population
        dst.mkdir(parents=True, exist_ok=True)
        records.append(_copy_complete_jsonl(src / "task_results.jsonl", dst / "task_results.jsonl"))
        history = src / "stage_history.jsonl"
        if history.exists():
            records.append(_copy_complete_jsonl(history, dst / "stage_history.jsonl"))
    all_src = live_root / f"seed_{SEED}" / "all_buyers"
    all_dst = snapshot / f"seed_{SEED}" / "all_buyers"
    for stage in ("family29", "all116", "all231"):
        shutil.copy2(all_src / f"{stage}.manifest.json", all_dst / f"{stage}.manifest.json")
    focal_src = live_root / f"seed_{SEED}" / "focal_buyer1" / "agenticpay_all_tasks_config.json"
    focal_dst = snapshot / f"seed_{SEED}" / "focal_buyer1" / "focal116.manifest.json"
    shutil.copy2(focal_src, focal_dst)
    for name in ("checkpoint.sha256", "code_commit.txt", "model_server_config.json", "protocol_events.jsonl"):
        path = live_root / name
        if path.exists():
            shutil.copy2(path, snapshot / name)
    metadata = {
        "kind": "running_experiment_snapshot",
        "cutoff_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "live_root": str(live_root), "seed_in_snapshot": SEED,
        "planned_seeds": list(PLANNED_SEEDS), "jsonl_files": records,
    }
    (snapshot / "snapshot_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def collect(snapshot: Path) -> tuple[dict, dict]:
    results = {stage: analyze(snapshot, [SEED], stage) for stage in STAGES}
    all_audit = audit(snapshot / f"seed_{SEED}" / "all_buyers",
                      snapshot / f"seed_{SEED}" / "all_buyers" / "all231.manifest.json")
    focal_audit = audit(snapshot / f"seed_{SEED}" / "focal_buyer1",
                        snapshot / f"seed_{SEED}" / "focal_buyer1" / "focal116.manifest.json")
    raw_errors = []
    for population in ("all_buyers", "focal_buyer1"):
        path = snapshot / f"seed_{SEED}" / population / "task_results.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("status") == "error" or row.get("error"):
                raw_errors.append(row)
    diagnostics = {
        "all": all_audit, "focal": focal_audit,
        "raw_error_rows": len(raw_errors),
        "raw_api_errors": sum(is_api_failure(row) for row in raw_errors),
        "raw_runner_errors": sum(not is_api_failure(row) for row in raw_errors),
    }
    return results, diagnostics


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
            + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def _variant_rows(result: dict, focal: bool = False, macro: bool = False) -> list[list[str]]:
    rows = []
    for variant, entry in result.get("mean_by_variant", {}).items():
        row = [LABELS.get(variant, variant), str(entry["n"]),
               _fmt(entry["official_buyer_score"]), _fmt(entry["agreement_rate"])]
        if focal:
            row += [_fmt(entry["buyer1_native_reward"]), _fmt(entry["buyer1_selected_rate"])]
        elif macro:
            row += [str(entry["product_macro_score_rows"])]
        rows.append(row)
    return rows


def _paired_rows(result: dict) -> list[list[str]]:
    rows = []
    for baseline, entry in result.get("paired_v60_minus_baseline", {}).items():
        delta = entry["official_buyer_score_delta"]
        ci = entry["official_buyer_score_cluster_bootstrap_95ci"]
        rows.append([LABELS.get(baseline, baseline), str(entry["task_clusters"]),
                     _fmt(delta), _ci(ci), _signal(delta, ci)])
    return rows


def render_report(results: dict, diag: dict, meta: dict, snapshot: Path) -> str:
    cutoff = meta["cutoff_utc"]
    physical_valid = results["all231"]["unique_valid_cells"] + results["focal116"]["unique_valid_cells"]
    planned_physical = (231 * 4 + 116 * 5) * len(PLANNED_SEEDS)
    lines = [
        "# AgenticPay 正式配对实验阶段汇报（非最终）", "",
        f"> **数据截止：{cutoff}。本报告是运行中快照，只包含 seed `{SEED}`；"
        "不能作为三 seed 最终结论。**", "",
        f"快照：`{snapshot}`。当前去重实际 rollout 进度为 **{physical_valid}/{planned_physical} "
        f"（{100*physical_valid/planned_physical:.1f}%）**。family-29、all-116 是 all-231 的嵌套分析总体，"
        "因此不重复计入实际 rollout 进度。", "",
        "## 当前阶段", "",
    ]
    stage_rows = []
    for stage, result in results.items():
        per_seed = result.get("tasks", 116 if stage == "focal116" else "—")
        variants = 5 if stage == "focal116" else 4
        current_expected = int(per_seed) * variants if per_seed != "—" else "—"
        full_expected = int(current_expected) * 3 if current_expected != "—" else "—"
        stage_rows.append([STAGE_LABEL[stage], str(per_seed),
                           f"{result.get('unique_valid_cells',0)}/{current_expected}",
                           f"{result.get('unique_valid_cells',0)}/{full_expected}",
                           "seed 1 闭合" if result.get("complete") else "seed 1 运行中"])
    lines += _md_table(["总体", "任务/seed", "seed 1 有效/预期", "三 seed 计划", "状态"], stage_rows)
    lines += ["", "seed 20260916、20260917 尚未开始。当前 focal-116 的变体覆盖不相等，"
                   "未完成变体的均值受 task 执行顺序影响，不用于变体优劣判断。", "",
                   "## 已闭合的 seed 20260915 结果", ""]
    for stage in ("family29", "all116", "all231"):
        result = results[stage]
        macro = stage == "all231"
        lines += [f"### {STAGE_LABEL[stage]}", ""]
        if macro:
            lines += [f"all-231 有 {result['product_macro_score_cells']} 个有效格采用"
                      " per-product 原生 BuyerScore 的 task macro fallback；该列因此称 task-level score。", ""]
        headers = ["变体", "n", "task-level score" if macro else "官方 BuyerScore", "agreement"]
        if macro:
            headers.append("macro fallback")
        lines += _md_table(headers, _variant_rows(result, macro=macro)) + [""]
        lines += ["探索性单-seed配对差值（V60 − 对照；以 task 聚类 bootstrap 4000 次）：", ""]
        lines += _md_table(["对照", "task 聚类", "Δ", "95% CI", "区间"], _paired_rows(result)) + [""]
    lines += ["### all-116 分 task family", ""]
    family_rows = []
    for variant, entry in results["all116"]["mean_by_variant"].items():
        for family, item in entry["by_task_family"].items():
            family_rows.append([family, LABELS.get(variant, variant), str(item["n"]),
                                _fmt(item["official_buyer_score"]), _fmt(item["agreement_rate"])])
    lines += _md_table(["family", "变体", "n", "BuyerScore", "agreement"], family_rows)
    lines += ["", "### all-231 分 task family", ""]
    family_rows = []
    for variant, entry in results["all231"]["mean_by_variant"].items():
        for family, item in entry["by_task_family"].items():
            family_rows.append([family, LABELS.get(variant, variant), str(item["n"]),
                                _fmt(item["official_buyer_score"]), _fmt(item["agreement_rate"]),
                                str(item["product_macro_score_rows"])])
    lines += _md_table(["family", "变体", "n", "task score", "agreement", "macro 格"], family_rows)
    focal = results["focal116"]
    lines += ["", "## focal Buyer 1：运行中读数", "",
              "这里的官方 aggregate BuyerScore、Buyer 1 native reward 和 Buyer 1 被选中率均直接来自"
              "官方摘要；没有构造 focal BuyerScore。只有 repo native 与 Direct 已覆盖 116/116；CoT 是"
              "当前前缀，full 与 V60 尚未开始。", ""]
    lines += _md_table(["变体", "有效 n/116", "官方 aggregate BuyerScore", "agreement",
                        "Buyer 1 native reward", "Buyer 1 被选中率"],
                       _variant_rows(focal, focal=True))
    lines += ["", "focal 的当前均值仅作运行监控。V60 尚无 focal 数据，因此当前不能回答 V60 是否改善"
                   "官方 aggregate、Buyer 1 reward 或被选中率。", "",
                   "## 阶段性观察", "",
                   f"- 在 seed `{SEED}` 的已闭合总体中，V60 的总体 score 为：family-29 "
                   f"{_fmt(results['family29']['mean_by_variant'][OURS]['official_buyer_score'])}、all-116 "
                   f"{_fmt(results['all116']['mean_by_variant'][OURS]['official_buyer_score'])}、all-231 "
                   f"{_fmt(results['all231']['mean_by_variant'][OURS]['official_buyer_score'])}。",
                   "- all-116 的四个 family 中，V60 当前总体均高于 Direct、CoT、full；其 agreement 也最高。",
                   "- all-231 的收益不均匀：V60 在多买家和多数多商品/多卖家 family 较强，"
                   "但 `single_buyer_product_seller` 的 task score 低于 Direct 与 full。"
                   "这说明 universal 方法仍需按拓扑诊断，不能只用总体均值概括。",
                   "- 以上均为单 seed 探索性结果。三 seed 未闭合前，不使用‘稳定提升’或‘显著优于’表述。",
                   "", "## 错误、resume 与分母", "",
                   f"快照中共有 {diag['raw_error_rows']} 条历史错误：API {diag['raw_api_errors']}、"
                   f"adapter/runner {diag['raw_runner_errors']}。all-231 最终为"
                   f" {diag['all']['unique_valid_cells']}/{diag['all']['expected_cells']} 唯一有效格，"
                   f"0 未解决错误；focal 当前为 {diag['focal']['unique_valid_cells']}/"
                   f"{diag['focal']['expected_cells']}，当前原始行中 0 错误。",
                   "", "40 条历史 runner 错误是修复前的官方 summary task 名称误报，已按同一 manifest、"
                   "seller、model、seed resume 回填。旧行只留审计，不进入 reward、agreement 或 focal 指标分母。",
                   "", "## 下一步", "",
                   "1. 完成 seed 20260915 的 focal CoT/full/V60，并先做 seed 内 paired 检查。",
                   "2. 按同一冻结协议完成 seed 20260916、20260917 的 all-buyer 与 focal 矩阵。",
                   "3. 三 seed 完成后重新计算 task-cluster paired bootstrap CI，并更新最终报告/PPT。",
                   "4. 对 `single_buyer_product_seller` 等负迁移 family 做 belief/planner/adapter/validator 轨迹消融。",
                   "", "## 快照审计", "",
                   "阶段报告只从冻结快照计算。`snapshot_metadata.json` 记录每个 JSONL 前缀的行数、字节数和"
                   " SHA256；实验继续写入不会改变本报告中的数值。", ""]
    return "\n".join(lines) + "\n"


def _stage_slide(prs, title: str, page: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, Inches(.11), GOLD)
    _textbox(slide, Inches(.62), Inches(.34), Inches(10.9), Inches(.68), title, 28, NAVY, True)
    _textbox(slide, Inches(.65), Inches(7.10), Inches(11.5), Inches(.25),
             "AgenticPay 阶段结果 · 非最终", 10, GREY)
    _textbox(slide, Inches(12.25), Inches(7.08), Inches(.5), Inches(.25), str(page), 10, GREY,
             align=PP_ALIGN.RIGHT)
    return slide


def _bar_slide(prs, result: dict, stage: str, page: int):
    slide = _stage_slide(prs, STAGE_LABEL[stage] + "：seed 20260915", page)
    entries = list(result["mean_by_variant"].items())
    values = [float(x[1]["official_buyer_score"]) for x in entries]
    maximum = max(values) * 1.10
    y0 = 1.40
    for index, ((variant, entry), value) in enumerate(zip(entries, values)):
        y = Inches(y0 + index * 1.08)
        _textbox(slide, Inches(.72), y + Inches(.14), Inches(1.55), Inches(.36),
                 LABELS.get(variant, variant), 15, NAVY, variant == OURS)
        _box(slide, Inches(2.35), y, Inches(8.65), Inches(.63), LIGHT)
        color = TEAL if variant == OURS else BLUE
        _box(slide, Inches(2.35), y, Inches(8.65 * value / maximum), Inches(.63), color)
        _textbox(slide, Inches(11.18), y + Inches(.10), Inches(1.10), Inches(.39),
                 _fmt(value, 2), 16, color, True, PP_ALIGN.RIGHT)
    note = (f"含 {result['product_macro_score_cells']} 格 per-product task macro fallback；非纯 top-level aggregate。"
            if stage == "all231" else "BuyerScore 直接来自官方 task summary。")
    _box(slide, Inches(.72), Inches(5.92), Inches(11.65), Inches(.72), LIGHT, radius=True)
    _textbox(slide, Inches(.95), Inches(6.10), Inches(11.15), Inches(.36), note, 13)
    return slide


def build_ppt(results: dict, diag: dict, meta: dict, snapshot: Path, output: Path) -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = PPT_W, PPT_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _box(slide, 0, 0, PPT_W, PPT_H, NAVY)
    _box(slide, 0, 0, Inches(.20), PPT_H, GOLD)
    _textbox(slide, Inches(.90), Inches(.94), Inches(11.5), Inches(1.20),
             "AgenticPay 正式配对实验", 36, WHITE, True)
    _textbox(slide, Inches(.92), Inches(2.25), Inches(11.2), Inches(.88),
             "阶段汇报 · 当前结果（非最终）", 28, RGBColor(255, 210, 124), True)
    _textbox(slide, Inches(.94), Inches(3.38), Inches(11.3), Inches(1.15),
             "seed 20260915：all-231 已闭合\nfocal Buyer 1 正在运行", 22, WHITE)
    _textbox(slide, Inches(.94), Inches(6.02), Inches(11.4), Inches(.56),
             "数据截止 " + meta["cutoff_utc"], 14, WHITE)
    page = 2
    physical_valid = results["all231"]["unique_valid_cells"] + results["focal116"]["unique_valid_cells"]
    planned = (231*4 + 116*5)*3
    slide = _stage_slide(prs, "目前跑到哪里", page)
    rows = []
    for stage, result in results.items():
        per_seed = result.get("tasks", 116 if stage == "focal116" else 0)
        expected = per_seed * (5 if stage == "focal116" else 4)
        rows.append([STAGE_LABEL[stage], f"{result.get('unique_valid_cells',0)}/{expected}",
                     "seed 1 完成" if result.get("complete") else "seed 1 运行中"])
    _ppt_table(slide, ["分析总体", "seed 1", "状态"], rows,
               Inches(.68), Inches(1.32), Inches(11.95), Inches(3.62), widths=[.55,.23,.22], font_size=16)
    _box(slide, Inches(.68), Inches(5.28), Inches(11.95), Inches(1.05), LIGHT, radius=True)
    _textbox(slide, Inches(.94), Inches(5.50), Inches(11.4), Inches(.60),
             f"实际不重复 rollout：{physical_valid}/{planned}（{100*physical_valid/planned:.1f}%）；seed 2/3 尚未开始。", 17)
    page += 1
    slide = _stage_slide(prs, "公平比较与统计口径", page)
    _ppt_table(slide, ["项目", "当前协议"], [
        ["配对", "同 task、model、native seller、seed、context policy"],
        ["变体", "Direct / CoT / full / V60；focal 加 repo native"],
        ["有效格", "每 task×seed×variant 唯一有效行"],
        ["错误", "只留审计，不算 no-deal，不进入 reward 分母"],
        ["区间", "当前仅单 seed；按 task 聚类 bootstrap，探索性"],
    ], Inches(.67), Inches(1.28), Inches(12.0), Inches(4.88), widths=[.20,.80], font_size=15)
    _textbox(slide, Inches(.77), Inches(6.42), Inches(11.5), Inches(.35),
             "三 seed 未完成前，不使用“稳定提升”或“显著优于”表述。", 14, GOLD, True)
    page += 1
    for stage in ("family29", "all116", "all231"):
        _bar_slide(prs, results[stage], stage, page)
        page += 1
    slide = _stage_slide(prs, "V60 − baseline：单-seed 探索性配对差值", page)
    rows = []
    for stage in ("family29", "all116", "all231"):
        for row in _paired_rows(results[stage]):
            rows.append([STAGE_LABEL[stage], *row])
    _ppt_table(slide, ["总体", "对照", "tasks", "Δ", "95% CI", "区间"], rows,
               Inches(.50), Inches(1.18), Inches(12.35), Inches(5.55),
               widths=[.24,.12,.09,.10,.28,.17], font_size=11)
    page += 1
    slide = _stage_slide(prs, "all-116：四种拓扑", page)
    rows = []
    for variant, entry in results["all116"]["mean_by_variant"].items():
        for family, item in entry["by_task_family"].items():
            rows.append([family.replace("multi_", "m_").replace("products", "prod"),
                         LABELS.get(variant, variant), _fmt(item["official_buyer_score"], 2),
                         _fmt(item["agreement_rate"], 2)])
    _ppt_table(slide, ["family", "Buyer", "score", "agree"], rows,
               Inches(.58), Inches(1.20), Inches(12.18), Inches(5.52),
               widths=[.49,.19,.17,.15], font_size=11)
    page += 1
    slide = _stage_slide(prs, "all-231：收益有拓扑差异", page)
    families = results["all231"]["mean_by_variant"][OURS]["by_task_family"]
    baseline_names = ["direct_prompt", "cot_prompt", "full_framework"]
    rows = []
    for family, ours_item in families.items():
        comparisons = [results["all231"]["mean_by_variant"][v]["by_task_family"][family]["official_buyer_score"]
                       for v in baseline_names]
        rows.append([family, _fmt(ours_item["official_buyer_score"],2),
                     _fmt(max(comparisons),2), _fmt(ours_item["official_buyer_score"]-max(comparisons),2)])
    _ppt_table(slide, ["task family", "V60", "最佳 baseline", "V60 − best"], rows,
               Inches(.57), Inches(1.20), Inches(12.20), Inches(4.95),
               widths=[.51,.16,.18,.15], font_size=12)
    _textbox(slide, Inches(.73), Inches(6.32), Inches(11.7), Inches(.45),
             "single_buyer_product_seller 是当前明确负迁移点，需要单独做轨迹与组件诊断。", 14, GOLD, True)
    page += 1
    slide = _stage_slide(prs, "focal Buyer 1：当前只可报告进度读数", page)
    focal_rows = _variant_rows(results["focal116"], focal=True)
    _ppt_table(slide, ["变体", "n", "official aggregate", "agree", "Buyer 1 reward", "Buyer 1 selected"],
               focal_rows, Inches(.47), Inches(1.25), Inches(12.40), Inches(3.55),
               widths=[.17,.10,.20,.13,.20,.20], font_size=12)
    _box(slide, Inches(.65), Inches(5.20), Inches(12.0), Inches(1.18), LIGHT, radius=True)
    _textbox(slide, Inches(.92), Inches(5.42), Inches(11.45), Inches(.76),
             "repo native、Direct 已完成；CoT 是 task 前缀；full、V60 尚未开始。"
             "覆盖不等时不作横向结论，也不自造 focal BuyerScore。", 15)
    page += 1
    slide = _stage_slide(prs, "错误、resume 与 reward 分母", page)
    _ppt_table(slide, ["审计项", "当前快照"], [
        ["all-231", f"{diag['all']['unique_valid_cells']}/{diag['all']['expected_cells']}；0 unresolved"],
        ["focal-116", f"{diag['focal']['unique_valid_cells']}/{diag['focal']['expected_cells']}；运行中"],
        ["历史错误", f"{diag['raw_error_rows']} 行：API {diag['raw_api_errors']}，runner {diag['raw_runner_errors']}"],
        ["旧误报", "40 条 summary task 命名检查；已回填，仍留原始审计"],
        ["分母", "只计唯一有效格；错误行不计 reward/agreement"],
    ], Inches(.67), Inches(1.30), Inches(12.0), Inches(4.82), widths=[.23,.77], font_size=15)
    page += 1
    slide = _stage_slide(prs, "阶段结论与边界", page)
    notes = [
        "seed 1 的三个已闭合总体中，V60 总体 score 最高。",
        "all-116 四个 family 均为正向；all-231 出现拓扑异质性。",
        "single_buyer_product_seller 上 V60 低于 Direct/full，需解释负迁移。",
        "focal V60 尚未运行；当前无法判断 Buyer 1 个体收益。",
        "三 seed 完成后再报告正式 paired CI 与稳定性结论。",
    ]
    for i, note in enumerate(notes):
        y = Inches(1.22 + i*1.03)
        _box(slide, Inches(.69), y, Inches(11.92), Inches(.78), LIGHT, radius=True)
        _textbox(slide, Inches(.97), y+Inches(.15), Inches(11.32), Inches(.43), note, 15,
                 GOLD if i in (2,3,4) else NAVY, i == 4)
    page += 1
    slide = _stage_slide(prs, "接下来完成什么", page)
    plans = [
        ["1", "完成 seed 1 focal CoT / full / V60"],
        ["2", "完成 seed 2、seed 3 的 all-buyer 与 focal"],
        ["3", "重算三 seed task-cluster paired bootstrap CI"],
        ["4", "对负迁移 family 做 belief/planner/adapter/validator 消融"],
        ["5", "生成最终报告和最终 PPT，替换本阶段版本"],
    ]
    _ppt_table(slide, ["", "工作"], plans, Inches(.70), Inches(1.30), Inches(11.90), Inches(4.92),
               widths=[.10,.90], font_size=16)
    _textbox(slide, Inches(.77), Inches(6.42), Inches(11.4), Inches(.33),
             "快照目录：" + str(snapshot), 10, GREY)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ppt", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot = (args.snapshot_dir or root / f"stage_briefing_snapshot_{stamp}").resolve()
    snapshot.mkdir(parents=True, exist_ok=False)
    meta = freeze(root, snapshot)
    results, diagnostics = collect(snapshot)
    report = render_report(results, diagnostics, meta, snapshot)
    build_ppt(results, diagnostics, meta, snapshot, args.ppt.resolve())
    args.report.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.report.resolve().write_text(report, encoding="utf-8")
    status = {
        "status": "partial_stage_briefing", "cutoff_utc": meta["cutoff_utc"],
        "snapshot": str(snapshot), "report": str(args.report.resolve()), "ppt": str(args.ppt.resolve()),
        "report_sha256": hashlib.sha256(args.report.resolve().read_bytes()).hexdigest(),
        "ppt_sha256": hashlib.sha256(args.ppt.resolve().read_bytes()).hexdigest(),
        "valid": {s: r.get("unique_valid_cells", 0) for s, r in results.items()},
    }
    (snapshot / "stage_briefing_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
