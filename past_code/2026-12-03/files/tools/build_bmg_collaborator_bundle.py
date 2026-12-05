#!/usr/bin/env python3
"""Build a review snapshot for the Belief–Planner–Generator report."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]
NAME = "2026-09-17_Belief_Model_Planner_Generator_合作者工作包"
OUT = ROOT / "docs" / "shared" / NAME
ARCHIVE = OUT.with_suffix(".tar.gz")
REPORT = ROOT / "docs/shared/2026-09-17_Belief_Model_Planner_Generator_合作者工作报告_CN.md"

# (group, repository-relative path, role)
FILES = [
    ("core", "framework/__init__.py", "共享接口导出"),
    ("core", "framework/schemas.py", "Canonical belief/candidate/decision schema"),
    ("core", "framework/events.py", "公开 evidence 与 provenance"),
    ("core", "framework/belief.py", "Belief update、reliability、change point"),
    ("core", "framework/planner.py", "Response prediction 与 candidate planning"),
    ("core", "framework/conservative_awr_planner.py", "AWR LCB、OOD 与 fallback"),
    ("core", "framework/trainable_planner.py", "可训练 candidate-Q planner"),
    ("core", "framework/engine.py", "Belief 到 locked action 编排"),
    ("simple", "Simple_Env/buyer/universal_framework.py", "Simple adapter 与 V5.9/V6.3"),
    ("simple", "Simple_Env/buyer/factory.py", "Buyer variant registry"),
    ("simple", "Simple_Env/eval.py", "Simple 正式评估入口"),
    ("simple", "Simple_Env/scripts/analyze_universal_framework_runs.py", "Reward/calibration/action-flip 分析"),
    ("casino", "CaSiNo_Env/buyer/belief_usable_planner/__init__.py", "CaSiNo 模块导出"),
    ("casino", "CaSiNo_Env/buyer/belief_usable_planner/belief_model.py", "Issue posterior 与 response scoring"),
    ("casino", "CaSiNo_Env/buyer/belief_usable_planner/planner.py", "Allocation candidate frontier"),
    ("casino", "CaSiNo_Env/buyer/belief_usable_planner/llm_chooser.py", "受限 candidate-ID chooser"),
    ("casino", "CaSiNo_Env/buyer/belief_usable_planner/generator.py", "Locked allocation generator"),
    ("casino", "CaSiNo_Env/buyer/belief_usable_planner/buyer.py", "CaSiNo pipeline composition"),
    ("casino", "CaSiNo_Env/eval.py", "CaSiNo 评估入口"),
    ("agenticpay", "AgenticPay_Env/buyer/universal_framework.py", "合同 adapter、per-seller state、V60"),
    ("agenticpay", "AgenticPay_Env/buyer/issue_classifier.py", "可拒绝 issue-role classifier"),
    ("agenticpay", "AgenticPay_Env/buyer/variants.py", "Variant registry"),
    ("agenticpay", "AgenticPay_Env/environment/all_tasks.py", "All-task/focal runner"),
    ("agenticpay", "AgenticPay_Env/eval.py", "统一评估入口"),
    ("negotiationarena", "NegotiationArena/arena_integration/decision_calibrated_agent.py", "V2-V8 particle belief/planner/gate"),
    ("negotiationarena", "NegotiationArena/arena_integration/repeated_agents.py", "Repeated-agent protocol base"),
    ("negotiationarena", "NegotiationArena/arena_integration/repeated_games.py", "Repeated game wrappers"),
    ("negotiationarena", "NegotiationArena/arena_integration/paper_aligned_opponent_simulation.py", "Opponent Simulation baseline"),
    ("negotiationarena", "NegotiationArena/arena_integration/run_opponent_simulation_setting.py", "四 focal setting runner"),
    ("training", "Simple_Env/tools/train_decision_boundary_planner_v2.py", "Candidate-Q supervised training"),
    ("training", "Simple_Env/tools/train_cross_environment_awr_planner.py", "Conservative offline AWR"),
    ("training", "Simple_Env/tools/train_verified_belief_calibrator.py", "Verified belief calibration"),
    ("training", "Simple_Env/tools/build_sft_dataset.py", "Planner/generator SFT dataset"),
    ("training", "Simple_Env/tools/train_lora_sft.py", "LoRA SFT trainer"),
    ("training", "experiments/train_agenticpay_issue_role_gate.py", "Issue-role gate trainer"),
    ("training", "experiments/train_agenticpay_settlement_eligibility_gate.py", "Settlement gate trainer"),
    ("evaluation", "tools/audit_agenticpay_formal.py", "Unique-cell/error audit"),
    ("evaluation", "tools/analyze_agenticpay_formal_matrix.py", "Paired matrix analysis"),
    ("evaluation", "tools/report_agenticpay_formal_matrix.py", "Live report builder"),
    ("evaluation", "scripts/run_agenticpay_paired_20260915.sh", "Formal paired scheduler"),
    ("evaluation", "scripts/postprocess_agenticpay_formal_20260915.sh", "Formal postprocess"),
    ("tests", "tests/test_universal_framework.py", "Shared engine tests"),
    ("tests", "Simple_Env/tests/test_conservative_awr_planner.py", "AWR fallback tests"),
    ("tests", "Simple_Env/tests/test_trainable_planner_v2.py", "Trainable planner tests"),
    ("tests", "Simple_Env/tests/test_identifiable_framework.py", "Belief identifiability tests"),
    ("tests", "tests/test_issue_classifier.py", "Issue classifier tests"),
    ("tests", "tests/test_agenticpay_runner_instrumentation.py", "Runner instrumentation tests"),
    ("tests", "tests/test_agenticpay_formal_audit.py", "Formal denominator audit tests"),
    ("context", "README.md", "Repository overview"),
    ("context", "AGENT_README_CN.md", "Research handoff"),
    ("context", "CODE_MAP_CN.md", "Repository code map"),
    ("evidence", "docs/shared/CLAIMS_LEDGER_CN.md", "Claims ledger"),
    ("evidence", "docs/simple/PRIMARY_METRICS.md", "Simple primary outcomes"),
    ("evidence", "docs/casino/2026-08-03_11_casino_belief_usable_planner_cn.md", "CaSiNo report"),
    ("evidence", "docs/negotiationarena/V8_CONFIRMATORY_ANALYSIS.md", "V8 causal matrix"),
    ("evidence", "docs/negotiationarena/NEGOTIATIONARENA_FINAL_REPORT_CN.md", "NegotiationArena report"),
    ("evidence", "docs/agenticpay/AGENTICPAY_ALL_ATTEMPTS_RESULTS_PROBLEMS_AND_TRAJECTORY_GUIDE_CN.md", "AgenticPay history"),
    ("evidence", "runs/agenticpay/formal_seeded_20260915/live_report.md", "AgenticPay aggregate snapshot"),
]

README = """# Belief Model–Planner–Generator 合作者工作包

本目录把方法报告、关键源码、训练和评估入口、测试以及审计证据放在一起。

推荐阅读顺序：

1. REPORT_CN.md：完整方法与实验报告。
2. CODE_MAP_CN.md：按 Belief Model、Planner、Generator 阅读代码。
3. snapshot/framework/：共享核心。
4. snapshot 下四个 benchmark 目录：环境适配。
5. snapshot/Simple_Env/tools/ 与 snapshot/experiments/：训练入口。
6. snapshot/tests/ 与 snapshot/Simple_Env/tests/：关键行为测试。
7. snapshot/docs/：结果和 claim 边界。

SOURCE_MANIFEST.tsv 记录源路径、职责、大小和 SHA256。WORKTREE_STATE.txt
记录构建时 commit 与工作区状态。本目录是阅读快照，后续修改仍应在主源码中完成。

工作包不包含 credentials、模型权重、原始 model calls、完整 trajectories 或 checkpoints，
也不是独立安装包；实际运行仍应使用主仓库和 benchmark 依赖环境。
"""

CODE_MAP = """# Belief Model–Planner–Generator 代码导读

## 共享核心阅读顺序

1. snapshot/framework/schemas.py：belief、candidate 和 decision schema。
2. snapshot/framework/events.py：正式响应、公开文本和 provenance。
3. snapshot/framework/belief.py：Beta evidence、reservation/aspiration、semantic gate、change point。
4. snapshot/framework/planner.py：response prediction、information value、frontier、terminal planning。
5. snapshot/framework/engine.py：update、rank、validate、locked render。
6. snapshot/framework/conservative_awr_planner.py：ensemble LCB、OOD、fallback。
7. snapshot/framework/trainable_planner.py：candidate-Q head。

## Benchmark 入口

- Simple：snapshot/Simple_Env/buyer/universal_framework.py
- CaSiNo：snapshot/CaSiNo_Env/buyer/belief_usable_planner/
- AgenticPay：snapshot/AgenticPay_Env/buyer/universal_framework.py
- NegotiationArena：snapshot/NegotiationArena/arena_integration/decision_calibrated_agent.py

Simple 和 AgenticPay 接入共享 framework 较深。CaSiNo 与 NegotiationArena 仍保留专用
belief/planner，是下一轮统一 ResponsePrediction 接口的主要迁移对象。AgenticPay 的合同、
routing 和 settlement 应继续留在 adapter/validator。

## 训练入口

- Planner V2：snapshot/Simple_Env/tools/train_decision_boundary_planner_v2.py
- Conservative AWR：snapshot/Simple_Env/tools/train_cross_environment_awr_planner.py
- Belief calibration：snapshot/Simple_Env/tools/train_verified_belief_calibrator.py
- LoRA SFT：snapshot/Simple_Env/tools/build_sft_dataset.py 和 train_lora_sft.py
- AgenticPay gates：snapshot/experiments/train_agenticpay_*_gate.py
"""


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    return result.stdout.rstrip()


def main() -> None:
    missing = [path for _, path, _ in FILES if not (ROOT / path).is_file()]
    if not REPORT.is_file():
        missing.append(str(REPORT.relative_to(ROOT)))
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))

    temporary = OUT.with_name(OUT.name + ".building")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    snapshot = temporary / "snapshot"
    shutil.copy2(REPORT, temporary / "REPORT_CN.md")
    (temporary / "README_CN.md").write_text(README, encoding="utf-8")
    (temporary / "CODE_MAP_CN.md").write_text(CODE_MAP, encoding="utf-8")

    rows = [("report", "合作者工作报告", str(REPORT.relative_to(ROOT)), "REPORT_CN.md")]
    for group, relative, role in FILES:
        source = ROOT / relative
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        rows.append((group, role, relative, str(target.relative_to(temporary))))

    manifest = ["group\trole\tsource_path\tbundle_path\tbytes\tsha256"]
    for group, role, relative, bundled in rows:
        path = temporary / bundled
        manifest.append(
            f"{group}\t{role}\t{relative}\t{bundled}\t{path.stat().st_size}\t{digest(path)}"
        )
    (temporary / "SOURCE_MANIFEST.tsv").write_text(
        "\n".join(manifest) + "\n", encoding="utf-8"
    )

    checkpoint = ROOT / "checkpoints/simple/cross_environment_awr_checkpoint.json"
    artifact = "# 未复制的运行依赖\n\n"
    artifact += "未复制 credentials、模型权重、原始 calls、完整 trajectories 和 checkpoints。\n\n"
    if checkpoint.is_file():
        artifact += (
            "当前 AWR checkpoint：\n\n"
            f"- 路径：{checkpoint.relative_to(ROOT)}\n"
            f"- SHA256：{digest(checkpoint)}\n\n"
        )
    artifact += "该 artifact 应通过受控渠道单独传递，或使用工作包中的训练代码重建。\n"
    (temporary / "ARTIFACTS_NOT_INCLUDED_CN.md").write_text(artifact, encoding="utf-8")

    state = (
        f"bundle_generated_utc: {datetime.now(timezone.utc).isoformat()}\n"
        f"git_commit: {git('rev-parse', 'HEAD')}\n\n"
        f"git_status_short:\n{git('status', '--short')}\n\n"
        f"git_diff_stat:\n{git('diff', '--stat')}\n"
    )
    (temporary / "WORKTREE_STATE.txt").write_text(state, encoding="utf-8")

    if OUT.exists():
        shutil.rmtree(OUT)
    temporary.rename(OUT)
    if ARCHIVE.exists():
        ARCHIVE.unlink()
    with tarfile.open(ARCHIVE, "w:gz") as archive:
        archive.add(OUT, arcname=OUT.name)

    print(f"bundle={OUT}")
    print(f"archive={ARCHIVE}")
    print(f"manifest_entries={len(rows)}")
    print(f"archive_sha256={digest(ARCHIVE)}")


if __name__ == "__main__":
    main()
