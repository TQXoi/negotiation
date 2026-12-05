#!/usr/bin/env python3
"""Build the belief + planner review bundle for a collaborator (2026-10-09).

Output: docs/shared/2026-10-09_BPG_belief_planner_合作者包/ and a .tar.gz next to it, with
  README_CN.md     the report (docs/shared/2026-10-09_BPG_belief与planner_合作者报告_CN.md)
  code/            repository files at their relative paths (framework/__init__.py replaced by a minimal stub,
                   because the package's __init__ imports an older, unrelated framework)
  artifacts/       fitted models (LLM caches left out) and small result summaries
  examples/        offline_demo.py (tools/bpg_offline_demo.py)
  MANIFEST.tsv     group, path, role, lines, sha256
Every text file is scanned for API keys, e-mail addresses and tokens before the bundle is written.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "2026-10-09_BPG_belief_planner_合作者包"
OUT = ROOT / "docs" / "shared" / NAME
ARCHIVE = OUT.parent / f"{NAME}.tar.gz"
REPORT = ROOT / "docs/shared/2026-10-09_BPG_belief与planner_合作者报告_CN.md"

# (group, repository-relative path, role)
FILES = [
    ("belief", "framework/bpg/seller_model.py", "卖家反应模型：既是 belief 的似然，又是 planner 的前向模型（Simple_Env）"),
    ("belief", "framework/bpg/belief.py", "GridBelief：先验 × 动作/还价/语言似然；BeliefConfig（温度）；LLM 直接给 belief 的对照"),
    ("belief", "framework/bpg/evidence.py", "语言证据：LLM 只出离散标签，标签含义在日志上校准成似然"),
    ("belief", "framework/bpg/toughness.py", "二维 belief（r, 卖家强硬程度 τ）与 ToughPlanner；离线改善、线上失败，作参考"),
    ("belief", "framework/reservation_belief.py", "开局先验 ScenarioCostPrior（标价、品类 → E[r]）"),
    ("belief", "framework/bpg/dialogue.py", "环境无关的对局表示（Episode / SellerResponse）及 Simple_Env 日志读取"),
    ("belief", "framework/private_reasoning.py", "去掉对方的内部思考，只留公开发言"),
    ("planner", "framework/bpg/planner.py", "决策论 planner（计划族、存活概率、counter option、动作锁）与 LLM planner"),
    ("planner", "framework/bpg/rl_planner.py", "强化学习训练的 LLM planner（紧凑状态 → 结构化动作）"),
    ("planner", "framework/bpg/agent.py", "把 belief、planner、generator 串起来；belief 模式（完整/冻结/只看动作/神谕/带噪声的神谕）"),
    ("agenticpay", "framework/bpg/agenticpay_paper.py", "AgenticPay：r = m/L 的后验（同意概率、让步比例）、“先出价再跟价”计划族、越界风险 AskHazard"),
    ("agenticpay", "framework/bpg/agenticpay_joint.py", "AgenticPay 多卖家：共享价位的联合 belief、parallel/sequential 联合规划、安全下限、越界风险进入前向模型"),
    ("support", "framework/bpg/generator.py", "generator（不是这次的重点，agent 依赖它）"),
    ("support", "framework/bpg/llm.py", "带缓存的 LLM 调用"),
    ("support", "framework/bpg/metrics.py", "belief 评分（CRPS 等）"),
    ("support", "framework/bpg/__init__.py", "包标记"),
    ("adapter", "Simple_Env/buyer/bpg_buyer.py", "Simple_Env 适配器与全部变体（只读：依赖 Simple_Env 环境代码）"),
    ("adapter", "NegotiationArena/arena_integration/bpg_arena.py", "NegotiationArena 适配器：对局映射与“OS 候选 + 我们的模型打分”（只读）"),
    ("fit", "tools/bpg_belief_replay.py", "Simple_Env：拟合卖家模型、语言校准、温度交叉拟合，以及 C1 离线回放"),
    ("fit", "tools/bpg_refit_for_seller.py", "Simple_Env：用新卖家的少量对局重拟合"),
    ("fit", "tools/fit_agenticpay_seller_model.py", "AgenticPay：按场景组留出拟合卖家模型"),
    ("fit", "tools/fit_agenticpay_ask_hazard.py", "AgenticPay：按场景组留出拟合越界风险模型"),
    ("fit", "tools/bpg_toughness_eval.py", "强硬程度参数的拟合与离线评估"),
    ("fit", "tools/arena_refit_cv.py", "NegotiationArena：重拟合配置的交叉验证（只用训练卖家）"),
    ("eval", "tools/bpg_e1_dose_response.py", "E1：同一个 planner、不同精度的 belief（运行脚本）"),
    ("eval", "tools/bpg_e1_analyze.py", "E1：分析（分位数损失、σ 斜率、真实 belief 在曲线上的位置）"),
    ("eval", "tools/bpg_toughness_repeated_replay.py", "强硬程度：重复对局离线回放"),
    ("eval", "tools/agenticpay_joint_run.py", "AgenticPay 联合版各组（含 E4）的运行脚本"),
    ("eval", "tools/agenticpay_joint_analyze.py", "AgenticPay 联合版分析（越界成交、不算失败局的得分）"),
    ("eval", "tools/os_repeated_simple.py", "Simple_Env 上复现 OS（R/S），含用我们 belief 模拟卖家的 BPGOpponent"),
]
ARTIFACTS = [
    ("checkpoints/bpg/simple_first128_v2b", "simple_first128_v2b", "Simple_Env 组件（802 件训练商品拟合）"),
    ("checkpoints/bpg/agenticpay_paper_v1", "agenticpay_paper_v1", "AgenticPay 卖家模型 v1（按场景组留出）"),
    ("checkpoints/bpg/agenticpay_paper_v2", "agenticpay_paper_v2", "AgenticPay 卖家模型 v2（回应部分用联合版对局重拟合；先验同 v1）"),
    ("checkpoints/bpg/agenticpay_ask_hazard", "agenticpay_ask_hazard", "越界风险模型（按场景组留出，AUC 0.844）"),
    ("checkpoints/bpg/arena_refit_v1", "arena_refit_v1", "NegotiationArena 重拟合的 Simple_Env 组件"),
]
RESULTS = [
    ("runs/bpg/e1_dose_response/report.json", "results/e1_dose_response.json", "E1 汇总"),
    ("runs/agenticpay_paper/e4/report.json", "results/agenticpay_e4.json", "E4 汇总"),
    ("runs/bpg/toughness_eval_v2/report.json", "results/toughness_eval_v2.json", "强硬程度参数与离线评估（toughness.py 读取）"),
]
SKIP_NAMES = {"llm_cache.jsonl"}
STUB_INIT = '''"""Minimal package marker for the collaborator bundle.

The repository's framework/__init__.py re-exports an older, unrelated framework; BPG (framework/bpg/) only needs
framework.reservation_belief and framework.private_reasoning, which are included.
"""
'''
SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_-]{20,}"), "API key"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "HF token"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "e-mail address"),
    (re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[=:]\s*['\"](?!dummy|EMPTY|x\b)[^'\"]{8,}['\"]"), "credential literal"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(path: Path) -> list:
    if path.suffix in {".pkl", ".npz", ".gz"}:
        return []
    text = path.read_text(errors="ignore")
    hits = []
    for pat, what in SECRET_PATTERNS:
        for m in pat.finditer(text):
            s = m.group(0)
            if what == "e-mail address" and s.endswith(("@anthropic.com",)):
                continue
            hits.append(f"{what}: {s[:40]}")
    return hits


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "code").mkdir(parents=True)
    rows = []
    for group, rel, role in FILES:
        src = ROOT / rel
        dst = OUT / "code" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        rows.append((group, f"code/{rel}", role, dst))
    stub = OUT / "code/framework/__init__.py"
    stub.write_text(STUB_INIT)
    rows.append(("support", "code/framework/__init__.py", "极简包标记（代替仓库里的同名文件）", stub))
    for src_dir, name, role in ARTIFACTS:
        for f in sorted((ROOT / src_dir).iterdir()):
            if f.is_file() and f.name not in SKIP_NAMES:
                dst = OUT / "artifacts" / name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                rows.append(("artifact", f"artifacts/{name}/{f.name}", role, dst))
    for src, rel, role in RESULTS:
        dst = OUT / "artifacts" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, dst)
        rows.append(("result", f"artifacts/{rel}", role, dst))
    demo = OUT / "examples/offline_demo.py"
    demo.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "tools/bpg_offline_demo.py", demo)
    rows.append(("example", "examples/offline_demo.py", "离线演示：不需要 GPU，也不调用 LLM", demo))
    readme = OUT / "README_CN.md"
    shutil.copy2(REPORT, readme)
    rows.append(("doc", "README_CN.md", "报告：belief 与 planner 的写法、证据、问题、请教清单", readme))

    problems = {r[1]: scan(r[3]) for r in rows}
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        for k, v in problems.items():
            print("SECRET-SCAN", k, v)
        shutil.rmtree(OUT)
        sys.exit("secret scan found matches; bundle not written")

    with open(OUT / "MANIFEST.tsv", "w") as f:
        f.write("group\tpath\trole\tlines\tbytes\tsha256\n")
        for group, rel, role, p in rows:
            lines = sum(1 for _ in open(p, errors="ignore")) if p.suffix not in {".pkl", ".npz"} else ""
            f.write(f"{group}\t{rel}\t{role}\t{lines}\t{p.stat().st_size}\t{sha256(p)}\n")
    with tarfile.open(ARCHIVE, "w:gz") as tar:
        tar.add(OUT, arcname=NAME)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"bundle: {OUT} ({len(rows)} files, {size / 1e6:.2f} MB); archive: {ARCHIVE} ({ARCHIVE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
