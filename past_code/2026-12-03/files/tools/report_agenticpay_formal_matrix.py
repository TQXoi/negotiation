"""Render staged AgenticPay paired results using official score and native focal metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.analyze_agenticpay_formal_matrix import STAGES, analyze
from tools.audit_agenticpay_formal import audit, is_api_failure


LABELS = {
    "direct_prompt": "Direct",
    "cot_prompt": "CoT",
    "full_framework": "full",
    "universal_framework_v60_resilient_multiseller_settlement": "V60",
    "repo_native": "repo native",
}


def _number(value: object, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _ci(value: object) -> str:
    if not isinstance(value, list) or len(value) != 2:
        return "—"
    return f"[{_number(value[0])}, {_number(value[1])}]"


def post_repair_error_counts(root: Path, seeds: list[int]) -> dict:
    """Separate Task15 summary-check diagnostic rows from later formal attempts."""
    api = runner = 0
    pending = []
    repair_recorded = (root / "protocol_events.jsonl").exists()
    for seed in seeds:
        for population in ("all_buyers", "focal_buyer1"):
            run_dir = root / f"seed_{seed}" / population
            rows_path = run_dir / "task_results.jsonl"
            if not rows_path.exists():
                continue
            rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line]
            first = 0
            if repair_recorded and seed == 20260915 and population == "all_buyers":
                history_path = run_dir / "stage_history.jsonl"
                events = ([json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line]
                          if history_path.exists() else [])
                attempts = [event for event in events if event.get("stage") == "family29"
                            and event.get("status") == "start_or_resume"
                            and int(event.get("attempt", 1)) >= 2]
                if not attempts:
                    pending.append(f"seed_{seed}/{population}: waiting for repaired family29 attempt")
                    continue
                first = int(attempts[0]["prior_raw_rows"])
            for row in rows[first:]:
                if row.get("status") != "error" and not row.get("error"):
                    continue
                if is_api_failure(row):
                    api += 1
                else:
                    runner += 1
    return {"api_failure_rows": api, "adapter_or_runner_error_rows": runner,
            "pending": pending}


def render(root: Path, seeds: list[int]) -> str:
    lines = [
        "# AgenticPay formal paired matrix",
        "",
        f"Run root: `{root}`. Seeds: {', '.join(map(str, seeds))}.",
        "",
        "Only one valid native result for each task × seed × variant enters a reward denominator. "
        "Error rows remain in the JSONL audit and never count as no-deal or reward. "
        "Focal runs report the official aggregate BuyerScore, Buyer 1 native reward, "
        "and Buyer 1 selection rate; no focal BuyerScore is synthesized.",
        "",
        "| Stage | Tasks/seed | Expected cells | Valid cells | Seed audits passed | Complete | API error rows (audit) | Adapter/runner error rows (audit) | Unresolved error rows |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    results = {}
    for stage in STAGES:
        result = analyze(root, seeds, stage)
        results[stage] = result
        audits = result.get("audits", [])
        tasks_per_seed = result.get("tasks", "—")
        expected_cells = result.get("expected_cells", "—")
        valid_cells = result.get("unique_valid_cells", "—")
        if tasks_per_seed == "—":
            live_audits = []
            for seed in seeds:
                run_dir = root / f"seed_{seed}" / STAGES[stage]
                history = run_dir / "stage_history.jsonl"
                current = run_dir / "agenticpay_all_tasks_config.json"
                if not history.exists() or not current.exists():
                    continue
                events = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines() if line]
                if events and events[-1].get("stage") == stage:
                    live_audits.append((audit(run_dir, current), json.loads(current.read_text(encoding="utf-8"))))
            if live_audits:
                tasks_per_seed = live_audits[0][1]["num_tasks"]
                expected_cells = live_audits[0][0]["expected_cells"] * len(seeds)
                valid_cells = sum(a["unique_valid_cells"] for a, _ in live_audits)
                audits = [a for a, _ in live_audits]
        api = sum(int(a.get("api_failure_rows") or 0) for a in audits)
        runner = sum(int(a.get("adapter_or_runner_error_rows") or 0) for a in audits)
        unresolved = sum(int(a.get("unresolved_error_rows") or 0) for a in audits)
        passed = sum(bool(a.get("clean")) for a in audits)
        lines.append(
            f"| {stage} | {tasks_per_seed} | {expected_cells} "
            f"| {valid_cells} | {passed}/{len(seeds)} | {'yes' if result.get('complete') else 'in progress'} "
            f"| {api} | {runner} | {unresolved} |"
        )
    for stage, result in results.items():
        if not result.get("mean_by_variant"):
            continue
        focal = stage == "focal116"
        normalized = stage == "all231"
        lines += ["", f"## {stage}", ""]
        if normalized:
            lines += [
                "For `only_multi_products` tasks lacking a native top-level BuyerScore, "
                "the runner uses the arithmetic mean of native per-product BuyerScores. "
                f"This explicit task-level macro fallback occurs in {result.get('product_macro_score_cells', 0)} valid cells.",
                "",
            ]
        if focal:
            lines += [
                "| Variant | Valid n | Official aggregate BuyerScore | Agreement | Buyer 1 native reward | Buyer 1 selected |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        elif normalized:
            lines += [
                "| Variant | Valid n | Task-level BuyerScore | Agreement | Product-macro fallback rows |",
                "|---|---:|---:|---:|---:|",
            ]
        else:
            lines += [
                "| Variant | Valid n | Official BuyerScore | Agreement |",
                "|---|---:|---:|---:|",
            ]
        for variant, entry in result["mean_by_variant"].items():
            base = (f"| {LABELS.get(variant, variant)} | {entry['n']} "
                    f"| {_number(entry['official_buyer_score'])} "
                    f"| {_number(entry['agreement_rate'])}")
            if focal:
                base += (f" | {_number(entry['buyer1_native_reward'])} "
                         f"| {_number(entry['buyer1_selected_rate'])}")
            elif normalized:
                base += f" | {entry['product_macro_score_rows']}"
            lines.append(base + " |")
        lines += ["", "By task family:", ""]
        if focal:
            lines += [
                "| Family | Variant | Valid n | Official aggregate BuyerScore | Buyer 1 native reward | Buyer 1 selected |",
                "|---|---|---:|---:|---:|---:|",
            ]
        elif normalized:
            lines += [
                "| Family | Variant | Valid n | Task-level BuyerScore | Agreement | Product-macro fallback rows |",
                "|---|---|---:|---:|---:|---:|",
            ]
        else:
            lines += [
                "| Family | Variant | Valid n | Official BuyerScore | Agreement |",
                "|---|---|---:|---:|---:|",
            ]
        for variant, entry in result["mean_by_variant"].items():
            for family, family_entry in entry["by_task_family"].items():
                base = (f"| {family} | {LABELS.get(variant, variant)} "
                        f"| {family_entry['n']} | {_number(family_entry['official_buyer_score'])}")
                if focal:
                    base += (f" | {_number(family_entry['buyer1_native_reward'])} "
                             f"| {_number(family_entry['buyer1_selected_rate'])}")
                else:
                    base += f" | {_number(family_entry['agreement_rate'])}"
                    if normalized:
                        base += f" | {family_entry['product_macro_score_rows']}"
                lines.append(base + " |")
        lines += [
            "",
            f"| V60 minus baseline | Paired task clusters | {'Task-level' if normalized else 'Official'} BuyerScore Δ | Task-cluster bootstrap 95% CI |",
            "|---|---:|---:|---:|",
        ]
        for baseline, entry in result["paired_v60_minus_baseline"].items():
            lines.append(
                f"| {LABELS.get(baseline, baseline)} | {entry['task_clusters']} "
                f"| {_number(entry['official_buyer_score_delta'])} "
                f"| {_ci(entry['official_buyer_score_cluster_bootstrap_95ci'])} |"
            )
        if focal:
            lines += [
                "",
                "| V60 minus baseline | Buyer 1 native reward Δ | Task-cluster bootstrap 95% CI |",
                "|---|---:|---:|",
            ]
            for baseline, entry in result["paired_v60_minus_baseline"].items():
                lines.append(
                    f"| {LABELS.get(baseline, baseline)} "
                    f"| {_number(entry['buyer1_native_reward_delta'])} "
                    f"| {_ci(entry['buyer1_native_reward_cluster_bootstrap_95ci'])} |"
                )
    lines += ["", "## Resume and audit", ""]
    post_repair = post_repair_error_counts(root, seeds)
    prefix = ("Post-repair error count is pending for the populations below; "
              if post_repair["pending"] else "After the summary-check repair boundary: ")
    lines.append(
        f"{prefix}{post_repair['api_failure_rows']} API error rows and "
        f"{post_repair['adapter_or_runner_error_rows']} adapter/runner error rows "
        "in populations with a known boundary."
    )
    for item in post_repair["pending"]:
        lines.append(f"- {item}.")
    for seed in seeds:
        for population in ("all_buyers", "focal_buyer1"):
            path = root / f"seed_{seed}" / population / "stage_history.jsonl"
            if not path.exists():
                continue
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
            starts = [e for e in events if e.get("status") == "start_or_resume"]
            completes = [e for e in events if e.get("status") == "complete"]
            detail = ", ".join(
                f"{e['stage']} attempt {e.get('attempt', 1)} (prior raw rows {e.get('prior_raw_rows', 0)})"
                for e in starts
            )
            lines.append(
                f"- Seed {seed}, {population}: {len(completes)} complete stages; starts/resumes: {detail}."
            )
    if not any(result.get("complete") for result in results.values()):
        lines += ["", "The matrix is still running; partial means and deltas are descriptive only."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", default="20260915,20260916,20260917")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    body = render(args.root, [int(s) for s in args.seeds.split(",")])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")


if __name__ == "__main__":
    main()
