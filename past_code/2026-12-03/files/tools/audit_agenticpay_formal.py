"""Audit official AgenticPay rows without treating infrastructure failures as deals.

Usage: python -m tools.audit_agenticpay_formal RUN_DIR --manifest MANIFEST.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cell(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("task_path"), row.get("seed"), row.get("buyer_variant"),
        row.get("focal_buyer_index"), row.get("buyer_model_spec"),
        row.get("seller_model_spec"), row.get("seller_variant"),
    )


def is_api_failure(row: dict[str, Any]) -> bool:
    """Classify model/API transport and request failures separately from runner errors."""
    message = str(row.get("error_type") or "") + str(row.get("error") or "")
    return any(token in message for token in (
        "APIConnection", "APIError", "InternalServerError", "ConnectError", "Timeout",
    ))


def audit(run_dir: Path, manifest: Path | None = None) -> dict[str, Any]:
    raw = _rows(run_dir / "task_results.jsonl")
    if manifest is None:
        manifest = run_dir / "agenticpay_all_tasks_config.json"
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    config = spec["config"]
    tasks = set(spec["tasks"])
    variants = set(config["buyer_variants"])
    expected = {(task, config["seed"], variant, config.get("focal_buyer_index"))
                for task in tasks for variant in variants}
    success: dict[tuple[Any, ...], dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    duplicate: list[tuple[Any, ...]] = []
    outside: list[tuple[Any, ...]] = []
    for row in raw:
        cell = _cell(row)
        short = cell[:4]
        if row.get("status") == "error" or row.get("error"):
            errors.append(row)
            continue
        if short not in expected:
            outside.append(short)
            continue
        if (row.get("buyer_model_spec") != config.get("buyer_model")
                or row.get("seller_model_spec") != config.get("seller_model")
                or row.get("seller_variant") != config.get("seller_variant")
                or row.get("request_seed_base") != config.get("request_seed_base")
                or row.get("context_policy", {}) != config.get("context_policy", {})):
            invalid.append({"cell": short, "reason": "model_seller_or_generation_policy_manifest_mismatch"})
            continue
        score = row.get("buyer_score")
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            invalid.append({"cell": short, "reason": "missing_official_buyer_score"})
            continue
        if config.get("focal_buyer_index") is not None:
            patch = row.get("buyer_patch_audit") or {}
            if patch.get("variant_buyer_instances") != 1:
                invalid.append({"cell": short, "reason": "focal_patch_count_not_one"})
                continue
            if row.get("focal_buyer_reward") is None or row.get("focal_buyer_selected") is None:
                invalid.append({"cell": short, "reason": "missing_focal_native_metric"})
                continue
        if cell in success:
            duplicate.append(short)
        else:
            success[cell] = row
    observed = {cell[:4] for cell in success}
    missing = sorted(expected - observed)
    per_variant: dict[str, dict[str, Any]] = {}
    for variant in sorted(variants):
        rows = [row for row in success.values() if row.get("buyer_variant") == variant]
        entry: dict[str, Any] = {
            "n": len(rows),
            "product_macro_score_rows": sum(row.get("buyer_score_source") == "macro_product_results" for row in rows),
            "official_buyer_score_mean": statistics.fmean(float(row["buyer_score"]) for row in rows) if rows else None,
            "agreement_rate": statistics.fmean(bool(row.get("success")) for row in rows) if rows else None,
            "by_task_family": {},
        }
        if config.get("focal_buyer_index") is not None:
            entry["buyer1_native_reward_mean"] = statistics.fmean(float(row["focal_buyer_reward"]) for row in rows) if rows else None
            entry["buyer1_selected_rate"] = statistics.fmean(bool(row["focal_buyer_selected"]) for row in rows) if rows else None
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get("task_family"))].append(row)
        for family, family_rows in sorted(grouped.items()):
            entry["by_task_family"][family] = {
                "n": len(family_rows),
                "official_buyer_score_mean": statistics.fmean(float(row["buyer_score"]) for row in family_rows),
            }
        per_variant[variant] = entry
    error_types = Counter(str(row.get("error_type") or "unknown") for row in errors)
    api_errors = [row for row in errors if is_api_failure(row)]
    stage_errors = [row for row in errors if _cell(row)[:4] in expected]
    stage_api_errors = [row for row in stage_errors if row in api_errors]
    unresolved_errors = [row for row in stage_errors if _cell(row)[:4] not in observed]
    recovered_errors = [row for row in stage_errors if _cell(row)[:4] in observed]
    return {
        "run_dir": str(run_dir), "manifest": str(manifest),
        "request_seed_base": config.get("request_seed_base"),
        "context_policy": config.get("context_policy", {}),
        "expected_cells": len(expected), "unique_valid_cells": len(observed),
        "raw_rows": len(raw), "missing_cells": missing,
        "duplicate_valid_cells": duplicate, "out_of_manifest_valid_cells": outside,
        "invalid_non_error_rows": invalid, "historical_error_rows": len(errors),
        "stage_error_rows": len(stage_errors),
        "recovered_error_rows": len(recovered_errors),
        "unresolved_error_rows": len(unresolved_errors),
        "api_failure_rows": len(stage_api_errors),
        "historical_api_failure_rows": len(api_errors),
        "adapter_or_runner_error_rows": len(stage_errors) - len(stage_api_errors),
        "error_types": dict(error_types),
        "reward_denominator": len(observed), "by_variant": per_variant,
        "product_macro_score_cells": sum(row.get("buyer_score_source") == "macro_product_results" for row in success.values()),
        # The same JSONL is incrementally extended by later stages. Rows from
        # other manifests are visible for audit but do not invalidate this one.
        "clean": not (missing or duplicate or invalid or unresolved_errors),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit nonzero unless every expected cell has one valid official row.")
    args = parser.parse_args()
    result = audit(args.run_dir, args.manifest)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    if args.strict and not result["clean"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
