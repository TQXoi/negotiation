"""Paired task-cluster analysis of the staged AgenticPay formal matrix."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from tools.audit_agenticpay_formal import audit


STAGES = {"family29": "all_buyers", "all116": "all_buyers", "all231": "all_buyers", "focal116": "focal_buyer1"}
OURS = "universal_framework_v60_resilient_multiseller_settlement"


def _valid_rows(run_dir: Path, manifest: dict) -> dict[tuple[str, int, str], dict]:
    config = manifest["config"]
    tasks = set(manifest["tasks"])
    variants = set(config["buyer_variants"])
    output = {}
    path = run_dir / "task_results.jsonl"
    if not path.exists():
        return output
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row.get("task_path"), row.get("seed"), row.get("buyer_variant"))
        if (row.get("status") == "error" or row.get("error")
                or key[0] not in tasks or key[1] != config["seed"] or key[2] not in variants
                or row.get("focal_buyer_index") != config.get("focal_buyer_index")
                or row.get("buyer_model_spec") != config["buyer_model"]
                or row.get("seller_model_spec") != config["seller_model"]
                or row.get("seller_variant") != config["seller_variant"]
                or row.get("request_seed_base") != config.get("request_seed_base")
                or row.get("context_policy", {}) != config.get("context_policy", {})
                or not isinstance(row.get("buyer_score"), (int, float))
                or not math.isfinite(float(row["buyer_score"]))
                or (config.get("focal_buyer_index") is not None and (
                    (row.get("buyer_patch_audit") or {}).get("variant_buyer_instances") != 1
                    or row.get("focal_buyer_reward") is None
                    or row.get("focal_buyer_selected") is None))):
            continue
        if key in output:
            raise ValueError(f"Duplicate valid formal cell: {key}")
        output[key] = row
    return output


def _cluster_ci(values: list[float], seed: int = 20260915, draws: int = 4000) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    sampled = rng.choice(array, size=(draws, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))]


def analyze(root: Path, seeds: list[int], stage: str) -> dict:
    population = STAGES[stage]
    all_rows: dict[tuple[str, int, str], dict] = {}
    audits = []
    manifests = []
    for seed in seeds:
        run_dir = root / f"seed_{seed}" / population
        manifest_path = run_dir / f"{stage}.manifest.json"
        if not manifest_path.exists():
            audits.append({"seed": seed, "missing_manifest": True})
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifests.append(manifest)
        audits.append({"seed": seed, **audit(run_dir, manifest_path)})
        all_rows.update(_valid_rows(run_dir, manifest))
    if not manifests:
        return {"stage": stage, "complete": False, "audits": audits}
    task_sets = {tuple(m["tasks"]) for m in manifests}
    variant_sets = {tuple(m["config"]["buyer_variants"]) for m in manifests}
    if len(task_sets) != 1 or len(variant_sets) != 1:
        raise ValueError("Task or variant manifests differ across seeds")
    tasks = list(manifests[0]["tasks"])
    variants = list(manifests[0]["config"]["buyer_variants"])
    expected = len(tasks) * len(variants) * len(seeds)
    complete = len(all_rows) == expected and all(a.get("clean") for a in audits)
    means = {}
    for variant in variants:
        rows = [r for (task, seed, name), r in all_rows.items() if name == variant]
        means[variant] = {
            "n": len(rows),
            "product_macro_score_rows": sum(r.get("buyer_score_source") == "macro_product_results" for r in rows),
            "official_buyer_score": statistics.fmean(float(r["buyer_score"]) for r in rows) if rows else None,
            "agreement_rate": statistics.fmean(bool(r.get("success")) for r in rows) if rows else None,
            "by_task_family": {},
        }
        if population == "focal_buyer1":
            native = [float(r["focal_buyer_reward"]) for r in rows if r.get("focal_buyer_reward") is not None]
            selected = [bool(r["focal_buyer_selected"]) for r in rows if r.get("focal_buyer_selected") is not None]
            means[variant]["buyer1_native_reward"] = statistics.fmean(native) if native else None
            means[variant]["buyer1_selected_rate"] = statistics.fmean(selected) if selected else None
        for family in sorted({str(r.get("task_family")) for r in rows}):
            family_rows = [r for r in rows if str(r.get("task_family")) == family]
            family_entry = {
                "n": len(family_rows),
                "product_macro_score_rows": sum(r.get("buyer_score_source") == "macro_product_results" for r in family_rows),
                "official_buyer_score": statistics.fmean(float(r["buyer_score"]) for r in family_rows),
                "agreement_rate": statistics.fmean(bool(r.get("success")) for r in family_rows),
            }
            if population == "focal_buyer1":
                family_entry["buyer1_native_reward"] = statistics.fmean(float(r["focal_buyer_reward"]) for r in family_rows)
                family_entry["buyer1_selected_rate"] = statistics.fmean(bool(r["focal_buyer_selected"]) for r in family_rows)
            means[variant]["by_task_family"][family] = family_entry
    paired = {}
    for baseline in variants:
        if baseline == OURS:
            continue
        cluster_deltas = []
        focal_deltas = []
        for task in tasks:
            pairs = [(all_rows.get((task, seed, OURS)), all_rows.get((task, seed, baseline))) for seed in seeds]
            if any(a is None or b is None for a, b in pairs):
                continue
            cluster_deltas.append(statistics.fmean(float(a["buyer_score"])-float(b["buyer_score"]) for a,b in pairs))
            if population == "focal_buyer1" and all(a.get("focal_buyer_reward") is not None and b.get("focal_buyer_reward") is not None for a,b in pairs):
                focal_deltas.append(statistics.fmean(float(a["focal_buyer_reward"])-float(b["focal_buyer_reward"]) for a,b in pairs))
        paired[baseline] = {
            "task_clusters": len(cluster_deltas),
            "official_buyer_score_delta": statistics.fmean(cluster_deltas) if cluster_deltas else None,
            "official_buyer_score_cluster_bootstrap_95ci": _cluster_ci(cluster_deltas),
        }
        if population == "focal_buyer1":
            paired[baseline]["buyer1_native_reward_delta"] = statistics.fmean(focal_deltas) if focal_deltas else None
            paired[baseline]["buyer1_native_reward_cluster_bootstrap_95ci"] = _cluster_ci(focal_deltas)
    return {"stage": stage, "seeds": seeds, "tasks": len(tasks), "expected_cells": expected,
            "unique_valid_cells": len(all_rows), "complete": complete,
            "product_macro_score_cells": sum(r.get("buyer_score_source") == "macro_product_results" for r in all_rows.values()),
            "mean_by_variant": means, "paired_v60_minus_baseline": paired,
            "audits": [{k: a.get(k) for k in ("seed", "clean", "expected_cells", "unique_valid_cells", "historical_error_rows", "stage_error_rows", "recovered_error_rows", "unresolved_error_rows", "api_failure_rows", "adapter_or_runner_error_rows")}
                       for a in audits]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", default="20260915,20260916,20260917")
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = analyze(args.root, [int(s) for s in args.seeds.split(",")], args.stage)
    body = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(body, encoding="utf-8")
    print(body, end="")


if __name__ == "__main__":
    main()
