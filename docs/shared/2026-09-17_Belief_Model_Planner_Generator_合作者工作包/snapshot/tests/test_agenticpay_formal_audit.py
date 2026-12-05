from __future__ import annotations

import json
from pathlib import Path

from tools.audit_agenticpay_formal import audit
from tools.report_agenticpay_formal_matrix import post_repair_error_counts


def test_recovered_error_is_audited_without_entering_official_reward(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config = {
        "buyer_model": "buyer", "seller_model": "seller", "seller_variant": "native",
        "seed": 7, "buyer_variants": ["v60"], "focal_buyer_index": 1,
    }
    manifest = {"config": config, "num_tasks": 1, "tasks": ["only_multi_buyer/Task1.py"]}
    (run_dir / "agenticpay_all_tasks_config.json").write_text(json.dumps(manifest))
    common = {
        "task_path": "only_multi_buyer/Task1.py", "seed": 7, "buyer_variant": "v60",
        "focal_buyer_index": 1, "buyer_model_spec": "buyer",
        "seller_model_spec": "seller", "seller_variant": "native",
    }
    error = {**common, "status": "error", "error_type": "APIConnectionError", "error": "connection lost"}
    valid = {
        **common, "status": "agreed", "error": None, "buyer_score": 31.0,
        "success": True, "focal_buyer_reward": 3.0,
        "focal_buyer_selected": False,
        "buyer_patch_audit": {"variant_buyer_instances": 1},
    }
    (run_dir / "task_results.jsonl").write_text("\n".join(json.dumps(row) for row in (error, valid)) + "\n")
    result = audit(run_dir)
    assert result["clean"]
    assert result["raw_rows"] == 2
    assert result["unique_valid_cells"] == result["reward_denominator"] == 1
    assert result["historical_error_rows"] == result["api_failure_rows"] == 1
    assert result["unresolved_error_rows"] == 0
    metrics = result["by_variant"]["v60"]
    assert metrics["official_buyer_score_mean"] == 31.0
    assert metrics["buyer1_native_reward_mean"] == 3.0
    assert metrics["buyer1_selected_rate"] == 0.0


def test_incremental_stage_ignores_valid_rows_from_later_manifest(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {"config": {
        "buyer_model": "buyer", "seller_model": "seller", "seller_variant": "native",
        "seed": 7, "buyer_variants": ["v60"], "focal_buyer_index": None,
        "request_seed_base": 7,
    }, "num_tasks": 1, "tasks": ["multi_products_multi_seller/Task5.py"]}
    (run_dir / "agenticpay_all_tasks_config.json").write_text(json.dumps(manifest))
    common = {"seed": 7, "buyer_variant": "v60", "focal_buyer_index": None,
              "buyer_model_spec": "buyer", "seller_model_spec": "seller",
              "seller_variant": "native", "request_seed_base": 7,
              "status": "agreed", "error": None, "buyer_score": 1.0}
    rows = [{**common, "task_path": "multi_products_multi_seller/Task5.py"},
            {**common, "task_path": "multi_products_multi_seller/Task6.py"},
            {**common, "task_path": "multi_products_multi_seller/Task6.py",
             "status": "error", "error_type": "APIError", "error": "overflow"}]
    (run_dir / "task_results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    result = audit(run_dir)
    assert result["clean"]
    assert result["unique_valid_cells"] == result["reward_denominator"] == 1
    assert len(result["out_of_manifest_valid_cells"]) == 1
    assert result["api_failure_rows"] == 0
    assert result["historical_api_failure_rows"] == 1


def test_post_repair_error_audit_starts_at_resume_boundary(tmp_path: Path):
    root = tmp_path / "formal"
    run_dir = root / "seed_20260915" / "all_buyers"
    run_dir.mkdir(parents=True)
    (root / "protocol_events.jsonl").write_text('{"event":"summary_fix"}\n')
    rows = [
        {"status": "agreed", "error": None},
        {"status": "error", "error_type": "RuntimeError", "error": "old check"},
        {"status": "agreed", "error": None},
        {"status": "error", "error_type": "APIError", "error": "request 400"},
        {"status": "error", "error_type": "RuntimeError", "error": "new runner bug"},
    ]
    (run_dir / "task_results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    events = [{"stage": "family29", "status": "start_or_resume", "attempt": 1, "prior_raw_rows": 1},
              {"stage": "family29", "status": "start_or_resume", "attempt": 2, "prior_raw_rows": 3}]
    (run_dir / "stage_history.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    counts = post_repair_error_counts(root, [20260915])
    assert counts == {"api_failure_rows": 1, "adapter_or_runner_error_rows": 1, "pending": []}
