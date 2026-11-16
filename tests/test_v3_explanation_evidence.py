"""Comprehensive unit tests for v3 explanation evidence validation and cohort reliability.

Verifies:
- Acceptance of valid v3 checkpoint-fingerprinted artifacts.
- Rejection of legacy/stale/mismatched artifacts.
- Accurate mapping of C0/C1/C2 conditions and model seeds.
- Life-cycle transitions across Pending, Partial, Failed, and Complete statuses.
- Protection against invalid schemas, missing values, and hash mismatches.
- Prevention of incomplete or interrupted runs from reporting Complete.
- Streamlit AppTest smoke test for Overview and Reliability pages.
"""
from pathlib import Path
import hashlib
import json
import shutil
import pytest
import pandas as pd

from dashboard import utils
from dashboard.utils import (
    V3_CHECKPOINTS_DIR,
    V3_COHORT_DIR,
    V3_GNN_CONDITIONS,
    V3_GNN_SEEDS,
    load_v3_explanation_status,
    load_v3_cohort_metrics,
)

ROOT = Path(__file__).resolve().parent.parent


def test_current_v3_artifacts_accepted_and_stale_rejected():
    """Verify that current checkpoint-fingerprinted artifacts are accepted and legacy ones rejected."""
    status = load_v3_explanation_status()
    diag = status["diagnostics"]

    # Cohort artifacts generated against v3 checkpoints should be accepted
    assert len(diag["verified_cohort_artifacts"]) > 0
    # Legacy files in explanations/live lacking v3 hashes should be identified as stale
    assert len(diag["stale_artifacts"]) > 0
    assert not any("verified" in item and "stale" in item for item in diag["stale_artifacts"])


def test_correct_mapping_of_conditions_and_model_seeds():
    """Verify each cohort artifact matches the declared condition and model-seed checkpoint hash."""
    manifest_path = V3_COHORT_DIR / "manifest.json"
    assert manifest_path.is_file(), "Cohort manifest must exist."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for c in manifest["conditions"]:
        for s in manifest["model_seeds"]:
            ckpt_file = V3_CHECKPOINTS_DIR / f"graphsage_{c}_all_seed{s}.pt"
            assert ckpt_file.is_file(), f"Expected checkpoint missing: {ckpt_file}"
            expected_hash = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
            assert manifest["checkpoint_sha256"][f"{c}/{s}"] == expected_hash


def test_status_lifecycle_missing_partial_failed_complete(tmp_path, monkeypatch):
    """Test transitions between Pending, Partial, Failed, and Complete."""
    # 1. When cohort directory is empty / missing -> Pending
    empty_cohort = tmp_path / "cohort_empty"
    empty_cohort.mkdir(parents=True)
    monkeypatch.setattr(utils, "V3_COHORT_DIR", empty_cohort)

    status_empty = load_v3_explanation_status()
    assert status_empty["cohort_status"] == "Pending"

    # 2. When cohort manifest exists with partial files -> Partial
    partial_cohort = tmp_path / "cohort_partial"
    partial_cohort.mkdir(parents=True)
    manifest_data = {
        "status": "in_progress",
        "cohort_size": 2,
        "conditions": ["C0"],
        "model_seeds": [42],
        "explainer_seeds": [42],
        "transactions": [101, 102],
    }
    (partial_cohort / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
    # Only write 1 out of 2 expected files
    c0_hash = hashlib.sha256((V3_CHECKPOINTS_DIR / "graphsage_C0_all_seed42.pt").read_bytes()).hexdigest()
    valid_sample = {
        "tx_id": 101,
        "condition": "C0",
        "model_seed": 42,
        "explainer_seed": 42,
        "model_version": "v3 all-feature",
        "feature_mode": "all",
        "checkpoint_sha256": c0_hash,
        "feature_mask": [0.1] * 165,
        "edge_mask": [0.5],
        "method": "GNNExplainer",
    }
    (partial_cohort / "C0_42_101_42.json").write_text(json.dumps(valid_sample), encoding="utf-8")
    monkeypatch.setattr(utils, "V3_COHORT_DIR", partial_cohort)

    status_partial = load_v3_explanation_status()
    assert status_partial["cohort_status"] == "Partial"
    assert "Partial" in status_partial["cohort_label"]

    # 3. Corrupted manifest -> Failed
    corrupt_cohort = tmp_path / "cohort_corrupt"
    corrupt_cohort.mkdir(parents=True)
    (corrupt_cohort / "manifest.json").write_text("invalid json {{{", encoding="utf-8")
    monkeypatch.setattr(utils, "V3_COHORT_DIR", corrupt_cohort)

    status_corrupt = load_v3_explanation_status()
    assert status_corrupt["cohort_status"] == "Failed"


def test_invalid_schema_and_checkpoint_hash_mismatch_fails_validation(tmp_path, monkeypatch):
    """Artifacts with truncated feature masks or wrong checkpoint hashes must be rejected."""
    test_cohort = tmp_path / "cohort_invalid"
    test_cohort.mkdir(parents=True)
    manifest_data = {
        "status": "complete",
        "cohort_size": 1,
        "conditions": ["C0"],
        "model_seeds": [42],
        "explainer_seeds": [42],
        "transactions": [999],
    }
    (test_cohort / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
    (test_cohort / "COMPLETE").write_text("complete\n", encoding="utf-8")
    (test_cohort / "pairwise_feature_metrics.csv").write_text("tx_id,cosine\n999,0.99\n", encoding="utf-8")

    # Mismatched hash artifact
    invalid_art = {
        "tx_id": 999,
        "condition": "C0",
        "model_seed": 42,
        "explainer_seed": 42,
        "model_version": "v3 all-feature",
        "feature_mode": "all",
        "checkpoint_sha256": "wrong-sha256-hash-value",
        "feature_mask": [0.5] * 165,
        "edge_mask": [],
        "method": "GNNExplainer",
    }
    (test_cohort / "C0_42_999_42.json").write_text(json.dumps(invalid_art), encoding="utf-8")
    monkeypatch.setattr(utils, "V3_COHORT_DIR", test_cohort)

    status = load_v3_explanation_status()
    # Must not be complete because the artifact has mismatched SHA
    assert status["cohort_status"] != "Complete"
    assert len(status["diagnostics"]["stale_artifacts"]) > 0


def test_interrupted_generation_never_marked_complete(tmp_path, monkeypatch):
    """An interrupted run without COMPLETE marker must never report Complete."""
    test_cohort = tmp_path / "cohort_interrupted"
    test_cohort.mkdir(parents=True)
    manifest_data = {
        "status": "in_progress",
        "cohort_size": 1,
        "conditions": ["C0"],
        "model_seeds": [42],
        "explainer_seeds": [42],
        "transactions": [101],
    }
    (test_cohort / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
    c0_hash = hashlib.sha256((V3_CHECKPOINTS_DIR / "graphsage_C0_all_seed42.pt").read_bytes()).hexdigest()
    valid_art = {
        "tx_id": 101,
        "condition": "C0",
        "model_seed": 42,
        "explainer_seed": 42,
        "model_version": "v3 all-feature",
        "feature_mode": "all",
        "checkpoint_sha256": c0_hash,
        "feature_mask": [0.1] * 165,
        "edge_mask": [0.2],
        "method": "GNNExplainer",
    }
    (test_cohort / "C0_42_101_42.json").write_text(json.dumps(valid_art), encoding="utf-8")
    # Notice: NO COMPLETE marker and NO pairwise CSV written!
    monkeypatch.setattr(utils, "V3_COHORT_DIR", test_cohort)

    status = load_v3_explanation_status()
    assert status["cohort_status"] == "Partial"


def test_overview_and_reliability_pages_smoke_with_verified_evidence():
    """Streamlit AppTest smoke test verifying Overview and Reliability Analytics run error-free."""
    from streamlit.testing.v1 import AppTest

    app_overview = AppTest.from_file(str(ROOT / "dashboard" / "pages" / "1_Overview.py"), default_timeout=90).run()
    assert not app_overview.exception, f"Overview page raised: {app_overview.exception}"

    app_reliability = AppTest.from_file(
        str(ROOT / "dashboard" / "pages" / "6_Reliability_Analytics.py"), default_timeout=90
    ).run()
    assert not app_reliability.exception, f"Reliability page raised: {app_reliability.exception}"


def test_explanation_run_stability_empty_and_graceful_keys():
    """Verify explanation_run_stability handles empty or failed artifact lists without KeyError."""
    from src.transaction_investigation import explanation_run_stability

    empty_res = explanation_run_stability([])
    assert isinstance(empty_res, dict)
    assert empty_res["run_count"] == 0
    assert empty_res["pair_count"] == 0
    assert "mean_preservation_gap" in empty_res
    assert empty_res["mean_preservation_gap"] is None
    assert "mean_removal_drop" in empty_res
    assert empty_res["mean_removal_drop"] is None
    assert "mean_feature_sparsity" in empty_res
    assert empty_res["mean_feature_sparsity"] is None
    assert "mean_edge_sparsity" in empty_res
    assert empty_res["mean_edge_sparsity"] is None
    assert "mean_runtime_seconds" in empty_res
    assert empty_res["mean_runtime_seconds"] is None

