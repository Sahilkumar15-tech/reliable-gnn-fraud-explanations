"""
Tests for Dataset Readiness Validation Script (scripts/validate_dataset.py).
Verifies:
  1. Validates real Bitcoin-OTC folder passes all checks.
  2. Validates deliberately broken folders fail with explicit reasons:
     - Missing time column
     - Empty CSV file
     - NaN / Inf values
     - Missing folder
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_dataset import validate_dataset_folder


def test_validate_real_bitcoin_otc_passes():
    """Verify validate_dataset_folder passes on the genuine bitcoin_otc folder."""
    otc_folder = PROJECT_ROOT / "data" / "external" / "bitcoin_otc"
    assert otc_folder.exists(), "Bitcoin-OTC data directory must exist"

    passed, failures, report = validate_dataset_folder(otc_folder)

    assert passed is True, f"Validation unexpectedly failed: {failures}"
    assert len(failures) == 0
    assert report["num_nodes"] == 5881
    assert report["num_edges"] == 35592
    assert report["has_time_column"] is True
    assert "splits" in report
    assert report["splits"]["train"]["illicit_positives"] == 254
    assert report["splits"]["val"]["illicit_positives"] == 315
    assert report["splits"]["test"]["illicit_positives"] == 180


def test_validate_nonexistent_folder_fails(tmp_path):
    """Verify validation fails cleanly when folder does not exist."""
    fake_folder = tmp_path / "does_not_exist"
    passed, failures, report = validate_dataset_folder(fake_folder)

    assert passed is False
    assert any("does not exist" in f for f in failures)


def test_validate_empty_csv_fails(tmp_path):
    """Verify validation fails on an empty CSV file."""
    empty_csv = tmp_path / "empty_graph.csv"
    empty_csv.write_text("", encoding="utf-8")

    passed, failures, report = validate_dataset_folder(tmp_path)

    assert passed is False
    assert any("0 bytes" in f or "zero rows" in f for f in failures)


def test_validate_missing_time_column_fails(tmp_path):
    """Verify validation fails when time column is missing (only source, target, rating)."""
    broken_csv = tmp_path / "broken_edges.csv"
    # Only 3 columns: source, target, rating (no timestamp)
    df = pd.DataFrame({
        "source": [1, 2, 3],
        "target": [2, 3, 1],
        "rating": [1, -1, 2]
    })
    df.to_csv(broken_csv, header=False, index=False)

    passed, failures, report = validate_dataset_folder(tmp_path)

    assert passed is False
    assert any("Missing required 'time' column" in f for f in failures)


def test_validate_nan_values_fails(tmp_path):
    """Verify validation fails when file contains NaNs."""
    nan_csv = tmp_path / "nan_edges.csv"
    nan_csv.write_text("1,2,1,1000\n2,3,,1001\n3,1,1,1002\n", encoding="utf-8")

    passed, failures, report = validate_dataset_folder(tmp_path)

    assert passed is False
    assert any("NaN" in f for f in failures)
