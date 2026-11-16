from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import format_omitted_fraction_formula


def test_feature_sparsity_formula_uses_saved_benchmark_counts():
    assert format_omitted_fraction_formula(10, 165, "features") == (
        "1 − 10/165 = 0.9394 (fraction of omitted features)"
    )
    assert format_omitted_fraction_formula(3, 10, "features") == (
        "1 − 3/10 = 0.7000 (fraction of omitted features)"
    )


@pytest.mark.parametrize(
    ("selected_count", "available_count"),
    [(None, 165), (10, None), (10, 0), (10, -1), (-1, 165), (166, 165)],
)
def test_sparsity_formula_handles_missing_or_invalid_counts(
    selected_count, available_count
):
    assert format_omitted_fraction_formula(
        selected_count, available_count, "features"
    ) == (
        "N/A (fraction of omitted features)"
    )


def test_page_labels_benchmark_as_single_transaction_and_offers_three_condition_resume(monkeypatch):
    try:
        from streamlit.testing.v1 import AppTest
        import streamlit as st
    except ImportError:
        pytest.skip("Streamlit AppTest is required for page testing.")

    class TestTab:
        def __init__(self, is_open):
            self.open = is_open

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(
        st,
        "tabs",
        lambda labels, **kwargs: [
            TestTab(index == 4) for index, _ in enumerate(labels)
        ],
    )

    page = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard" / "pages" / "7_Transaction_Investigation_Lab.py"),
        default_timeout=120,
    ).run()

    assert not page.exception, f"Page failed to render saved benchmark data: {page.exception}"
    assert not any("Matched v3 C0/C1" in item.value for item in page.success)
    assert any(
        "Artifacts are per-transaction GNNExplainer runs, not cohort results" in item.value
        for item in page.info
    ), "The benchmark must be identified as transaction-specific, not cohort-level reliability."

    assert any(
        button.label == "🚀 Run / Resume C0/C1/C2 Stability Benchmark (15 explainer runs)"
        and not button.value
        for button in page.button
    ), "The benchmark should offer resumable runs for all three conditions."
