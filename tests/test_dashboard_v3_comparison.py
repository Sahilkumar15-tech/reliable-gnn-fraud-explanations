from pathlib import Path
import shutil

import pandas as pd
import pytest

from dashboard import utils
from dashboard.utils import (
    V3_GNN_CONDITIONS,
    V3_GNN_SEEDS,
    format_v3_comparison_table,
    load_v3_classification_summary,
)

ROOT = Path(__file__).resolve().parent.parent


def test_v3_all_feature_runs_match_manifest_and_summary():
    summary = load_v3_classification_summary()

    assert set(summary["condition"]) == set(V3_GNN_CONDITIONS)
    assert set(summary["n_seeds"]) == {len(V3_GNN_SEEDS)}
    assert summary.groupby("condition")["metric"].nunique().to_dict() == {
        condition: 4 for condition in V3_GNN_CONDITIONS
    }


def test_comparison_table_has_c2_once_and_displays_mean_and_sample_sd():
    table = format_v3_comparison_table(load_v3_classification_summary())

    assert len(table) == 3
    assert table["Model"].str.contains("C2").sum() == 1
    assert {"PR-AUC", "ROC-AUC", "F1", "MCC"}.issubset(table.columns)
    assert table["Seeds"].tolist() == [5, 5, 5]
    assert all(table[metric].str.contains(" ± ").all() for metric in ("PR-AUC", "ROC-AUC", "F1", "MCC"))


def test_comparison_subtitle_and_primary_source_match_displayed_conditions():
    page = (ROOT / "dashboard" / "pages" / "3_Model_Comparison.py").read_text(encoding="utf-8")

    assert "Latest v3 all-feature results for GraphSAGE C0" in page
    assert "C1 (weighted BCE), and C2 (focal loss)" in page
    assert "load_v3_classification_summary()" in page
    assert "results/v3/analysis/summary.csv" in page
    assert "VERIFIED_MODEL_BENCHMARK_RESULTS_CSV" not in page
    assert "single-seed results are not substituted." in page


def test_overview_keeps_explanation_reliability_pending():
    page = (ROOT / "dashboard" / "pages" / "1_Overview.py").read_text(encoding="utf-8")

    assert "load_v3_classification_summary" in page
    assert "C2 — Focal loss:** v3 all-feature classification runs are complete" in page
    assert "Explanation reliability remains pending." in page
    assert "no completed v3 cohort results" in page
    assert "| v3 explanation cohort and reliability | ⏳ Pending |" in page
    assert "| C2 focal-loss experiment | ⏳ Pending |" not in page


def test_inconsistent_v3_summary_is_rejected(tmp_path, monkeypatch):
    source = ROOT / "results" / "v3"
    for relative_path in (
        Path("study_manifest.json"),
        Path("training") / "runs.csv",
        Path("analysis") / "summary.csv",
    ):
        destination = tmp_path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative_path, destination)

    for condition in V3_GNN_CONDITIONS:
        for seed in V3_GNN_SEEDS:
            marker = tmp_path / "training" / f"{condition}_all_seed{seed}" / "COMPLETE"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("complete\n", encoding="utf-8")

    summary_path = tmp_path / "analysis" / "summary.csv"
    summary = pd.read_csv(summary_path)
    row = (summary["condition"] == "C2") & (summary["feature_mode"] == "all") & (summary["metric"] == "f1")
    summary.loc[row, "mean"] += 0.01
    summary.to_csv(summary_path, index=False)
    monkeypatch.setattr(utils, "V3_RESULTS_DIR", tmp_path)

    with pytest.raises(ValueError, match="inconsistent with run records"):
        load_v3_classification_summary()


def test_overview_and_comparison_pages_smoke():
    from streamlit.testing.v1 import AppTest

    for relative_path in (
        "dashboard/pages/1_Overview.py",
        "dashboard/pages/3_Model_Comparison.py",
    ):
        app = AppTest.from_file(str(ROOT / relative_path), default_timeout=30).run()
        assert not app.exception, f"{relative_path} raised: {app.exception}"


def test_home_page_smoke():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()

    assert not app.exception, f"dashboard/app.py raised: {app.exception}"
    assert any("Executed v3 classification study" in item.value for item in app.subheader)


def test_explanation_analysis_smoke_preserves_historical_scope():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(ROOT / "dashboard" / "pages" / "4_Explanation_Analysis.py"),
        default_timeout=30,
    ).run()

    assert not app.exception, f"Explanation Analysis raised: {app.exception}"
    assert any("Pairwise comparison" in item.value for item in app.subheader)
    assert any(
        "Broad reliability remains unverified" in item.value
        for item in app.warning
    )
    assert len(app.dataframe) == 3
