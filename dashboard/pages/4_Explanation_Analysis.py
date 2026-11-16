"""Historical, exploratory explanation-consistency comparison."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import load_custom_css, render_project_header

st.set_page_config(
    page_title="Explanation Analysis | Reliable GNN Fraud",
    page_icon="🔍",
    layout="wide",
)
load_custom_css()

render_project_header(
    "Explanation consistency",
    "Historical, exploratory comparison of saved feature-attribution summaries across C0, C1, and C2.",
    statuses=(
        ("historical", "Single-transaction legacy comparison"),
        ("pending", "Current v3 cohort reliability unverified"),
    ),
    compact=True,
)

st.caption(
    "Scope: three pairwise comparisons from one historical transaction. "
    "These values are not current checkpoint-fingerprinted v3 or cohort-level evidence."
)

consistency_path = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "C0_vs_C1_vs_C2_explanation_consistency.csv"
)
required_columns = {
    "comparison",
    "cosine_similarity",
    "spearman_r",
    "spearman_p",
    "jaccard_top10",
    "top5_overlap_ratio",
    "method_A",
    "method_B",
}

if not consistency_path.is_file():
    st.info(
        "Unavailable for this run: the saved explanation-consistency comparison "
        "CSV is missing. No replacement values are generated."
    )
else:
    try:
        consistency = pd.read_csv(consistency_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        st.error(f"Could not read the saved explanation-consistency comparison: {exc}")
    else:
        missing_columns = required_columns - set(consistency.columns)
        if missing_columns:
            st.error(
                "The saved explanation-consistency comparison is missing required "
                f"columns: {', '.join(sorted(missing_columns))}."
            )
        elif consistency.empty:
            st.info("No comparison rows are available in the saved artifact.")
        else:
            comparison_order = ["C0_vs_C1", "C0_vs_C2", "C1_vs_C2"]
            metrics = (
                ("Cosine similarity", "cosine_similarity"),
                ("Spearman ρ", "spearman_r"),
                ("Spearman p-value", "spearman_p"),
                ("Top-10 Jaccard", "jaccard_top10"),
                ("Top-5 overlap", "top5_overlap_ratio"),
            )
            numeric_values = consistency[
                [source for _, source in metrics]
            ].apply(pd.to_numeric, errors="coerce")
            invalid_values = (
                consistency[[source for _, source in metrics]].notna()
                & numeric_values.isna()
            )
            observed_comparisons = set(consistency["comparison"].astype(str))
            expected_comparisons = set(comparison_order)
            has_duplicate_comparisons = consistency["comparison"].duplicated().any()
            if invalid_values.any().any():
                st.error(
                    "The saved comparison contains non-numeric metric values; "
                    "the table is not displayed."
                )
            elif observed_comparisons != expected_comparisons or has_duplicate_comparisons:
                missing = sorted(expected_comparisons - observed_comparisons)
                unexpected = sorted(observed_comparisons - expected_comparisons)
                st.error(
                    "The saved comparison must contain one row for each of C0 vs C1, "
                    "C0 vs C2, and C1 vs C2. "
                    f"Missing: {missing or 'none'}; unexpected: {unexpected or 'none'}; "
                    f"duplicates: {bool(has_duplicate_comparisons)}."
                )
            else:
                st.subheader("Pairwise comparison")
                comparison_cols = st.columns(len(comparison_order))
                for column, comparison in zip(comparison_cols, comparison_order):
                    with column:
                        row = consistency.loc[
                            consistency["comparison"] == comparison
                        ].iloc[0]
                        pair_label = comparison.replace("_vs_", " ↔ ")
                        st.markdown(f"#### {pair_label}")
                        metric_rows = [
                            {
                                "Metric": label,
                                "Value": (
                                    f"{float(row[source]):.4f}"
                                    if pd.notna(row[source])
                                    else "Unavailable"
                                ),
                            }
                            for label, source in metrics
                        ]
                        st.dataframe(
                            pd.DataFrame(metric_rows),
                            use_container_width=True,
                            hide_index=True,
                        )
                        st.caption(
                            f"Methods (A / B): {row['method_A']} / {row['method_B']}"
                        )
            st.caption(
                "Similarity and overlap values are descriptive measures, not a ranking "
                "of explanation quality. The p-values do not establish reliability."
            )

st.warning(
    "This legacy single-transaction table is not checkpoint-fingerprinted current v3 C0/C1/C2 "
    "evidence. It does not establish explanation preservation across transactions, model seeds, "
    "or operational decisions. Broad reliability remains unverified."
)
