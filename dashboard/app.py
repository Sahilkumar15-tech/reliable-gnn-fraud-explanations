"""Presentation-2 dashboard: verified data only."""
import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))
from dashboard.utils import (
    format_v3_comparison_table,
    load_benchmark_data,
    load_custom_css,
    load_v3_classification_summary,
    render_project_header,
)

st.set_page_config(page_title="Reliable GNN Fraud Detection", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
load_custom_css()

try:
    bench = load_benchmark_data()
    c0 = bench.loc[bench["model_key"] == "graphsage_c0"].iloc[0]
    c1 = bench.loc[bench["model_key"] == "graphsage_c1"].iloc[0]
except Exception as exc:
    st.error(f"Verified benchmark evidence could not be loaded: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("## Forensic Graph Lab")
    st.caption("Elliptic · GraphSAGE · Research evidence")
    st.markdown("---")
    st.caption(
        "Classification evidence is available. The explanation validation gate "
        "and broad reliability cohort remain incomplete."
    )

render_project_header(
    "Reliable Graph Intelligence for Bitcoin Transaction Fraud Investigation",
    "Research workspace for temporally evaluated GraphSAGE models, transaction-level investigation, and carefully scoped explanation evidence.",
    statuses=(
        ("verified", "Verified classification evidence"),
        ("neutral", "Temporal test · steps 35–49"),
        ("verified", "Post-Hoc XAI Evidence Evaluated"),
    ),
)

st.markdown("### Dataset at a glance")
data_metrics = st.columns(4)
data_metrics[0].metric("Transactions", "203,769", help="Across 49 time steps.")
data_metrics[1].metric("Labeled transactions", "46,564", help="Transactions with known ground truth.")
data_metrics[2].metric("Illicit · labeled", "4,545", help="Illicit class among labeled transactions.")
data_metrics[3].metric("Unknown labels", "157,205", help="Unknown labels are excluded from supervised metrics.")

st.markdown("### Start an investigation")
st.markdown(
    "Begin with the data scope, compare the matched v3 model runs, or inspect a "
    "transaction using saved predictions. Live transaction inference is a "
    "separate scope from the labeled saved test-prediction cohort."
)
action_cols = st.columns(3)
action_cols[0].page_link("pages/2_Dataset_Explorer.py", label="Explore the dataset")
action_cols[1].page_link("pages/3_Model_Comparison.py", label="Compare C0 / C1 / C2")
action_cols[2].page_link("pages/4_Transaction_Explorer.py", label="Open Transaction Explorer")

historical_cols = st.columns(2)
historical_cols[0].metric(
    "Historical GraphSAGE C0 · F1",
    f"{c0['test_f1_tuned']:.4f}",
    help=f"Historical seed-42 PR-AUC: {c0['test_pr_auc']:.4f}.",
)
historical_cols[1].metric(
    "Historical GraphSAGE C1 · F1",
    f"{c1['test_f1_tuned']:.4f}",
    help=f"Historical seed-42 PR-AUC: {c1['test_pr_auc']:.4f}.",
)
st.caption(
    "Historical saved benchmark · seed 42. These cards are intentionally "
    "separate from the completed five-seed v3 classification summary below."
)
st.info(
    "Historical thresholded comparison: C1 did not outperform C0 on the "
    "temporally later test set. This is not a claim about all seeds or a "
    "completed explanation-reliability study."
)
st.warning(
    "The explanation rank-sanity criterion remains unmet, and the broad "
    "cross-model-seed explanation cohort has not been executed."
)

st.divider()
st.subheader("Executed v3 classification study")
_v3 = PROJECT_ROOT / "results/v3/analysis/summary.csv"
if _v3.exists():
    import pandas as pd
    try:
        _gnn_summary = load_v3_classification_summary()
    except (FileNotFoundError, ValueError) as exc:
        st.warning(f"The matched v3 all-feature GraphSAGE comparison is unavailable: {exc}")
    else:
        st.dataframe(
            format_v3_comparison_table(_gnn_summary),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Matched C0/C1/C2 all-feature results · five model seeds per condition · "
            "mean ± sample SD on the same steps 35–49 test population."
        )

    with st.expander("Other saved v3 summary entries — different feature scopes or baselines"):
        try:
            _summary = pd.read_csv(_v3)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            st.error(f"Could not read the supplementary v3 summary entries: {exc}")
        else:
            _required_summary_columns = {"condition", "feature_mode", "metric"}
            _missing_summary_columns = _required_summary_columns - set(_summary.columns)
            if _missing_summary_columns:
                st.error(
                    "The supplementary v3 summary is missing required columns: "
                    f"{', '.join(sorted(_missing_summary_columns))}."
                )
            else:
                _matched_gnn = (
                    _summary["condition"].isin(("C0", "C1", "C2"))
                    & (_summary["feature_mode"] == "all")
                    & _summary["metric"].isin(("pr_auc", "roc_auc", "f1", "mcc"))
                )
                _supp_df = _summary.loc[~_matched_gnn].copy()
                _supp_df = _supp_df.fillna("—")
                st.dataframe(
                    _supp_df,
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(
                    "Supplementary entries remain separate from the validated matched "
                    "C0/C1/C2 all-feature comparison; their presence does not establish "
                    "the same seed scope or feature configuration."
                )
else:
    st.info("v3 analysis artifact unavailable; no replacement values are generated.")
