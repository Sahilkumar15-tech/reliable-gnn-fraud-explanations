"""Compare the completed v3 all-feature GraphSAGE classification runs."""

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import (
    CONDITION_COLORS,
    V3_GNN_SEEDS,
    V3_GNN_MODEL_NAMES,
    V3_METRICS,
    V3_TEST_STEPS,
    apply_plotly_theme,
    load_custom_css,
    load_v3_classification_summary,
    format_v3_comparison_table,
)

st.set_page_config(page_title="Model Comparison | Reliable GNN Fraud", page_icon="🏆", layout="wide")
load_custom_css()

st.title("GraphSAGE Classification Comparison")
st.markdown(
    "Latest v3 all-feature results for GraphSAGE C0 (standard BCE), "
    "C1 (weighted BCE), and C2 (focal loss). Values use one consistent "
    "protocol; condition colors match the Transaction Explorer."
)

try:
    v3_summary = load_v3_classification_summary()
except (FileNotFoundError, ValueError) as exc:
    st.warning(
        "The v3 comparison is unavailable because its manifest, completed run "
        f"records, or summary are missing or inconsistent: {exc} Historical "
        "single-seed results are not substituted."
    )
    st.stop()

metric_names = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "f1": "F1",
    "mcc": "MCC",
}

st.subheader("Latest v3 all-feature results — mean ± sample SD")
st.dataframe(format_v3_comparison_table(v3_summary), hide_index=True, use_container_width=True)
st.caption(
    f"v3 all-feature · model seeds {', '.join(map(str, V3_GNN_SEEDS))} · "
    f"test steps {V3_TEST_STEPS[0]}–{V3_TEST_STEPS[-1]}. Source: "
    "results/v3/analysis/summary.csv. The manifest, run records, completion "
    "markers, and summary statistics are checked before display. Historical "
    "seed-42 results use a different run set and are not combined here; "
    "single-seed results are not substituted."
)

selected_metric = st.selectbox(
    "Metric to visualize",
    V3_METRICS,
    format_func=lambda metric: metric_names[metric],
)
metric_rows = v3_summary[v3_summary["metric"] == selected_metric].copy()
metric_rows["condition_name"] = metric_rows["condition"].map(V3_GNN_MODEL_NAMES)
fig = px.bar(
    metric_rows,
    x="condition_name",
    y="mean",
    error_y="sd",
    text="mean",
    title=f"{metric_names[selected_metric]} across v3 training seeds",
    labels={"condition_name": "Condition", "mean": "Mean score"},
    color="condition",
    color_discrete_map=CONDITION_COLORS,
)
fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
fig.update_layout(
    height=430,
    showlegend=False,
    xaxis_title=None,
    yaxis_range=[0.0, 1.05],
)
st.plotly_chart(
    apply_plotly_theme(fig),
    use_container_width=True,
    theme="streamlit",
)

st.info(
    "Explanation-reliability results remain pending: no verified explanations "
    "from v3 checkpoints or completed v3 cohort results are available."
)
