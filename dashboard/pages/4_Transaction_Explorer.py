"""Explore matched v3 C0/C1/C2 saved test predictions."""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import (
    CONDITION_COLORS,
    V3_GNN_CONDITIONS,
    apply_plotly_theme,
    build_v3_prediction_comparison,
    filter_v3_prediction_evidence,
    load_custom_css,
    load_v3_prediction_comparison,
)

st.set_page_config(
    page_title="Transaction Explorer | Reliable GNN Fraud",
    page_icon="🔍",
    layout="wide",
)
load_custom_css()
st.title("🔍 Verified Transaction Prediction Explorer")
st.caption(
    "Saved, matched v3 all-feature test predictions for C0 (standard BCE), C1 (weighted BCE), "
    "and C2 (focal loss). These files cover labeled test transactions only (steps 35–49), "
    "not every transaction in the Elliptic dataset; no model retraining or generated predictions are used."
)

try:
    predictions, metadata = load_v3_prediction_comparison(seed=42)
    evidence = build_v3_prediction_comparison(predictions, metadata)
except FileNotFoundError as exc:
    st.error(f"Matched v3 prediction result unavailable for this run: {exc}")
    st.stop()
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Cannot compare the saved v3 predictions: {exc}")
    st.stop()

run_metadata = metadata["C0"]
test_steps = run_metadata["test_steps"]
st.info(
    f"{run_metadata['model_version']} saved test predictions · seed {run_metadata['seed']} · "
    f"test steps {test_steps[0]}–{test_steps[-1]} · {len(evidence):,} labeled test transactions. "
    "All three conditions use matching transaction IDs, labels, and time steps."
)
category = st.sidebar.radio(
    "Select evidence category",
    [
        "All test transactions",
        "All three models agree",
        "At least one model disagrees",
        "Illicit — all three correct",
        "Licit — all three correct",
        "At least one error (known ground truth)",
        "Ground truth unavailable",
    ],
)
subset = filter_v3_prediction_evidence(evidence, category)
if subset.empty:
    st.info("No transactions match this three-model evidence category.")
    st.stop()

selected = int(
    st.sidebar.selectbox(
        "Transaction ID",
        subset["txId"].astype(int).tolist(),
    )
)
row = evidence.loc[evidence["txId"] == selected].iloc[0]
label_value = int(row["true_label"])
label_display = {1: "Illicit", 0: "Licit", -1: "Ground truth unavailable"}[label_value]

cols = st.columns(4)
cols[0].metric("Transaction ID", str(selected))
cols[1].metric("Time step", int(row["timestep"]))
cols[2].metric("Ground truth", label_display)
cols[3].metric("Saved test transactions", f"{len(evidence):,}")

chart = go.Figure()
for condition in V3_GNN_CONDITIONS:
    probability = float(row[f"{condition} probability"])
    threshold = float(row[f"{condition} threshold"])
    chart.add_bar(
        name=f"{condition} · threshold {threshold:.4f}",
        x=["Selected transaction"],
        y=[probability],
        marker_color=CONDITION_COLORS[condition],
        text=[f"{probability:.4f}"],
        textposition="outside",
        hovertemplate=f"{condition} probability: %{{y:.6f}}<extra></extra>",
    )
chart.update_layout(
    title="Saved illicit-class probabilities and condition-specific thresholds",
    yaxis=dict(range=[0, 1.08], title="Probability"),
    barmode="group",
    showlegend=True,
    height=390,
)
st.plotly_chart(
    apply_plotly_theme(chart),
    use_container_width=True,
    theme="streamlit",
)

summary = pd.DataFrame(
    [
        {
            "Condition": condition,
            "Probability": float(row[f"{condition} probability"]),
            "Tuned threshold": float(row[f"{condition} threshold"]),
            "Decision": "Illicit" if int(row[f"{condition} prediction"]) == 1 else "Licit",
            "Ground-truth status": (
                "Ground truth unavailable"
                if label_value == -1
                else "Correct"
                if bool(row[f"{condition} correctness"])
                else "Incorrect"
            ),
        }
        for condition in V3_GNN_CONDITIONS
    ]
)
st.dataframe(
    summary.style.format({"Probability": "{:.6f}", "Tuned threshold": "{:.6f}"}),
    use_container_width=True,
    hide_index=True,
)

threshold_details = " · ".join(
    f"{condition} {metadata[condition]['selected_threshold']:.6f}"
    for condition in V3_GNN_CONDITIONS
)
st.caption(
    f"Thresholds (validation-tuned, condition-specific): {threshold_details}. "
    "The selected thresholds are transferred from validation steps 32–34; they were not calibrated on the test period."
)
if label_value == -1:
    st.info("Ground truth unavailable. Model predictions are shown without correctness judgments.")
