"""
Page 2: Interactive Dataset Explorer.
Visualizes temporal dynamics, class distributions, degree distributions, and feature groups.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import (
    CLASS_COLORS,
    CONDITION_COLORS,
    load_custom_css,
    load_eda_summary,
    apply_plotly_theme,
)

st.set_page_config(page_title="Dataset Explorer | Reliable GNN Fraud", page_icon="📊", layout="wide")
load_custom_css()

st.title("📊 Elliptic Bitcoin Dataset Explorer")
st.markdown("Explore transaction volume, class imbalance, and temporal dynamics across the 49 disjoint graph components.")

eda_df = load_eda_summary()

if eda_df.empty:
    st.warning("EDA summary data not found. Please run notebooks/01_dataset_eda.ipynb or data generation scripts.")
    st.stop()

# Interactive Filter Controls
st.sidebar.markdown("### 🎛️ Explorer Controls")
step_range = st.sidebar.slider(
    "Select Time Step Range (2-week intervals):",
    min_value=1,
    max_value=49,
    value=(1, 49)
)

filtered_df = eda_df.loc[step_range[0]:step_range[1]].copy()

# Summary Metrics Bar
tot_illicit = int(filtered_df["Illicit"].sum())
tot_licit = int(filtered_df["Licit"].sum())
tot_unlabelled = int(filtered_df["Unlabelled"].sum())
tot_all = tot_illicit + tot_licit + tot_unlabelled
tot_labeled = tot_illicit + tot_licit
illicit_pct_labeled = (tot_illicit / tot_labeled * 100) if tot_labeled > 0 else 0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Selected Range Total Txs", f"{tot_all:,}")
m2.metric("Illicit Transactions", f"{tot_illicit:,}", f"{illicit_pct_labeled:.2f}% of labeled", delta_color="inverse")
m3.metric("Licit Transactions", f"{tot_licit:,}")
m4.metric("Unlabelled Nodes", f"{tot_unlabelled:,}")

st.markdown("---")

# Chart Row 1: Temporal Volume and Illicit Ratio
c_left, c_right = st.columns([3, 2])

with c_left:
    st.subheader("📈 Temporal Evolution Across Time Steps")
    
    fig_time = go.Figure()
    fig_time.add_trace(go.Scatter(
        x=filtered_df.index, y=filtered_df["Unlabelled"],
        mode="lines", name="Unlabelled",
        line=dict(color=CLASS_COLORS["Unknown"], width=1.5, dash="dash")
    ))
    fig_time.add_trace(go.Scatter(
        x=filtered_df.index, y=filtered_df["Licit"],
        mode="lines+markers", name="Licit (Class 2)",
        line=dict(color=CLASS_COLORS["Licit"], width=2.5)
    ))
    fig_time.add_trace(go.Scatter(
        x=filtered_df.index, y=filtered_df["Illicit"],
        mode="lines+markers", name="Illicit (Class 1)",
        line=dict(color=CLASS_COLORS["Illicit"], width=3)
    ))

    # Add vertical split indicator if within range
    if step_range[0] <= 34 <= step_range[1]:
        fig_time.add_vline(
            x=34.5, line_width=2, line_dash="dot", line_color=CONDITION_COLORS["C2"],
            annotation_text="Train (1-34) / Test (35-49) Split",
            annotation_position="top right"
        )

    fig_time.update_layout(
        title="Transaction Volume by Entity Category",
        xaxis_title="Time Step (2-Week Intervals)",
        yaxis_title="Transaction Count",
        height=400
    )
    st.plotly_chart(
        apply_plotly_theme(fig_time),
        use_container_width=True,
        theme="streamlit",
    )

with c_right:
    st.subheader("🍩 Class Distribution Breakdown")
    pie_toggle = st.radio(
        "View Distribution For:",
        ["All Transactions (Including Unknown)", "Labeled Only (Licit vs Illicit)"],
        horizontal=True
    )
    
    if "All" in pie_toggle:
        pie_data = pd.Series({"Unlabelled": tot_unlabelled, "Licit": tot_licit, "Illicit": tot_illicit})
        pie_colors = [
            CLASS_COLORS["Unknown"],
            CLASS_COLORS["Licit"],
            CLASS_COLORS["Illicit"],
        ]
    else:
        pie_data = pd.Series({"Licit": tot_licit, "Illicit": tot_illicit})
        pie_colors = [CLASS_COLORS["Licit"], CLASS_COLORS["Illicit"]]
        
    fig_pie = px.pie(
        values=pie_data.values,
        names=pie_data.index,
        hole=0.55,
        color_discrete_sequence=pie_colors
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(height=350, margin=dict(t=20, b=20, l=10, r=10))
    st.plotly_chart(
        apply_plotly_theme(fig_pie),
        use_container_width=True,
        theme="streamlit",
    )

# Chart Row 2: Illicit Ratio Over Time & Node Degree Distribution
c_ratio, c_feat = st.columns(2)

with c_ratio:
    st.subheader("📉 Illicit Ratio Over Time (%)")
    labeled_sub = filtered_df["Illicit"] + filtered_df["Licit"]
    illicit_ratios = (filtered_df["Illicit"] / labeled_sub * 100).fillna(0)
    
    fig_ratio = px.area(
        x=filtered_df.index, y=illicit_ratios,
        labels={"x": "Time Step", "y": "Illicit % (Labeled)"},
        color_discrete_sequence=[CLASS_COLORS["Illicit"]]
    )
    fig_ratio.update_layout(height=320, yaxis_title="Illicit %")
    st.plotly_chart(
        apply_plotly_theme(fig_ratio),
        use_container_width=True,
        theme="streamlit",
    )

with c_feat:
    st.subheader("🧬 165 Model Input Features")
    st.markdown("""
        The raw feature file contains a transaction ID plus 166 columns. The first feature is the time step and is separated before modelling. The resulting 165 model inputs are:
        - **93 local transaction features**
        - **72 aggregated one-hop neighbourhood features**
    """)
    feature_summary_df = pd.DataFrame([
        {"Feature Group": "Local (transaction)", "Feature Count": 93, "Description": "Anonymised local transaction attributes", "Indices": "93 inputs"},
        {"Feature Group": "Aggregated (1-hop)", "Feature Count": 72, "Description": "Anonymised neighbourhood aggregates", "Indices": "72 inputs"}
    ])
    st.dataframe(feature_summary_df, use_container_width=True, hide_index=True)
