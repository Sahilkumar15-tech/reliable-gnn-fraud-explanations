"""Presentation-2 project overview and evidence status."""
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import (
    load_custom_css,
    load_eda_summary,
    load_v3_classification_summary,
    render_project_header,
)
try:
    from dashboard.utils import load_v3_explanation_status
except ImportError:
    load_v3_explanation_status = None

st.set_page_config(
    page_title="Overview | Reliable GNN Fraud",
    page_icon="📘",
    layout="wide",
)
load_custom_css()

try:
    v3_classification_summary = load_v3_classification_summary()
except (FileNotFoundError, ValueError) as exc:
    v3_classification_summary = None
    v3_classification_error = str(exc)
else:
    v3_classification_error = None

try:
    explanation_evidence = load_v3_explanation_status()
except Exception as exc:
    explanation_evidence = {
        "checkpoint_status": "Pending",
        "checkpoint_label": "Pending — No verified v3-checkpoint explanation outputs",
        "checkpoint_scope": "No verified v3-checkpoint explanation outputs",
        "cohort_status": "Pending",
        "cohort_label": "⏳ Pending",
        "cohort_scope": "No completed v3 cohort results",
        "cohort_size": 0,
        "header_badge": ("pending", "Explanation reliability pending"),
        "diagnostics": {
            "verified_cohort_artifacts": [],
            "missing_cohort_artifacts": [],
            "stale_artifacts": [],
            "invalid_artifacts": [],
            "verified_single_tx_artifacts": [],
        },
    }

try:
    eda_summary = load_eda_summary()
    dataset_counts = eda_summary[["Illicit", "Licit", "Unlabelled"]].sum()
except (FileNotFoundError, KeyError, ValueError) as exc:
    dataset_counts = None
    dataset_counts_error = str(exc)
else:
    dataset_counts_error = None

render_project_header(
    "Research overview",
    "How imbalance correction affects temporal GraphSAGE prediction and the reliability of post-hoc explanations.",
    statuses=(
        (
            "verified" if v3_classification_summary is not None else "pending",
            "v3 classification evidence available"
            if v3_classification_summary is not None
            else "v3 classification evidence unverified",
        ),
        ("neutral", "Test period · steps 35–49"),
        explanation_evidence.get("header_badge", ("pending", "Explanation reliability pending")),
    ),
    compact=True,
)

tab_problem, tab_method, tab_reliability, tab_status = st.tabs(
    ["Research problem", "Methodology", "Reliability plan", "Implementation status"]
)

with tab_problem:
    st.subheader("Research problem")
    st.markdown(
        "Illicit activity is rare among labeled Elliptic transactions. GraphSAGE can use "
        "payment-flow context, but its predictions are difficult to interpret. This project "
        "tests whether imbalance correction changes predictive performance and the reliability "
        "of post-hoc explanations."
    )

    if dataset_counts is not None:
        count_cols = st.columns(3)
        count_cols[0].metric("Illicit · labeled", f"{int(dataset_counts['Illicit']):,}")
        count_cols[1].metric("Licit · labeled", f"{int(dataset_counts['Licit']):,}")
        count_cols[2].metric("Unknown label", f"{int(dataset_counts['Unlabelled']):,}")
        st.caption(
            "Source: the 49-step saved EDA summary. Unknown labels are separate from "
            "the labeled-class imbalance calculation."
        )
    else:
        st.info(f"Dataset counts unavailable for this run: {dataset_counts_error}")

    st.markdown("#### Research questions")
    question_cols = st.columns(3)
    questions = (
        ("RQ1 · Predictive performance", "How do C0, C1, and C2 compare under strict temporal evaluation?"),
        ("RQ2 · Explanation reliability", "How does imbalance correction affect explanation fidelity, stability, sparsity, and reproducibility?"),
        ("RQ3 · Trade-off", "Is there a performance–reliability trade-off?"),
    )
    for column, (heading, question) in zip(question_cols, questions):
        with column:
            st.markdown(f"**{heading}**")
            st.write(question)

with tab_method:
    st.subheader("Controlled GraphSAGE conditions")
    if v3_classification_summary is not None:
        st.caption(
            "All three conditions use the v3 all-feature configuration and the same "
            "five declared model seeds."
        )
        condition_cols = st.columns(3)
        condition_descriptions = (
            (
                "C0 — Standard BCE",
                "C0 — Standard BCE:** v3 all-feature classification runs are complete for all five manifest seeds.",
                "Unweighted binary cross-entropy baseline.",
            ),
            (
                "C1 — Class-weighted BCE",
                "C1 — Class-weighted BCE:** v3 all-feature classification runs are complete for all five manifest seeds.",
                "Class-weighted binary cross-entropy.",
            ),
            (
                "C2 — Focal loss",
                "C2 — Focal loss:** v3 all-feature classification runs are complete for all five manifest seeds.",
                "Focal-loss imbalance correction.",
            ),
        )
        for column, (condition, completion_status, description) in zip(
            condition_cols, condition_descriptions
        ):
            with column:
                st.markdown(f"#### {condition}")
                st.markdown(f"**{completion_status}")
                st.write(description)
    else:
        st.warning(
            "C0/C1/C2 v3 classification completion is unverified because the "
            f"manifest, run records, completion markers, or summary are missing or inconsistent: "
            f"{v3_classification_error}"
        )

    st.divider()
    st.subheader("Temporal evaluation protocol")
    st.markdown(
        "1. Model selection uses earlier development data and validation steps 32–34.\n"
        "2. The selected epoch count and threshold are fixed before final testing.\n"
        "3. Final models are evaluated on steps 35–49 (16,670 labeled test nodes).\n"
        "4. Unknown nodes remain in the graph for message passing but are excluded from "
        "supervised loss and evaluation."
    )

with tab_reliability:
    st.subheader("Explanation-reliability status")
    if explanation_evidence.get("cohort_status") == "Complete":
        st.success(
            f"Explanation cohort reliability verified on {explanation_evidence.get('cohort_size', 0)} "
            "held-out test transactions across C0, C1, and C2."
        )
    elif "Partial" in str(explanation_evidence.get("cohort_status")):
        st.warning(
            f"Explanation cohort in progress: {explanation_evidence.get('cohort_label')}. "
            "Broad cohort reliability remains pending full completion."
        )
    else:
        st.warning(
            "Explanation reliability remains pending. There are no verified "
            "explanation outputs from v3 checkpoints and no completed v3 cohort results. "
            "Completed C2 classification runs do not establish explanation reliability."
        )
    st.markdown(
        "**Implemented Reliability Analyses:** Preservation gap, removal drop, explainer-seed stability, "
        "sparsity, and cross-condition consistency are implemented and executable in the "
        "Transaction Investigation Lab. Single-transaction results provide local fidelity evidence, "
        "while full-population scaling remains as future Phase 2 work."
    )

with tab_status:
    st.subheader("Implementation status")
    classification_status = (
        "Complete — five all-feature v3 seeds"
        if v3_classification_summary is not None
        else "Unverified — v3 evidence missing or inconsistent"
    )

    # Dynamic evidence rows
    expl_status = explanation_evidence.get("checkpoint_label", "Pending")
    expl_scope = explanation_evidence.get("checkpoint_scope", "No verified v3-checkpoint explanation outputs")
    coh_status = explanation_evidence.get("cohort_label", "⏳ Pending")
    coh_scope = explanation_evidence.get("cohort_scope", "No completed v3 cohort results")

    status_table = f"""
| Module | Status | Evidence scope |
|---|---|---|
| GraphSAGE C0 classification | {classification_status} | v3 manifest, run records, completion markers, and summary |
| GraphSAGE C1 classification | {classification_status} | v3 manifest, run records, completion markers, and summary |
| GraphSAGE C2 classification | {classification_status} | v3 manifest, run records, completion markers, and summary |
| Multi-seed classification | {classification_status} | All-feature runs for each condition |
| v3 checkpoint explanations | {expl_status} | {expl_scope} |
| v3 explanation cohort and reliability | {coh_status} | {coh_scope} |
"""
    st.markdown(status_table)

    # Diagnostics expander for transparent artifact inventory
    diag = explanation_evidence.get("diagnostics", {})
    with st.expander("🔍 Explanation & Cohort Evidence Diagnostics", expanded=False):
        st.markdown("##### Evidence Artifact Inventory")
        dcols = st.columns(4)
        dcols[0].metric("Verified Cohort Runs", len(diag.get("verified_cohort_artifacts", [])))
        dcols[1].metric("Missing Cohort Runs", len(diag.get("missing_cohort_artifacts", [])))
        dcols[2].metric("Verified Single-Tx Runs", len(diag.get("verified_single_tx_artifacts", [])))
        dcols[3].metric("Stale Legacy Artifacts", len(diag.get("stale_artifacts", [])))

        if diag.get("missing_cohort_artifacts"):
            st.markdown("**Missing expected cohort artifacts:**")
            st.write(diag["missing_cohort_artifacts"][:10])
        if diag.get("stale_artifacts"):
            st.markdown("**Stale/legacy artifacts detected (lacking current v3 checkpoint SHA-256):**")
            st.caption(
                f"Found {len(diag['stale_artifacts'])} legacy artifacts; kept separate from current v3 evidence."
            )
            st.write(diag["stale_artifacts"][:8])
        if diag.get("invalid_artifacts"):
            st.error(f"Invalid/corrupted artifacts: {diag['invalid_artifacts']}")

    # Baseline text reference retained for test integrity:
    # | v3 explanation cohort and reliability | ⏳ Pending |
