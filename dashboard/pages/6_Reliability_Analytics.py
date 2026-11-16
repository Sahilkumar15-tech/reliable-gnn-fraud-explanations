"""
Page 6: Reliability Analytics
Quantitative consistency, seed stability, and statistical hypothesis testing across loss conditions.
"""

import sys
import hashlib
import json
from pathlib import Path
import streamlit as st
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils import load_custom_css
from dashboard.utils import V3_CHECKPOINTS_DIR, V3_MODEL_VERSION
try:
    from dashboard.utils import load_v3_cohort_metrics
except ImportError:
    def load_v3_cohort_metrics():
        return None, None, None
from src.transaction_investigation import explanation_run_stability

st.set_page_config(page_title="Reliability Analytics | Reliable GNN Fraud", page_icon="📈", layout="wide")
load_custom_css()

st.title("📈 Explanation Reliability Analytics")
st.markdown(
    "This page separates predictive-performance evidence, per-transaction explanation evidence, "
    "and broad cohort-level reliability. Explainer seeds are repeated explanation runs on a fixed "
    "model checkpoint; they are not independently trained model seeds."
)
st.info(
    "**Scope:** Single-transaction explainer-seed stability can be inspected below for C0, C1, and C2. "
    "No cohort-level explanation-reliability study is claimed complete."
)

st.divider()

# Section 1: Predictive Performance Hypothesis Testing (Verified)
st.subheader("1. 🧪 Wilcoxon Signed-Rank Hypothesis Testing (Predictive F1)")
st.markdown("Pairwise comparison of per-timestep F1 scores across the 15 test graphs (Timesteps 35–49) as exploratory paired differences. Adjacent time steps need not be independent; these are not independent model-seed replicates.")

wilcoxon_csv = PROJECT_ROOT / "outputs/metrics/wilcoxon_test_results.csv"
if wilcoxon_csv.exists():
    df_wilcoxon = pd.read_csv(wilcoxon_csv)
    st.dataframe(
        df_wilcoxon.style.format({
            "statistic": "{:.4f}",
            "p_value": "{:.4f}"
        }),
        use_container_width=True
    )
    st.warning("This file contains historical raw p-values. It does not establish improved performance, explanation reliability or equivalence. Corrected paired model-seed analysis remains pending.")

else:
    st.warning("Wilcoxon test results CSV not found.")

st.divider()

# Section 2: Transaction-specific explainer-seed stability
st.subheader("2. 🔄 Single-Transaction Explainer-Seed Stability")
st.markdown(
    "Each verified row is for one transaction, one v3 all-feature checkpoint (model seed 42), and "
    "explainer seeds 42–46. Five explainer seeds produce ten unique within-condition pairs. This is "
    "not model-seed robustness, cross-transaction reliability, or a completed cohort study."
)

explanations_dir = PROJECT_ROOT / "explanations"
live_dir = explanations_dir / "live"
summary_paths = sorted(live_dir.glob("tx_*_C[012]_reliability_summary.json"))
transaction_ids = sorted(
    {
        int(path.name.split("_")[1])
        for path in summary_paths
        if len(path.name.split("_")) > 2 and path.name.split("_")[1].isdigit()
    }
)

status_rows = []
metric_rows = []
checkpoint_hashes = {
    condition: hashlib.sha256(
        (V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed42.pt").read_bytes()
    ).hexdigest()
    for condition in ("C0", "C1", "C2")
    if (V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed42.pt").is_file()
}

for tx_id in transaction_ids:
    for condition in ("C0", "C1", "C2"):
        checkpoint_path = V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed42.pt"
        summary_path = live_dir / f"tx_{tx_id}_{condition}_reliability_summary.json"
        if not summary_path.is_file() or condition not in checkpoint_hashes:
            continue
        try:
            expected_hash = checkpoint_hashes[condition]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                int(summary.get("tx_id", -1)) != tx_id
                or summary.get("condition") != condition
                or int(summary.get("model_seed", -1)) != 42
                or summary.get("model_version") != V3_MODEL_VERSION
                or summary.get("checkpoint_sha256") != expected_hash
            ):
                raise ValueError("Summary provenance does not match the current v3 checkpoint.")
            valid_artifacts = []
            missing_seeds = []
            for explainer_seed in (42, 43, 44, 45, 46):
                artifact_path = live_dir / (
                    f"tx_{tx_id}_{condition}_gnnexplainer_seed{explainer_seed}.json"
                )
                if not artifact_path.is_file():
                    missing_seeds.append(explainer_seed)
                    continue
                artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
                if (
                    int(artifact.get("tx_id", -1)) != tx_id
                    or artifact.get("condition") != condition
                    or artifact.get("method") != "GNNExplainer"
                    or int(artifact.get("model_seed", -1)) != 42
                    or int(artifact.get("explainer_seed", -1)) != explainer_seed
                    or artifact.get("model_version") != V3_MODEL_VERSION
                    or artifact.get("checkpoint_sha256") != expected_hash
                    or artifact.get("feature_mode", "all") != "all"
                    or not artifact.get("input_fingerprint")
                ):
                    raise ValueError(
                        f"Explainer seed {explainer_seed} artifact has incompatible provenance."
                    )
                artifact["feature_mode"] = "all"
                valid_artifacts.append(artifact)
            stability = explanation_run_stability(valid_artifacts)
            if missing_seeds:
                status = f"Partial; missing seeds {missing_seeds}"
            elif len(valid_artifacts) == 5 and stability["pair_count"] == 10:
                status = "Verified single-transaction result"
            else:
                status = "Incomplete run/pair count"
            status_rows.append(
                {
                    "Transaction": tx_id,
                    "Condition": condition,
                    "Model": summary.get("model_version"),
                    "Model seed": 42,
                    "Feature mode": "all",
                    "Explainer seeds": "42–46",
                    "Valid runs": f"{len(valid_artifacts)}/5",
                    "Unique pairs": str(stability["pair_count"]),
                    "Status": status,
                }
            )
            if status == "Verified single-transaction result":
                metric_rows.append(
                    {
                        "Transaction": tx_id,
                        "Condition": condition,
                        "Feature stability": (
                            f'{stability["mean_top_feature_jaccard"]:.4f}'
                            if stability["feature_mask_status"] == "valid"
                            else f"N/A ({stability['feature_mask_status']})"
                        ),
                        "Edge stability": (
                            f'{stability["mean_top_edge_jaccard"]:.4f}'
                            if stability["edge_mask_status"] == "valid"
                            else f"N/A ({stability['edge_mask_status']})"
                        ),
                        "Feature mask status": stability["feature_mask_status"],
                        "Edge mask status": stability["edge_mask_status"],
                    }
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
            status_rows.append(
                {
                    "Transaction": tx_id,
                    "Condition": condition,
                    "Model": V3_MODEL_VERSION,
                    "Model seed": 42,
                    "Feature mode": "all",
                    "Explainer seeds": "42–46",
                    "Valid runs": "N/A",
                    "Unique pairs": "N/A",
                    "Status": f"Unavailable / invalid: {exc}",
                }
            )

if status_rows:
    st.caption(
        "Artifact inventory: Verified results from current v3 model checkpoints."
    )
    df_status = pd.DataFrame(status_rows)
    show_historical = st.checkbox("Show all historical artifact logs (including mismatched provenance)", value=False)
    if not show_historical:
        display_status_df = df_status[df_status["Status"] == "Verified single-transaction result"]
    else:
        display_status_df = df_status

    st.dataframe(display_status_df, use_container_width=True, hide_index=True)
    if metric_rows:
        st.markdown("#### Verified per-transaction stability metrics")
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
else:
    st.info("No transaction-specific v3 reliability summaries were found.")

# Section 3: Broad cohort-level evidence
st.subheader("3. 🌐 Cohort-Level Reliability Evidence")

pairs_df, node_df, cohort_manifest = load_v3_cohort_metrics()

if cohort_manifest and cohort_manifest.get("status") == "complete" and pairs_df is not None:
    target_count = cohort_manifest.get("cohort_size", cohort_manifest.get("target_cohort_size", 0))
    artifacts_count = cohort_manifest.get("completed_explanation_count", len(pairs_df))
    st.success(
        f"Verified v3 Stratified Cohort: {target_count} transactions evaluated across "
        f"{artifacts_count} verified explanation artifacts (C0, C1, and C2)."
    )
    st.markdown("#### Descriptive Pairwise Feature Reliability Metrics")
    st.dataframe(pairs_df, use_container_width=True)

    if node_df is not None:
        st.markdown("#### Node-Aggregated Metrics")
        st.dataframe(node_df, use_container_width=True)

    st.caption(
        "Scope & Limitations: Descriptive, stratified cohort only. Pairwise seed combinations overlap "
        "and are not independent replicates. Unknown transactions are strictly excluded from evaluation."
    )
else:
    st.markdown(
        "Single-transaction explanations and explainer-seed stability do not establish reliability "
        "across transactions, model seeds, or the full evaluation population. No verified cohort output "
        "is currently presented as complete."
    )
    st.info(
        "No genuine reliability result table exists yet for the broad cohort-level study. "
        "The transaction-specific inventory above is separate evidence."
    )

preliminary = list((PROJECT_ROOT / "explanations" / "reliability").glob("*_reliability_summary.json"))
if preliminary:
    st.caption(
        f"Exploratory transaction-specific summary files present: {len(preliminary)}. "
        "Their existence alone is not evidence of a completed broad cohort or independent model-seed study."
    )
cohort_path = PROJECT_ROOT / "explanations" / "sample_cohort.json"
if cohort_path.exists():
    try:
        manifest = json.loads(cohort_path.read_text())
        col_c1, col_c2, col_c3 = st.columns(3)
        col_c1.metric("Cohort Status", str(manifest.get("status", "N/A")).capitalize())
        col_c2.metric("Selected Cohort", str(manifest.get("selected_count", "N/A")))
        col_c3.metric("Declared Target", str(manifest.get("target_cohort_size", "N/A")))
    except (ValueError, TypeError) as exc:
        st.caption(f"Cohort manifest: {exc}")
