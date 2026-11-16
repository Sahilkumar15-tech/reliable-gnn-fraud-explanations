"""Unified Transaction Investigation Lab: Search, Visual Explorer, Blind Validation, Unknown Investigation, and Reliability Benchmark."""
from __future__ import annotations

import json
import hashlib
import importlib
from pathlib import Path
from random import choice
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASSES_CSV, EXPLANATIONS_DIR, FEATURES_CSV
from dashboard.utils import (
    V3_GNN_CONDITIONS,
    V3_CHECKPOINTS_DIR,
    V3_MODEL_VERSION,
    build_v3_prediction_comparison,
    format_omitted_fraction_formula,
    load_v3_prediction_comparison,
    load_custom_css,
)
import src.transaction_investigation as _transaction_investigation

if not hasattr(_transaction_investigation, "compute_multi_condition_consistency"):
    importlib.reload(_transaction_investigation)

from src.transaction_investigation import (
    RuntimeBundle,
    build_transaction_subgraph_figure,
    check_runtime_artifacts,
    classify_transaction_input,
    compute_condition_stability,
    compute_multi_condition_consistency,
    compute_edge_selection,
    compute_feature_selection,
    explain_transaction,
    extract_transaction_subgraph,
    get_local_two_hop_probability,
    dataset_class_counts,
    ground_truth_label_disclosure,
    load_raw_dataset_metadata,
    NODE_ID_MAPPING_PATH,
    ground_truth_disclosure,
    infer_transaction,
    investigate_transaction,
    list_saved_explanations,
    list_unknown_candidates,
    load_runtime_bundle,
    load_saved_explanation,
    search_dataset_transactions,
    select_dataset_transaction,
    dataset_transaction_ids,
    verify_transaction_alignment,
)

st.set_page_config(
    page_title="Transaction Investigation Lab",
    page_icon="🧪",
    layout="wide",
)
load_custom_css()

st.title("🧪 Transaction Investigation Lab")
st.caption(
    "Unified multi-perspective investigation platform for GNN fraud detection. "
    "Live investigation applies matched v3 all-feature C0/C1/C2 seed-42 checkpoints to the selected "
    "processed-graph transaction; this scope includes transactions outside the saved test cohort. "
    "The separate blind-validation tab uses saved labeled test predictions from steps 35–49. "
    "No synthetic values or fallback predictions are generated."
)

# Central session state management
if "active_tx_id" not in st.session_state:
    st.session_state["active_tx_id"] = 199945135
if "search_input_val" not in st.session_state:
    st.session_state["search_input_val"] = "199945135"
if "submitted_transaction_id" not in st.session_state:
    st.session_state["submitted_transaction_id"] = st.session_state["search_input_val"]
if "tx_history" not in st.session_state:
    st.session_state["tx_history"] = [199945135]
if "tx_history_idx" not in st.session_state:
    st.session_state["tx_history_idx"] = 0


def push_tx_history(new_tx_id: int):
    try:
        val = int(new_tx_id)
    except (ValueError, TypeError):
        return
    history = st.session_state.get("tx_history", [199945135])
    idx = st.session_state.get("tx_history_idx", 0)
    if history and 0 <= idx < len(history) and history[idx] == val:
        return
    st.session_state["tx_history"] = history[: idx + 1] + [val]
    st.session_state["tx_history_idx"] = len(st.session_state["tx_history"]) - 1


def navigate_tx_history(direction: int):
    history = st.session_state.get("tx_history", [199945135])
    if not history:
        return
    current_index = st.session_state.get("tx_history_idx", 0)
    next_index = max(0, min(len(history) - 1, current_index + direction))
    if next_index == current_index:
        return
    tx_id = history[next_index]
    st.session_state["tx_history_idx"] = next_index
    st.session_state["active_tx_id"] = tx_id
    st.session_state["search_input_val"] = str(tx_id)
    st.session_state["submitted_transaction_id"] = str(tx_id)
    st.session_state["input_search_box"] = str(tx_id)
    st.session_state["input_visual_tx"] = int(tx_id)


def change_page(session_key: str, current_page: int, total_pages: int, delta: int):
    st.session_state[session_key] = max(
        1, min(total_pages, current_page + delta)
    )


def reveal_transaction_ground_truth(tx_id: int):
    st.session_state["revealed_ground_truth_tx_id"] = tx_id


def apply_quick_demo_case():
    selected = st.session_state.get("quick_demo_case", "Custom input")
    if selected == "Custom input":
        return
    tx_id = int(selected.split()[0])
    tx_id_str = str(tx_id)
    st.session_state["input_search_box"] = tx_id_str
    st.session_state["search_input_val"] = tx_id_str
    st.session_state["submitted_transaction_id"] = tx_id_str
    st.session_state["active_tx_id"] = tx_id
    push_tx_history(tx_id)


def run_explanation_with_feedback(**parameters):
    try:
        return explain_transaction(**parameters)
    except TimeoutError as exc:
        st.error(
            "The explanation operation timed out. Reduce the optimization epochs or retry "
            f"after the system is responsive. Completed saved runs remain available. Details: {exc}"
        )
    except Exception as exc:
        st.error(
            "The explanation operation failed. Completed saved runs remain available; "
            f"you can retry after checking the runtime artifacts. Details: {exc}"
        )
    st.stop()


@st.cache_resource(show_spinner="Loading temporal graphs and verified checkpoints…")
def get_runtime_bundle() -> RuntimeBundle:
    return load_runtime_bundle("cpu")


@st.cache_resource(show_spinner="Loading temporal graph…")
def get_graph_bundle() -> RuntimeBundle:
    return load_runtime_bundle("cpu", load_models=False)


# Check runtime artifacts according to Rule 3
artifact_status = check_runtime_artifacts()
if not artifact_status["all_present"]:
    st.warning("### ⚠️ Some Live Investigation Artifacts Are Missing")
    st.markdown(
        "Dataset browsing remains available. Live graph, inference, or explanation actions "
        "require the following verified artifacts:"
    )
    for m in artifact_status["missing"]:
        with st.container():
            st.markdown(f"**Missing Artifact:** `{m['name']}`")
            st.markdown(f"- **Expected Path:** `{m['path']}`")
            st.markdown(f"- **Description:** {m['description']}")
            st.markdown(f"- **Required Action:** {m['action']}")
            st.markdown("---")

def decision_name(value: int | float | None) -> str:
    if value is None:
        return "Unknown"
    return "Illicit" if int(value) == 1 else "Licit"


@st.cache_data
def get_raw_dataset_class_counts(classes_path: str, modified_ns: int):
    del modified_ns
    return dataset_class_counts(Path(classes_path))


@st.cache_resource(show_spinner="Loading read-only transaction metadata…")
def get_raw_dataset_metadata(
    classes_path: str,
    features_path: str,
    classes_modified_ns: int,
    features_modified_ns: int,
    mapping_modified_ns: int,
):
    del classes_modified_ns, features_modified_ns, mapping_modified_ns
    return load_raw_dataset_metadata(Path(classes_path), Path(features_path))


@st.cache_resource
def get_raw_dataset_transaction_ids(classes_path: str, modified_ns: int):
    del modified_ns
    return frozenset(dataset_transaction_ids(Path(classes_path)))


@st.cache_data
def get_transaction_search(
    query: str,
    label_filter: str,
    timestep_filter: str,
    page: int,
    page_size: int,
    classes_modified_ns: int,
    features_modified_ns: int,
    mapping_modified_ns: int,
):
    metadata = get_raw_dataset_metadata(
        str(CLASSES_CSV),
        str(FEATURES_CSV),
        classes_modified_ns,
        features_modified_ns,
        mapping_modified_ns,
    )
    return search_dataset_transactions(
        id_query=query,
        label_filter=label_filter,
        timestep_filter=timestep_filter,
        page=page,
        page_size=page_size,
        metadata=metadata,
    )


def _raw_file_version(path: Path) -> int:
    stat = path.stat()
    return stat.st_mtime_ns ^ stat.st_size


def _v3_checkpoint_sha256(condition: str) -> str:
    checkpoint_path = V3_CHECKPOINTS_DIR / (
        f"graphsage_{condition}_all_seed42.pt"
    )
    return hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()


def _load_verified_stability_summary(condition: str, tx_id: int):
    """Rebuild a display summary only from artifacts matching the selected checkpoint."""
    expected_hash = _v3_checkpoint_sha256(condition)
    config_path = (
        PROJECT_ROOT
        / "results"
        / "v3"
        / "training"
        / f"{condition}_all_seed42"
        / "config.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("condition") != condition
        or config.get("seed") != 42
        or config.get("feature_mode") != "all"
    ):
        raise ValueError(f"{condition} checkpoint config is not v3 all-feature seed 42.")

    summary_path = (
        EXPLANATIONS_DIR
        / "live"
        / f"tx_{tx_id}_{condition}_reliability_summary.json"
    )
    saved_summary = None
    if summary_path.is_file():
        saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            int(saved_summary.get("tx_id", -1)) != int(tx_id)
            or saved_summary.get("condition") != condition
            or int(saved_summary.get("model_seed", -1)) != 42
            or saved_summary.get("model_version") != V3_MODEL_VERSION
            or saved_summary.get("checkpoint_sha256") != expected_hash
        ):
            raise ValueError(
                f"Saved {condition} stability summary does not match the selected v3 checkpoint."
            )

    artifacts = []
    missing_seeds = []
    for seed in (42, 43, 44, 45, 46):
        artifact_path = (
            EXPLANATIONS_DIR
            / "live"
            / f"tx_{tx_id}_{condition}_gnnexplainer_seed{seed}.json"
        )
        if not artifact_path.is_file():
            missing_seeds.append(seed)
            continue
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        artifact_mode = artifact.get("feature_mode")
        if artifact_mode is None and artifact.get("model_version") == V3_MODEL_VERSION:
            artifact_mode = "all"
            artifact["feature_mode"] = artifact_mode
        if (
            int(artifact.get("tx_id", -1)) != int(tx_id)
            or artifact.get("condition") != condition
            or artifact.get("method") != "GNNExplainer"
            or int(artifact.get("model_seed", -1)) != 42
            or int(artifact.get("explainer_seed", -1)) != seed
            or artifact.get("model_version") != V3_MODEL_VERSION
            or artifact.get("checkpoint_sha256") != expected_hash
            or artifact_mode != "all"
            or not artifact.get("input_fingerprint")
            or not isinstance(artifact.get("top_features"), list)
            or not isinstance(artifact.get("top_edges"), list)
        ):
            raise ValueError(
                f"Saved {condition} explanation for explainer seed {seed} has missing or "
                "incompatible checkpoint/transaction provenance."
            )
        artifacts.append(artifact)

    from src.transaction_investigation import explanation_run_stability

    stability = explanation_run_stability(artifacts)
    summary = saved_summary or {}
    summary.update(
        {
            "verified": not missing_seeds and len(artifacts) == 5,
            "status": "complete" if not missing_seeds and len(artifacts) == 5 else "partial",
            "tx_id": int(tx_id),
            "condition": condition,
            "model_seed": 42,
            "model_version": V3_MODEL_VERSION,
            "feature_mode": "all",
            "checkpoint_sha256": expected_hash,
            "explainer_seeds": [42, 43, 44, 45, 46],
            "completed_seeds": sorted(int(artifact["explainer_seed"]) for artifact in artifacts),
            "missing_seeds": missing_seeds,
            "run_count": len(artifacts),
            "pair_count": stability.get("pair_count", 0),
            "artifacts": artifacts,
            "feature_mask_status": stability.get("feature_mask_status", "missing"),
            "edge_mask_status": stability.get("edge_mask_status", "missing"),
            "feature_stability_mean": stability.get("mean_top_feature_jaccard"),
            "feature_stability_std": stability.get("std_top_feature_jaccard"),
            "feature_stability_min": stability.get("min_top_feature_jaccard"),
            "feature_stability_max": stability.get("max_top_feature_jaccard"),
            "edge_stability_mean": stability.get("mean_top_edge_jaccard"),
            "edge_stability_std": stability.get("std_top_edge_jaccard"),
            "edge_stability_min": stability.get("min_top_edge_jaccard"),
            "edge_stability_max": stability.get("max_top_edge_jaccard"),
            "preservation_gap_mean": stability.get("mean_preservation_gap"),
            "preservation_gap_std": stability.get("std_preservation_gap"),
            "preservation_gap_min": stability.get("min_preservation_gap"),
            "preservation_gap_max": stability.get("max_preservation_gap"),
            "removal_drop_mean": stability.get("mean_removal_drop"),
            "removal_drop_std": stability.get("std_removal_drop"),
            "removal_drop_min": stability.get("min_removal_drop"),
            "removal_drop_max": stability.get("max_removal_drop"),
            "feature_sparsity_mean": stability.get("mean_feature_sparsity"),
            "feature_sparsity_std": stability.get("std_feature_sparsity"),
            "edge_sparsity_mean": stability.get("mean_edge_sparsity"),
            "edge_sparsity_std": stability.get("std_edge_sparsity"),
            "runtime_seconds_mean": stability.get("mean_runtime_seconds"),
            "runtime_seconds_std": stability.get("std_runtime_seconds"),
            "pairwise_comparisons": stability.get("pairwise_comparisons", []),
            "available_feature_count": stability.get("available_feature_count"),
            "selected_feature_count": stability.get("selected_feature_count"),
            "available_edge_count": stability.get("available_edge_count"),
            "selected_edge_count": stability.get("selected_edge_count"),
            "selection_rule": stability.get("selection_rule", {}),
        }
    )
    if not artifacts:
        raise ValueError(f"No valid {condition} explanation artifacts are available.")
    return summary


try:
    classes_version = _raw_file_version(CLASSES_CSV)
    features_version = _raw_file_version(FEATURES_CSV)
    mapping_version = (
        _raw_file_version(NODE_ID_MAPPING_PATH)
        if NODE_ID_MAPPING_PATH.is_file()
        else 0
    )
    raw_class_counts = get_raw_dataset_class_counts(str(CLASSES_CSV), classes_version)
    raw_transaction_ids = get_raw_dataset_transaction_ids(
        str(CLASSES_CSV), classes_version
    )
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Could not read the Elliptic class labels: {exc}")
    st.stop()

count_cols = st.columns(4)
count_cols[0].metric("Illicit transactions", f"{raw_class_counts['illicit']:,}")
count_cols[1].metric("Licit transactions", f"{raw_class_counts['licit']:,}")
count_cols[2].metric("Unknown transactions", f"{raw_class_counts['unknown']:,}")
ratio = raw_class_counts["imbalance_ratio_licit_to_illicit"]
count_cols[3].metric(
    "Licit / illicit ratio",
    f"{ratio:.2f}:1" if ratio is not None else "Unavailable",
    help="Calculated from labeled licit and illicit rows only; unknown rows are excluded.",
)

# 5-Tab Architecture as required by Section E
tab_search, tab_visual, tab_blind, tab_unknown, tab_reliability = st.tabs(
    [
        "1 · Search by Transaction ID",
        "2 · Visual Graph Explorer",
        "3 · Blind Held-Out Validation",
        "4 · Genuine Unknown Investigation",
        "5 · Explanation & Reliability",
    ],
    on_change="rerun",
)

# ==============================================================================
# TAB 1: SEARCH BY TRANSACTION ID
# ==============================================================================
if tab_search.open:
    with tab_search:
        st.subheader("🔍 Transaction Input & Unified Investigation")
        st.caption(
            "Enter a numeric transaction ID from the supplied Elliptic dataset. Bitcoin hashes are not supported."
        )

        # Dataset Transaction Discovery Expander
        with st.expander("🌐 Browse & Search Dataset Transactions (203,769 total nodes)", expanded=False):
            st.markdown("##### Search genuine Elliptic transactions by ID or timestep")
            with st.form("dataset_search_form"):
                d_col1, d_col2, d_col3, d_col4 = st.columns([2, 1.2, 1, 1])
                with d_col1:
                    disc_query = st.text_input(
                        "Filter by ID substring",
                        value=st.session_state.get("disc_query_submitted", ""),
                        key="disc_id_search",
                        placeholder="e.g. 19994 or 624",
                        help="Type a partial numeric ID, then submit to search.",
                    )
                with d_col2:
                    disc_label = st.selectbox(
                        "Label filter",
                        ["All", "Licit", "Illicit", "Unknown"],
                        key="disc_label_filter",
                    )
                with d_col3:
                    disc_ts = st.selectbox(
                        "Timestep filter",
                        ["All"] + [str(i) for i in range(1, 50)],
                        key="disc_ts_filter",
                    )
                with d_col4:
                    disc_page_size = st.selectbox(
                        "Page size", [10, 20, 50], index=1, key="disc_page_size"
                    )
                search_submitted = st.form_submit_button("Search transaction IDs")

            if search_submitted:
                st.session_state["disc_query_submitted"] = disc_query
                st.session_state["disc_label_submitted"] = disc_label
                st.session_state["disc_ts_submitted"] = disc_ts
                st.session_state["disc_page_size_submitted"] = disc_page_size
                st.session_state["disc_page_num"] = 1

            # Session state for pagination
            if "disc_page_num" not in st.session_state:
                st.session_state["disc_page_num"] = 1

            search_res = None
            if "disc_query_submitted" in st.session_state:
                search_res = get_transaction_search(
                    st.session_state["disc_query_submitted"],
                    st.session_state.get("disc_label_submitted", "All"),
                    st.session_state.get("disc_ts_submitted", "All"),
                    page=st.session_state["disc_page_num"],
                    page_size=st.session_state.get("disc_page_size_submitted", 20),
                    classes_modified_ns=classes_version,
                    features_modified_ns=features_version,
                    mapping_modified_ns=mapping_version,
                )
                st.caption(
                    f"Showing transactions **{search_res['start_idx']}–{search_res['end_idx']}** of **{search_res['total_count']:,}** matching items "
                    f"(Page **{search_res['page']}** of **{search_res['total_pages']}**)"
                )

            if search_res and search_res["items"]:
                # Display paginated items table
                disc_df = pd.DataFrame(search_res["items"])
                display_df = disc_df[["tx_id_str", "timestep"]].copy()
                display_df.columns = ["Transaction ID (Exact)", "Timestep"]

                sel_row_col, nav_prev_col, nav_next_col = st.columns([3, 1, 1])
                with sel_row_col:
                    selected_disc_tx = st.selectbox(
                        "Select transaction from this page",
                        options=[item["tx_id_str"] for item in search_res["items"]],
                        key="sb_disc_tx_pick",
                        format_func=lambda x: f"Tx {x} (Step {next((i['timestep'] for i in search_res['items'] if i['tx_id_str'] == x), '')})",
                    )
                    if st.button("Use selected transaction", key="btn_investigate_disc_tx", type="primary"):
                        try:
                            selected_id = select_dataset_transaction(
                                selected_disc_tx, dataset_ids=raw_transaction_ids
                            )
                        except ValueError as exc:
                            st.error(str(exc))
                        else:
                            st.session_state["active_tx_id"] = selected_id
                            st.session_state["search_input_val"] = str(selected_id)
                            st.session_state["submitted_transaction_id"] = str(selected_id)
                            st.session_state["input_search_box"] = str(selected_id)
                            st.session_state.pop("investigation_result", None)
                            st.session_state.pop("revealed_ground_truth_tx_id", None)
                            push_tx_history(selected_id)

                with nav_prev_col:
                    st.button(
                        "◀ Previous Page",
                        disabled=(search_res["page"] <= 1),
                        key="btn_disc_prev",
                        width="stretch",
                        on_click=change_page,
                        args=("disc_page_num", search_res["page"], search_res["total_pages"], -1),
                    )
                with nav_next_col:
                    st.button(
                        "Next Page ▶",
                        disabled=(search_res["page"] >= search_res["total_pages"]),
                        key="btn_disc_next",
                        width="stretch",
                        on_click=change_page,
                        args=("disc_page_num", search_res["page"], search_res["total_pages"], 1),
                    )

                table_event = st.dataframe(
                    display_df,
                    width="stretch",
                    hide_index=True,
                    selection_mode="single-row",
                    on_select="rerun",
                    key="disc_results_table",
                )
                if table_event and table_event.get("selection", {}).get("rows"):
                    clicked_row = table_event["selection"]["rows"][0]
                    if 0 <= clicked_row < len(search_res["items"]):
                        clicked_tx = search_res["items"][clicked_row]["tx_id_str"]
                        if clicked_tx != st.session_state.get("sb_disc_tx_pick"):
                            st.session_state["sb_disc_tx_pick"] = clicked_tx
                            st.rerun()
            elif search_res is not None:
                st.info("No matching dataset transactions found for the specified filters.")
            else:
                st.info("Enter an ID filter and submit the form to browse matching transactions.")

        st.markdown("---")

        col_input, col_preset = st.columns([3, 1])
        with col_input:
            with st.form("transaction_id_search_form"):
                st.text_input(
                    "Elliptic transaction ID (txId)",
                    value=str(st.session_state["search_input_val"]),
                    key="input_search_box",
                    help="Enter the numeric txId from the supplied Elliptic dataset.",
                )
                input_search_submitted = st.form_submit_button("Search transaction ID")
            if input_search_submitted:
                submitted_input = st.session_state["input_search_box"].strip()
                st.session_state["submitted_transaction_id"] = submitted_input
                st.session_state["search_input_val"] = submitted_input
        with col_preset:
            preset_choice = st.selectbox(
                "Quick demo cases",
                [
                    "Custom input",
                    "199945135 (Imbalance-sensitive)",
                    "6245395 (Clear illicit)",
                    "69016047 (Clear licit)",
                    "31730193 (Genuine unknown)",
                ],
                index=0,
                key="quick_demo_case",
                on_change=apply_quick_demo_case,
            )

        user_input = str(st.session_state["submitted_transaction_id"])

        # Action buttons
        btn_cols = st.columns(4)
        with btn_cols[0]:
            btn_infer = st.button("Run genuine C0/C1/C2 inference", width="stretch")
        with btn_cols[1]:
            btn_graph = st.button("Open transaction graph", width="stretch")
        with btn_cols[2]:
            btn_explain = st.button("Open explanation tab", width="stretch")
        with btn_cols[3]:
            btn_benchmark = st.button("Run reliability benchmark", width="stretch")

        # Classify input
        classification = classify_transaction_input(
            user_input, dataset_ids=raw_transaction_ids
        )

        if classification["case"] == 3:
            st.error(classification["message"])

        elif classification["case"] == 2:
            # Case 2: Elliptic-like ID not found
            st.error(f"❌ Transaction ID not found in this dataset. No model inference executed.")
            st.caption("No fallback prediction values or synthetic transactions are generated.")

        elif classification["case"] == 4:
            # Case 4: Invalid input
            st.warning(f"ℹ️ {classification['message']}")

        elif classification["case"] == 1:
            # Case 1: Valid Elliptic ID
            tx_id = classification["tx_id"]
            if st.session_state.get("active_tx_id") != tx_id:
                st.session_state["active_tx_id"] = tx_id
                st.session_state["search_input_val"] = str(tx_id)
            st.success(f"✅ {classification['message']}")

            # Handle navigation actions; prediction runs only after an explicit click.
            if btn_graph:
                st.info(
                    f"Active transaction set to `{tx_id}`. Please switch to **Tab 2 · Visual Graph Explorer** to interact with the local graph."
                )
            if btn_explain:
                st.info(
                    f"Active transaction set to `{tx_id}`. Please switch to **Tab 5 · Explanation & Reliability** to generate instance-level explanations."
                )
            if btn_benchmark:
                st.info(
                    f"Active transaction set to `{tx_id}`. Please switch to **Tab 5 · Explanation & Reliability** to view or run the full 10-run benchmark."
                )

            if btn_infer:
                try:
                    selected_id = select_dataset_transaction(
                        tx_id, dataset_ids=raw_transaction_ids
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    try:
                        with st.status(
                            f"Loading matched v3 checkpoints and running C0/C1/C2 inference for {selected_id}…",
                            expanded=True,
                        ) as status:
                            bundle = get_runtime_bundle()
                            st.write("Running inference on the selected dataset transaction.")
                            st.session_state["investigation_result"] = investigate_transaction(
                                bundle, selected_id, run_prediction=True
                            )
                            status.update(
                                label="v3 C0/C1/C2 inference completed.",
                                state="complete",
                                expanded=False,
                            )
                        st.session_state.pop("revealed_ground_truth_tx_id", None)
                    except Exception as exc:
                        st.error(f"Could not run transaction inference: {exc}")

            inv = st.session_state.get("investigation_result")
            if inv is not None and inv["transaction_id"] == tx_id:
                revealed = st.session_state.get("revealed_ground_truth_tx_id") == tx_id
                disclosure = ground_truth_label_disclosure(
                    int(inv["ground_truth_code"]),
                    prediction_complete=True,
                    reveal=revealed,
                )

                m_cols = st.columns(4)
                m_cols[0].metric("Transaction ID", f"{inv['transaction_id']}")
                m_cols[1].metric("Temporal Time Step", f"{inv['timestep']}")
                m_cols[2].metric("Ground Truth", disclosure["display"])
                m_cols[3].metric(
                    "Graph Connectivity",
                    f"Degree {inv['degree']['total_degree']}",
                    f"In: {inv['degree']['in_degree']} | Out: {inv['degree']['out_degree']}",
                )

                with st.expander(f"Immediate Graph Neighbours ({len(inv['neighbours'])} connected transactions)"):
                    st.write(inv["neighbours"])

                st.markdown("#### Genuine v3 C0/C1/C2 Model Predictions")
                st.caption(
                    "Live full-graph inference · v3 all-feature · model seed 42. "
                    "Predictions are not limited to the saved test-prediction file."
                )
                pred_table = pd.DataFrame(
                    [
                        {
                            "Condition": "C0 — Standard BCE",
                            "Illicit probability": f"{inv['C0']['probability']:.6f}",
                            "Tuned threshold": f"{inv['C0']['threshold']:.2f}",
                            "Prediction": inv["C0"]["decision"],
                        },
                        {
                            "Condition": "C1 — Weighted BCE",
                            "Illicit probability": f"{inv['C1']['probability']:.6f}",
                            "Tuned threshold": f"{inv['C1']['threshold']:.2f}",
                            "Prediction": inv["C1"]["decision"],
                        },
                        {
                            "Condition": "C2 — Focal loss",
                            "Illicit probability": f"{inv['C2']['probability']:.6f}",
                            "Tuned threshold": f"{inv['C2']['threshold']:.6f}",
                            "Prediction": inv["C2"]["decision"],
                        },
                    ]
                )
                st.dataframe(pred_table, width="stretch", hide_index=True)

                diff_col1, diff_col2 = st.columns(2)
                diff_col1.metric(
                    "C1 − C0 Probability Shift",
                    f"{inv['probability_change_c1_minus_c0']:+.6f}",
                )
                diff_col2.metric(
                    "Operational Decision Changed",
                    "Yes" if inv["operational_decision_changed"] else "No",
                )

                if not disclosure["available"]:
                    st.info("Ground truth unavailable. The displayed values above are model predictions only.")
                elif revealed:
                    condition_status = "; ".join(
                        f"{condition}: "
                        f"{'Correct' if inv[condition]['correctness'] else 'Incorrect'}"
                        for condition in V3_GNN_CONDITIONS
                    )
                    st.success(
                        f"Ground truth: **{disclosure['display']}**. "
                        f"{condition_status}."
                    )
                else:
                    st.button(
                        "Reveal ground-truth label",
                        key=f"reveal_input_label_{tx_id}",
                        on_click=reveal_transaction_ground_truth,
                        args=(tx_id,),
                    )
                    st.caption("Ground truth remains hidden until you choose to reveal it.")

                st.markdown("#### Existing saved explanations")
                explanation_bundle = get_runtime_bundle()
                for condition in V3_GNN_CONDITIONS:
                    try:
                        saved_artifacts = list_saved_explanations(
                            tx_id, condition, bundle=explanation_bundle
                        )
                    except (OSError, ValueError, TypeError, AttributeError) as exc:
                        st.warning(f"{condition}: could not read the saved explanation artifact: {exc}")
                        continue
                    if not saved_artifacts:
                        st.caption(
                            f"{condition}: no compatible, checkpoint-verified GNNExplainer artifact "
                            "is available for this transaction."
                        )
                        continue
                    for saved in saved_artifacts:
                        st.markdown(
                            f"**{saved['method']} · {condition} · explainer seed {saved.get('explainer_seed', 'unknown')}**"
                        )
                        if saved.get("top_features"):
                            st.dataframe(
                                pd.DataFrame(saved["top_features"]),
                                width="stretch",
                                hide_index=True,
                            )
                        if saved.get("top_edges"):
                            st.dataframe(
                                pd.DataFrame(saved["top_edges"]),
                                width="stretch",
                                hide_index=True,
                            )
                c2_pilot_path = PROJECT_ROOT / "results" / "v3" / "explanations" / "pgexplainer" / "C2_pgexplainer.json"
                if c2_pilot_path.is_file():
                    st.info(
                        "The saved v3 C2 PGExplainer pilot is not reused here: it does not record a "
                        "checkpoint fingerprint, and its reference-node explanation is not a "
                        "checkpoint-verified per-transaction GNNExplainer result. Generate a verified "
                        "C2 explanation in Tab 5 for this selected transaction."
                    )

                st.caption(
                    "An explanation identifies evidence influencing the model output; "
                    "it does not prove criminal intent or actual illegal activity."
                )

# ==============================================================================
# TAB 2: VISUAL GRAPH EXPLORER
# ==============================================================================
if tab_visual.open:
    with tab_visual:
        try:
            bundle = get_graph_bundle()
        except Exception as exc:
            st.error(f"Could not load the temporal graph for the visual explorer: {exc}")
            st.stop()

        st.subheader("🌐 Interactive Local Graph Explorer")
        st.caption(
            "Interactive 2D/3D visualization of the selected transaction's genuine neighbourhood. "
            "Node coordinates are visualization layouts and have no financial or blockchain meaning."
        )

        # Explicit Transaction Navigation History Bar
        hist_col1, hist_col2, hist_col3, hist_col4 = st.columns([1, 1, 2, 2])
        history = st.session_state.get("tx_history", [199945135])
        idx = st.session_state.get("tx_history_idx", 0)

        with hist_col1:
            st.button(
                "⬅️ Back Tx",
                disabled=(idx <= 0),
                key="btn_hist_back",
                width="stretch",
                on_click=navigate_tx_history,
                args=(-1,),
            )

        with hist_col2:
            st.button(
                "Forward Tx ➡️",
                disabled=(idx >= len(history) - 1),
                key="btn_hist_fwd",
                width="stretch",
                on_click=navigate_tx_history,
                args=(1,),
            )

        with hist_col3:
            st.markdown(f"**Investigated Tx History:** Step **{idx + 1}** of **{len(history)}** (`{history[idx] if history else ''}`)")

        with hist_col4:
            if st.button("🎯 Reset View / Recenter Graph", key="btn_recenter_graph", width="stretch"):
                st.session_state["graph_view_reset_counter"] = st.session_state.get("graph_view_reset_counter", 0) + 1

        current_active = st.session_state.get("active_tx_id", 199945135)
        vg_col1, vg_col2, vg_col3, vg_col4 = st.columns([2, 1, 1, 1])
        with vg_col1:
            tx_for_graph = int(
                st.number_input(
                    "Transaction ID to visualize",
                    value=int(current_active),
                    min_value=1,
                    step=1,
                    key="input_visual_tx",
                )
            )
            if tx_for_graph != current_active:
                st.session_state["active_tx_id"] = tx_for_graph
                st.session_state["search_input_val"] = str(tx_for_graph)
                push_tx_history(tx_for_graph)
        with vg_col2:
            num_hops = st.radio("Neighbourhood hops", [1, 2], index=1, horizontal=True, key="vis_num_hops")
        with vg_col3:
            dim_view = st.radio("Layout view", ["2D", "3D"], index=0, horizontal=True, key="vis_dim_mode")
            dim_mode = dim_view
        with vg_col4:
            node_cap = st.selectbox("Max node cap", [30, 50, 100, 200, None], index=2, key="vis_node_cap")

        # Explanation, comparison, and display toggles
        t_col1, t_col2, t_col3, t_col4, t_col5 = st.columns([1.2, 1.2, 1.2, 1.2, 1.2])
        with t_col1:
            toggle_show_labels = st.checkbox("Show node ID labels", value=True, key="vis_show_labels")
        with t_col2:
            toggle_show_exp = st.checkbox("Show explanation evidence", value=False, key="vis_show_exp")
        with t_col3:
            toggle_sel_only = st.checkbox("Show selected evidence only", value=False, disabled=not toggle_show_exp, key="vis_sel_only")
        with t_col4:
            toggle_compare = st.checkbox("Compare C0, C1, and C2", value=False, disabled=not toggle_show_exp, key="vis_compare")
        with t_col5:
            toggle_color_pred = st.checkbox("Colour by prediction", value=False, key="vis_color_pred")

        exp_cond_choice = "C0"
        exp_seed_choice = 42
        if toggle_show_exp and not toggle_compare:
            sc_col1, sc_col2 = st.columns(2)
            with sc_col1:
                exp_cond_choice = st.selectbox(
                    "Explanation condition", list(V3_GNN_CONDITIONS), key="vis_exp_cond"
                )
            with sc_col2:
                exp_seed_choice = st.selectbox("Explainer seed", [42, 43, 44, 45, 46], key="vis_exp_seed")

        # Load artifacts for visual overlay if requested
        c0_exp_art = None
        c1_exp_art = None
        c2_exp_art = None
        compare_conditions_ready = False
        if toggle_show_exp:
            explanation_artifacts = {}
            for condition in ("C0", "C1", "C2"):
                try:
                    explanation_artifacts[condition] = load_saved_explanation(
                        tx_for_graph,
                        condition,
                        exp_seed_choice,
                        bundle=bundle,
                    )
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    st.warning(f"{condition} explanation unavailable: {exc}")
                    explanation_artifacts[condition] = None
            c0_exp_art = explanation_artifacts["C0"]
            c1_exp_art = explanation_artifacts["C1"]
            c2_exp_art = explanation_artifacts["C2"]

            if toggle_compare:
                missing_conditions = [
                    condition
                    for condition, artifact in explanation_artifacts.items()
                    if not artifact
                ]
                if missing_conditions:
                    st.info(
                        f"Three-condition overlay is unavailable because verified artifacts are missing for "
                        f"{', '.join(missing_conditions)} at explainer seed {exp_seed_choice}. "
                        "Generate or resume the corresponding explanation in **Tab 5 · Explanation & Reliability**."
                    )
                else:
                    compare_conditions_ready = True
            else:
                active_art = explanation_artifacts[exp_cond_choice]
                if not active_art:
                    st.info(
                        f"No checkpoint-verified {exp_cond_choice} GNNExplainer artifact for seed "
                        f"{exp_seed_choice} and transaction {tx_for_graph}. Generate it in **Tab 5** "
                        "to view evidence overlay."
                    )

        # Extract genuine local subgraph
        try:
            subgraph = extract_transaction_subgraph(
                bundle, tx_for_graph, num_hops=num_hops, max_nodes=node_cap
            )
        except KeyError as exc:
            st.error(f"Cannot visualize transaction: {exc}")
            st.stop()

        if subgraph.get("is_capped"):
            st.warning(f"⚠️ {subgraph['cap_notice']}")

        st.caption(
            "ℹ️ **Neighbourhood Extraction:** Extraction follows undirected message-passing neighbours "
            "matching the PyG GraphSAGE aggregation schema. Graph exploration does not retrain models or alter inference inputs."
        )

        # Instructions banner for interactive gestures
        if dim_mode == "2D":
            st.info(
                "💡 **2D Graph Navigation Gestures:** Drag to pan · Scroll to zoom · Hover top-right toolbar for box zoom, autoscale, or reset view. "
                "(Scroll wheel zooms the graph canvas when hovering over it; scroll outside canvas to scroll the page).",
                icon="ℹ️",
            )
        else:
            st.info(
                "💡 **3D Graph Navigation Gestures:** Left-click drag to orbit/rotate · Right-click drag (or Shift+Left-click) to pan camera · "
                "Scroll wheel or pinch to zoom/dolly camera · Hover top-right toolbar for 3D reset camera and turntable.",
                icon="ℹ️",
            )

        # Predictions are computed only after an explicit request.
        prediction_key = f"graph_prediction_{tx_for_graph}"
        if toggle_color_pred and st.button(
            "Compute selected transaction prediction",
            key=f"btn_graph_prediction_{tx_for_graph}",
        ):
            try:
                with st.status(
                    f"Running v3 C0/C1/C2 inference for transaction {tx_for_graph}…",
                    expanded=True,
                ) as status:
                    active_inf = infer_transaction(bundle, tx_for_graph)
                    st.session_state[prediction_key] = active_inf["predictions"]
                    status.update(
                        label="Prediction completed.",
                        state="complete",
                        expanded=False,
                    )
            except Exception as exc:
                st.error(f"Could not run graph transaction inference: {exc}")
        cached_preds = {}
        if prediction_key in st.session_state:
            cached_preds[tx_for_graph] = st.session_state[prediction_key]

        # Build Plotly figure
        fig = build_transaction_subgraph_figure(
            subgraph=subgraph,
            target_tx_id=tx_for_graph,
            view_mode=dim_mode,
            show_explanation_evidence=(
                toggle_show_exp and (not toggle_compare or compare_conditions_ready)
            ),
            show_selected_only=toggle_sel_only,
            compare_conditions=toggle_compare and compare_conditions_ready,
            c0_explanation=c0_exp_art,
            c1_explanation=c1_exp_art,
            c2_explanation=c2_exp_art,
            layout_seed=42,
            color_by_prediction=toggle_color_pred,
            cached_predictions=cached_preds,
            show_node_labels=toggle_show_labels,
            hide_ground_truth=True,
            target_ground_truth_revealed=(
                st.session_state.get("revealed_ground_truth_tx_id") == tx_for_graph
            ),
        )

        plotly_config = {
            "scrollZoom": True,
            "displayModeBar": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d"],
            "toImageButtonOptions": {
                "format": "png",
                "filename": f"transaction_{tx_for_graph}_subgraph",
                "height": 700,
                "width": 1000,
                "scale": 2,
            },
        }

        reset_counter = st.session_state.get("graph_view_reset_counter", 0)

        # Render interactive figure with stable key to prevent DOM component unmounting and blinking
        st.plotly_chart(
            fig,
            width="stretch",
            config=plotly_config,
            key=f"plotly_explorer_stable_{reset_counter}",
            theme="streamlit",
        )

        # Synchronized node selection
        st.markdown("---")
        st.markdown("#### 🎯 Node & Edge Inspection")

        node_select_col, edge_select_col = st.columns(2)

        with node_select_col:
            st.markdown("**Inspect Local Subgraph Node**")
            node_options = [n["tx_id"] for n in subgraph["nodes"]]
            selected_sub_node = st.selectbox(
                "Select transaction node to inspect",
                node_options,
                index=0 if tx_for_graph in node_options else 0,
                key="sb_inspect_node",
            )

            node_info = next((n for n in subgraph["nodes"] if n["tx_id"] == selected_sub_node), None)
            if node_info:
                n_cols = st.columns(3)
                n_cols[0].metric("Transaction ID", f"{node_info['tx_id']}")
                n_cols[1].metric("Timestep", f"{node_info['timestep']}")
                node_revealed = st.session_state.get("revealed_ground_truth_tx_id") == selected_sub_node
                node_disclosure = ground_truth_disclosure(
                    bundle,
                    int(selected_sub_node),
                    prediction_complete=(selected_sub_node == tx_for_graph),
                    reveal=node_revealed,
                )
                n_cols[2].metric("Ground Truth", node_disclosure["display"])

                if st.button(f"Open complete investigation for Tx {selected_sub_node}", key="btn_open_investigation"):
                    st.session_state["active_tx_id"] = selected_sub_node
                    st.session_state["search_input_val"] = str(selected_sub_node)
                    push_tx_history(selected_sub_node)
                    st.success(f"Transferred Transaction {selected_sub_node} to Search tab. Switch to Tab 1 to view full analysis.")

        with edge_select_col:
            st.markdown("**Inspect Explanation Edge**")
            edge_options = [
                f"{e['source_tx_id']} → {e['target_tx_id']}" for e in subgraph["edges"]
            ]
            if not edge_options:
                st.info("No edges present in this isolated local subgraph.")
            else:
                selected_edge_str = st.selectbox("Inspect explanation edge", edge_options, key="sb_inspect_edge")
                src_str, dst_str = selected_edge_str.split(" → ")
                s_id, d_id = int(src_str), int(dst_str)

                c0_imp = None
                c1_imp = None
                c0_sel = False
                c1_sel = False
                if c0_exp_art:
                    for idx, te in enumerate(c0_exp_art.get("top_edges", [])):
                        if (te["source_tx_id"] == s_id and te["target_tx_id"] == d_id) or (
                            te["source_tx_id"] == d_id and te["target_tx_id"] == s_id
                        ):
                            c0_imp = te.get("importance")
                            c0_sel = True
                            break
                if c1_exp_art:
                    for idx, te in enumerate(c1_exp_art.get("top_edges", [])):
                        if (te["source_tx_id"] == s_id and te["target_tx_id"] == d_id) or (
                            te["source_tx_id"] == d_id and te["target_tx_id"] == s_id
                        ):
                            c1_imp = te.get("importance")
                            c1_sel = True
                            break

                st.markdown(f"**Connection:** `{s_id}` ➔ `{d_id}`")
                st.markdown("✅ *Confirmed: This edge exists in the genuine processed Elliptic graph.*")
                e_cols = st.columns(3)
                e_cols[0].markdown(f"**C0 Importance:** {f'{c0_imp:.6f}' if c0_imp is not None else 'Not evaluated'}")
                e_cols[0].markdown(f"**Selected by C0:** {'Yes' if c0_sel else 'No'}")
                e_cols[1].markdown(f"**C1 Importance:** {f'{c1_imp:.6f}' if c1_imp is not None else 'Not evaluated'}")
                e_cols[1].markdown(f"**Selected by C1:** {'Yes' if c1_sel else 'No'}")
                c2_imp = None
                c2_sel = False
                if c2_exp_art:
                    for edge in c2_exp_art.get("top_edges", []):
                        if (edge["source_tx_id"] == s_id and edge["target_tx_id"] == d_id) or (
                            edge["source_tx_id"] == d_id and edge["target_tx_id"] == s_id
                        ):
                            c2_imp = edge.get("importance")
                            c2_sel = True
                            break
                e_cols[2].markdown(f"**C2 Importance:** {f'{c2_imp:.6f}' if c2_imp is not None else 'Not evaluated'}")
                e_cols[2].markdown(f"**Selected by C2:** {'Yes' if c2_sel else 'No'}")
                st.caption(
                    "Notice: This graph connection influenced the model output according to the selected explanation. "
                    "It does not independently prove illicit activity."
                )

# ==============================================================================
# TAB 3: BLIND HELD-OUT VALIDATION
# ==============================================================================
if tab_blind.open:
    with tab_blind:
        st.subheader("🛡️ Blind Held-Out Transaction Challenge")
        st.caption(
            "Evaluate one transaction from matched v3 all-feature saved test predictions (seed 42, steps 35–49). "
            "These files contain labeled test transactions only, not the full dataset. "
            "The ground-truth label is concealed until you reveal it, preventing confirmation bias."
        )

        try:
            predictions, prediction_metadata = load_v3_prediction_comparison(seed=42)
            evidence = build_v3_prediction_comparison(predictions, prediction_metadata)
        except Exception as exc:
            st.error(f"C2 result unavailable or matched v3 test predictions cannot be loaded: {exc}")
            st.stop()

        thresholds = {
            condition: float(prediction_metadata[condition]["selected_threshold"])
            for condition in V3_GNN_CONDITIONS
        }
        st.info(
            "v3 saved test predictions · seed 42 · test steps 35–49 · "
            f"{len(evidence):,} transactions. Thresholds use the validation-selected v3 run records."
        )

        presets = {
            "Imbalance-sensitive — at least one decision differs": 199945135,
            "Clear illicit — all three correct": 6245395,
            "Clear licit — all three correct": 69016047,
            "Random held-out transaction": "random",
            "Choose any held-out test transaction": "manual",
        }
        selected_preset = st.selectbox("Demonstration case selector", list(presets))
        preset_tx = presets[selected_preset]

        if preset_tx == "random":
            if "random_test_tx" not in st.session_state:
                st.session_state["random_test_tx"] = int(choice(evidence["txId"].tolist()))
            if st.button("Sample another random test transaction"):
                st.session_state["random_test_tx"] = int(choice(evidence["txId"].tolist()))
            test_tx = st.session_state["random_test_tx"]
        elif preset_tx == "manual":
            test_tx = int(
                st.selectbox("Select test transaction ID", evidence["txId"].astype(int).tolist())
            )
        else:
            test_tx = int(preset_tx)

        test_row = evidence.loc[evidence["txId"].astype(int) == test_tx].iloc[0]
        reveal_key = f"reveal_truth_{test_tx}"
        if reveal_key not in st.session_state:
            st.session_state[reveal_key] = False

        rev_cols = st.columns([3, 1])
        with rev_cols[0]:
            st.markdown(f"### Evaluating Test Transaction: `{test_tx}`")
        with rev_cols[1]:
            if st.button("Reveal ground truth", type="primary", key=f"btn_reveal_{test_tx}"):
                st.session_state[reveal_key] = True

        is_revealed = st.session_state[reveal_key]
        truth_value = int(test_row["true_label"])
        shown_truth = "🔒 Hidden for blind evaluation"
        if is_revealed:
            shown_truth = (
                "Ground truth unavailable"
                if truth_value == -1
                else decision_name(truth_value)
            )

        blind_top = st.columns(4)
        blind_top[0].metric("Transaction ID", f"{test_tx}")
        blind_top[1].metric("Temporal Step", int(test_row["timestep"]))
        blind_top[2].metric("Ground Truth", shown_truth)
        blind_top[3].metric(
            "Three-model disagreement",
            "Yes"
            if len({int(test_row[f"{condition} prediction"]) for condition in V3_GNN_CONDITIONS}) > 1
            else "No",
        )

        st.markdown("#### C0/C1/C2 Predictions (Before Truth Reveal)")
        blind_comp = pd.DataFrame(
            [
                {
                    "Condition": f"{condition} — {prediction_metadata[condition]['model_version']}",
                    "Illicit probability": f"{float(test_row[f'{condition} probability']):.6f}",
                    "Tuned threshold": f"{thresholds[condition]:.6f}",
                    "Prediction": decision_name(test_row[f"{condition} prediction"]),
                }
                for condition in V3_GNN_CONDITIONS
            ]
        )
        st.dataframe(
            blind_comp,
            width="stretch",
            hide_index=True,
        )
        if is_revealed:
            st.markdown("---")
            st.markdown("#### 🎯 Post-Reveal Diagnostic Evaluation")
            actual_label = truth_value

            if actual_label == -1:
                st.info(
                    "Ground truth unavailable. No condition can be described as correct or incorrect."
                )
            else:
                predictions_by_condition = {
                    condition: int(test_row[f"{condition} prediction"])
                    for condition in V3_GNN_CONDITIONS
                }

                def confusion_type(pred: int, truth: int) -> str:
                    if pred == 1 and truth == 1:
                        return "True Positive (Correct illicit detection)"
                    if pred == 0 and truth == 0:
                        return "True Negative (Correct licit classification)"
                    if pred == 1 and truth == 0:
                        return "False Positive (False alarm — licit misclassified as illicit)"
                    return "False Negative (Missed fraud — illicit misclassified as licit)"

                rev_res_cols = st.columns(3)
                for column, condition in zip(rev_res_cols, V3_GNN_CONDITIONS):
                    prediction = predictions_by_condition[condition]
                    with column:
                        st.markdown(f"**{condition} Evaluation:**")
                        st.markdown(f"- Outcome: **{confusion_type(prediction, actual_label)}**")
                        st.markdown(
                            f"- Correctness: {'✅ Correct' if prediction == actual_label else '❌ Incorrect'}"
                        )

            distinct_predictions = {
                int(test_row[f"{condition} prediction"]) for condition in V3_GNN_CONDITIONS
            }
            if len(distinct_predictions) > 1:
                st.warning(
                    "The three v3 conditions do not all agree on this transaction's operational decision."
                )
            else:
                st.info(
                    f"All three v3 conditions reached the same operational decision "
                    f"({decision_name(next(iter(distinct_predictions))) })."
                )

        if st.button("Transfer this transaction to Tab 1 & Tab 2 for deep investigation", key=f"btn_transfer_{test_tx}"):
            st.session_state["active_tx_id"] = test_tx
            st.session_state["search_input_val"] = str(test_tx)
            st.success(f"Transaction {test_tx} active. Switch to Tab 1 or Tab 2 to continue.")

# ==============================================================================
# TAB 4: GENUINE UNKNOWN INVESTIGATION
# ==============================================================================
if tab_unknown.open:
    with tab_unknown:
        st.subheader("❓ Genuine Unknown-Label Transaction Investigation")
        st.info(
            "Elliptic label −1 means ground truth is unavailable. The model may generate a "
            "deployment-style prediction because the node exists in the graph, but the "
            "prediction cannot be verified as correct or incorrect."
        )

        un_sel_mode = st.radio(
            "Unknown candidate selection method",
            [
                "Representative test candidates (50 pre-filtered by degree ≥ 2 in later steps)",
                "Browse all unknown dataset transactions (paginated search)",
                "Manual unknown transaction ID search",
            ],
            horizontal=True,
            key="radio_unknown_mode",
        )

        unknown_tx = None
        if un_sel_mode.startswith("Representative"):
            if st.button("Load representative graph candidates", key="btn_load_unknown_candidates"):
                st.session_state["load_unknown_candidates"] = True
            if st.session_state.get("load_unknown_candidates"):
                try:
                    with st.status("Loading graph metadata for representative candidates…") as status:
                        bundle = get_graph_bundle()
                        candidates = list_unknown_candidates(bundle)
                        status.update(
                            label=f"Loaded {len(candidates)} representative candidates.",
                            state="complete",
                            expanded=False,
                        )
                    if not candidates:
                        st.error("No unknown candidates found meeting the deterministic selection criteria.")
                    else:
                        c_labels = {
                            f"Tx {row['tx_id']} · Step {row['timestep']} · Degree {row['degree']}": row["tx_id"]
                            for row in candidates
                        }
                        cand_key = st.selectbox("Representative candidates", list(c_labels), key="sb_rep_cand")
                        unknown_tx = int(c_labels[cand_key])
                except Exception as exc:
                    st.error(f"Could not load representative candidates: {exc}")
        elif un_sel_mode.startswith("Browse all"):
            with st.form("unknown_search_form"):
                u_col1, u_col2, u_col3, u_col4 = st.columns([2, 1.5, 1, 1])
                with u_col1:
                    u_query = st.text_input(
                        "Filter unknown ID substring",
                        value=st.session_state.get("un_query_submitted", ""),
                        key="un_id_search",
                    )
                with u_col2:
                    u_ts = st.selectbox(
                        "Timestep filter",
                        ["All"] + [str(i) for i in range(1, 50)],
                        key="un_ts_filter",
                    )
                with u_col3:
                    u_ps = st.selectbox(
                        "Page size", [10, 20, 50], index=1, key="un_page_size"
                    )
                with u_col4:
                    unknown_search_submitted = st.form_submit_button("Search unknown IDs")

            if unknown_search_submitted:
                st.session_state["un_query_submitted"] = u_query
                st.session_state["un_ts_submitted"] = u_ts
                st.session_state["un_page_size_submitted"] = u_ps
                st.session_state["un_page_num"] = 1

            if "un_page_num" not in st.session_state:
                st.session_state["un_page_num"] = 1

            un_res = None
            if "un_query_submitted" in st.session_state:
                un_res = get_transaction_search(
                    st.session_state["un_query_submitted"],
                    "Unknown",
                    st.session_state.get("un_ts_submitted", "All"),
                    page=st.session_state["un_page_num"],
                    page_size=st.session_state.get("un_page_size_submitted", 20),
                    classes_modified_ns=classes_version,
                    features_modified_ns=features_version,
                    mapping_modified_ns=mapping_version,
                )
                st.caption(
                    f"Showing unknown transactions **{un_res['start_idx']}–{un_res['end_idx']}** of **{un_res['total_count']:,}** "
                    f"(Page **{un_res['page']}** of **{un_res['total_pages']}**)"
                )

            if un_res and un_res["items"]:
                u_options = [item["tx_id_str"] for item in un_res["items"]]
                u_pick = st.selectbox(
                    "Select unknown transaction to inspect",
                    u_options,
                    key="sb_un_pick",
                    format_func=lambda x: f"Tx {x} (Step {next((i['timestep'] for i in un_res['items'] if i['tx_id_str'] == x), '')})",
                )
                u_btn1, u_btn2 = st.columns(2)
                with u_btn1:
                    st.button(
                        "◀ Previous Page",
                        disabled=(un_res["page"] <= 1),
                        key="btn_un_prev",
                        on_click=change_page,
                        args=("un_page_num", un_res["page"], un_res["total_pages"], -1),
                    )
                with u_btn2:
                    st.button(
                        "Next Page ▶",
                        disabled=(un_res["page"] >= un_res["total_pages"]),
                        key="btn_un_next",
                        on_click=change_page,
                        args=("un_page_num", un_res["page"], un_res["total_pages"], 1),
                    )

                unknown_tx = int(u_pick)
            elif un_res is not None:
                st.info("No unknown transactions match the specified filters.")
            else:
                st.info("Enter an ID filter and submit the form to browse unknown transactions.")
        else:
            unknown_tx = int(
                st.number_input(
                    "Enter any unknown Transaction ID (e.g., 31730193, 230569374)",
                    min_value=1,
                    value=31730193,
                    step=1,
                    key="manual_unknown_input",
                )
            )

        if unknown_tx is not None:
            try:
                if unknown_tx not in raw_transaction_ids:
                    st.error("Transaction ID was not found in the processed Elliptic graph.")
                else:
                    prediction_key = f"unknown_investigation_{unknown_tx}"
                    if st.button(
                        f"Run C0/C1/C2 predictions for transaction {unknown_tx}",
                        key=f"btn_unknown_prediction_{unknown_tx}",
                    ):
                        with st.status(
                            f"Running v3 C0/C1/C2 inference for unknown transaction {unknown_tx}…",
                            expanded=True,
                        ) as status:
                            bundle = get_runtime_bundle()
                            if unknown_tx not in bundle.tx_lookup:
                                raise KeyError(
                                    f"Transaction ID {unknown_tx} is missing from the processed graph."
                                )
                            inv = investigate_transaction(
                                bundle, unknown_tx, run_prediction=True
                            )
                            st.session_state[prediction_key] = inv
                            status.update(
                                label="Prediction completed.",
                                state="complete",
                                expanded=False,
                            )

                    inv_unknown = st.session_state.get(prediction_key)
                    if inv_unknown is None:
                        st.info("Run prediction to inspect model outputs. No inference has been run yet.")
                    elif inv_unknown["ground_truth_code"] != -1:
                        st.warning(
                            f"Transaction `{unknown_tx}` is not an unknown-label transaction. "
                            "Choose an ID whose raw dataset label is unknown."
                        )
                    else:
                        st.session_state["active_tx_id"] = unknown_tx
                        st.session_state["search_input_val"] = str(unknown_tx)

                        u_head = st.columns(4)
                        u_head[0].metric("Transaction ID", f"{inv_unknown['transaction_id']}")
                        u_head[1].metric("Time Step", f"{inv_unknown['timestep']}")
                        u_head[2].metric("Ground Truth", "Ground truth unavailable")
                        u_head[3].metric("Total Degree", f"{inv_unknown['degree']['total_degree']}")

                        st.markdown("#### 🔬 Deployment-Style Prediction (Unverifiable)")
                        u_rows = [
                            {
                                "Condition": "C0 — Standard BCE",
                                "Illicit probability": f"{inv_unknown['C0']['probability']:.6f}" if isinstance(inv_unknown["C0"]["probability"], (int, float)) else str(inv_unknown["C0"]["probability"]),
                                "Tuned threshold": f"{inv_unknown['C0']['threshold']:.2f}" if isinstance(inv_unknown["C0"]["threshold"], (int, float)) else str(inv_unknown["C0"]["threshold"]),
                                "Prediction": inv_unknown["C0"]["decision"],
                                "Verification Status": "Unverifiable (Ground truth unavailable)",
                            },
                            {
                                "Condition": "C1 — Weighted BCE",
                                "Illicit probability": f"{inv_unknown['C1']['probability']:.6f}" if isinstance(inv_unknown["C1"]["probability"], (int, float)) else str(inv_unknown["C1"]["probability"]),
                                "Tuned threshold": f"{inv_unknown['C1']['threshold']:.2f}" if isinstance(inv_unknown["C1"]["threshold"], (int, float)) else str(inv_unknown["C1"]["threshold"]),
                                "Prediction": inv_unknown["C1"]["decision"],
                                "Verification Status": "Unverifiable (Ground truth unavailable)",
                            },
                            {
                                "Condition": "C2 — Focal loss",
                                "Illicit probability": f"{inv_unknown['C2']['probability']:.6f}",
                                "Tuned threshold": f"{inv_unknown['C2']['threshold']:.6f}",
                                "Prediction": inv_unknown["C2"]["decision"],
                                "Verification Status": "Unverifiable (Ground truth unavailable)",
                            },
                        ]
                        st.dataframe(
                            pd.DataFrame(u_rows),
                            width="stretch",
                            hide_index=True,
                        )

                        u_diff1, u_diff2 = st.columns(2)
                        u_diff1.metric(
                            "C1 − C0 Probability Shift",
                            f"{inv_unknown['probability_change_c1_minus_c0']:+.6f}",
                        )
                        u_diff2.metric(
                            "Operational Decision Changed",
                            "Yes" if inv_unknown["operational_decision_changed"] else "No",
                        )

                        with st.expander(f"Immediate Graph Neighbours ({len(inv_unknown['neighbours'])} connected transactions)"):
                            st.write(inv_unknown["neighbours"])

                        st.warning(
                            "Prediction cannot be marked correct or incorrect because Elliptic ground truth is unavailable. "
                            "Never report deployment predictions on unknown nodes as supervised accuracy metrics."
                        )

                        act_cols = st.columns(2)
                        with act_cols[0]:
                            if st.button("Explore this unknown transaction in Tab 2 Visual Graph", key="btn_unknown_graph"):
                                st.info("Active transaction set. Switch to Tab 2 to view its neighbourhood graph.")
                        with act_cols[1]:
                            if st.button("Generate explanation for this unknown transaction in Tab 5", key="btn_unknown_exp"):
                                st.info("Active transaction set. Switch to Tab 5 to generate its GNNExplainer mask.")

            except Exception as exc:
                st.error(f"Failed to investigate unknown transaction: {exc}")

# ==============================================================================
# TAB 5: EXPLANATION AND RELIABILITY
# ==============================================================================
if tab_reliability.open:
    with tab_reliability:
        st.subheader("🔬 Post-Hoc Explanation & Reliability Benchmark")
        st.caption(
            "Evaluate GNNExplainer on a two-hop transaction subgraph using a principled, non-degenerate "
            "selection rule with the matched v3 all-feature C0/C1/C2 seed-42 checkpoints. A single-transaction "
            "explanation or repeated-run stability summary is not a cohort-level reliability study."
        )

        explain_tx = int(st.session_state.get("active_tx_id", 199945135))
        st.markdown(f"### 🎯 Active Transaction: `{explain_tx}`")

        # Step 1: Verification & Probabilities
        evidence_key = f"reliability_evidence_{explain_tx}"
        if st.button(
            "Load prediction and graph verification evidence",
            key=f"btn_reliability_evidence_{explain_tx}",
        ):
            try:
                with st.status(
                    f"Loading verified checkpoints and computing evidence for {explain_tx}…",
                    expanded=True,
                ) as status:
                    bundle = get_runtime_bundle()
                    alignment = verify_transaction_alignment(bundle, explain_tx)
                    live_tx_info = infer_transaction(bundle, explain_tx)
                    local_probabilities = {
                        condition: float(
                            get_local_two_hop_probability(bundle, explain_tx, condition)
                        )
                        for condition in V3_GNN_CONDITIONS
                    }
                    sub_for_exp = extract_transaction_subgraph(
                        bundle, explain_tx, num_hops=2, max_nodes=None
                    )
                    st.session_state[evidence_key] = {
                        "alignment": alignment,
                        "live_tx_info": live_tx_info,
                        "local_probabilities": local_probabilities,
                        "available_edges": int(sub_for_exp["edge_count"]),
                        "thresholds": dict(bundle.thresholds),
                    }
                    status.update(
                        label="Prediction and graph evidence loaded.",
                        state="complete",
                        expanded=False,
                    )
            except Exception as exc:
                st.error(f"Could not load reliability evidence: {exc}")

        evidence = st.session_state.get(evidence_key)
        if evidence is None:
            st.info("Load verification evidence to compute predictions and graph comparisons.")
        else:
            alignment = evidence["alignment"]
            live_tx_info = evidence["live_tx_info"]
            local_probabilities = evidence["local_probabilities"]
            available_E = evidence["available_edges"]
            thresholds = evidence["thresholds"]
            full_probabilities = {
                condition: float(live_tx_info["predictions"][condition]["probability"])
                for condition in V3_GNN_CONDITIONS
            }

            info_cols = st.columns(4)
            info_cols[0].metric("Selected Transaction ID", f"{explain_tx}")
            info_cols[1].metric("Time Step", live_tx_info["timestep"])
            disclosure = ground_truth_label_disclosure(
                int(live_tx_info["label"]),
                prediction_complete=True,
                reveal=st.session_state.get("revealed_ground_truth_tx_id")
                == explain_tx,
            )
            info_cols[2].metric("Ground Truth", disclosure["display"])
            info_cols[3].metric(
                "Prediction Evidence Alignment",
                "✅ PASS (v3 test rows)"
                if alignment.get("in_test_set")
                else "Outside saved test scope",
            )

            st.markdown("#### 🔬 Model Probabilities (Full Graph vs. Two-Hop Subgraph)")
            st.caption(
                "Full temporal-graph and two-hop isolated subgraph probabilities are shown separately."
            )
            prob_table = pd.DataFrame(
                [
                    {
                        "Condition": condition,
                        "Full Temporal-Graph Illicit Prob": f"{full_probabilities[condition]:.6f}",
                        "Saved v3 Test Prediction": (
                            f"{alignment[condition]['saved']:.6f}"
                            if alignment.get("in_test_set")
                            else "Outside saved test scope"
                        ),
                        "Two-Hop Subgraph Illicit Prob": f"{local_probabilities[condition]:.6f}",
                        "Absolute Approx Error": (
                            f"{abs(full_probabilities[condition] - local_probabilities[condition]):.8e}"
                        ),
                        "Operational Threshold": f"{float(thresholds[condition]):.6f}",
                        "Decision": decision_name(
                            int(full_probabilities[condition] >= float(thresholds[condition]))
                        ),
                    }
                    for condition in V3_GNN_CONDITIONS
                ]
            )
            st.dataframe(prob_table, width="stretch", hide_index=True)

            sel_E, edge_sp = compute_edge_selection(available_E)
            sel_F, feat_sp = compute_feature_selection(165)
            st.info(
                f"**Selection Rule for Transaction `{explain_tx}`:** "
                f"Features: Top {sel_F} / 165 (Sparsity: {feat_sp:.4f}). "
                f"Edges: Subgraph has E = {available_E} edges; selected {sel_E} "
                f"(Sparsity: {edge_sp:.4f})."
            )

        st.divider()

        # MODE 1: Quick Single Explanation
        st.markdown("### 1 · Quick Single-Run Explanation")
        st.caption("Preliminary single-run explanation — not a complete reliability conclusion.")

        c1_q, c2_q, c3_q = st.columns(3)
        with c1_q:
            q_condition = st.selectbox(
                "Condition to explain", list(V3_GNN_CONDITIONS), key="quick_cond"
            )
        with c2_q:
            q_seed = int(st.selectbox("Explainer seed", [42, 43, 44, 45, 46], key="quick_seed"))
        with c3_q:
            q_epochs = int(st.number_input("Optimization epochs", min_value=50, max_value=300, value=200, step=50, key="quick_epochs"))

        if q_condition == "C2":
            st.info(
                "C2 explanations use the genuine v3 C2 all-feature seed-42 checkpoint. The saved v3 "
                "PGExplainer pilot is not a checkpoint-verified per-transaction GNNExplainer result, "
                "so it will not be substituted. A saved GNNExplainer is reused only when its transaction, "
                "condition, method, model version, model seed, checkpoint hash, and explainer seed match."
            )

        if st.button("Generate genuine GNNExplainer explanation", type="primary", key="btn_quick_explain"):
            try:
                bundle = get_runtime_bundle()
                with st.status(
                    "Running GNNExplainer on the selected transaction; this optimization may take several minutes.",
                    expanded=True,
                ) as status:
                    q_artifact = run_explanation_with_feedback(
                        bundle=bundle,
                        tx_id=explain_tx,
                        condition=q_condition,
                        explainer_seed=q_seed,
                        epochs=q_epochs,
                        save_artifact=True,
                        reuse_existing=True,
                    )
                    st.session_state["last_quick_explanation"] = q_artifact
                    status.update(
                        label=f"GNNExplainer completed in {q_artifact['runtime_seconds']:.1f} seconds.",
                        state="complete",
                        expanded=False,
                    )
            except Exception as exc:
                st.error(f"GNNExplainer operation failed: {exc}")

        q_art = st.session_state.get("last_quick_explanation")
        if (
            q_art
            and int(q_art.get("tx_id", 0)) == explain_tx
            and q_art.get("condition") == q_condition
            and int(q_art.get("explainer_seed", 0)) == q_seed
            and q_art.get("model_version") == V3_MODEL_VERSION
            and q_art.get("feature_mode") == "all"
            and q_art.get("checkpoint_sha256")
        ):
            m1 = st.columns(5)
            m1[0].metric("Target Native Class", f"Class {q_art['explainer_target_native_class']} ({'Illicit' if q_art['explainer_target_native_class']==1 else 'Licit'})")
            m1[1].metric("Full Graph Prob", f"{q_art['full_graph_illicit_probability']:.6f}")
            m1[2].metric("Target Confidence", f"{q_art['original_target_confidence']:.4f}")
            m1[3].metric("Preservation Gap ↓", f"{q_art['preservation_gap']:.4f}")
            m1[4].metric("Removal Drop ↑", f"{q_art['removal_drop']:.4f}")

            m2 = st.columns(5)
            m2[0].metric("Available Edges (E)", f"{q_art['available_edge_count']}")
            m2[1].metric("Selected Edges", f"{q_art['selected_edge_count']}")
            m2[2].metric("Edge Sparsity", f"{q_art['edge_sparsity']:.4f}")
            m2[3].metric("Feature Sparsity", f"{q_art['feature_sparsity']:.4f}")
            m2[4].metric("Runtime", f"{q_art['runtime_seconds']:.2f}s")

            left_exp, right_exp = st.columns(2)
            with left_exp:
                st.markdown("#### Top Features (Anonymized feature_1 to feature_165)")
                st.dataframe(
                    pd.DataFrame(q_art["top_features"]).style.format({"importance": "{:.6f}", "value": "{:.6f}"}),
                    width="stretch",
                    hide_index=True,
                )
            with right_exp:
                st.markdown(f"#### Top Edges (Selected {q_art['selected_edge_count']} of {q_art['available_edge_count']})")
                st.dataframe(
                    pd.DataFrame(q_art["top_edges"]).style.format({"importance": "{:.6f}"}),
                    width="stretch",
                    hide_index=True,
                )
            st.success(
                f"Genuine {q_art['condition']} GNNExplainer artifact saved: "
                f"`{q_art.get('saved_path')}`"
            )
            st.caption(
                f"{q_art['method']} · {q_art['condition']} · {q_art['model_version']} · "
                f"model seed {q_art['model_seed']} · explainer seed {q_art['explainer_seed']} · "
                f"transaction {q_art['tx_id']} · checkpoint SHA-256 "
                f"`{q_art['checkpoint_sha256']}`."
            )

        st.divider()

        # MODE 2: Per-transaction explainer-seed stability
        st.markdown("### 2 · Single-Transaction Explainer-Seed Stability")
        st.markdown(
            "This benchmark compares C0, C1, and C2 for one selected transaction using each v3 all-feature "
            "model checkpoint at model seed 42. The five values (42–46) are **explainer seeds**, not five "
            "independently trained model seeds. It is not a cohort-level reliability study."
        )

        if st.button(
            "🚀 Run / Resume C0/C1/C2 Stability Benchmark (15 explainer runs)",
            type="primary",
            key="btn_run_bench_c0_c1_c2",
        ):
            try:
                bundle = get_runtime_bundle()
            except Exception as exc:
                st.error(f"Could not load checkpoints for the reliability benchmark: {exc}")
                st.stop()
            p_bar = st.progress(0, text="Initializing benchmark runs…")
            with st.status(
                "Running or resuming up to 15 GNNExplainer runs; valid saved runs are reused.",
                expanded=True,
            ):
                summaries = {}
                for condition_index, condition in enumerate(V3_GNN_CONDITIONS):
                    p_bar.progress(
                        int(condition_index * 100 / len(V3_GNN_CONDITIONS)),
                        text=f"Resuming {condition} explainer seeds 42–46…",
                    )
                    summaries[condition] = compute_condition_stability(
                        bundle,
                        explain_tx,
                        condition,
                        explainer_seeds=[42, 43, 44, 45, 46],
                        epochs=200,
                        save_artifact=True,
                    )
                cross_summary = compute_multi_condition_consistency(
                    summaries, explain_tx, save_artifact=True
                )
                st.session_state["benchmark_tx"] = explain_tx
                st.session_state["benchmark_conditions"] = summaries
                st.session_state["benchmark_cross"] = cross_summary
                p_bar.progress(100, text="Three-condition benchmark run/resume complete.")

        bench_by_condition = st.session_state.get("benchmark_conditions")
        benchmark_load_errors = {}
        if (
            not isinstance(bench_by_condition, dict)
            or st.session_state.get("benchmark_tx") != explain_tx
        ):
            bench_by_condition = {}
            for condition in V3_GNN_CONDITIONS:
                try:
                    bench_by_condition[condition] = _load_verified_stability_summary(
                        condition, explain_tx
                    )
                except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
                    benchmark_load_errors[condition] = str(exc)
            st.session_state["benchmark_tx"] = explain_tx
            st.session_state["benchmark_conditions"] = bench_by_condition

        cross_inputs = {
            condition: summary
            for condition, summary in bench_by_condition.items()
            if summary.get("artifacts") and summary.get("checkpoint_sha256")
        }
        try:
            bench_cross = compute_multi_condition_consistency(
                cross_inputs, explain_tx, save_artifact=False
            )
        except (TypeError, ValueError, KeyError) as exc:
            bench_cross = {"comparisons": [], "error": str(exc)}
        st.session_state["benchmark_cross"] = bench_cross

        status_rows = []
        for condition in V3_GNN_CONDITIONS:
            summary = bench_by_condition.get(condition)
            if summary:
                status_rows.append(
                    {
                        "Condition": condition,
                        "Checkpoint": summary.get("model_version", "unavailable"),
                        "Model seed": summary.get("model_seed", "N/A"),
                        "Feature mode": summary.get("feature_mode", "N/A"),
                        "Valid explainer runs": f"{summary.get('run_count', 0)}/5",
                        "Unique within-condition pairs": summary.get("pair_count", 0),
                        "Status": summary.get("status", "unverified"),
                    }
                )
            else:
                status_rows.append(
                    {
                        "Condition": condition,
                        "Checkpoint": V3_MODEL_VERSION,
                        "Model seed": 42,
                        "Feature mode": "all",
                        "Valid explainer runs": "0/5",
                        "Unique within-condition pairs": 0,
                        "Status": "Unavailable / invalid",
                    }
                )
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)
        for condition, error in benchmark_load_errors.items():
            st.warning(
                f"{condition} saved benchmark is not displayed as verified: {error}. "
                "The run/resume action will reuse only valid artifacts."
            )
        for condition, summary in bench_by_condition.items():
            if isinstance(summary, dict) and summary.get("failed_runs"):
                st.error(
                    f"{condition} encountered errors during explainer execution on seeds: {summary['failed_runs']}"
                )

        complete_conditions = [
            condition
            for condition, summary in bench_by_condition.items()
            if summary.get("verified") and summary.get("run_count") == 5
        ]
        if len(complete_conditions) == len(V3_GNN_CONDITIONS):
            st.success(
                f"Verified 15-run single-transaction explainer-seed stability results are available "
                f"for Transaction `{explain_tx}` (five explainer seeds per condition)."
            )
        elif bench_by_condition:
            st.info(
                f"Verified condition results currently available: {', '.join(complete_conditions) or 'none'}. "
                "Invalid or missing condition/seed artifacts are listed above and can be resumed."
            )

        def fmt_stat(m, s, mn=None, mx=None) -> str:
            if m is None or s is None:
                return "N/A"
            if mn is not None and mx is not None:
                return f"{m:.4f} ± {s:.4f} [{mn:.4f}, {mx:.4f}]"
            return f"{m:.4f} ± {s:.4f}"

        if bench_by_condition:

            st.markdown("#### 📊 Within-Condition Single-Transaction Explainer-Seed Stability")
            st.caption(
                "Scope: **single-transaction explainer-seed stability** for one selected transaction, one "
                "v3 all-feature checkpoint per condition (model seed 42), and explainer seeds 42–46. "
                "Evaluated across 5 explainer seeds (42–46) yielding 10 pairwise comparisons per condition. "
                "This is not model-seed reproducibility across retrained models or a cohort-level reliability study."
            )

            metric_definitions = [
                ("Preservation gap ↓", "preservation_gap", "Lower is better: |original target confidence − retained-evidence confidence|"),
                ("Removal drop ↑", "removal_drop", "Larger positive suggests influence: original target confidence − removed-evidence confidence"),
                ("Feature stability", "feature_stability", "Mean pairwise top-feature Jaccard over unique explainer-seed pairs"),
                ("Edge stability", "edge_stability", "Mean pairwise top-edge Jaccard over unique explainer-seed pairs"),
                ("Feature sparsity", "feature_sparsity", "1 − selected feature count / available feature count"),
                ("Edge sparsity", "edge_sparsity", "1 − selected edge count / available edge count"),
                ("Runtime per run", "runtime_seconds", "Optimization runtime for 200 GNNExplainer epochs"),
            ]
            table1_rows = []
            for label, metric_key, interpretation in metric_definitions:
                row = {"Metric": label}
                for condition in V3_GNN_CONDITIONS:
                    summary = bench_by_condition.get(condition)
                    if not summary:
                        row[condition] = "N/A"
                        continue
                    if metric_key in ("preservation_gap", "removal_drop", "feature_stability", "edge_stability"):
                        row[condition] = fmt_stat(
                            summary.get(f"{metric_key}_mean"),
                            summary.get(f"{metric_key}_std"),
                            summary.get(f"{metric_key}_min"),
                            summary.get(f"{metric_key}_max"),
                        )
                    elif metric_key in ("feature_sparsity", "edge_sparsity", "runtime_seconds"):
                        row[condition] = fmt_stat(
                            summary.get(f"{metric_key}_mean"),
                            summary.get(f"{metric_key}_std"),
                        )
                    if metric_key == "feature_stability" and summary.get("feature_mask_status") != "valid":
                        row[condition] = f"N/A ({summary.get('feature_mask_status', 'undefined')})"
                    if metric_key == "edge_stability" and summary.get("edge_mask_status") != "valid":
                        row[condition] = f"N/A ({summary.get('edge_mask_status', 'undefined')})"
                row["Formula & Interpretation"] = interpretation
                table1_rows.append(row)
            st.dataframe(pd.DataFrame(table1_rows), width="stretch", hide_index=True)

            st.markdown("#### 🔄 Cross-Condition Consistency for Matched Explainer Seeds")
            st.caption(
                "Only compares the same transaction and matching explainer-seed values across conditions. "
                "These are cross-condition comparisons, not within-condition stability."
            )

            table2_rows = []
            for comparison in bench_cross.get("comparisons", []):
                left_condition, right_condition = comparison["condition_pair"]
                label = f"{left_condition} vs {right_condition}"
                table2_rows.extend(
                    [
                        {
                            "Condition pair": label,
                            "Metric": "Feature-mask consistency",
                            "Value": fmt_stat(
                                comparison.get("feature_consistency_mean"),
                                comparison.get("feature_consistency_std"),
                                comparison.get("feature_consistency_min"),
                                comparison.get("feature_consistency_max"),
                            ),
                            "Matched explainer seeds": comparison.get("matched_seeds", []),
                            "Status": comparison.get("status", "unavailable"),
                        },
                        {
                            "Condition pair": label,
                            "Metric": "Edge-mask consistency",
                            "Value": fmt_stat(
                                comparison.get("edge_consistency_mean"),
                                comparison.get("edge_consistency_std"),
                                comparison.get("edge_consistency_min"),
                                comparison.get("edge_consistency_max"),
                            ),
                            "Matched explainer seeds": comparison.get("matched_seeds", []),
                            "Status": comparison.get("status", "unavailable"),
                        },
                    ]
                )
            st.dataframe(pd.DataFrame(table2_rows), width="stretch", hide_index=True)

            with st.expander(f"Inspect condition-specific pairs and matched cross-condition seeds for `{explain_tx}`"):
                pair_columns = st.columns(len(V3_GNN_CONDITIONS))
                for condition, column in zip(V3_GNN_CONDITIONS, pair_columns):
                    with column:
                        summary = bench_by_condition.get(condition)
                        st.markdown(f"**{condition} within-condition pairs**")
                        if not summary:
                            st.info("No verified explanations.")
                            continue
                        pair_df = pd.DataFrame(
                            [
                                {
                                    "Explainer seeds": f"{pair['pair'][0]} vs {pair['pair'][1]}",
                                    "Feature Jaccard": pair.get("feature_jaccard"),
                                    "Feature status": pair.get("feature_status"),
                                    "Edge Jaccard": pair.get("edge_jaccard"),
                                    "Edge status": pair.get("edge_status"),
                                }
                                for pair in summary.get("pairwise_comparisons", [])
                            ]
                        )
                        st.dataframe(pair_df, width="stretch", hide_index=True)

            st.info(
                f"**Artifacts are per-transaction GNNExplainer runs, not cohort results:** five explainer "
                f"seeds per condition are expected at `explanations/live/tx_{explain_tx}_<C0|C1|C2>_"
                "gnnexplainer_seed[42..46].json`; summaries record the checkpoint and mask status. "
                f"Cross-condition results: `{EXPLANATIONS_DIR / 'live' / f'tx_{explain_tx}_C0_vs_C1_vs_C2_consistency_summary.json'}`."
            )
        else:
            st.info(
                "No valid saved single-transaction explanation runs are available for this transaction. "
                "Use Run / Resume to compute only missing or incompatible condition/seed artifacts. "
                "No cohort-level reliability result is claimed."
            )

        st.divider()

        # Section K: Reliability Interpretation Help Boxes
        st.markdown("### 📚 Reliability Metric Definitions & Scientific Interpretation")

        with st.expander("📖 Preservation Gap (Fidelity+)"):
            st.markdown(
                "**Formula:** `|original target confidence − confidence using only retained evidence|`  \n"
                "**Interpretation:**  \n"
                "- Lower is better.  \n"
                "- A small gap indicates that the explanatory evidence retained by the selection rule is "
                "sufficient to preserve the model's confidence in the target class.  \n"
                "- A large value means selected evidence alone did not preserve the original confidence well."
            )

        with st.expander("📖 Removal Drop (Fidelity−)"):
            st.markdown(
                "**Formula:** `original target confidence − confidence after removing selected evidence`  \n"
                "**Interpretation:**  \n"
                "- Larger positive drop suggests selected evidence was influential to the classification decision.  \n"
                "- A near-zero or negative drop indicates the masked evidence was redundant or that removing it "
                "did not diminish the model's target-class conviction."
            )

        with st.expander("📖 Sparsity (Feature & Edge)"):
            st.markdown(
                "**Formula:** `1 − (selected_count / total_available_count)`  \n"
                "**Interpretation:**  \n"
                "- Higher sparsity means a smaller, more concise explanation for human analyst inspection.  \n"
                "- High sparsity alone does not imply high fidelity; a valid explanation must balance sparsity with high preservation."
            )

        with st.expander("📖 Explainer Stability vs. Cross-Condition Consistency vs. Model Reproducibility"):
            st.markdown(
                "- **Explainer Run-to-Run Stability:** Measures similarity of explanations across repeated explainer seeds "
                "(`42, 43, 44, 45, 46`) for the *same trained model checkpoint*.  \n"
                "- **Cross-Condition Consistency:** Measures similarity between C0 (Standard BCE) and C1 (Class-Weighted BCE) explanations "
                "for the *same transaction* with matched explainer seeds. It quantifies how training-loss imbalance correction alters post-hoc explanations.  \n"
                "- **Model-Seed Reproducibility:** Measures explanation consistency across independently trained model checkpoints initialized with different random seeds. "
                "This is *not* currently available until multi-seed trained checkpoints are completed."
            )
