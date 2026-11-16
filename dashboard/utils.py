"""Shared styling and verified-data loaders for the Presentation-2 dashboard."""
from pathlib import Path
from typing import Any
from html import escape
import json
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
EXPLANATIONS_DIR = PROJECT_ROOT / "explanations"
DATA_DIR = PROJECT_ROOT / "data" / "raw"
V3_RESULTS_DIR = PROJECT_ROOT / "results" / "v3"
V3_PREDICTIONS_DIR = V3_RESULTS_DIR / "predictions"
V3_CHECKPOINTS_DIR = V3_RESULTS_DIR / "checkpoints"
V3_TRAINING_DIR = V3_RESULTS_DIR / "training"
V3_COHORT_DIR = V3_RESULTS_DIR / "cohort"
V3_GNN_CONDITIONS = ("C0", "C1", "C2")
V3_TEST_STEPS = tuple(range(35, 50))
V3_MODEL_VERSION = "v3 all-feature"
V3_GNN_MODEL_NAMES = {
    "C0": "GraphSAGE C0 — Standard BCE",
    "C1": "GraphSAGE C1 — Weighted BCE",
    "C2": "GraphSAGE C2 — Focal Loss",
}
V3_GNN_SEEDS = (42, 123, 456, 789, 1011)
V3_METRICS = ("pr_auc", "roc_auc", "f1", "mcc")
CONDITION_COLORS = {
    "C0": "#2563EB",
    "C1": "#7C3AED",
    "C2": "#B45309",
}
CLASS_COLORS = {
    "Illicit": "#DC2626",
    "Licit": "#15803D",
    "Unknown": "#64748B",
}


def load_custom_css():
    """Apply shared styles that follow Streamlit's active light or dark theme."""
    st.markdown("""
    <style>
    :root {
        --fi-c0: #2563EB;
        --fi-c1: #7C3AED;
        --fi-c2: #B45309;
        --fi-red: #DC2626;
        --fi-green: #15803D;
        --fi-gray: #64748B;
        --fi-radius: 12px;
        --fi-shadow: 0 8px 24px rgba(0, 0, 0, .16);
    }

    [data-testid="stAppViewContainer"], section[data-testid="stSidebar"] {
        font-family: Inter, "Segoe UI", Arial, sans-serif;
    }
    [data-testid="stMain"] .block-container {
        max-width: 1480px;
        padding: 2rem clamp(1.15rem, 3vw, 2.8rem) 3rem;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid color-mix(in srgb, currentColor 16%, transparent);
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
        padding: .65rem .55rem 1rem;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
        border-radius: 9px;
        margin: 2px 0;
        min-height: 2.45rem;
        transition: background-color .16s ease, color .16s ease;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
        background: color-mix(in srgb, currentColor 7%, transparent);
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: color-mix(in srgb, currentColor 9%, transparent);
        border-left: 3px solid currentColor;
    }
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        letter-spacing: -.025em;
        line-height: 1.25;
    }
    [data-testid="stAppViewContainer"] h1,
    section[data-testid="stSidebar"] h1 { font-size: clamp(1.75rem, 2.8vw, 2.35rem) !important; }
    [data-testid="stAppViewContainer"] h2,
    section[data-testid="stSidebar"] h2 { font-size: clamp(1.3rem, 2vw, 1.65rem) !important; }
    [data-testid="stAppViewContainer"] h3,
    section[data-testid="stSidebar"] h3 { font-size: 1.12rem !important; }
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: color-mix(in srgb, currentColor 78%, transparent);
        line-height: 1.62;
    }
    [data-testid="stAppViewContainer"] code,
    [data-testid="stAppViewContainer"] pre,
    section[data-testid="stSidebar"] code,
    section[data-testid="stSidebar"] pre {
        font-family: "Cascadia Code", Consolas, monospace !important;
    }
    div[data-testid="stPageLink"] {
        height: 100%;
    }
    div[data-testid="stPageLink"] a {
        align-items: center;
        background: color-mix(in srgb, currentColor 4%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: 9px;
        display: flex;
        min-height: 2.8rem;
        padding: .6rem .8rem;
        text-decoration: none;
        transition: border-color .16s ease, background-color .16s ease;
    }
    div[data-testid="stPageLink"] a:hover {
        background: color-mix(in srgb, currentColor 8%, transparent);
        border-color: currentColor;
    }

    .hero-banner, .fi-page-header {
        background: color-mix(in srgb, currentColor 4%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: var(--fi-radius);
        box-shadow: var(--fi-shadow);
        padding: clamp(1.1rem, 2.5vw, 1.8rem);
        margin: .25rem 0 1.35rem;
    }
    .fi-page-header-compact {
        padding: clamp(.85rem, 1.8vw, 1.2rem);
        margin-bottom: 1rem;
    }
    .hero-banner h1, .fi-page-header h1 {
        font-size: clamp(1.65rem, 2.7vw, 2.2rem) !important;
        margin: .65rem 0 .45rem;
    }
    .fi-page-header-compact h1 {
        margin: .35rem 0 .25rem;
    }
    .hero-banner p, .fi-page-header p {
        color: color-mix(in srgb, currentColor 78%, transparent) !important;
        max-width: 78ch;
        margin: 0;
    }
    .fi-eyebrow {
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .fi-status-row {
        display: flex;
        flex-wrap: wrap;
        gap: .5rem;
        margin: .5rem 0 .85rem;
    }
    .badge, .fi-status-chip {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: 999px;
        font-size: .78rem;
        font-weight: 650;
        line-height: 1.35;
        padding: .34rem .68rem;
        white-space: normal;
        --fi-status-color: var(--fi-gray);
        background: color-mix(in srgb, var(--fi-status-color) 12%, transparent);
        border-color: color-mix(in srgb, var(--fi-status-color) 48%, currentColor);
    }
    .badge-blue {
        --fi-status-color: var(--fi-c0);
    }
    .fi-status-verified, .badge-green {
        --fi-status-color: var(--fi-green);
    }
    .badge-orange, .fi-status-pending {
        --fi-status-color: var(--fi-c2);
    }
    .fi-status-historical, .fi-status-pilot {
        --fi-status-color: var(--fi-c2);
    }
    .badge-red, .fi-status-error {
        --fi-status-color: var(--fi-red);
    }
    .fi-status-neutral { --fi-status-color: var(--fi-gray); }
    [data-testid="stMetric"] {
        background: color-mix(in srgb, currentColor 4%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: var(--fi-radius);
        box-shadow: 0 4px 16px rgba(0, 0, 0, .12);
        padding: .9rem 1rem;
        min-height: 6.1rem;
    }
    [data-testid="stMetricLabel"] p {
        color: color-mix(in srgb, currentColor 78%, transparent) !important;
        font-size: .82rem;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.2rem, 2vw, 1.75rem);
    }
    [data-testid="stAlert"] {
        border-radius: 10px;
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        box-shadow: 0 3px 12px rgba(0, 0, 0, .1);
    }
    [data-testid="stAlert"][kind="info"] { border-left: 3px solid var(--fi-c0); }
    [data-testid="stAlert"][kind="success"] { border-left: 3px solid var(--fi-green); }
    [data-testid="stAlert"][kind="warning"] { border-left: 3px solid var(--fi-c2); }
    [data-testid="stAlert"][kind="error"] { border-left: 3px solid var(--fi-red); }
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: 10px;
        overflow: hidden;
    }
    div[data-testid="stDataFrame"] > div { border-radius: 10px; }
    [data-testid="stTextInputRootElement"],
    [data-testid="stNumberInputRootElement"],
    [data-testid="stTextAreaRootElement"],
    [data-testid="stDateInputRootElement"],
    [data-testid="stTimeInputRootElement"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        border-color: color-mix(in srgb, currentColor 16%, transparent) !important;
    }
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        border-radius: 9px;
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        transition: border-color .16s ease, background-color .16s ease, transform .16s ease;
    }
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        border-color: currentColor;
        background: color-mix(in srgb, currentColor 8%, transparent);
        transform: translateY(-1px);
    }
    [data-testid="stAppViewContainer"] input:focus-visible,
    [data-testid="stAppViewContainer"] textarea:focus-visible,
    [data-testid="stAppViewContainer"] button:focus-visible,
    [data-testid="stAppViewContainer"] [role="combobox"]:focus-visible,
    [data-testid="stAppViewContainer"] [role="slider"]:focus-visible {
        outline: 2px solid currentColor !important;
        outline-offset: 2px;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        border-radius: 8px 8px 0 0;
        min-height: 2.7rem;
    }
    div[data-testid="stExpander"] {
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: 10px;
    }
    [data-testid="stAppViewContainer"] hr {
        border-color: color-mix(in srgb, currentColor 16%, transparent);
    }
    @media (max-width: 760px) {
        [data-testid="stMain"] .block-container {
            padding: 1.1rem .85rem 2rem;
        }
        .hero-banner, .fi-page-header { padding: 1rem; }
        [data-testid="stMetric"] { min-height: 5.4rem; padding: .7rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            animation-duration: .01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: .01ms !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)


def render_project_header(
    title: str,
    subtitle: str,
    statuses: tuple[tuple[str, str], ...] = (),
    eyebrow: str = "Forensic Graph Intelligence Lab",
    compact: bool = False,
) -> None:
    """Render a compact shared project header and truthful status chips."""
    chips = "".join(
        f'<span class="fi-status-chip fi-status-{escape(status)}">{escape(label)}</span>'
        for status, label in statuses
    )
    header_class = (
        "fi-page-header fi-page-header-compact" if compact else "fi-page-header"
    )
    st.markdown(
        f"""
        <section class="{header_class}">
            <div class="fi-eyebrow">{escape(eyebrow)}</div>
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
            <div class="fi-status-row">{chips}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _read_required_csv(name: str) -> pd.DataFrame:
    path = METRICS_DIR / name
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required verified evidence is missing: {path}")
    return pd.read_csv(path)


@st.cache_data
def load_eda_summary() -> pd.DataFrame:
    path = METRICS_DIR / "dataset_eda_summary.csv"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Required EDA evidence is missing: {path}")
    return pd.read_csv(path, index_col=0)


@st.cache_data
def load_benchmark_data() -> pd.DataFrame:
    return _read_required_csv("verified_model_benchmark_results.csv")


def load_v3_classification_summary() -> pd.DataFrame:
    """Load v3 all-feature GNN summary after validating manifest and completed runs."""
    manifest_path = V3_RESULTS_DIR / "study_manifest.json"
    runs_path = V3_RESULTS_DIR / "training" / "runs.csv"
    summary_path = V3_RESULTS_DIR / "analysis" / "summary.csv"
    for path in (manifest_path, runs_path, summary_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required v3 classification evidence is missing: {path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read the v3 study manifest at {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"The v3 study manifest at {manifest_path} must contain a JSON object.")
    seeds = manifest.get("seeds")
    if (
        not isinstance(seeds, list)
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or set(seeds) != set(V3_GNN_SEEDS)
        or len(seeds) != len(V3_GNN_SEEDS)
    ):
        raise ValueError(
            f"The v3 manifest must declare exactly the expected GNN seeds {list(V3_GNN_SEEDS)}."
        )

    try:
        runs = pd.read_csv(runs_path)
        summary = pd.read_csv(summary_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Could not read the v3 run records or summary: {exc}") from exc

    run_columns = {"condition", "feature_mode", "seed", *V3_METRICS}
    if not run_columns.issubset(runs.columns):
        raise ValueError(f"The v3 run records are missing required columns: {sorted(run_columns - set(runs.columns))}")
    gnn_runs = runs[
        runs["condition"].isin(V3_GNN_CONDITIONS) & (runs["feature_mode"] == "all")
    ].copy()
    if gnn_runs.duplicated(["condition", "feature_mode", "seed"]).any():
        raise ValueError("The v3 run records contain duplicate all-feature GNN runs.")

    expected_runs = {
        (condition, seed)
        for condition in V3_GNN_CONDITIONS
        for seed in V3_GNN_SEEDS
    }
    try:
        actual_runs = {
            (row.condition, int(row.seed))
            for row in gnn_runs.itertuples(index=False)
        }
    except (TypeError, ValueError) as exc:
        raise ValueError("The v3 run records contain an invalid seed value.") from exc
    if actual_runs != expected_runs:
        raise ValueError("The v3 run records do not contain exactly the manifest's C0/C1/C2 all-feature runs.")

    missing_markers = [
        V3_RESULTS_DIR / "training" / f"{condition}_all_seed{seed}" / "COMPLETE"
        for condition, seed in sorted(expected_runs)
        if not (
            V3_RESULTS_DIR / "training" / f"{condition}_all_seed{seed}" / "COMPLETE"
        ).is_file()
    ]
    if missing_markers:
        raise ValueError(f"Completed v3 run markers are missing: {missing_markers}")

    summary_columns = {"condition", "feature_mode", "metric", "n_seeds", "mean", "sd"}
    if not summary_columns.issubset(summary.columns):
        raise ValueError(
            f"The v3 summary is missing required columns: {sorted(summary_columns - set(summary.columns))}"
        )
    gnn_summary = summary[
        summary["condition"].isin(V3_GNN_CONDITIONS)
        & (summary["feature_mode"] == "all")
        & summary["metric"].isin(V3_METRICS)
    ].copy()
    if gnn_summary.duplicated(["condition", "feature_mode", "metric"]).any():
        raise ValueError("The v3 summary contains duplicate condition/metric rows.")

    expected_summary = {
        (condition, metric)
        for condition in V3_GNN_CONDITIONS
        for metric in V3_METRICS
    }
    actual_summary = {
        (row.condition, row.metric)
        for row in gnn_summary.itertuples(index=False)
    }
    if actual_summary != expected_summary:
        raise ValueError("The v3 summary does not contain all requested metrics for C0, C1, and C2.")

    for condition, metric in expected_summary:
        summary_row = gnn_summary[
            (gnn_summary["condition"] == condition) & (gnn_summary["metric"] == metric)
        ].iloc[0]
        run_values = pd.to_numeric(
            gnn_runs.loc[gnn_runs["condition"] == condition, metric], errors="coerce"
        ).to_numpy(dtype=float)
        try:
            sample_size = int(summary_row["n_seeds"])
            mean = float(summary_row["mean"])
            sd = float(summary_row["sd"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"The v3 summary has invalid values for {condition}/{metric}.") from exc
        if (
            sample_size != len(V3_GNN_SEEDS)
            or len(run_values) != len(V3_GNN_SEEDS)
            or not pd.notna(mean)
            or not pd.notna(sd)
            or not (abs(mean - run_values.mean()) <= 1e-12)
            or not (abs(sd - run_values.std(ddof=1)) <= 1e-12)
        ):
            raise ValueError(f"The v3 summary is inconsistent with run records for {condition}/{metric}.")

    return gnn_summary.sort_values(
        ["condition", "metric"],
        key=lambda values: values.map(
            {
                **{condition: index for index, condition in enumerate(V3_GNN_CONDITIONS)},
                **{metric: index for index, metric in enumerate(V3_METRICS)},
            }
        ),
    ).reset_index(drop=True)


def load_v3_explanation_status() -> dict[str, Any]:
    """Audit explanation artifacts and cohort outputs against current v3 checkpoints.

    Returns evidence-driven statuses, counts, and diagnostic details.
    """
    ckpt_hashes = {}
    for cond in V3_GNN_CONDITIONS:
        for seed in V3_GNN_SEEDS:
            cp = V3_CHECKPOINTS_DIR / f"graphsage_{cond}_all_seed{seed}.pt"
            if cp.is_file() and cp.stat().st_size > 0:
                ckpt_hashes[(cond, seed)] = hashlib.sha256(cp.read_bytes()).hexdigest()

    diagnostics = {
        "verified_cohort_artifacts": [],
        "missing_cohort_artifacts": [],
        "stale_artifacts": [],
        "invalid_artifacts": [],
        "verified_single_tx_artifacts": [],
    }

    cohort_manifest_path = V3_COHORT_DIR / "manifest.json"
    cohort_complete_path = V3_COHORT_DIR / "COMPLETE"
    cohort_pairs_path = V3_COHORT_DIR / "pairwise_feature_metrics.csv"

    cohort_status = "Pending"
    cohort_label = "⏳ Pending"
    cohort_scope = "No completed v3 cohort results"
    cohort_size = 0

    checkpoint_status = "Pending"
    checkpoint_label = "Pending"
    checkpoint_scope = "No verified v3-checkpoint explanation outputs"
    header_badge = ("pending", "Explanation reliability pending")

    # 1. Inspect cohort outputs if manifest exists
    if cohort_manifest_path.is_file() and cohort_manifest_path.stat().st_size > 0:
        try:
            manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
            target_size = int(manifest.get("target_cohort_size", manifest.get("cohort_size", 0)))
            cohort_size = target_size
            m_seeds = [int(s) for s in manifest.get("model_seeds", [])]
            e_seeds = [int(s) for s in manifest.get("explainer_seeds", [])]
            conds = [str(c) for c in manifest.get("conditions", [])]
            tx_ids = [int(t) for t in manifest.get("transactions", [])]
            expected_count = len(tx_ids) * len(conds) * len(m_seeds) * len(e_seeds)

            valid_artifacts = 0
            for tx in tx_ids:
                for c in conds:
                    for ms in m_seeds:
                        for es in e_seeds:
                            art_path = V3_COHORT_DIR / f"{c}_{ms}_{tx}_{es}.json"
                            expected_sha = ckpt_hashes.get((c, ms))
                            if not art_path.is_file():
                                diagnostics["missing_cohort_artifacts"].append(art_path.name)
                                continue
                            try:
                                art = json.loads(art_path.read_text(encoding="utf-8"))
                                if (
                                    art.get("tx_id") == tx
                                    and art.get("condition") == c
                                    and art.get("model_seed") == ms
                                    and art.get("explainer_seed") == es
                                    and art.get("model_version") == V3_MODEL_VERSION
                                    and art.get("feature_mode") == "all"
                                    and art.get("checkpoint_sha256") == expected_sha
                                    and isinstance(art.get("feature_mask"), list)
                                    and len(art.get("feature_mask")) == 165
                                ):
                                    valid_artifacts += 1
                                    diagnostics["verified_cohort_artifacts"].append(art_path.name)
                                else:
                                    diagnostics["stale_artifacts"].append(
                                        f"{art_path.name} (provenance mismatch or stale SHA)"
                                    )
                            except Exception as exc:
                                diagnostics["invalid_artifacts"].append(f"{art_path.name}: {exc}")

            has_pairs = cohort_pairs_path.is_file() and cohort_pairs_path.stat().st_size > 0
            is_complete_marked = cohort_complete_path.is_file()

            if expected_count > 0 and valid_artifacts == expected_count and is_complete_marked and has_pairs:
                cohort_status = "Complete"
                cohort_label = f"Complete — {target_size} test transactions evaluated"
                cohort_scope = "v3 cohort manifest, validated artifacts, and pairwise metrics"
                checkpoint_status = "Complete"
                checkpoint_label = f"Complete — {valid_artifacts} verified all-feature artifacts"
                checkpoint_scope = f"Validated against current v3 checkpoints across {len(conds)} conditions"
                header_badge = ("verified", f"v3 explanation cohort complete ({target_size} nodes)")
            elif valid_artifacts > 0:
                cohort_status = "Partial"
                cohort_label = f"Partial — {valid_artifacts}/{expected_count} artifacts validated"
                cohort_scope = f"Cohort generation incomplete ({expected_count - valid_artifacts} missing or unverified)"
                checkpoint_status = "Partial"
                checkpoint_label = f"Partial — {valid_artifacts}/{expected_count} expected artifacts validated"
                checkpoint_scope = "Cohort explanation generation in progress"
                header_badge = ("pending", f"v3 explanation cohort partial ({valid_artifacts}/{expected_count})")
            elif manifest.get("status") == "failed":
                cohort_status = "Failed"
                cohort_label = f"Failed — {manifest.get('failure_reason', 'Generation failed')}"
                cohort_scope = "Execution terminated with errors"
                checkpoint_status = "Failed"
                checkpoint_label = "Failed"
                checkpoint_scope = "Cohort generation failed"
                header_badge = ("pending", "Cohort generation failed")
        except Exception as exc:
            diagnostics["invalid_artifacts"].append(f"manifest.json parse error: {exc}")
            cohort_status = "Failed"
            cohort_label = f"Failed — corrupted cohort manifest: {exc}"
            cohort_scope = "Cohort manifest error"

    # 2. Inspect single-transaction explanations in explanations/live
    live_dir = PROJECT_ROOT / "explanations" / "live"
    if live_dir.is_dir():
        for f in live_dir.glob("tx_*_*_gnnexplainer_seed*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                cond = data.get("condition")
                ms = data.get("model_seed", 42)
                sha = data.get("checkpoint_sha256")
                expected_sha = ckpt_hashes.get((cond, ms))
                if sha and expected_sha and sha == expected_sha:
                    diagnostics["verified_single_tx_artifacts"].append(f.name)
                else:
                    diagnostics["stale_artifacts"].append(
                        f"{f.name} (stale/legacy artifact; SHA missing or mismatch)"
                    )
            except Exception:
                pass

    if checkpoint_status == "Pending" and len(diagnostics["verified_single_tx_artifacts"]) > 0:
        v_count = len(diagnostics["verified_single_tx_artifacts"])
        checkpoint_status = "Partial"
        checkpoint_label = f"Partial — {v_count} single-tx artifacts verified; cohort pending"
        checkpoint_scope = "Single-transaction explainer-seed evidence only; cohort pending"

    return {
        "checkpoint_status": checkpoint_status,
        "checkpoint_label": checkpoint_label,
        "checkpoint_scope": checkpoint_scope,
        "cohort_status": cohort_status,
        "cohort_label": cohort_label,
        "cohort_scope": cohort_scope,
        "cohort_size": cohort_size,
        "header_badge": header_badge,
        "diagnostics": diagnostics,
    }


def load_v3_cohort_metrics() -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict | None]:
    """Load validated v3 cohort pairwise metrics, node summary, and manifest."""
    manifest_path = V3_COHORT_DIR / "manifest.json"
    pairs_path = V3_COHORT_DIR / "pairwise_feature_metrics.csv"
    node_path = V3_COHORT_DIR / "node_level_descriptive_metrics.csv"
    complete_path = V3_COHORT_DIR / "COMPLETE"

    if not manifest_path.is_file() or not pairs_path.is_file() or not complete_path.is_file():
        return None, None, None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pairs = pd.read_csv(pairs_path)
        node = pd.read_csv(node_path) if node_path.is_file() else None
        return pairs, node, manifest
    except Exception:
        return None, None, None


def format_v3_comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Format validated v3 GNN metrics as one mean ± sample-SD row per condition."""
    metric_names = {
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "f1": "F1",
        "mcc": "MCC",
    }
    table_rows = []
    for condition in V3_GNN_CONDITIONS:
        rows = summary[summary["condition"] == condition].set_index("metric")
        table_row = {
            "Model": V3_GNN_MODEL_NAMES[condition],
            "Seeds": int(rows["n_seeds"].iloc[0]),
        }
        for metric in V3_METRICS:
            result = rows.loc[metric]
            table_row[metric_names[metric]] = f"{result['mean']:.4f} ± {result['sd']:.4f}"
        table_rows.append(table_row)
    return pd.DataFrame(table_rows)


def format_omitted_fraction_formula(
    selected_count: int | None,
    available_count: int | None,
    item_name: str,
) -> str:
    """Format the fraction of omitted items from saved benchmark counts."""
    if (
        not isinstance(selected_count, int)
        or isinstance(selected_count, bool)
        or not isinstance(available_count, int)
        or isinstance(available_count, bool)
        or available_count <= 0
        or selected_count < 0
        or selected_count > available_count
    ):
        return f"N/A (fraction of omitted {item_name})"

    sparsity = 1 - selected_count / available_count
    return (
        f"1 − {selected_count}/{available_count} = "
        f"{sparsity:.4f} (fraction of omitted {item_name})"
    )


def _read_v3_run_metadata(condition: str, seed: int) -> tuple[dict, str]:
    if condition not in V3_GNN_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Model seed must be an integer.")

    manifest_path = V3_RESULTS_DIR / "study_manifest.json"
    runs_path = V3_TRAINING_DIR / "runs.csv"
    config_path = V3_TRAINING_DIR / f"{condition}_all_seed{seed}" / "config.json"
    checkpoint_path = V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed{seed}.pt"
    for path in (manifest_path, runs_path, config_path, checkpoint_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"v3 {condition} result unavailable for seed {seed}: required artifact is missing: {path}"
            )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        runs = pd.read_csv(runs_path)
    except (OSError, json.JSONDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Could not read v3 {condition} metadata for seed {seed}: {exc}") from exc

    manifest_seeds = manifest.get("seeds") if isinstance(manifest, dict) else None
    if not isinstance(manifest_seeds, list) or seed not in manifest_seeds:
        raise ValueError(f"The v3 study manifest does not declare model seed {seed}.")
    if (
        config.get("condition") != condition
        or config.get("seed") != seed
        or config.get("feature_mode") != "all"
        or config.get("test_steps") != [35, 49]
    ):
        raise ValueError(
            f"The v3 config for {condition} seed {seed} does not describe the all-feature test run on steps 35–49."
        )

    required = {"condition", "seed", "feature_mode", "tuned_threshold", "protocol"}
    if not required.issubset(runs.columns):
        raise ValueError(f"v3 run records are missing columns: {sorted(required - set(runs.columns))}")
    selected = runs[
        (runs["condition"] == condition)
        & (pd.to_numeric(runs["seed"], errors="coerce") == seed)
        & (runs["feature_mode"] == "all")
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one v3 all-feature run record for {condition} seed {seed}; found {len(selected)}."
        )
    run = selected.iloc[0].to_dict()
    if run["protocol"] != "v3_exact_threshold_train_only_weight":
        raise ValueError(f"{condition} seed {seed} uses an unexpected threshold protocol.")

    try:
        import torch

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        selected_threshold = float(run["tuned_threshold"])
        checkpoint_threshold = float(checkpoint["selected_threshold"])
        checkpoint_seed = int(checkpoint.get("seed", checkpoint.get("random_seed")))
    except (ImportError, OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Could not verify the v3 {condition} seed {seed} checkpoint: {exc}") from exc

    checkpoint_mode = (checkpoint.get("model_config") or checkpoint.get("config") or {}).get(
        "feature_mode"
    )
    test_steps = checkpoint.get("test_timestep_range")
    if (
        checkpoint.get("condition") != condition
        or checkpoint_seed != seed
        or checkpoint_mode != "all"
        or test_steps != list(V3_TEST_STEPS)
        or not np.isfinite(selected_threshold)
        or not 0 <= selected_threshold <= 1
        or checkpoint_threshold != selected_threshold
    ):
        raise ValueError(
            f"The v3 {condition} seed {seed} checkpoint does not match its run record, test period, or threshold."
        )

    return {
        "condition": condition,
        "model_version": V3_MODEL_VERSION,
        "seed": seed,
        "feature_mode": "all",
        "test_steps": V3_TEST_STEPS,
        "selected_threshold": selected_threshold,
        "protocol": run["protocol"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "threshold_source": run.get("threshold_source"),
        "threshold_transfer_limitation": run.get("threshold_transfer_limitation"),
    }, run


def load_v3_prediction_comparison(seed: int = 42) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Load and validate matched v3 C0/C1/C2 saved test predictions and run metadata."""
    predictions: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict] = {}
    reference = None

    for condition in V3_GNN_CONDITIONS:
        prediction_path = V3_PREDICTIONS_DIR / f"{condition}_all_seed{seed}.npz"
        if not prediction_path.is_file() or prediction_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"{condition} result unavailable for this run: saved prediction artifact is missing: {prediction_path}"
            )
        condition_metadata, _ = _read_v3_run_metadata(condition, seed)
        try:
            with np.load(prediction_path, allow_pickle=False) as artifact:
                required = {"tx_id", "timestep", "y_true", "prob"}
                if not required.issubset(artifact.files):
                    raise ValueError(
                        f"{condition} prediction artifact is missing arrays: {sorted(required - set(artifact.files))}"
                    )
                tx_ids = np.asarray(artifact["tx_id"])
                timesteps = np.asarray(artifact["timestep"])
                labels = np.asarray(artifact["y_true"])
                probabilities = np.asarray(artifact["prob"], dtype=float)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not read v3 {condition} predictions at {prediction_path}: {exc}") from exc

        if not (tx_ids.ndim == timesteps.ndim == labels.ndim == probabilities.ndim == 1):
            raise ValueError(f"{condition} predictions must contain one-dimensional arrays.")
        if len({len(tx_ids), len(timesteps), len(labels), len(probabilities)}) != 1 or len(tx_ids) == 0:
            raise ValueError(f"{condition} prediction arrays have missing or inconsistent rows.")
        if not np.issubdtype(tx_ids.dtype, np.integer) or not np.issubdtype(timesteps.dtype, np.integer):
            raise ValueError(f"{condition} transaction IDs and time steps must be integers.")
        if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, (-1, 0, 1)).all():
            raise ValueError(f"{condition} labels must be 0, 1, or -1 (ground truth unavailable).")
        if pd.Series(tx_ids).duplicated().any():
            raise ValueError(f"{condition} prediction artifact contains duplicate transaction IDs.")
        if not np.isin(timesteps, V3_TEST_STEPS).all():
            raise ValueError(f"{condition} prediction artifact contains rows outside test steps 35–49.")
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError(f"{condition} prediction artifact contains invalid probabilities.")

        frame = pd.DataFrame(
            {
                "txId": tx_ids.astype(np.int64),
                "timestep": timesteps.astype(np.int64),
                "true_label": labels.astype(np.int64),
                "probability": probabilities.astype(float),
            }
        )
        condition_metadata["prediction_path"] = str(prediction_path)
        frame.attrs.update(condition_metadata)
        predictions[condition] = frame
        metadata[condition] = condition_metadata

        alignment = frame[["txId", "timestep", "true_label"]]
        if reference is None:
            reference = alignment
        elif not reference.equals(alignment):
            raise ValueError(
                f"v3 {condition} transaction IDs, labels, or time steps do not match the other model conditions."
            )

    return predictions, metadata


def load_prediction_data(condition: str, seed: int = 42) -> pd.DataFrame:
    """Load one condition's verified v3 saved test predictions for the requested seed."""
    if condition not in V3_GNN_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")
    predictions, _ = load_v3_prediction_comparison(seed)
    return predictions[condition]


def load_result_data(condition: str, seed: int = 42) -> pd.DataFrame:
    """Load one condition's v3 run record, including its own threshold and provenance."""
    if condition not in V3_GNN_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")
    _, metadata = _read_v3_run_metadata(condition, seed)
    return pd.DataFrame(
        [
            {
                "condition": condition,
                "selected_threshold": metadata["selected_threshold"],
                "model_version": metadata["model_version"],
                "seed": metadata["seed"],
                "feature_mode": metadata["feature_mode"],
                "test_steps": metadata["test_steps"],
                "protocol": metadata["protocol"],
                "checkpoint_path": metadata["checkpoint_path"],
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "threshold_source": metadata["threshold_source"],
                "threshold_transfer_limitation": metadata["threshold_transfer_limitation"],
            }
        ]
    )


def build_v3_prediction_comparison(
    predictions: dict[str, pd.DataFrame],
    metadata: dict[str, dict],
) -> pd.DataFrame:
    """Combine validated prediction frames and compute each model's own decision."""
    if set(predictions) != set(V3_GNN_CONDITIONS) or set(metadata) != set(V3_GNN_CONDITIONS):
        raise ValueError("A three-condition comparison requires C0, C1, and C2.")
    reference = predictions["C0"][["txId", "timestep", "true_label"]]
    for condition in V3_GNN_CONDITIONS[1:]:
        if not reference.equals(predictions[condition][["txId", "timestep", "true_label"]]):
            raise ValueError(f"{condition} rows do not align with C0 transaction IDs, labels, and steps.")
        for key in ("model_version", "seed", "feature_mode", "test_steps"):
            if metadata[condition].get(key) != metadata["C0"].get(key):
                raise ValueError(f"{condition} prediction metadata does not match C0 for {key}.")

    combined = reference.copy()
    for condition in V3_GNN_CONDITIONS:
        threshold = float(metadata[condition]["selected_threshold"])
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"{condition} threshold must be a finite probability in [0, 1].")
        combined[f"{condition} probability"] = predictions[condition]["probability"].to_numpy()
        combined[f"{condition} threshold"] = threshold
        combined[f"{condition} prediction"] = (
            combined[f"{condition} probability"] >= threshold
        ).astype(int)
        combined[f"{condition} correctness"] = [
            None if int(label) == -1 else int(prediction) == int(label)
            for label, prediction in zip(combined["true_label"], combined[f"{condition} prediction"])
        ]
    return combined


def filter_v3_prediction_evidence(data: pd.DataFrame, category: str) -> pd.DataFrame:
    """Apply evidence categories with agreement and correctness defined across all three models."""
    predictions = [data[f"{condition} prediction"] for condition in V3_GNN_CONDITIONS]
    unanimous = (predictions[0] == predictions[1]) & (predictions[1] == predictions[2])
    all_correct = data[[f"{condition} correctness" for condition in V3_GNN_CONDITIONS]].apply(
        lambda row: all(value is True or isinstance(value, np.bool_) and bool(value) for value in row),
        axis=1,
    )
    if category == "All test transactions":
        return data
    if category == "All three models agree":
        return data[unanimous]
    if category == "At least one model disagrees":
        return data[~unanimous]
    if category == "Illicit — all three correct":
        return data[(data["true_label"] == 1) & all_correct]
    if category == "Licit — all three correct":
        return data[(data["true_label"] == 0) & all_correct]
    if category == "At least one error (known ground truth)":
        known_label = data["true_label"].isin((0, 1))
        return data[known_label & ~all_correct]
    if category == "Ground truth unavailable":
        return data[data["true_label"] == -1]
    raise ValueError(f"Unknown evidence category: {category}")


def apply_plotly_theme(fig: go.Figure) -> go.Figure:
    """Keep Plotly figures transparent so Streamlit's selected theme styles them."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=30, t=50, b=40),
    )
    return fig
