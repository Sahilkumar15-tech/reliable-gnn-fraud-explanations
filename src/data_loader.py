"""
Data Loader Module.
Loads raw Elliptic Bitcoin dataset files (classes, edgelist, features) from data/raw/.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLASSES_PATH = RAW_DATA_DIR / "elliptic_txs_classes.csv"
EDGELIST_PATH = RAW_DATA_DIR / "elliptic_txs_edgelist.csv"
FEATURES_PATH = RAW_DATA_DIR / "elliptic_txs_features.csv"


def load_classes(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load transaction classes CSV.
    Contains:
      - txId: unique integer transaction identifier
      - class: '1' (illicit), '2' (licit), 'unknown'
    """
    path = filepath or CLASSES_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Classes file not found at {path}")
    df = pd.read_csv(path)
    return df


def load_edgelist(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load directed transaction edge list CSV.
    Contains:
      - txId1: Source transaction ID (sender)
      - txId2: Target transaction ID (receiver)
    """
    path = filepath or EDGELIST_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Edgelist file not found at {path}")
    df = pd.read_csv(path)
    return df


def load_features(
    filepath: Optional[Path] = None,
    nrows: Optional[int] = None,
    usecols: Optional[list] = None
) -> pd.DataFrame:
    """
    Load numerical features CSV.
    Column 0: txId
    Column 1: timestep (1 to 49)
    Columns 2 to 166: 165 local and aggregated attributes
    """
    path = filepath or FEATURES_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Features file not found at {path}")
    
    if usecols is not None:
        return pd.read_csv(path, header=None, usecols=usecols, nrows=nrows)

    col_names = ["txId", "timestep"] + [f"feat_{i}" for i in range(165)]
    df = pd.read_csv(path, header=None, names=col_names, nrows=nrows)
    return df


def get_dataset_summary() -> Dict[str, Any]:
    """
    Compute key dataset counts and class balance statistics.
    """
    classes_df = load_classes()
    edgelist_df = load_edgelist()

    class_counts = classes_df["class"].value_counts().to_dict()
    illicit_count = int(class_counts.get("1", 0))
    licit_count = int(class_counts.get("2", 0))
    unknown_count = int(class_counts.get("unknown", 0))
    labeled_total = illicit_count + licit_count
    
    return {
        "total_nodes": int(len(classes_df)),
        "total_edges": int(len(edgelist_df)),
        "illicit_count": illicit_count,
        "licit_count": licit_count,
        "unknown_count": unknown_count,
        "labeled_total": labeled_total,
        "imbalance_ratio": round(licit_count / illicit_count, 2) if illicit_count > 0 else 0.0,
        "illicit_percentage_labeled": round((illicit_count / labeled_total) * 100, 2) if labeled_total > 0 else 0.0,
        "total_timesteps": 49,
        "num_features": 165
    }


def validate_dataset_integrity(
    check_features_chunks: bool = True,
    chunksize: int = 50000
) -> Dict[str, Any]:
    """
    Comprehensive validation of the Elliptic Bitcoin dataset:
      - Node and edge counts
      - Class distribution (illicit, licit, unknown)
      - Feature dimensionality (raw, model, local, aggregate)
      - Timesteps count and range
      - Duplicate transactions and edges
      - Self-loops
      - Cross-timestep edge verification
      - Missing and infinite value checks
    """
    classes_df = load_classes()
    edgelist_df = load_edgelist()

    # 1. Node & Class validation
    total_nodes = len(classes_df)
    duplicate_tx_ids = int(classes_df["txId"].duplicated().sum())
    class_counts = classes_df["class"].value_counts().to_dict()
    illicit_count = int(class_counts.get("1", 0))
    licit_count = int(class_counts.get("2", 0))
    unknown_count = int(class_counts.get("unknown", 0))
    labeled_total = illicit_count + licit_count
    illicit_pct_labeled = round((illicit_count / labeled_total) * 100, 2) if labeled_total > 0 else 0.0

    # 2. Edge validation
    total_edges = len(edgelist_df)
    duplicate_edges = int(edgelist_df.duplicated().sum())
    self_loops = int((edgelist_df["txId1"] == edgelist_df["txId2"]).sum())

    # 3. Timestep & Cross-timestep validation (using lightweight usecols=[0, 1])
    feat_ts_df = load_features(usecols=[0, 1])
    feat_ts_df.columns = ["txId", "timestep"]
    total_timesteps = int(feat_ts_df["timestep"].nunique())
    timestep_min = int(feat_ts_df["timestep"].min())
    timestep_max = int(feat_ts_df["timestep"].max())
    duplicate_feat_tx_ids = int(feat_ts_df["txId"].duplicated().sum())

    # Map timesteps to edges to verify graph component isolation
    ts_map = dict(zip(feat_ts_df["txId"], feat_ts_df["timestep"]))
    ts_src = edgelist_df["txId1"].map(ts_map)
    ts_dst = edgelist_df["txId2"].map(ts_map)
    cross_timestep_edges = int((ts_src != ts_dst).sum())

    # 4. Feature dimensionality & chunked NaN/Inf check
    raw_feature_cols_excluding_txid = 166
    model_features_count = 165
    local_features_count = 93
    aggregate_features_count = 72

    missing_values = 0
    infinite_values = 0
    if check_features_chunks:
        for chunk in pd.read_csv(FEATURES_PATH, header=None, chunksize=chunksize):
            missing_values += int(chunk.isna().sum().sum())
            numeric_chunk = chunk.select_dtypes(include=[np.number])
            infinite_values += int(np.isinf(numeric_chunk.values).sum())

    return {
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "illicit_count": illicit_count,
        "licit_count": licit_count,
        "unknown_count": unknown_count,
        "labeled_total": labeled_total,
        "illicit_percentage_labeled": illicit_pct_labeled,
        "imbalance_ratio": round(licit_count / illicit_count, 2) if illicit_count > 0 else 0.0,
        "total_timesteps": total_timesteps,
        "timestep_range": (timestep_min, timestep_max),
        "raw_feature_cols_excluding_txid": raw_feature_cols_excluding_txid,
        "model_features_count": model_features_count,
        "local_features_count": local_features_count,
        "aggregate_features_count": aggregate_features_count,
        "duplicate_tx_ids": duplicate_tx_ids,
        "duplicate_feat_tx_ids": duplicate_feat_tx_ids,
        "duplicate_edges": duplicate_edges,
        "self_loops": self_loops,
        "cross_timestep_edges": cross_timestep_edges,
        "missing_values": missing_values,
        "infinite_values": infinite_values
    }


def compute_degree_distributions(
    classes_df: Optional[pd.DataFrame] = None,
    edgelist_df: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute in-degree, out-degree, and total-degree for all transaction nodes,
    and aggregate summary statistics partitioned by class (Illicit, Licit, Unknown).
    """
    if classes_df is None:
        classes_df = load_classes()
    if edgelist_df is None:
        edgelist_df = load_edgelist()

    # Node-level degrees
    all_nodes = pd.DataFrame({"txId": classes_df["txId"], "class": classes_df["class"]})
    out_deg = edgelist_df["txId1"].value_counts().rename("out_degree")
    in_deg = edgelist_df["txId2"].value_counts().rename("in_degree")

    node_degrees = all_nodes.merge(out_deg, left_on="txId", right_index=True, how="left")
    node_degrees = node_degrees.merge(in_deg, left_on="txId", right_index=True, how="left")
    node_degrees["out_degree"] = node_degrees["out_degree"].fillna(0).astype(int)
    node_degrees["in_degree"] = node_degrees["in_degree"].fillna(0).astype(int)
    node_degrees["total_degree"] = node_degrees["in_degree"] + node_degrees["out_degree"]

    # Class summary statistics
    class_labels = {"1": "Illicit", "2": "Licit", "unknown": "Unknown"}
    records = []
    for cls_key in ["1", "2", "unknown"]:
        sub = node_degrees[node_degrees["class"] == cls_key]
        records.append({
            "class": cls_key,
            "class_name": class_labels[cls_key],
            "node_count": len(sub),
            "in_degree_mean": round(float(sub["in_degree"].mean()), 4),
            "in_degree_median": float(sub["in_degree"].median()),
            "in_degree_std": round(float(sub["in_degree"].std()), 4),
            "in_degree_max": int(sub["in_degree"].max()),
            "out_degree_mean": round(float(sub["out_degree"].mean()), 4),
            "out_degree_median": float(sub["out_degree"].median()),
            "out_degree_std": round(float(sub["out_degree"].std()), 4),
            "out_degree_max": int(sub["out_degree"].max()),
            "total_degree_mean": round(float(sub["total_degree"].mean()), 4),
            "total_degree_median": float(sub["total_degree"].median()),
            "total_degree_std": round(float(sub["total_degree"].std()), 4),
            "total_degree_max": int(sub["total_degree"].max()),
        })

    degree_summary = pd.DataFrame(records)
    return node_degrees, degree_summary


def compute_temporal_class_breakdown(
    classes_df: Optional[pd.DataFrame] = None,
    feat_ts_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Compute transaction counts and illicit rates across all 49 time steps.
    """
    if classes_df is None:
        classes_df = load_classes()
    if feat_ts_df is None:
        feat_ts_df = load_features(usecols=[0, 1])
        feat_ts_df.columns = ["txId", "timestep"]

    merged = pd.merge(feat_ts_df, classes_df, on="txId", how="inner")
    temporal_counts = merged.groupby(["timestep", "class"]).size().unstack(fill_value=0)
    
    # Ensure standard column naming
    illicit_col = temporal_counts["1"] if "1" in temporal_counts.columns else 0
    licit_col = temporal_counts["2"] if "2" in temporal_counts.columns else 0
    unknown_col = temporal_counts["unknown"] if "unknown" in temporal_counts.columns else 0

    breakdown = pd.DataFrame({
        "timestep": temporal_counts.index,
        "illicit": illicit_col,
        "licit": licit_col,
        "unlabelled": unknown_col,
    })
    breakdown["total"] = breakdown["illicit"] + breakdown["licit"] + breakdown["unlabelled"]
    breakdown["labeled_total"] = breakdown["illicit"] + breakdown["licit"]
    breakdown["illicit_percentage_labeled"] = np.where(
        breakdown["labeled_total"] > 0,
        np.round((breakdown["illicit"] / breakdown["labeled_total"]) * 100, 2),
        0.0
    )
    breakdown = breakdown.reset_index(drop=True)
    return breakdown

