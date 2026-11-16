"""
Dataset Adapter Module.
Provides a unified, non-invasive interface to load both the primary Elliptic Bitcoin benchmark
and secondary portability datasets (e.g. Bitcoin-OTC) without modifying Elliptic code paths.

Design Principles:
- Additive only: Elliptic functions and data paths remain 100% untouched.
- Leakage-free: Features and message-passing edges for stage k are built strictly
  from interactions occurring prior to cutoff T_k (t <= T_k).
- Forward-looking labels: Grounded in ratings occurring strictly in the forward
  window (T_k, T_{k+1}].
- Label Declaration: DEFINED BY STUDENT, not a ground-truth fraud label.
- Unknown nodes: Nodes unrated in the label window receive y = -1 and labeled_mask = False;
  they participate in graph convolution / message passing but are masked out from loss and metrics.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DatasetBundle:
    """
    Standardized container for dataset artifacts returned by load_dataset().
    """
    name: str                                # Dataset identifier ('elliptic', 'bitcoin_otc')
    num_features: int                        # Number of node feature channels (in_channels)
    num_classes: int                         # Output target dimension (1 for binary classification)
    train_graphs: List[Data]                 # Training graph sequence / split
    val_graphs: List[Data]                   # Validation graph sequence / split
    test_graphs: List[Data]                  # Test graph sequence / split
    pos_weight: float                        # Training class imbalance ratio (N_negative / N_positive)
    has_temporal_steps: bool                 # True if dynamic/temporal; False if static
    split_protocol: str                      # Stated protocol description
    label_rule_notice: str                   # Declaration of labeling authority / rule
    metadata: Dict[str, Any]                 # Detailed node, edge, and class distribution metadata


def _load_elliptic_bundle() -> DatasetBundle:
    """
    Loads existing Elliptic processed temporal graphs without altering any existing file.
    Preserves exact 1..31 train, 32..34 val, and 35..49 test temporal partitions.
    """
    graphs_path = PROJECT_ROOT / "data" / "processed" / "elliptic_temporal_graphs.pt"
    if not graphs_path.exists():
        raise FileNotFoundError(f"Elliptic processed graphs missing at: {graphs_path}")

    graphs = torch.load(graphs_path, weights_only=False, map_location="cpu")

    def get_ts(g: Any) -> int:
        return int(g.timestep.item()) if hasattr(g.timestep, "item") else int(g.timestep)

    train_graphs = [g for g in graphs if get_ts(g) in range(1, 32)]
    val_graphs   = [g for g in graphs if get_ts(g) in range(32, 35)]
    test_graphs  = [g for g in graphs if get_ts(g) in range(35, 50)]

    n_pos = sum(int((g.y[g.labeled_mask] == 1).sum().item()) for g in train_graphs)
    n_neg = sum(int((g.y[g.labeled_mask] == 0).sum().item()) for g in train_graphs)
    pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    in_channels = int(train_graphs[0].x.size(1)) if train_graphs else 165

    return DatasetBundle(
        name="elliptic",
        num_features=in_channels,
        num_classes=1,
        train_graphs=train_graphs,
        val_graphs=val_graphs,
        test_graphs=test_graphs,
        pos_weight=pos_weight,
        has_temporal_steps=True,
        split_protocol="temporal_strict (1-31 train, 32-34 val, 35-49 test)",
        label_rule_notice="Elliptic benchmark ground-truth labels (1=illicit, 2=licit, unknown=-1)",
        metadata={
            "total_graphs": len(graphs),
            "train_graphs_count": len(train_graphs),
            "val_graphs_count": len(val_graphs),
            "test_graphs_count": len(test_graphs),
            "num_features": in_channels,
            "train_pos_weight": pos_weight,
        }
    )


def _load_bitcoin_otc_bundle(force_reload: bool = False) -> DatasetBundle:
    """
    Loads and processes Bitcoin-OTC into temporal PyG Data objects with zero label leakage.

    Protocol Specifications:
      - Cutoffs T1, T2, T3 at 60%, 80%, 90% edge-timestamp quantiles.
      - Rolling design:
          * train:      features & edges from t <= T1; labels from (T1, T2]
          * validation: features & edges from t <= T2; labels from (T2, T3]
          * test:       features & edges from t <= T3; labels from (T3, T_max]
      - Features (8 channels) only from past window (t <= T_k):
          1. in_degree
          2. out_degree
          3. in_rating_mean
          4. in_rating_sum
          5. in_rating_std
          6. out_rating_mean
          7. unique_raters
          8. account_age_days
      - Labels (DEFINED BY STUDENT, not a ground-truth fraud label):
          * Primary: Illicit (1) if net received rating in label window < 0; else Licit (0).
          * Sensitivity check: Illicit (1) if net < 0 AND min received rating <= -5; else Licit (0).
          * Unknown (-1): Nodes receiving 0 ratings in label window; excluded from loss/metrics.
    """
    processed_dir = PROJECT_ROOT / "data" / "processed" / "bitcoin_otc"
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / "processed_bundle.pt"

    if cache_path.exists() and not force_reload:
        return torch.load(cache_path, weights_only=False, map_location="cpu")

    raw_csv = PROJECT_ROOT / "data" / "external" / "bitcoin_otc" / "soc-sign-bitcoinotc.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(f"Raw Bitcoin-OTC CSV not found at: {raw_csv}")

    df = pd.read_csv(raw_csv, header=None, names=["source", "target", "rating", "time"])
    df = df.sort_values("time").reset_index(drop=True)

    all_nodes = sorted(list(set(df["source"]).union(set(df["target"]))))
    node_to_idx = {nid: i for i, nid in enumerate(all_nodes)}
    num_nodes = len(all_nodes)

    # Cutoffs at 60%, 80%, 90% quantiles
    T1 = float(df["time"].quantile(0.60))
    T2 = float(df["time"].quantile(0.80))
    T3 = float(df["time"].quantile(0.90))
    T_max = float(df["time"].max()) + 1.0

    windows = [
        ("train", T1, T2),
        ("val", T2, T3),
        ("test", T3, T_max),
    ]

    bundle_graphs = []
    split_info = {}

    for split_name, t_cutoff, t_label_end in windows:
        # 1. Past historical interactions strictly up to t_cutoff
        hist_edges = df[df["time"] <= t_cutoff].copy()

        # Leakage Assertion: assert no feature edge has time > t_cutoff
        assert (hist_edges["time"] > t_cutoff).sum() == 0, (
            f"LEAKAGE DETECTED in {split_name}: feature edges contain timestamps > {t_cutoff}"
        )

        # 2. Forward label interactions strictly in (t_cutoff, t_label_end]
        label_edges = df[(df["time"] > t_cutoff) & (df["time"] <= t_label_end)].copy()

        # 3. Compute 8 past features strictly from hist_edges
        feat_df = pd.DataFrame(index=all_nodes)
        
        in_deg = hist_edges.groupby("target")["rating"].count()
        in_sum = hist_edges.groupby("target")["rating"].sum()
        in_mean = hist_edges.groupby("target")["rating"].mean()
        in_std = hist_edges.groupby("target")["rating"].std().fillna(0.0)
        unique_raters = hist_edges.groupby("target")["source"].nunique()

        out_deg = hist_edges.groupby("source")["rating"].count()
        out_mean = hist_edges.groupby("source")["rating"].mean()

        first_in = hist_edges.groupby("target")["time"].min()
        first_out = hist_edges.groupby("source")["time"].min()
        first_activity = pd.concat([first_in, first_out]).groupby(level=0).min()
        account_age_days = (t_cutoff - first_activity) / 86400.0

        feat_df["in_degree"] = in_deg
        feat_df["out_degree"] = out_deg
        feat_df["in_rating_mean"] = in_mean
        feat_df["in_rating_sum"] = in_sum
        feat_df["in_rating_std"] = in_std
        feat_df["out_rating_mean"] = out_mean
        feat_df["unique_raters"] = unique_raters
        feat_df["account_age_days"] = account_age_days
        feat_df = feat_df.fillna(0.0)

        x_tensor = torch.tensor(feat_df.values, dtype=torch.float32)

        # 4. Compute labels strictly from label_edges (DEFINED BY STUDENT)
        # Primary definition: net rating received < 0 -> Illicit (1), else Licit (0)
        # Stricter sensitivity check: net < 0 AND at least one rating <= -5 -> Illicit (1)
        y_array = np.full(num_nodes, -1, dtype=np.int64)
        y_strict_array = np.full(num_nodes, -1, dtype=np.int64)
        labeled_mask_array = np.zeros(num_nodes, dtype=bool)

        target_ratings = label_edges.groupby("target")["rating"].sum()
        target_min_rating = label_edges.groupby("target")["rating"].min()

        for target_id, rating_sum in target_ratings.items():
            if target_id in node_to_idx:
                idx = node_to_idx[target_id]
                is_illicit_primary = (rating_sum < 0)
                is_illicit_strict = (rating_sum < 0) and (target_min_rating[target_id] <= -5)

                y_array[idx] = 1 if is_illicit_primary else 0
                y_strict_array[idx] = 1 if is_illicit_strict else 0
                labeled_mask_array[idx] = True

        y_tensor = torch.tensor(y_array, dtype=torch.long)
        y_strict_tensor = torch.tensor(y_strict_array, dtype=torch.long)
        labeled_mask_tensor = torch.tensor(labeled_mask_array, dtype=torch.bool)

        # 5. Message-passing topology strictly from historical edges (t <= t_cutoff)
        src_indices = [node_to_idx[s] for s in hist_edges["source"] if s in node_to_idx]
        dst_indices = [node_to_idx[t] for t in hist_edges["target"] if t in node_to_idx]
        edge_index_tensor = torch.tensor([src_indices, dst_indices], dtype=torch.long)

        data = Data(
            x=x_tensor,
            edge_index=edge_index_tensor,
            y=y_tensor,
            labeled_mask=labeled_mask_tensor,
        )
        data.y_strict = y_strict_tensor
        data.tx_id = torch.tensor(all_nodes, dtype=torch.long)
        data.global_node_index = torch.arange(num_nodes, dtype=torch.long)
        data.timestep = t_cutoff
        data.split_name = split_name

        bundle_graphs.append(data)
        split_info[split_name] = {
            "feature_cutoff_T": t_cutoff,
            "label_window": [t_cutoff, t_label_end],
            "feature_edges": len(hist_edges),
            "label_edges": len(label_edges),
            "labeled_nodes": int(labeled_mask_tensor.sum().item()),
            "primary_illicit_nodes": int((y_tensor[labeled_mask_tensor] == 1).sum().item()),
            "primary_licit_nodes": int((y_tensor[labeled_mask_tensor] == 0).sum().item()),
            "strict_illicit_nodes": int((y_strict_tensor[labeled_mask_tensor] == 1).sum().item()),
            "strict_licit_nodes": int((y_strict_tensor[labeled_mask_tensor] == 0).sum().item()),
            "unknown_nodes": int((~labeled_mask_tensor).sum().item()),
        }

    train_g = [bundle_graphs[0]]
    val_g   = [bundle_graphs[1]]
    test_g  = [bundle_graphs[2]]

    n_pos = split_info["train"]["primary_illicit_nodes"]
    n_neg = split_info["train"]["primary_licit_nodes"]
    pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    feature_names = [
        "in_degree", "out_degree", "in_rating_mean", "in_rating_sum",
        "in_rating_std", "out_rating_mean", "unique_raters", "account_age_days"
    ]

    bundle = DatasetBundle(
        name="bitcoin_otc",
        num_features=8,
        num_classes=1,
        train_graphs=train_g,
        val_graphs=val_g,
        test_graphs=test_g,
        pos_weight=pos_weight,
        has_temporal_steps=True,
        split_protocol="protocol differs from Elliptic: 3 temporal windows with student-defined cutoffs (60/80/90%)",
        label_rule_notice="DEFINED BY STUDENT, not a ground-truth fraud label: Illicit (1) if net received rating in forward window < 0; else Licit (0); Unknown (-1) if unrated in window.",
        metadata={
            "total_nodes": num_nodes,
            "total_raw_edges": len(df),
            "num_features": 8,
            "feature_names": feature_names,
            "split_info": split_info,
            "train_pos_weight": pos_weight,
            "sensitivity_rule": "Strict definition: net rating < 0 AND at least one rating <= -5",
        }
    )

    torch.save(bundle, cache_path)
    return bundle


def load_dataset(name: str = "elliptic", **kwargs) -> DatasetBundle:
    """
    Unified entry point for loading graph datasets.
    Defaults strictly to 'elliptic' without modifying any existing Elliptic code.
    """
    norm_name = str(name).strip().lower()
    if norm_name == "elliptic":
        return _load_elliptic_bundle()
    elif norm_name in {"bitcoin_otc", "bitcoinotc"}:
        return _load_bitcoin_otc_bundle(**kwargs)
    else:
        raise ValueError(
            f"Unsupported dataset: '{name}'. Supported options are 'elliptic' (default) and 'bitcoin_otc'."
        )
