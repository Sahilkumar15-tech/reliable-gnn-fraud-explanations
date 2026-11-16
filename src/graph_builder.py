"""
Graph Builder Module.
Constructs full PyTorch Geometric graph, 49 discrete temporal graphs, and strict temporal masks.
Implements memory-efficient data loading, deterministic node ID mapping, and invariant validation.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Set, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

import torch
from torch_geometric.data import Data

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASSES_CSV,
    EDGELIST_CSV,
    FEATURES_CSV,
    DATA_PROCESSED_DIR,
    OUTPUTS_DIR,
    LABEL_MAPPING,
    TRAIN_TIMESTEPS,
    TEST_TIMESTEPS,
    ROLLING_VALIDATION_FOLDS,
    LOCAL_FEATURE_INDICES,
    AGGREGATE_FEATURE_INDICES
)

# Target Processed Output Paths
NODE_ID_MAPPING_CSV = DATA_PROCESSED_DIR / "node_id_mapping.csv"
TEMPORAL_MASKS_PT = DATA_PROCESSED_DIR / "temporal_masks.pt"
ELLIPTIC_FULL_GRAPH_PT = DATA_PROCESSED_DIR / "elliptic_full_graph.pt"
ELLIPTIC_TEMPORAL_GRAPHS_PT = DATA_PROCESSED_DIR / "elliptic_temporal_graphs.pt"
GRAPH_METADATA_JSON = DATA_PROCESSED_DIR / "graph_metadata.json"
GRAPH_CONSTRUCTION_SUMMARY_CSV = OUTPUTS_DIR / "metrics" / "graph_construction_summary.csv"
SAMPLE_SUBGRAPH_PNG = OUTPUTS_DIR / "plots" / "sample_transaction_subgraph.png"


def load_raw_features_single_pass(
    features_path: Union[str, Path] = FEATURES_CSV
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load 690 MB features file efficiently in a single pass without redundant reloading.
    Column 0: txId (int64)
    Column 1: timestep (int64)
    Columns 2..166: 165 model features (float32)

    Returns:
        tx_ids (np.ndarray): shape [203769], dtype int64
        timesteps (np.ndarray): shape [203769], dtype int64
        x (np.ndarray): shape [203769, 165], dtype float32
    """
    path = Path(features_path)
    if not path.exists():
        raise FileNotFoundError(f"Features file not found at {path}")

    # Build typed column spec to minimize memory overhead
    dtype_dict = {0: np.int64, 1: np.int64}
    for i in range(2, 167):
        dtype_dict[i] = np.float32

    # Load via pandas with exact dtypes
    df = pd.read_csv(path, header=None, dtype=dtype_dict)
    if df.shape[0] != 203769 or df.shape[1] != 167:
        raise ValueError(f"Unexpected features shape: {df.shape}, expected (203769, 167)")

    tx_ids = df[0].values.astype(np.int64)
    timesteps = df[1].values.astype(np.int64)
    x = df.iloc[:, 2:167].to_numpy(dtype=np.float32)

    return tx_ids, timesteps, x


def build_deterministic_node_mapping(
    tx_ids: np.ndarray,
    timesteps: np.ndarray,
    classes_path: Union[str, Path] = CLASSES_CSV
) -> Tuple[pd.DataFrame, Dict[int, int], np.ndarray]:
    """
    Create a 0-indexed deterministic mapping from txId to node_index (0..203,768).
    Preserves all 203,769 transactions and merges encoded class labels.

    Returns:
        mapping_df (pd.DataFrame): columns [node_index, txId, timestep, label]
        tx_to_idx (dict): mapping from txId to integer node index
        y (np.ndarray): label array [203769], -1=unknown, 0=licit, 1=illicit
    """
    cls_df = pd.read_csv(classes_path)
    label_map = {"1": 1, "2": 0, "unknown": -1}
    cls_df["label"] = cls_df["class"].map(label_map).fillna(-1).astype(np.int64)
    cls_label_lookup = dict(zip(cls_df["txId"].values, cls_df["label"].values))

    # Node indices correspond to row order in feature file (0..203768)
    n_nodes = len(tx_ids)
    node_indices = np.arange(n_nodes, dtype=np.int64)
    tx_to_idx = {int(tx_id): int(idx) for idx, tx_id in enumerate(tx_ids)}

    y = np.array([cls_label_lookup.get(tx_id, -1) for tx_id in tx_ids], dtype=np.int64)

    mapping_df = pd.DataFrame({
        "node_index": node_indices,
        "txId": tx_ids,
        "timestep": timesteps,
        "label": y
    })

    return mapping_df, tx_to_idx, y


def build_edge_index(
    edgelist_path: Union[str, Path],
    tx_to_idx: Dict[int, int],
    timesteps: np.ndarray
) -> torch.Tensor:
    """
    Convert directed edge list into PyG edge_index [2, 234355] with dtype torch.long.
    Validates edge endpoints and confirms zero cross-timestep edges.
    """
    path = Path(edgelist_path)
    if not path.exists():
        raise FileNotFoundError(f"Edgelist file not found at {path}")

    edges_df = pd.read_csv(path)
    if len(edges_df) != 234355:
        raise ValueError(f"Expected 234355 edges, found {len(edges_df)}")

    # Map transaction IDs to integer node indices
    u_ids = edges_df["txId1"].values
    v_ids = edges_df["txId2"].values

    src_nodes = [tx_to_idx[u] for u in u_ids]
    dst_nodes = [tx_to_idx[v] for v in v_ids]

    src_arr = np.array(src_nodes, dtype=np.int64)
    dst_arr = np.array(dst_nodes, dtype=np.int64)

    # Validate no cross-timestep edges
    src_ts = timesteps[src_arr]
    dst_ts = timesteps[dst_arr]
    cross_ts_count = int(np.sum(src_ts != dst_ts))
    if cross_ts_count != 0:
        raise ValueError(f"Found {cross_ts_count} cross-timestep edges; expected 0.")

    # Validate no self-loops
    self_loops = int(np.sum(src_arr == dst_arr))
    if self_loops != 0:
        raise ValueError(f"Found {self_loops} self-loops; expected 0.")

    edge_index = torch.tensor(np.vstack([src_arr, dst_arr]), dtype=torch.long)
    return edge_index


def generate_temporal_masks(
    y: torch.Tensor,
    timesteps: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    Generate strict temporal and rolling-validation masks.
    Guarantees:
      - Unknown nodes (y == -1) excluded from all supervised masks
      - development_mask (timesteps 1..34) and test_mask (timesteps 35..49) are disjoint
      - Rolling folds strictly partition labeled development nodes without future contamination
    """
    labeled_mask = (y == 0) | (y == 1)
    unknown_mask = (y == -1)

    # Train/Test Temporal Split
    dev_ts = torch.tensor(TRAIN_TIMESTEPS, dtype=torch.long)
    test_ts = torch.tensor(TEST_TIMESTEPS, dtype=torch.long)

    development_mask = labeled_mask & torch.isin(timesteps, dev_ts)
    test_mask = labeled_mask & torch.isin(timesteps, test_ts)

    # Assert non-overlapping
    assert (development_mask & test_mask).sum().item() == 0, "Development and test masks overlap!"
    assert (development_mask.sum() + test_mask.sum()).item() == labeled_mask.sum().item(), (
        "Sum of development and test masks must equal labeled_mask sum!"
    )

    # Rolling Validation Folds
    rolling_masks = {}
    for i, fold in enumerate(ROLLING_VALIDATION_FOLDS, start=1):
        f_train_ts = torch.tensor(fold["train"], dtype=torch.long)
        f_val_ts = torch.tensor(fold["val"], dtype=torch.long)

        train_mask = labeled_mask & torch.isin(timesteps, f_train_ts)
        val_mask = labeled_mask & torch.isin(timesteps, f_val_ts)

        # Invariants for rolling folds
        assert (train_mask & val_mask).sum().item() == 0, f"Fold {i} train and val masks overlap!"
        assert (train_mask & test_mask).sum().item() == 0, f"Fold {i} train contains test nodes!"
        assert (val_mask & test_mask).sum().item() == 0, f"Fold {i} val contains test nodes!"

        rolling_masks[f"fold{i}_train_mask"] = train_mask
        rolling_masks[f"fold{i}_val_mask"] = val_mask

    all_masks = {
        "labeled_mask": labeled_mask,
        "unknown_mask": unknown_mask,
        "development_mask": development_mask,
        "test_mask": test_mask,
        **rolling_masks
    }

    return all_masks


def decompose_temporal_graphs(
    full_data: Data
) -> List[Data]:
    """
    Decompose the full graph into 49 independent temporal PyG Data objects.
    Each object contains:
      - x: [N_t, 165] (float32)
      - edge_index: [2, E_t] (long, local indices)
      - y: [N_t] (long)
      - tx_id: [N_t] (long, global transaction IDs)
      - timestep: int
      - labeled_mask: [N_t] (bool)
      - global_node_index: [N_t] (long, maps local node index -> global index)
    """
    temporal_graphs = []
    total_nodes = full_data.num_nodes
    src_all = full_data.edge_index[0]
    dst_all = full_data.edge_index[1]

    sum_nodes = 0
    sum_edges = 0

    for t in range(1, 50):
        # Global node indices for timestep t
        node_mask_t = (full_data.timestep == t)
        global_indices_t = torch.nonzero(node_mask_t, as_tuple=False).squeeze(-1)
        n_t = len(global_indices_t)
        sum_nodes += n_t

        # Create mapping: global node index -> local index (0..n_t-1)
        local_lookup = {global_idx.item(): local_idx for local_idx, global_idx in enumerate(global_indices_t)}

        # Edge mask: both endpoints in timestep t
        edge_mask_t = (full_data.timestep[src_all] == t)
        t_src = src_all[edge_mask_t].numpy()
        t_dst = dst_all[edge_mask_t].numpy()

        local_src = [local_lookup[u] for u in t_src]
        local_dst = [local_lookup[v] for v in t_dst]
        edge_index_t = torch.tensor([local_src, local_dst], dtype=torch.long)
        sum_edges += edge_index_t.shape[1]

        # Build local Data object
        g_t = Data(
            x=full_data.x[global_indices_t].clone(),
            edge_index=edge_index_t,
            y=full_data.y[global_indices_t].clone(),
            tx_id=full_data.tx_id[global_indices_t].clone(),
            timestep=t,
            labeled_mask=full_data.labeled_mask[global_indices_t].clone(),
            global_node_index=global_indices_t.clone()
        )
        temporal_graphs.append(g_t)

    assert sum_nodes == 203769, f"Sum of temporal nodes {sum_nodes} != 203769"
    assert sum_edges == 234355, f"Sum of temporal edges {sum_edges} != 234355"

    return temporal_graphs


def validate_graph_invariants(
    full_data: Data,
    masks: Dict[str, torch.Tensor],
    temporal_graphs: List[Data]
) -> Dict[str, Any]:
    """
    Validate all 16 required dataset and graph construction facts.
    """
    n_nodes = full_data.num_nodes
    n_edges = full_data.num_edges
    num_features = full_data.x.shape[1]
    
    illicit_count = int((full_data.y == 1).sum().item())
    licit_count = int((full_data.y == 0).sum().item())
    unknown_count = int((full_data.y == -1).sum().item())
    labeled_count = illicit_count + licit_count

    dev_mask = masks["development_mask"]
    test_mask = masks["test_mask"]

    dev_labeled = int(dev_mask.sum().item())
    dev_illicit = int(((full_data.y == 1) & dev_mask).sum().item())
    dev_licit = int(((full_data.y == 0) & dev_mask).sum().item())

    test_labeled = int(test_mask.sum().item())
    test_illicit = int(((full_data.y == 1) & test_mask).sum().item())
    test_licit = int(((full_data.y == 0) & test_mask).sum().item())

    # Check endpoints, duplicates, self-loops, and cross-timestep edges
    src = full_data.edge_index[0].numpy()
    dst = full_data.edge_index[1].numpy()
    missing_endpoints = int(np.sum((src < 0) | (src >= n_nodes) | (dst < 0) | (dst >= n_nodes)))
    
    edge_pairs = pd.DataFrame({"src": src, "dst": dst})
    duplicate_edges = int(edge_pairs.duplicated().sum())
    self_loops = int(np.sum(src == dst))

    ts_src = full_data.timestep[src].numpy()
    ts_dst = full_data.timestep[dst].numpy()
    cross_ts_edges = int(np.sum(ts_src != ts_dst))

    # Feature checks: missing / infinite
    x_nan = int(torch.isnan(full_data.x).sum().item())
    x_inf = int(torch.isinf(full_data.x).sum().item())

    # Duplicate txIds
    unique_txids = len(np.unique(full_data.tx_id.numpy()))
    duplicate_txids = n_nodes - unique_txids

    # Assertions
    assert n_nodes == 203769, f"Node count mismatch: {n_nodes} != 203769"
    assert n_edges == 234355, f"Edge count mismatch: {n_edges} != 234355"
    assert num_features == 165, f"Feature count mismatch: {num_features} != 165"
    assert len(LOCAL_FEATURE_INDICES) == 93, "Local features != 93"
    assert len(AGGREGATE_FEATURE_INDICES) == 72, "Aggregated features != 72"
    assert len(temporal_graphs) == 49, f"Temporal graphs count mismatch: {len(temporal_graphs)} != 49"
    assert illicit_count == 4545, f"Illicit count mismatch: {illicit_count} != 4545"
    assert licit_count == 42019, f"Licit count mismatch: {licit_count} != 42019"
    assert unknown_count == 157205, f"Unknown count mismatch: {unknown_count} != 157205"
    assert labeled_count == 46564, f"Labeled count mismatch: {labeled_count} != 46564"
    assert cross_ts_edges == 0, f"Cross-timestep edges found: {cross_ts_edges}"
    assert missing_endpoints == 0, f"Missing edge endpoints: {missing_endpoints}"
    assert duplicate_txids == 0, f"Duplicate txIds: {duplicate_txids}"
    assert duplicate_edges == 0, f"Duplicate edges: {duplicate_edges}"
    assert self_loops == 0, f"Self-loops found: {self_loops}"
    assert x_nan == 0 and x_inf == 0, f"Invalid features found (NaN: {x_nan}, Inf: {x_inf})"

    # Split assertions
    assert dev_labeled == 29894, f"Dev labeled mismatch: {dev_labeled} != 29894"
    assert dev_illicit == 3462, f"Dev illicit mismatch: {dev_illicit} != 3462"
    assert dev_licit == 26432, f"Dev licit mismatch: {dev_licit} != 26432"

    assert test_labeled == 16670, f"Test labeled mismatch: {test_labeled} != 16670"
    assert test_illicit == 1083, f"Test illicit mismatch: {test_illicit} != 1083"
    assert test_licit == 15587, f"Test licit mismatch: {test_licit} != 15587"

    metadata = {
        "node_count": n_nodes,
        "edge_count": n_edges,
        "feature_count": num_features,
        "local_feature_count": len(LOCAL_FEATURE_INDICES),
        "aggregated_feature_count": len(AGGREGATE_FEATURE_INDICES),
        "timestep_count": len(temporal_graphs),
        "class_counts": {
            "illicit": illicit_count,
            "licit": licit_count,
            "unknown": unknown_count
        },
        "labeled_and_unknown_counts": {
            "labeled": labeled_count,
            "unknown": unknown_count
        },
        "development_and_test_counts": {
            "development_labeled": dev_labeled,
            "development_illicit": dev_illicit,
            "development_licit": dev_licit,
            "test_labeled": test_labeled,
            "test_illicit": test_illicit,
            "test_licit": test_licit
        },
        "cross_timestep_edge_count": cross_ts_edges,
        "duplicate_edge_count": duplicate_edges,
        "self_loop_count": self_loops,
        "feature_data_type": str(full_data.x.dtype),
        "edge_index_data_type": str(full_data.edge_index.dtype),
        "creation_timestamp": datetime.now(timezone.utc).isoformat(),
        "source_filenames": [
            "data/raw/elliptic_txs_classes.csv",
            "data/raw/elliptic_txs_edgelist.csv",
            "data/raw/elliptic_txs_features.csv"
        ]
    }
    return metadata


def build_and_save_all_graph_artifacts(
    save_dir: Union[str, Path] = DATA_PROCESSED_DIR
) -> Tuple[Data, List[Data], Dict[str, Any]]:
    """
    Orchestrate full Week 5 graph construction pipeline:
    1. Load raw data efficiently
    2. Build deterministic mapping and save node_id_mapping.csv
    3. Build directed edge_index
    4. Generate masks and save temporal_masks.pt
    5. Construct full Data object and save elliptic_full_graph.pt
    6. Decompose into 49 temporal graphs and save elliptic_temporal_graphs.pt
    7. Validate all invariants and save graph_metadata.json
    8. Generate graph_construction_summary.csv
    9. Plot sample transaction subgraph
    """
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "metrics").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "plots").mkdir(parents=True, exist_ok=True)

    print("Loading features in single pass (float32)...")
    tx_ids, timesteps, x_matrix = load_raw_features_single_pass()

    print("Building deterministic node mapping...")
    mapping_df, tx_to_idx, y_arr = build_deterministic_node_mapping(tx_ids, timesteps)
    mapping_df.to_csv(NODE_ID_MAPPING_CSV, index=False)
    print(f"Saved node ID mapping to {NODE_ID_MAPPING_CSV} ({len(mapping_df)} rows).")

    print("Constructing edge index...")
    edge_index = build_edge_index(EDGELIST_CSV, tx_to_idx, timesteps)

    # PyTorch Tensors
    x_tensor = torch.tensor(x_matrix, dtype=torch.float32)
    y_tensor = torch.tensor(y_arr, dtype=torch.long)
    tx_id_tensor = torch.tensor(tx_ids, dtype=torch.long)
    ts_tensor = torch.tensor(timesteps, dtype=torch.long)

    print("Generating temporal and rolling masks...")
    masks = generate_temporal_masks(y_tensor, ts_tensor)
    torch.save(masks, TEMPORAL_MASKS_PT)
    print(f"Saved temporal masks to {TEMPORAL_MASKS_PT}.")

    # Assemble Full PyG Data Object
    full_graph = Data(
        x=x_tensor,
        edge_index=edge_index,
        y=y_tensor,
        tx_id=tx_id_tensor,
        timestep=ts_tensor,
        labeled_mask=masks["labeled_mask"],
        unknown_mask=masks["unknown_mask"],
        development_mask=masks["development_mask"],
        test_mask=masks["test_mask"]
    )
    torch.save(full_graph, ELLIPTIC_FULL_GRAPH_PT)
    print(f"Saved full PyG graph to {ELLIPTIC_FULL_GRAPH_PT}.")

    print("Decomposing into 49 temporal subgraphs...")
    temporal_graphs = decompose_temporal_graphs(full_graph)
    torch.save(temporal_graphs, ELLIPTIC_TEMPORAL_GRAPHS_PT)
    print(f"Saved {len(temporal_graphs)} temporal graphs to {ELLIPTIC_TEMPORAL_GRAPHS_PT}.")

    print("Validating dataset invariants & saving metadata...")
    metadata = validate_graph_invariants(full_graph, masks, temporal_graphs)
    with open(GRAPH_METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved graph metadata to {GRAPH_METADATA_JSON}.")

    print("Generating graph construction summary CSV...")
    generate_graph_construction_summary(full_graph, masks, temporal_graphs)

    print("Generating sample transaction subgraph visualization...")
    plot_sample_transaction_subgraph()

    return full_graph, temporal_graphs, metadata


def generate_graph_construction_summary(
    full_graph: Data,
    masks: Dict[str, torch.Tensor],
    temporal_graphs: List[Data]
) -> pd.DataFrame:
    """
    Generate outputs/metrics/graph_construction_summary.csv containing rows for:
      - Full graph
      - Development graph
      - Final test graph
      - Each rolling-validation fold
      - Each of the 49 temporal graphs
    """
    records = []

    # 1. Full Graph
    n_nodes = full_graph.num_nodes
    n_edges = full_graph.num_edges
    illicit_total = int((full_graph.y == 1).sum().item())
    licit_total = int((full_graph.y == 0).sum().item())
    unknown_total = int((full_graph.y == -1).sum().item())
    labeled_total = illicit_total + licit_total

    records.append({
        "subset_name": "Full Graph",
        "timesteps": "1-49",
        "num_nodes": n_nodes,
        "num_edges": n_edges,
        "illicit_count": illicit_total,
        "licit_count": licit_total,
        "unknown_count": unknown_total,
        "labeled_count": labeled_total,
        "illicit_pct_labeled": round((illicit_total / labeled_total) * 100, 2)
    })

    # 2. Development Graph (Steps 1-34)
    dev_mask = masks["development_mask"]
    dev_nodes = int((full_graph.timestep <= 34).sum().item())
    dev_edges = sum(g.num_edges for g in temporal_graphs[:34])
    dev_illicit = int(((full_graph.y == 1) & dev_mask).sum().item())
    dev_licit = int(((full_graph.y == 0) & dev_mask).sum().item())
    dev_unknown = int(((full_graph.y == -1) & (full_graph.timestep <= 34)).sum().item())
    dev_labeled = dev_illicit + dev_licit

    records.append({
        "subset_name": "Development Graph",
        "timesteps": "1-34",
        "num_nodes": dev_nodes,
        "num_edges": dev_edges,
        "illicit_count": dev_illicit,
        "licit_count": dev_licit,
        "unknown_count": dev_unknown,
        "labeled_count": dev_labeled,
        "illicit_pct_labeled": round((dev_illicit / dev_labeled) * 100, 2)
    })

    # 3. Final Test Graph (Steps 35-49)
    test_mask = masks["test_mask"]
    test_nodes = int((full_graph.timestep >= 35).sum().item())
    test_edges = sum(g.num_edges for g in temporal_graphs[34:])
    test_illicit = int(((full_graph.y == 1) & test_mask).sum().item())
    test_licit = int(((full_graph.y == 0) & test_mask).sum().item())
    test_unknown = int(((full_graph.y == -1) & (full_graph.timestep >= 35)).sum().item())
    test_labeled = test_illicit + test_licit

    records.append({
        "subset_name": "Final Test Graph",
        "timesteps": "35-49",
        "num_nodes": test_nodes,
        "num_edges": test_edges,
        "illicit_count": test_illicit,
        "licit_count": test_licit,
        "unknown_count": test_unknown,
        "labeled_count": test_labeled,
        "illicit_pct_labeled": round((test_illicit / test_labeled) * 100, 2)
    })

    # 4. Rolling Folds
    for i, fold in enumerate(ROLLING_VALIDATION_FOLDS, start=1):
        tr_mask = masks[f"fold{i}_train_mask"]
        val_mask = masks[f"fold{i}_val_mask"]

        tr_illicit = int(((full_graph.y == 1) & tr_mask).sum().item())
        tr_licit = int(((full_graph.y == 0) & tr_mask).sum().item())
        tr_labeled = tr_illicit + tr_licit
        tr_edges = sum(temporal_graphs[t - 1].num_edges for t in fold["train"])
        tr_nodes = sum(temporal_graphs[t - 1].num_nodes for t in fold["train"])
        tr_unknown = tr_nodes - tr_labeled

        records.append({
            "subset_name": f"Fold {i} Train",
            "timesteps": f"{min(fold['train'])}-{max(fold['train'])}",
            "num_nodes": tr_nodes,
            "num_edges": tr_edges,
            "illicit_count": tr_illicit,
            "licit_count": tr_licit,
            "unknown_count": tr_unknown,
            "labeled_count": tr_labeled,
            "illicit_pct_labeled": round((tr_illicit / tr_labeled) * 100, 2) if tr_labeled > 0 else 0.0
        })

        val_illicit = int(((full_graph.y == 1) & val_mask).sum().item())
        val_licit = int(((full_graph.y == 0) & val_mask).sum().item())
        val_labeled = val_illicit + val_licit
        val_edges = sum(temporal_graphs[t - 1].num_edges for t in fold["val"])
        val_nodes = sum(temporal_graphs[t - 1].num_nodes for t in fold["val"])
        val_unknown = val_nodes - val_labeled

        records.append({
            "subset_name": f"Fold {i} Val",
            "timesteps": f"{min(fold['val'])}-{max(fold['val'])}",
            "num_nodes": val_nodes,
            "num_edges": val_edges,
            "illicit_count": val_illicit,
            "licit_count": val_licit,
            "unknown_count": val_unknown,
            "labeled_count": val_labeled,
            "illicit_pct_labeled": round((val_illicit / val_labeled) * 100, 2) if val_labeled > 0 else 0.0
        })

    # 5. Each of the 49 Temporal Graphs
    for g in temporal_graphs:
        t = g.timestep
        g_illicit = int((g.y == 1).sum().item())
        g_licit = int((g.y == 0).sum().item())
        g_unknown = int((g.y == -1).sum().item())
        g_labeled = g_illicit + g_licit

        records.append({
            "subset_name": f"Timestep {t:02d}",
            "timesteps": str(t),
            "num_nodes": g.num_nodes,
            "num_edges": g.num_edges,
            "illicit_count": g_illicit,
            "licit_count": g_licit,
            "unknown_count": g_unknown,
            "labeled_count": g_labeled,
            "illicit_pct_labeled": round((g_illicit / g_labeled) * 100, 2) if g_labeled > 0 else 0.0
        })

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(GRAPH_CONSTRUCTION_SUMMARY_CSV, index=False)
    print(f"Saved graph construction summary to {GRAPH_CONSTRUCTION_SUMMARY_CSV} ({len(summary_df)} rows).")
    return summary_df


def plot_sample_transaction_subgraph(
    output_path: Union[str, Path] = SAMPLE_SUBGRAPH_PNG
) -> None:
    """
    Generate outputs/plots/sample_transaction_subgraph.png
    Extracts a small 2-hop neighborhood around a real labeled illicit transaction.
    Visualizes directed payment flow using NetworkX and Matplotlib.
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    classes_df = pd.read_csv(CLASSES_CSV)
    edgelist_df = pd.read_csv(EDGELIST_CSV)

    # Pick an illicit transaction that has active connections
    illicit_ids = set(classes_df[classes_df["class"] == "1"]["txId"].values)
    edges_with_illicit = edgelist_df[
        edgelist_df["txId1"].isin(illicit_ids) | edgelist_df["txId2"].isin(illicit_ids)
    ]

    # Select the most connected illicit node in timestep 1
    center_tx_id = int(edges_with_illicit["txId1"].value_counts().index[0])

    # Extract small 1-2 hop neighborhood (max 25 nodes)
    subgraph_meta = extract_ego_subgraph(
        center_tx_id=center_tx_id,
        edgelist_df=edgelist_df,
        classes_df=classes_df,
        max_hops=2,
        max_nodes=20
    )

    G = nx.DiGraph()
    for node in subgraph_meta["nodes"]:
        G.add_node(
            node["id"],
            label_desc=node["label_desc"],
            color=node["color"],
            is_target=node["is_target"]
        )

    for u, v in subgraph_meta["edges"]:
        if u in G and v in G:
            G.add_edge(u, v)

    # Layout
    plt.figure(figsize=(10, 8), facecolor="#0F172A")
    ax = plt.gca()
    ax.set_facecolor("#0F172A")

    pos = nx.spring_layout(G, seed=42, k=0.8)

    # Node colors
    color_map = []
    node_sizes = []
    labels = {}
    for node in G.nodes():
        node_data = G.nodes[node]
        color_map.append(node_data["color"])
        node_sizes.append(900 if node_data["is_target"] else 500)
        # Shortened txId for clean visualization
        labels[node] = f"{str(node)[:6]}.."

    # Draw directed edges
    nx.draw_networkx_edges(
        G, pos,
        edge_color="#94A3B8",
        arrows=True,
        arrowsize=16,
        arrowstyle="-|>",
        width=1.6,
        connectionstyle="arc3,rad=0.1",
        ax=ax
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color=color_map,
        node_size=node_sizes,
        edgecolors="#FFFFFF",
        linewidths=1.5,
        ax=ax
    )

    # Draw labels
    nx.draw_networkx_labels(
        G, pos,
        labels=labels,
        font_size=8,
        font_color="#F8FAFC",
        font_weight="bold",
        ax=ax
    )

    # Legend elements
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Target Fraud Tx', markerfacecolor='#F59E0B', markersize=12),
        Line2D([0], [0], marker='o', color='w', label='Illicit (Fraud)', markerfacecolor='#EF4444', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Licit (Normal)', markerfacecolor='#10B981', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Unlabelled (Context)', markerfacecolor='#64748B', markersize=10),
    ]
    ax.legend(
        handles=legend_elements,
        loc="upper right",
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#334155",
        labelcolor="#F8FAFC",
        fontsize=9
    )

    plt.title(
        f"Elliptic Payment Subgraph (Target Tx: {center_tx_id})\nDirected Payment Flow & Neighborhood Topology",
        color="#F8FAFC",
        fontsize=12,
        pad=15,
        fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, facecolor="#0F172A", edgecolor="none")
    plt.close()
    print(f"Saved sample transaction subgraph plot to {out_file}.")


# Retain backward-compatible utility functions
def build_timestep_graph(
    timestep: int,
    features_df: pd.DataFrame,
    classes_df: pd.DataFrame,
    edgelist_df: pd.DataFrame
) -> Any:
    """
    Construct a graph object for a single time step.
    Retains all transaction nodes (including unknown with label=-1 for message passing).
    """
    ts_features = features_df[features_df["timestep"] == timestep].copy()
    if ts_features.empty:
        return None
        
    merged = pd.merge(ts_features, classes_df[["txId", "label"]], on="txId", how="left")
    merged["label"] = merged["label"].fillna(-1).astype(int)
    
    tx_ids = merged["txId"].values
    tx_to_idx = {tx_id: idx for idx, tx_id in enumerate(tx_ids)}
    
    feat_cols = [c for c in ts_features.columns if c.startswith("feat_")]
    x_matrix = merged[feat_cols].values.astype(np.float32)
    y_vector = merged["label"].values.astype(np.int64)
    
    tx_set = set(tx_ids)
    step_edges = edgelist_df[
        edgelist_df["txId1"].isin(tx_set) & edgelist_df["txId2"].isin(tx_set)
    ]
    
    src = [tx_to_idx[u] for u in step_edges["txId1"].values]
    dst = [tx_to_idx[v] for v in step_edges["txId2"].values]
    
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    x = torch.tensor(x_matrix, dtype=torch.float)
    y = torch.tensor(y_vector, dtype=torch.long)
    labeled_mask = (y != -1)
    
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        labeled_mask=labeled_mask,
        timestep=timestep,
        tx_ids=tx_ids
    )
    return data


def extract_ego_subgraph(
    center_tx_id: int,
    edgelist_df: pd.DataFrame,
    classes_df: pd.DataFrame,
    max_hops: int = 2,
    max_nodes: int = 35
) -> Dict[str, Any]:
    """
    Extract a k-hop directed ego-network around a target transaction ID.
    Returns node attributes, colors, and directed edge connections.
    """
    nodes_visited: Set[int] = {center_tx_id}
    current_frontier: Set[int] = {center_tx_id}
    subgraph_edges: List[Tuple[int, int]] = []
    
    for _ in range(max_hops):
        if len(nodes_visited) >= max_nodes:
            break
            
        out_edges = edgelist_df[edgelist_df["txId1"].isin(current_frontier)]
        in_edges = edgelist_df[edgelist_df["txId2"].isin(current_frontier)]
        step_edges = pd.concat([out_edges, in_edges]).drop_duplicates()
        
        new_frontier: Set[int] = set()
        for _, row in step_edges.iterrows():
            u, v = int(row["txId1"]), int(row["txId2"])
            subgraph_edges.append((u, v))
            if u not in nodes_visited and len(nodes_visited) < max_nodes:
                nodes_visited.add(u)
                new_frontier.add(u)
            if v not in nodes_visited and len(nodes_visited) < max_nodes:
                nodes_visited.add(v)
                new_frontier.add(v)
                
        current_frontier = new_frontier
        if not current_frontier:
            break

    subgraph_edges = list(set(subgraph_edges))
    node_list = list(nodes_visited)
    
    label_dict = {}
    if "label" in classes_df.columns:
        label_dict = classes_df[classes_df["txId"].isin(node_list)].set_index("txId")["label"].to_dict()
    elif "class" in classes_df.columns:
        cls_dict = classes_df[classes_df["txId"].isin(node_list)].set_index("txId")["class"].to_dict()
        label_dict = {k: (1 if v == "1" else (0 if v == "2" else -1)) for k, v in cls_dict.items()}
        
    nodes_meta = []
    for node_id in node_list:
        lbl = label_dict.get(node_id, -1)
        if lbl == 1:
            desc = "Illicit (Fraud)"
            color = "#EF4444"
        elif lbl == 0:
            desc = "Licit (Normal)"
            color = "#10B981"
        else:
            desc = "Unlabelled"
            color = "#64748B"
            
        is_center = (node_id == center_tx_id)
        nodes_meta.append({
            "id": node_id,
            "label": lbl,
            "label_desc": desc,
            "color": "#F59E0B" if is_center else color,
            "is_target": is_center,
            "size": 22 if is_center else 14
        })
        
    return {
        "center_tx_id": center_tx_id,
        "nodes": nodes_meta,
        "edges": subgraph_edges
    }


def create_plotly_network_figure(
    subgraph_data: Dict[str, Any],
    title: str = "Transaction Neighborhood (2-Hop)"
) -> Any:
    """
    Generate an interactive 2D layout Plotly figure from subgraph data.
    """
    import plotly.graph_objects as go
    nodes = subgraph_data["nodes"]
    edges = subgraph_data["edges"]
    
    n_nodes = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    
    pos_x = {}
    pos_y = {}
    for idx, n in enumerate(nodes):
        if n["is_target"]:
            pos_x[n["id"]] = 0.0
            pos_y[n["id"]] = 0.0
        else:
            radius = float(np.random.uniform(0.7, 1.2))
            pos_x[n["id"]] = radius * np.cos(angles[idx])
            pos_y[n["id"]] = radius * np.sin(angles[idx])

    edge_x = []
    edge_y = []
    for u, v in edges:
        if u in pos_x and v in pos_x:
            edge_x.extend([pos_x[u], pos_x[v], None])
            edge_y.extend([pos_y[u], pos_y[v], None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1.5, color="#4B5563"),
        hoverinfo="none",
        mode="lines"
    )

    node_x = [pos_x[n["id"]] for n in nodes]
    node_y = [pos_y[n["id"]] for n in nodes]
    node_colors = [n["color"] for n in nodes]
    node_sizes = [n["size"] for n in nodes]
    node_texts = [
        f"TxID: {n['id']}<br>Status: {n['label_desc']}" + ("<br><b>[TARGET TRANSACTION]</b>" if n['is_target'] else "")
        for n in nodes
    ]

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        hoverinfo="text",
        text=[str(n['id']) if n['is_target'] else "" for n in nodes],
        textposition="top center",
        hovertext=node_texts,
        marker=dict(
            showscale=False,
            color=node_colors,
            size=node_sizes,
            line=dict(width=2, color="#FFFFFF")
        )
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=dict(text=title, font=dict(size=16, color="#F3F4F6")),
            showlegend=False,
            hovermode="closest",
            margin=dict(b=20, l=20, r=20, t=40),
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
    )
    return fig


if __name__ == "__main__":
    build_and_save_all_graph_artifacts()
