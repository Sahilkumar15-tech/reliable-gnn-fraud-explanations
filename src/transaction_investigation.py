"""Live, evidence-preserving transaction inference and explanation utilities.

This module deliberately has no generated fallback. Live analysis requires the
saved temporal graph and matched v3 C0/C1/C2 checkpoints. Label -1 means that
Elliptic ground truth is unavailable; it does not mean that the model cannot
produce a prediction.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from importlib.metadata import version, PackageNotFoundError
import json
import math
from pathlib import Path
import re
import sys
from threading import RLock
from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import (
    CLASSES_CSV,
    DATA_PROCESSED_DIR,
    EXPLANATIONS_DIR,
    FEATURES_CSV,
    PROJECT_ROOT,
)

TEMPORAL_GRAPHS_PATH = DATA_PROCESSED_DIR / "elliptic_temporal_graphs.pt"
NODE_ID_MAPPING_PATH = DATA_PROCESSED_DIR / "node_id_mapping.csv"
V3_RESULTS_DIR = PROJECT_ROOT / "results" / "v3"
V3_CHECKPOINTS_DIR = V3_RESULTS_DIR / "checkpoints"
V3_MANIFEST_PATH = V3_RESULTS_DIR / "study_manifest.json"
V3_MODEL_VERSION = "v3 all-feature"
V3_MODEL_SEED = 42
V3_TEST_STEPS = list(range(35, 50))
V3_CONDITIONS = ("C0", "C1", "C2")


def _runtime_imports():
    try:
        import torch
        from torch_geometric.utils import k_hop_subgraph
    except ImportError as exc:
        raise RuntimeError(
            "Live investigation requires PyTorch and PyTorch Geometric. "
            "Install the project requirements in the environment running Streamlit."
        ) from exc
    from src.models import GraphSAGEClassifier
    from src.explain import GNNExplainerInterface

    return torch, k_hop_subgraph, GraphSAGEClassifier, GNNExplainerInterface


def runtime_requirements() -> Dict[str, bool]:
    """Return the exact local files needed for live v3 C0/C1/C2 inference."""
    requirements = {str(TEMPORAL_GRAPHS_PATH): TEMPORAL_GRAPHS_PATH.exists()}
    requirements.update(
        {
            str(V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed{V3_MODEL_SEED}.pt"):
            (V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed{V3_MODEL_SEED}.pt").is_file()
            for condition in V3_CONDITIONS
        }
    )
    requirements[str(V3_MANIFEST_PATH)] = V3_MANIFEST_PATH.is_file()
    return requirements


def check_runtime_artifacts() -> Dict[str, Any]:
    """
    Check runtime requirements and return detailed status for missing artifacts.
    Adheres strictly to Rule 3:
      - what is missing,
      - expected path,
      - what the user must do.
    """
    artifacts = [
        {
            "name": "Processed Elliptic Temporal Graph",
            "path": TEMPORAL_GRAPHS_PATH,
            "exists": TEMPORAL_GRAPHS_PATH.exists(),
            "description": "Genuine temporal graph dataset containing 49 temporal graph slices and 203,769 transaction nodes.",
            "action": "Ensure that 'data/processed/elliptic_temporal_graphs.pt' exists in the project root.",
        },
        {
            "name": "v3 GraphSAGE C0/C1/C2 all-feature checkpoints (seed 42)",
            "path": V3_CHECKPOINTS_DIR,
            "exists": all(
                (V3_CHECKPOINTS_DIR / f"graphsage_{condition}_all_seed{V3_MODEL_SEED}.pt").is_file()
                for condition in V3_CONDITIONS
            ),
            "description": "Matched v3 GraphSAGE checkpoints using the all-feature configuration and seed 42.",
            "action": "Ensure all three v3 seed-42 checkpoint files and results/v3/study_manifest.json are present.",
        },
        {
            "name": "v3 study manifest",
            "path": V3_MANIFEST_PATH,
            "exists": V3_MANIFEST_PATH.is_file(),
            "description": "Declares the v3 seed set and processed graph provenance.",
            "action": "Restore results/v3/study_manifest.json from the same v3 study run.",
        },
    ]
    missing = [a for a in artifacts if not a["exists"]]
    return {
        "all_present": len(missing) == 0,
        "artifacts": artifacts,
        "missing": missing,
    }


@dataclass
class RuntimeBundle:
    temporal_graphs: List[Any]
    models: Dict[str, Any]
    thresholds: Dict[str, float]
    checkpoints: Dict[str, Dict[str, Any]]
    tx_lookup: Dict[int, tuple]
    device: Any
    inference_cache: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    subgraph_cache: Dict[Tuple[int, int, Optional[int]], Dict[str, Any]] = field(default_factory=dict)


def _model_from_checkpoint(checkpoint: Dict[str, Any], device: Any):
    _, _, GraphSAGEClassifier, _ = _runtime_imports()
    cfg = checkpoint.get("model_config") or checkpoint.get("config") or {}
    model = GraphSAGEClassifier(
        in_channels=int(cfg.get("in_channels", 165)),
        hidden_channels=int(cfg.get("hidden_channels", 128)),
        out_channels=int(cfg.get("out_channels", 1)),
        dropout=float(cfg.get("dropout", 0.3)),
        aggr=str(cfg.get("aggregator", cfg.get("aggr", "mean"))),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _verify_v3_graph_provenance() -> None:
    if not V3_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Live v3 inference requires the study manifest: {V3_MANIFEST_PATH}")
    try:
        manifest = json.loads(V3_MANIFEST_PATH.read_text(encoding="utf-8"))
        expected_hash = manifest["sources"]["processed_graph_sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"Could not read the v3 processed-graph provenance: {exc}") from exc
    if not isinstance(manifest.get("seeds"), list) or V3_MODEL_SEED not in manifest["seeds"]:
        raise ValueError(f"The v3 study manifest does not declare model seed {V3_MODEL_SEED}.")

    digest = hashlib.sha256()
    try:
        with TEMPORAL_GRAPHS_PATH.open("rb") as graph_file:
            for block in iter(lambda: graph_file.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise OSError(f"Could not hash the live temporal graph {TEMPORAL_GRAPHS_PATH}: {exc}") from exc
    if digest.hexdigest() != expected_hash:
        raise ValueError(
            "The live temporal graph does not match results/v3/study_manifest.json; "
            "v3 checkpoints will not be applied to a different graph artifact."
        )


_RUNTIME_BUNDLE_CACHE: Dict[str, RuntimeBundle] = {}
_RUNTIME_BUNDLE_LOCK = RLock()


def _load_runtime_models(
    bundle: RuntimeBundle,
    conditions: Tuple[str, ...] = V3_CONDITIONS,
) -> None:
    """Load requested matched v3 seed-42 checkpoints into a graph bundle on demand."""
    with _RUNTIME_BUNDLE_LOCK:
        if not set(conditions).issubset(V3_CONDITIONS):
            raise ValueError("Requested model conditions must be C0, C1, or C2.")
        if set(conditions) == set(V3_CONDITIONS):
            for existing_condition in bundle.models:
                checkpoint = bundle.checkpoints.get(existing_condition, {})
                if (
                    checkpoint.get("model_version") != V3_MODEL_VERSION
                    or not checkpoint.get("checkpoint_sha256")
                ):
                    raise ValueError(
                        "A partially populated runtime bundle contains a model without verified "
                        "v3 checkpoint provenance; refusing to mix model versions."
                    )
        to_load = [
            condition
            for condition in conditions
            if condition not in bundle.models or condition not in bundle.thresholds
        ]
        if not to_load:
            return

        paths = {
            condition: V3_CHECKPOINTS_DIR
            / f"graphsage_{condition}_all_seed{V3_MODEL_SEED}.pt"
            for condition in to_load
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Live inference and explanations require these verified checkpoints: "
                f"{', '.join(missing)}"
            )

        torch, _, _, _ = _runtime_imports()
        try:
            run_records = pd.read_csv(V3_RESULTS_DIR / "training" / "runs.csv")
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(f"Could not read matched v3 run records: {exc}") from exc
        run_columns = {"condition", "seed", "feature_mode", "tuned_threshold", "protocol"}
        if not run_columns.issubset(run_records.columns):
            raise ValueError(
                f"v3 run records are missing columns: {sorted(run_columns - set(run_records.columns))}"
            )
        checkpoints: Dict[str, Dict[str, Any]] = {}
        models: Dict[str, Any] = {}
        thresholds: Dict[str, float] = {}
        for condition, path in paths.items():
            checkpoint = torch.load(path, map_location=bundle.device, weights_only=False)
            threshold = checkpoint.get("selected_threshold")
            if threshold is None:
                raise ValueError(f"{condition} checkpoint has no selected_threshold.")
            model_config = checkpoint.get("model_config") or checkpoint.get("config") or {}
            checkpoint_seed = checkpoint.get("seed", checkpoint.get("random_seed"))
            if (
                checkpoint.get("condition") != condition
                or int(checkpoint_seed) != V3_MODEL_SEED
                or model_config.get("feature_mode") != "all"
                or checkpoint.get("test_timestep_range") != V3_TEST_STEPS
            ):
                raise ValueError(
                    f"{condition} checkpoint metadata does not match v3 all-feature seed "
                    f"{V3_MODEL_SEED} test steps 35–49."
                )
            config_path = (
                V3_RESULTS_DIR
                / "training"
                / f"{condition}_all_seed{V3_MODEL_SEED}"
                / "config.json"
            )
            if not config_path.is_file():
                raise FileNotFoundError(
                    f"Matched v3 run config is missing: {config_path}"
                )
            try:
                run_config = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Could not read v3 {condition} run config: {exc}") from exc
            if (
                run_config.get("condition") != condition
                or run_config.get("seed") != V3_MODEL_SEED
                or run_config.get("feature_mode") != "all"
                or run_config.get("test_steps") != [35, 49]
            ):
                raise ValueError(
                    f"{condition} run config does not match v3 all-feature seed "
                    f"{V3_MODEL_SEED} test steps 35–49."
                )
            matching_run = run_records[
                (run_records["condition"] == condition)
                & (pd.to_numeric(run_records["seed"], errors="coerce") == V3_MODEL_SEED)
                & (run_records["feature_mode"] == "all")
            ]
            if len(matching_run) != 1:
                raise ValueError(
                    f"Expected exactly one v3 all-feature run record for {condition} seed {V3_MODEL_SEED}."
                )
            run = matching_run.iloc[0]
            if (
                run["protocol"] != "v3_exact_threshold_train_only_weight"
                or float(run["tuned_threshold"]) != float(threshold)
            ):
                raise ValueError(
                    f"{condition} checkpoint threshold or protocol does not match its v3 run record."
                )
            threshold = float(threshold)
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f"{condition} checkpoint has an invalid selected_threshold.")
            checkpoint["model_version"] = V3_MODEL_VERSION
            checkpoint["checkpoint_path"] = str(path)
            checkpoint["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            checkpoints[condition] = checkpoint
            models[condition] = _model_from_checkpoint(checkpoint, bundle.device)
            thresholds[condition] = threshold

        bundle.checkpoints.update(checkpoints)
        bundle.models.update(models)
        bundle.thresholds.update(thresholds)


def load_runtime_bundle(
    device_name: str = "cpu",
    load_models: bool = True,
) -> RuntimeBundle:
    """Load and cache temporal graphs; optionally defer checkpoint loading."""
    with _RUNTIME_BUNDLE_LOCK:
        bundle = _RUNTIME_BUNDLE_CACHE.get(device_name)
        if bundle is None:
            if not TEMPORAL_GRAPHS_PATH.is_file():
                raise FileNotFoundError(
                    f"Live graph analysis requires the verified temporal graph: {TEMPORAL_GRAPHS_PATH}"
                )

            _verify_v3_graph_provenance()
            torch, _, _, _ = _runtime_imports()
            device = torch.device(device_name)
            temporal_graphs = torch.load(
                TEMPORAL_GRAPHS_PATH, map_location="cpu", weights_only=False
            )

            tx_lookup: Dict[int, tuple] = {}
            for graph_position, graph in enumerate(temporal_graphs):
                for local_index, tx_id in enumerate(graph.tx_id.tolist()):
                    tx_lookup[int(tx_id)] = (graph_position, int(local_index))

            bundle = RuntimeBundle(
                temporal_graphs=temporal_graphs,
                models={},
                thresholds={},
                checkpoints={},
                tx_lookup=tx_lookup,
                device=device,
            )
            _RUNTIME_BUNDLE_CACHE[device_name] = bundle

        if load_models:
            _load_runtime_models(bundle)

        return bundle


def _node_degree(edge_index: Any, node_index: int) -> Dict[str, int]:
    src, dst = edge_index[0], edge_index[1]
    out_degree = int((src == node_index).sum().item())
    in_degree = int((dst == node_index).sum().item())
    return {
        "in_degree": in_degree,
        "out_degree": out_degree,
        "total_degree": in_degree + out_degree,
    }


def _neighbour_ids(graph: Any, node_index: int) -> List[int]:
    src, dst = graph.edge_index[0], graph.edge_index[1]
    incident = (src == node_index) | (dst == node_index)
    endpoints = graph.edge_index[:, incident].reshape(-1).tolist()
    neighbours = sorted({int(v) for v in endpoints if int(v) != node_index})
    return [int(graph.tx_id[v].item()) for v in neighbours]


def infer_transaction(bundle: RuntimeBundle, tx_id: int) -> Dict[str, Any]:
    """Run genuine matched v3 C0/C1/C2 inference for a transaction in the graph."""
    tx_id = int(tx_id)
    if hasattr(bundle, "inference_cache") and tx_id in bundle.inference_cache:
        return copy.deepcopy(bundle.inference_cache[tx_id])

    _load_runtime_models(bundle)
    torch, _, _, _ = _runtime_imports()
    if tx_id not in bundle.tx_lookup:
        raise KeyError(f"Transaction {tx_id} is not present in the processed graph.")

    graph_position, local_index = bundle.tx_lookup[tx_id]
    graph = bundle.temporal_graphs[graph_position]
    x = graph.x.to(bundle.device)
    edge_index = graph.edge_index.to(bundle.device)

    predictions: Dict[str, Any] = {}
    with torch.inference_mode():
        for condition, model in bundle.models.items():
            model.eval()
            probability = float(
                torch.sigmoid(model(x, edge_index)[local_index].view(-1)[0]).item()
            )
            threshold = bundle.thresholds[condition]
            predictions[condition] = {
                "probability": probability,
                "threshold": threshold,
                "prediction": int(probability >= threshold),
                "native_prediction": int(probability >= 0.5),
            }

    label = int(graph.y[local_index].item())
    degree = _node_degree(graph.edge_index, local_index)
    result = {
        "tx_id": tx_id,
        "timestep": int(graph.timestep),
        "graph_position": graph_position,
        "local_node_index": local_index,
        "label": label,
        "label_name": {1: "Illicit", 0: "Licit", -1: "Unknown"}[label],
        **degree,
        "neighbour_tx_ids": _neighbour_ids(graph, local_index),
        "predictions": predictions,
        "probability_change_c1_minus_c0": (
            predictions["C1"]["probability"] - predictions["C0"]["probability"]
        ),
        "operational_decision_changed": (
            predictions["C0"]["prediction"] != predictions["C1"]["prediction"]
        ),
    }
    if hasattr(bundle, "inference_cache"):
        bundle.inference_cache[tx_id] = result
    return result


HEX_64_REGEX = re.compile(r"^[0-9a-fA-F]{64}$")


def classify_transaction_input(
    raw_input: Any,
    bundle: Optional[RuntimeBundle] = None,
    dataset_ids: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """
    Classify user input into one of four strictly defined cases:
      CASE 1: Valid Elliptic transaction ID found in the supplied dataset or graph.
      CASE 2: Numeric/Elliptic-like ID not found in the supplied dataset or graph.
      CASE 3: 64-char hex string (unsupported; no hash-to-txId mapping exists).
      CASE 4: Invalid/empty/malformed input.
    """
    if raw_input is None:
        raw_str = ""
    elif isinstance(raw_input, (int, np.integer)):
        raw_str = str(int(raw_input)).strip()
    else:
        raw_str = str(raw_input).strip()

    if not raw_str:
        return {
            "case": 4,
            "case_name": "INVALID_INPUT",
            "is_valid_elliptic": False,
            "can_run_inference": False,
            "message": "Enter a numeric Elliptic transaction ID.",
            "raw_input": raw_str,
        }

    # A Bitcoin hash is not an Elliptic transaction ID; no mapping is available.
    if HEX_64_REGEX.match(raw_str):
        return {
            "case": 3,
            "case_name": "UNSUPPORTED_HASH",
            "is_valid_elliptic": False,
            "can_run_inference": False,
            "message": "64-character hashes are unsupported. Enter a numeric Elliptic transaction ID; no hash-to-txId mapping is available.",
            "raw_input": raw_str,
        }

    # Check if input is a valid positive integer string
    if re.fullmatch(r"[0-9]{1,20}", raw_str):
        tx_id = int(raw_str)
        in_graph = (
            bundle is not None
            and hasattr(bundle, "tx_lookup")
            and tx_id in bundle.tx_lookup
        )
        in_dataset = dataset_ids is not None and tx_id in dataset_ids

        if in_graph and (dataset_ids is None or in_dataset):
            return {
                "case": 1,
                "case_name": "VALID_ELLIPTIC_ID",
                "is_valid_elliptic": True,
                "can_run_inference": True,
                "tx_id": tx_id,
                "message": "Valid Elliptic transaction ID found in the processed graph.",
                "raw_input": raw_str,
            }
        if in_dataset:
            return {
                "case": 1,
                "case_name": "VALID_ELLIPTIC_ID",
                "is_valid_elliptic": True,
                "can_run_inference": True,
                "tx_id": tx_id,
                "message": "Valid Elliptic transaction ID found in the supplied dataset.",
                "raw_input": raw_str,
            }

        not_found_in = (
            "supplied Elliptic dataset"
            if dataset_ids is not None
            else "processed Elliptic graph"
        )
        return {
            "case": 2,
            "case_name": "ELLIPTIC_ID_NOT_FOUND",
            "is_valid_elliptic": False,
            "can_run_inference": False,
            "tx_id": tx_id,
            "message": f"Transaction ID was not found in the {not_found_in}.",
            "raw_input": raw_str,
        }

    # CASE 4: Invalid/unsupported text
    return {
        "case": 4,
        "case_name": "INVALID_INPUT",
        "is_valid_elliptic": False,
        "can_run_inference": False,
        "message": "Enter a numeric Elliptic transaction ID.",
        "raw_input": raw_str,
    }


def extract_transaction_subgraph(
    bundle: RuntimeBundle,
    tx_id: int,
    num_hops: int = 2,
    max_nodes: Optional[int] = 100,
) -> Dict[str, Any]:
    """
    Extract the genuine local subgraph (1-hop or 2-hop) for transaction_id.
    Caps nodes if max_nodes is specified, preserving target node first.
    """
    tx_id = int(tx_id)
    cache_key = (tx_id, int(num_hops), int(max_nodes) if max_nodes is not None else None)
    if hasattr(bundle, "subgraph_cache") and cache_key in bundle.subgraph_cache:
        return copy.deepcopy(bundle.subgraph_cache[cache_key])

    torch, k_hop_subgraph, _, _ = _runtime_imports()
    if tx_id not in bundle.tx_lookup:
        raise KeyError(f"Transaction {tx_id} is not present in the processed graph.")

    graph_position, local_index = bundle.tx_lookup[tx_id]
    graph = bundle.temporal_graphs[graph_position]
    x_full = graph.x
    edge_full = graph.edge_index

    subset, local_edges, mapping, _ = k_hop_subgraph(
        local_index,
        num_hops=int(num_hops),
        edge_index=edge_full,
        relabel_nodes=True,
        num_nodes=graph.num_nodes,
        flow="source_to_target",
        directed=False,
    )
    target_local = int(mapping.view(-1)[0].item())
    original_node_count = int(subset.shape[0])
    original_edge_count = int(local_edges.shape[1])

    is_capped = False
    if max_nodes is not None and original_node_count > max_nodes and max_nodes > 1:
        is_capped = True
        nodes_list = [target_local]
        other_nodes = [i for i in range(original_node_count) if i != target_local]
        degrees = [(local_edges == i).sum().item() for i in other_nodes]
        sorted_others = [n for _, n in sorted(zip(degrees, other_nodes), reverse=True)]
        nodes_list.extend(sorted_others[: max_nodes - 1])
        keep_nodes_set = set(nodes_list)

        src_mask = [
            (s.item() in keep_nodes_set) and (d.item() in keep_nodes_set)
            for s, d in zip(local_edges[0], local_edges[1])
        ]
        edge_mask_tensor = torch.tensor(src_mask, dtype=torch.bool)
        filtered_edges = local_edges[:, edge_mask_tensor]
        subset = subset[nodes_list]
        old_to_new = {old: new for new, old in enumerate(nodes_list)}
        new_src = [old_to_new[s.item()] for s in filtered_edges[0]]
        new_dst = [old_to_new[d.item()] for d in filtered_edges[1]]
        local_edges = torch.tensor([new_src, new_dst], dtype=torch.long)
        target_local = 0

    subset_cpu = subset.detach().cpu()
    edges_cpu = local_edges.detach().cpu()
    nodes = []
    for i, global_idx in enumerate(subset_cpu):
        g_idx = int(global_idx.item())
        node_tx_id = int(graph.tx_id[g_idx].item())
        node_label = int(graph.y[g_idx].item())
        node_deg = _node_degree(edge_full, g_idx)["total_degree"]
        nodes.append({
            "subgraph_index": i,
            "global_index": g_idx,
            "tx_id": node_tx_id,
            "timestep": int(graph.timestep),
            "label": node_label,
            "label_name": {1: "Illicit", 0: "Licit", -1: "Unknown"}.get(node_label, "Unknown"),
            "degree": node_deg,
            "is_target": bool(node_tx_id == tx_id),
        })

    edges = []
    for j in range(edges_cpu.shape[1]):
        l_src = int(edges_cpu[0, j].item())
        l_dst = int(edges_cpu[1, j].item())
        g_src = int(subset_cpu[l_src].item())
        g_dst = int(subset_cpu[l_dst].item())
        src_tx = int(graph.tx_id[g_src].item())
        dst_tx = int(graph.tx_id[g_dst].item())
        edges.append({
            "source_local": l_src,
            "target_local": l_dst,
            "source_tx_id": src_tx,
            "target_tx_id": dst_tx,
        })

    sub_dict = {
        "tx_id": tx_id,
        "num_hops": int(num_hops),
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "target_subgraph_index": target_local,
        "is_capped": is_capped,
        "original_node_count": original_node_count,
        "original_edge_count": original_edge_count,
        "capped_limit": max_nodes if is_capped else None,
        "cap_notice": (
            f"Visualization capped at {max_nodes} nodes for readability. Prediction still uses the "
            "model's genuine graph input unless existing inference code specifies otherwise."
            if is_capped else None
        ),
    }
    if hasattr(bundle, "subgraph_cache"):
        bundle.subgraph_cache[cache_key] = sub_dict
    return sub_dict


def investigate_transaction(
    bundle: RuntimeBundle,
    transaction_id: int | str,
    run_prediction: bool = True,
    explanation_condition: Optional[str] = None,
    explainer_seed: int = 42,
    run_full_reliability: bool = False,
    num_hops: int = 2,
    max_nodes: Optional[int] = 100,
) -> Dict[str, Any]:
    """
    Unified transaction-investigation backend called identically by typed-ID and visual workflows.
    Produces complete structured dictionary with metadata, inference, local graph, explanation and reliability.
    """
    tx_id = int(transaction_id)
    if tx_id not in bundle.tx_lookup:
        raise KeyError(
            f"Transaction ID {tx_id} was not found in the processed Elliptic graph. "
            "The current model can analyse only transactions represented using the processed Elliptic schema."
        )

    graph_position, local_index = bundle.tx_lookup[tx_id]
    graph = bundle.temporal_graphs[graph_position]
    label = int(graph.y[local_index].item())
    gt_available = (label != -1)
    gt_display = {1: "Illicit", 0: "Licit", -1: "Unknown / unavailable"}[label]

    # Subgraph
    local_subgraph = extract_transaction_subgraph(bundle, tx_id, num_hops=num_hops, max_nodes=max_nodes)
    degree_info = _node_degree(graph.edge_index, local_index)
    neighbours = _neighbour_ids(graph, local_index)

    # Genuine inference
    live_inf = infer_transaction(bundle, tx_id) if run_prediction else None
    thresholds = {condition: float(bundle.thresholds[condition]) for condition in V3_CONDITIONS}

    c0_prob = float(live_inf["predictions"]["C0"]["probability"]) if live_inf else None
    c1_prob = float(live_inf["predictions"]["C1"]["probability"]) if live_inf else None
    c2_prob = float(live_inf["predictions"]["C2"]["probability"]) if live_inf else None
    c0_pred = int(c0_prob >= thresholds["C0"]) if c0_prob is not None else None
    c1_pred = int(c1_prob >= thresholds["C1"]) if c1_prob is not None else None
    c2_pred = int(c2_prob >= thresholds["C2"]) if c2_prob is not None else None

    c0_correct = (c0_pred == label) if (gt_available and c0_pred is not None) else None
    c1_correct = (c1_pred == label) if (gt_available and c1_pred is not None) else None
    c2_correct = (c2_pred == label) if (gt_available and c2_pred is not None) else None

    prob_change = (c1_prob - c0_prob) if (c0_prob is not None and c1_prob is not None) else None
    decision_changed = (c0_pred != c1_pred) if (c0_pred is not None and c1_pred is not None) else None

    c0_data = {
        "condition": "C0 — Standard BCE",
        "probability": c0_prob,
        "threshold": thresholds["C0"],
        "prediction": c0_pred,
        "decision": ("Illicit" if c0_pred == 1 else "Licit") if c0_pred is not None else None,
        "correctness": c0_correct,
    }
    c1_data = {
        "condition": "C1 — Weighted BCE",
        "probability": c1_prob,
        "threshold": thresholds["C1"],
        "prediction": c1_pred,
        "decision": ("Illicit" if c1_pred == 1 else "Licit") if c1_pred is not None else None,
        "correctness": c1_correct,
    }
    c2_data = {
        "condition": "C2 — Focal loss",
        "probability": c2_prob,
        "threshold": thresholds["C2"],
        "prediction": c2_pred,
        "decision": ("Illicit" if c2_pred == 1 else "Licit") if c2_pred is not None else None,
        "correctness": c2_correct,
    }

    warnings = []
    if not gt_available:
        warnings.append(
            "Prediction cannot be marked correct or incorrect because Elliptic ground truth is unavailable."
        )
    if local_subgraph.get("is_capped"):
        warnings.append(local_subgraph["cap_notice"])
    warnings.append("An explanation identifies evidence influencing the model output; it does not prove criminal intent or actual illegal activity.")
    warnings.append("Node coordinates are visualization layouts and have no financial meaning.")

    artifact_paths = []
    exp_status = "not_requested"
    feat_importance = []
    sel_features = []
    edge_importance = []
    sel_edges = []
    pres_gap = None
    rem_drop = None
    feat_sparsity = None
    edge_sparsity = None
    exp_runtime = None

    if explanation_condition in V3_CONDITIONS:
        try:
            exp_art = explain_transaction(
                bundle,
                tx_id=tx_id,
                condition=explanation_condition,
                explainer_seed=explainer_seed,
                epochs=200,
                save_artifact=True,
                reuse_existing=True,
            )
            exp_status = "executed"
            feat_importance = exp_art.get("top_features", [])
            sel_features = [f["feature_name"] for f in feat_importance]
            edge_importance = exp_art.get("top_edges", [])
            sel_edges = [(e["source_tx_id"], e["target_tx_id"]) for e in edge_importance]
            pres_gap = exp_art.get("preservation_gap")
            rem_drop = exp_art.get("removal_drop")
            feat_sparsity = exp_art.get("feature_sparsity")
            edge_sparsity = exp_art.get("edge_sparsity")
            exp_runtime = exp_art.get("runtime_seconds")
            if exp_art.get("saved_path"):
                artifact_paths.append(exp_art["saved_path"])
        except Exception as exc:
            exp_status = f"failed: {exc}"
            warnings.append(f"Explanation failed: {exc}")

    repeated_stability = None
    condition_consistency = None
    if run_full_reliability:
        repeated_stability = {
            condition: compute_condition_stability(
                bundle, tx_id, condition, save_artifact=True
            )
            for condition in V3_CONDITIONS
        }
        cons = compute_multi_condition_consistency(
            repeated_stability, tx_id, save_artifact=True
        )
        condition_consistency = cons
        for stability in repeated_stability.values():
            if stability.get("saved_path"):
                artifact_paths.append(stability["saved_path"])
        if cons.get("saved_path"):
            artifact_paths.append(cons["saved_path"])

    return {
        "transaction_id": tx_id,
        "node_index": local_index,
        "timestep": int(graph.timestep),
        "ground_truth_code": label,
        "ground_truth_display": gt_display,
        "ground_truth_available": gt_available,
        "degree": degree_info,
        "neighbours": neighbours,
        "local_subgraph": local_subgraph,
        "C0": c0_data,
        "C1": c1_data,
        "C2": c2_data,
        "probability_change_c1_minus_c0": prob_change,
        "operational_decision_changed": decision_changed,
        "explanation_status": exp_status,
        "explanation_condition": explanation_condition,
        "explanation_seed": explainer_seed,
        "feature_importance": feat_importance,
        "selected_features": sel_features,
        "edge_importance": edge_importance,
        "selected_edges": sel_edges,
        "preservation_gap": pres_gap,
        "removal_drop": rem_drop,
        "feature_sparsity": feat_sparsity,
        "edge_sparsity": edge_sparsity,
        "runtime": exp_runtime,
        "repeated_run_stability": repeated_stability,
        "cross_condition_consistency": condition_consistency,
        "warnings": warnings,
        "artifact_paths": artifact_paths,
    }


_LAYOUT_CACHE: Dict[Tuple[Any, ...], Any] = {}


def build_transaction_subgraph_figure(
    subgraph: Dict[str, Any],
    target_tx_id: int,
    view_mode: str = "2D",
    show_explanation_evidence: bool = False,
    show_selected_only: bool = False,
    compare_conditions: bool = False,
    c0_explanation: Optional[Dict[str, Any]] = None,
    c1_explanation: Optional[Dict[str, Any]] = None,
    c2_explanation: Optional[Dict[str, Any]] = None,
    layout_seed: int = 42,
    color_by_prediction: bool = False,
    cached_predictions: Optional[Dict[int, Dict[str, Any]]] = None,
    show_node_labels: Optional[bool] = None,
    hide_ground_truth: bool = False,
    target_ground_truth_revealed: bool = False,
) -> go.Figure:
    """
    Build Plotly 2D or 3D interactive graph figure for local transaction neighbourhood.
    Adheres strictly to color requirements:
      Node colors:
        - Red = labelled illicit (Ground truth 1)
        - Green = labelled licit (Ground truth 0)
        - Grey = unknown / unlabelled (Ground truth -1)
        - Amber border or unique symbol = selected target transaction
      Edge colors:
        - Grey = ordinary or shared multi-condition graph connections
        - Blue = selected evidence in a single-condition view
        - C0/C1/C2 colors = condition-specific evidence in comparison mode
      Notice:
        - "Node coordinates are visualization layouts and have no financial meaning."
    """
    target_tx_id = int(target_tx_id)
    is_3d = (str(view_mode).upper() == "3D")
    nodes = subgraph.get("nodes", [])
    edges = subgraph.get("edges", [])

    effective_show_labels = (
        show_node_labels if show_node_labels is not None else (len(nodes) <= 20)
    )

    G = nx.Graph()
    for n in nodes:
        G.add_node(n["tx_id"])
    for e in edges:
        G.add_edge(e["source_tx_id"], e["target_tx_id"])

    # Compute deterministic positions
    dim = 3 if is_3d else 2
    layout_key = (target_tx_id, tuple(sorted(n["tx_id"] for n in nodes)), tuple(sorted((e["source_tx_id"], e["target_tx_id"]) for e in edges)), is_3d, int(layout_seed))
    if layout_key in _LAYOUT_CACHE:
        pos = _LAYOUT_CACHE[layout_key]
    else:
        if len(nodes) == 1:
            pos = {target_tx_id: np.array([0.0, 0.0, 0.0] if is_3d else [0.0, 0.0])}
        else:
            pos = nx.spring_layout(G, seed=int(layout_seed), dim=dim, k=0.6 if len(nodes) > 10 else 1.0)
        _LAYOUT_CACHE[layout_key] = pos

    explanation_edges = {}
    for condition, explanation in (
        ("C0", c0_explanation),
        ("C1", c1_explanation),
        ("C2", c2_explanation),
    ):
        selected_edges = set()
        if explanation and "top_edges" in explanation:
            for item in explanation["top_edges"]:
                source, target = int(item["source_tx_id"]), int(item["target_tx_id"])
                selected_edges.update(((source, target), (target, source)))
        explanation_edges[condition] = selected_edges

    selected_condition_edges = {}
    single_sel_edges = []
    ordinary_edges = []

    for e in edges:
        s = e["source_tx_id"]
        d = e["target_tx_id"]
        pair = (s, d)

        if compare_conditions:
            selected_by = tuple(
                condition
                for condition in V3_CONDITIONS
                if pair in explanation_edges[condition]
            )
            if selected_by:
                selected_condition_edges.setdefault(selected_by, []).append((s, d))
            else:
                ordinary_edges.append((s, d))
        elif show_explanation_evidence:
            if any(pair in selected for selected in explanation_edges.values()):
                single_sel_edges.append((s, d))
            else:
                ordinary_edges.append((s, d))
        else:
            ordinary_edges.append((s, d))

    fig = go.Figure()

    def add_edge_trace(edge_list, color, width, name, show_legend=True):
        if not edge_list:
            return
        if is_3d:
            xs, ys, zs = [], [], []
            for s, d in edge_list:
                if s in pos and d in pos:
                    xs.extend([pos[s][0], pos[d][0], None])
                    ys.extend([pos[s][1], pos[d][1], None])
                    zs.extend([pos[s][2], pos[d][2], None])
            fig.add_trace(
                go.Scatter3d(
                    x=xs, y=ys, z=zs,
                    mode="lines",
                    line=dict(color=color, width=width * 1.5),
                    name=name,
                    hoverinfo="none",
                    showlegend=show_legend,
                )
            )
        else:
            xs, ys = [], []
            for s, d in edge_list:
                if s in pos and d in pos:
                    xs.extend([pos[s][0], pos[d][0], None])
                    ys.extend([pos[s][1], pos[d][1], None])
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys,
                    mode="lines",
                    line=dict(color=color, width=width),
                    name=name,
                    hoverinfo="none",
                    showlegend=show_legend,
                )
            )

    # Add edges
    if not show_selected_only:
        add_edge_trace(ordinary_edges, "rgba(180, 180, 180, 0.45)", 1.5, "Ordinary Connection", show_legend=True)

    if compare_conditions:
        combination_colors = {
            ("C0",): "#2563EB",
            ("C1",): "#7C3AED",
            ("C2",): "#B45309",
            ("C0", "C1"): "#64748B",
            ("C0", "C2"): "#64748B",
            ("C1", "C2"): "#64748B",
            ("C0", "C1", "C2"): "#64748B",
        }
        for conditions, selected_edges in selected_condition_edges.items():
            add_edge_trace(
                selected_edges,
                combination_colors[conditions],
                3.5,
                "Selected by " + " & ".join(conditions),
                show_legend=True,
            )
    elif show_explanation_evidence:
        add_edge_trace(single_sel_edges, "#2563EB", 3.5, "Selected Explanation Evidence", show_legend=True)

    # Nodes categorization
    nodes_illicit = []
    nodes_licit = []
    nodes_unknown = []
    target_node = None

    for n in nodes:
        if n["tx_id"] == target_tx_id:
            target_node = n
        else:
            lbl = n["label"]
            if lbl == 1:
                nodes_illicit.append(n)
            elif lbl == 0:
                nodes_licit.append(n)
            else:
                nodes_unknown.append(n)

    def node_hover_text(n):
        txt = (
            f"<b>Transaction ID:</b> {n['tx_id']}<br>"
            f"<b>Graph Node Index:</b> {n['global_index']}<br>"
            f"<b>Time Step:</b> {n['timestep']}<br>"
            f"<b>Ground Truth:</b> "
            f"{'Ground truth unavailable' if n['label'] == -1 else ('Hidden until prediction and reveal' if hide_ground_truth and not (n['tx_id'] == target_tx_id and target_ground_truth_revealed) else n['label_name'])}<br>"
            f"<b>Degree:</b> {n['degree']}"
        )
        if cached_predictions and n["tx_id"] in cached_predictions:
            p = cached_predictions[n["tx_id"]]
            for condition in V3_CONDITIONS:
                if condition in p:
                    txt += (
                        f"<br><b>{condition} Prob:</b> "
                        f"{p[condition].get('probability', 'N/A')} "
                        f"({p[condition].get('decision', 'N/A')})"
                    )
        return txt

    def add_node_group(node_list, color, symbol, size, name, is_target=False):
        if not node_list:
            return
        hover = [node_hover_text(n) for n in node_list]
        custom = [[n["tx_id"], n["global_index"], n["label_name"]] for n in node_list]
        labels = [str(n["tx_id"]) if (effective_show_labels or is_target) else "" for n in node_list]
        mode_str = "markers+text" if effective_show_labels else "markers"

        if is_3d:
            xs = [pos[n["tx_id"]][0] for n in node_list if n["tx_id"] in pos]
            ys = [pos[n["tx_id"]][1] for n in node_list if n["tx_id"] in pos]
            zs = [pos[n["tx_id"]][2] for n in node_list if n["tx_id"] in pos]
            fig.add_trace(
                go.Scatter3d(
                    x=xs, y=ys, z=zs,
                    mode=mode_str,
                    text=labels if effective_show_labels else None,
                    textposition="top center",
                    textfont=dict(size=11),
                    marker=dict(
                        size=size,
                        color=color,
                        symbol=symbol,
                        line=dict(color="#B45309" if is_target else "#64748B", width=3 if is_target else 1),
                    ),
                    name=name,
                    hovertext=hover,
                    hoverinfo="text",
                    customdata=custom,
                )
            )
        else:
            xs = [pos[n["tx_id"]][0] for n in node_list if n["tx_id"] in pos]
            ys = [pos[n["tx_id"]][1] for n in node_list if n["tx_id"] in pos]
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys,
                    mode=mode_str,
                    text=labels if effective_show_labels else None,
                    textposition="top center",
                    textfont=dict(size=11),
                    marker=dict(
                        size=size,
                        color=color,
                        symbol=symbol,
                        line=dict(color="#B45309" if is_target else "#64748B", width=3 if is_target else 1),
                    ),
                    name=name,
                    hovertext=hover,
                    hoverinfo="text",
                    customdata=custom,
                )
            )

    # Add ground truth / prediction groups with improved, readable node sizes
    if color_by_prediction:
        pred_illicit = []
        pred_licit = []
        unpred = []
        for n in [nd for nd in nodes if nd["tx_id"] != target_tx_id]:
            c_p = cached_predictions.get(n["tx_id"], {}) if cached_predictions else {}
            pred_val = None
            if "C1" in c_p and "prediction" in c_p["C1"]:
                pred_val = c_p["C1"]["prediction"]
            elif "C0" in c_p and "prediction" in c_p["C0"]:
                pred_val = c_p["C0"]["prediction"]
            if pred_val == 1:
                pred_illicit.append(n)
            elif pred_val == 0:
                pred_licit.append(n)
            else:
                unpred.append(n)
        add_node_group(pred_illicit, "#DC2626", "square", 22 if not is_3d else 14, "Predicted Illicit (Model Prediction, NOT Ground Truth)")
        add_node_group(pred_licit, "#15803D", "circle", 20 if not is_3d else 12, "Predicted Licit (Model Prediction, NOT Ground Truth)")
        add_node_group(unpred, "#64748B", "circle", 18 if not is_3d else 10, "Prediction Not Computed")
    elif hide_ground_truth:
        nodes_hidden = [nd for nd in nodes if nd["tx_id"] != target_tx_id]
        add_node_group(nodes_hidden, "#64748B", "circle", 18 if not is_3d else 10, "Ground Truth Hidden")
    else:
        add_node_group(nodes_illicit, "#DC2626", "circle", 22 if not is_3d else 14, "Labelled Illicit (Ground Truth 1)")
        add_node_group(nodes_licit, "#15803D", "circle", 20 if not is_3d else 12, "Labelled Licit (Ground Truth 0)")
        add_node_group(nodes_unknown, "#64748B", "circle", 18 if not is_3d else 10, "Unknown Label (Ground Truth -1)")

    # Target node on top with prominent size and styling
    if target_node:
        add_node_group(
            [target_node],
            "#B45309",
            "diamond" if is_3d else "star",
            32 if not is_3d else 20,
            f"Active Transaction ({target_tx_id})",
            is_target=True,
        )

    # Compute explicit range bounds with 20% padding to guarantee all nodes are fully visible
    xs_all = [pos[n["tx_id"]][0] for n in nodes if n["tx_id"] in pos]
    ys_all = [pos[n["tx_id"]][1] for n in nodes if n["tx_id"] in pos]

    title_text = (
        f"Local {subgraph.get('num_hops', 2)}-Hop Graph Neighbourhood: Tx {target_tx_id} "
        f"({subgraph.get('node_count', len(nodes))} nodes, {subgraph.get('edge_count', len(edges))} edges)"
    )

    num_n = len(nodes)
    if num_n <= 10:
        canvas_height = 480
    elif num_n <= 50:
        canvas_height = 540
    else:
        canvas_height = 620

    ui_rev_key = f"{target_tx_id}_{subgraph.get('num_hops', 2)}_{view_mode}"

    if is_3d:
        zs_all = [pos[n["tx_id"]][2] for n in nodes if n["tx_id"] in pos]
        if xs_all and ys_all and zs_all:
            x_min, x_max = min(xs_all), max(xs_all)
            y_min, y_max = min(ys_all), max(ys_all)
            z_min, z_max = min(zs_all), max(zs_all)
            x_span = max(x_max - x_min, 0.4)
            y_span = max(y_max - y_min, 0.4)
            z_span = max(z_max - z_min, 0.4)
            x_pad = x_span * 0.20
            y_pad = y_span * 0.20
            z_pad = z_span * 0.20
            x_r3d = [x_min - x_pad, x_max + x_pad]
            y_r3d = [y_min - y_pad, y_max + y_pad]
            z_r3d = [z_min - z_pad, z_max + z_pad]
        else:
            x_r3d = y_r3d = z_r3d = [-1.2, 1.2]

        fig.update_layout(
            title=dict(text=title_text, x=0.01, y=0.98, xanchor="left", yanchor="top", font=dict(size=14)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=110, b=50),
            dragmode="orbit",
            uirevision=ui_rev_key,
            legend=dict(
                bgcolor="rgba(0, 0, 0, 0)",
                bordercolor="rgba(100, 116, 139, 0.35)",
                borderwidth=1,
                orientation="h",
                yanchor="top",
                y=0.91,
                xanchor="left",
                x=0.01,
                font=dict(size=11),
            ),
            scene=dict(
                xaxis=dict(range=x_r3d, showgrid=False, zeroline=False, showticklabels=False, visible=False),
                yaxis=dict(range=y_r3d, showgrid=False, zeroline=False, showticklabels=False, visible=False),
                zaxis=dict(range=z_r3d, showgrid=False, zeroline=False, showticklabels=False, visible=False),
                bgcolor="rgba(0,0,0,0)",
                aspectmode="cube",
                camera=dict(eye=dict(x=1.6, y=1.6, z=1.6)),
            ),
            annotations=[
                dict(
                    text="Notice: Node coordinates are visualization layouts and have no financial or blockchain meaning.",
                    showarrow=False,
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=-0.06,
                    xanchor="center",
                    font=dict(size=11),
                )
            ],
            height=canvas_height,
        )
    else:
        if xs_all and ys_all:
            x_min, x_max = min(xs_all), max(xs_all)
            y_min, y_max = min(ys_all), max(ys_all)
            x_span = max(x_max - x_min, 0.4)
            y_span = max(y_max - y_min, 0.4)
            x_pad = x_span * 0.25
            y_pad = y_span * 0.25
            x_r2d = [x_min - x_pad, x_max + x_pad]
            y_r2d = [y_min - y_pad, y_max + y_pad]
        else:
            x_r2d = y_r2d = [-1.2, 1.2]

        fig.update_layout(
            title=dict(text=title_text, x=0.01, y=0.98, xanchor="left", yanchor="top", font=dict(size=14)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=110, b=50),
            dragmode="pan",
            uirevision=ui_rev_key,
            xaxis=dict(
                range=x_r2d,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                visible=False,
                autorange=False,
            ),
            yaxis=dict(
                range=y_r2d,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                visible=False,
                autorange=False,
            ),
            legend=dict(
                bgcolor="rgba(0, 0, 0, 0)",
                bordercolor="rgba(100, 116, 139, 0.35)",
                borderwidth=1,
                orientation="h",
                yanchor="top",
                y=0.91,
                xanchor="left",
                x=0.01,
                font=dict(size=11),
            ),
            annotations=[
                dict(
                    text="Notice: Node coordinates are visualization layouts and have no financial or blockchain meaning.",
                    showarrow=False,
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=-0.06,
                    xanchor="center",
                    font=dict(size=11),
                )
            ],
            height=canvas_height,
        )

    return fig


_UNKNOWN_CANDIDATES_CACHE: Dict[Tuple[Any, ...], List[Dict[str, int]]] = {}
_DATASET_INDEX_CACHE: Dict[int, Tuple[Any, List[Dict[str, Any]]]] = {}


def get_dataset_metadata_index(bundle: RuntimeBundle) -> List[Dict[str, Any]]:
    """Build and cache flat metadata index for all 203,769 Elliptic dataset nodes."""
    cached = _DATASET_INDEX_CACHE.get(id(bundle))
    if cached is not None and cached[0] is bundle:
        return cached[1]

    index = []
    for graph_pos, graph in enumerate(bundle.temporal_graphs):
        ts = int(graph.timestep)
        tx_ids = graph.tx_id.tolist()
        labels = graph.y.tolist()
        for local_idx, (tx_id, lbl) in enumerate(zip(tx_ids, labels)):
            lbl_int = int(lbl)
            gt_str = "Illicit" if lbl_int == 1 else ("Licit" if lbl_int == 0 else "Unknown (-1)")
            index.append(
                {
                    "tx_id": int(tx_id),
                    "tx_id_str": str(tx_id),
                    "timestep": ts,
                    "label": lbl_int,
                    "ground_truth": gt_str,
                    "graph_pos": graph_pos,
                    "local_idx": local_idx,
                }
            )
    _DATASET_INDEX_CACHE[id(bundle)] = (bundle, index)
    return index


def load_raw_dataset_metadata(
    classes_path: Path = CLASSES_CSV,
    features_path: Path = FEATURES_CSV,
) -> pd.DataFrame:
    """Load browsing metadata, preferring the compact processed ID mapping."""
    if (
        classes_path == CLASSES_CSV
        and features_path == FEATURES_CSV
        and NODE_ID_MAPPING_PATH.is_file()
    ):
        mapping = pd.read_csv(
            NODE_ID_MAPPING_PATH,
            usecols=["txId", "timestep", "label"],
            dtype={"txId": "int64", "timestep": "int16", "label": "int8"},
        )
        if mapping[["txId", "timestep", "label"]].isna().any().any():
            raise ValueError(f"The processed transaction mapping contains missing values: {NODE_ID_MAPPING_PATH}")
        if mapping["txId"].duplicated().any():
            raise ValueError(f"The processed transaction mapping contains duplicate IDs: {NODE_ID_MAPPING_PATH}")
        if not mapping["label"].isin([-1, 0, 1]).all():
            raise ValueError(f"The processed transaction mapping contains unsupported labels: {NODE_ID_MAPPING_PATH}")
        if not mapping["timestep"].between(1, 49).all():
            raise ValueError(f"The processed transaction mapping contains an invalid timestep: {NODE_ID_MAPPING_PATH}")

        metadata = mapping.rename(columns={"txId": "tx_id"})
        metadata["tx_id_str"] = metadata["tx_id"].astype(str)
        metadata["ground_truth"] = metadata["label"].map(
            {1: "Illicit", 0: "Licit", -1: "Unknown (-1)"}
        )
        return metadata[["tx_id", "tx_id_str", "timestep", "label", "ground_truth"]]

    classes = pd.read_csv(classes_path, dtype={"class": str})
    if not {"txId", "class"}.issubset(classes.columns):
        raise ValueError(f"Expected txId and class columns in {classes_path}")

    features = pd.read_csv(
        features_path,
        header=None,
        usecols=[0, 1],
        names=["tx_id", "timestep"],
    )
    metadata = features.merge(
        classes[["txId", "class"]],
        left_on="tx_id",
        right_on="txId",
        how="left",
        validate="one_to_one",
    )
    if metadata["class"].isna().any():
        raise ValueError("Some feature transaction IDs have no matching raw class label.")

    labels = metadata["class"].str.strip().str.lower()
    metadata["label"] = labels.map({"1": 1, "2": 0, "unknown": -1})
    if metadata["label"].isna().any():
        raise ValueError("The raw class file contains an unsupported label value.")
    metadata["label"] = metadata["label"].astype(int)
    metadata["tx_id"] = metadata["tx_id"].astype(int)
    metadata["tx_id_str"] = metadata["tx_id"].astype(str)
    metadata["timestep"] = metadata["timestep"].astype(int)
    metadata["ground_truth"] = metadata["label"].map(
        {1: "Illicit", 0: "Licit", -1: "Unknown (-1)"}
    )
    return metadata[["tx_id", "tx_id_str", "timestep", "label", "ground_truth"]]


def dataset_class_counts(classes_path: Path = CLASSES_CSV) -> Dict[str, Any]:
    """Count the raw Elliptic class labels and compute licit/illicit imbalance."""
    classes = pd.read_csv(classes_path, dtype={"class": str})
    if not {"txId", "class"}.issubset(classes.columns):
        raise ValueError(f"Expected txId and class columns in {classes_path}")

    labels = classes["class"].str.strip().str.lower()
    counts = {
        "illicit": int((labels == "1").sum()),
        "licit": int((labels == "2").sum()),
        "unknown": int((labels == "unknown").sum()),
    }
    counts["labeled_total"] = counts["licit"] + counts["illicit"]
    counts["imbalance_ratio_licit_to_illicit"] = (
        counts["licit"] / counts["illicit"] if counts["illicit"] else None
    )
    return counts


def dataset_transaction_ids(classes_path: Path = CLASSES_CSV) -> set[int]:
    """Read the numeric txIds from the supplied raw Elliptic class file."""
    classes = pd.read_csv(classes_path, usecols=["txId"])
    return set(classes["txId"].astype(int).tolist())


def ground_truth_disclosure(
    bundle: RuntimeBundle,
    transaction_id: int,
    *,
    prediction_complete: bool,
    reveal: bool = False,
) -> Dict[str, Any]:
    """Return a label only after inference and an explicit reveal action."""
    tx_id = int(transaction_id)
    if tx_id not in bundle.tx_lookup:
        raise KeyError(f"Transaction ID {tx_id} was not found in the processed Elliptic graph.")
    graph_position, local_index = bundle.tx_lookup[tx_id]
    label = int(bundle.temporal_graphs[graph_position].y[local_index].item())
    return ground_truth_label_disclosure(
        label, prediction_complete=prediction_complete, reveal=reveal
    )


def ground_truth_label_disclosure(
    label: int,
    *,
    prediction_complete: bool,
    reveal: bool = False,
) -> Dict[str, Any]:
    """Apply disclosure policy to a label already present in an inference result."""
    if label == -1:
        return {"available": False, "display": "Ground truth unavailable", "label": None}
    if not prediction_complete:
        return {"available": True, "display": "Hidden until after prediction", "label": None}
    if not reveal:
        return {"available": True, "display": "Hidden — select reveal after prediction", "label": None}
    return {
        "available": True,
        "display": "Illicit" if label == 1 else "Licit",
        "label": label,
    }


def load_saved_explanation(
    transaction_id: int,
    condition: str,
    explainer_seed: int = 42,
    bundle: Optional[RuntimeBundle] = None,
) -> Optional[Dict[str, Any]]:
    """Load an explanation only when its condition and checkpoint provenance match."""
    if condition not in V3_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")
    artifact_path = EXPLANATIONS_DIR / "live" / (
        f"tx_{int(transaction_id)}_{condition}_gnnexplainer_seed{int(explainer_seed)}.json"
    )
    if not artifact_path.is_file():
        return None

    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if (
        int(artifact.get("tx_id", -1)) != int(transaction_id)
        or artifact.get("condition") != condition
        or artifact.get("method") != "GNNExplainer"
        or int(artifact.get("explainer_seed", -1)) != int(explainer_seed)
    ):
        raise ValueError(f"Saved explanation metadata does not match {artifact_path}")
    required_metadata = (
        "model_version",
        "model_seed",
        "checkpoint_sha256",
        "explainer_seed",
    )
    missing_metadata = [key for key in required_metadata if artifact.get(key) is None]
    if missing_metadata:
        raise ValueError(
            f"Saved explanation at {artifact_path} is incompatible: missing provenance metadata "
            f"{', '.join(missing_metadata)}."
        )
    if bundle is not None:
        _load_runtime_models(bundle, (condition,))
        checkpoint = bundle.checkpoints[condition]
        checkpoint_config = checkpoint.get("model_config") or checkpoint.get("config") or {}
        feature_mode = checkpoint_config.get("feature_mode")
        if (
            artifact["model_version"] != checkpoint.get("model_version")
            or int(artifact["model_seed"]) != int(checkpoint.get("seed", -1))
            or artifact["checkpoint_sha256"] != checkpoint.get("checkpoint_sha256")
            or feature_mode != "all"
            or artifact.get("feature_mode", feature_mode) != feature_mode
        ):
            raise ValueError(
                f"Saved explanation at {artifact_path} was not generated from the selected "
                f"{condition} model checkpoint."
            )
        if "feature_mode" not in artifact:
            artifact["feature_mode"] = feature_mode
            artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    elif artifact.get("feature_mode") != "all":
        raise ValueError(
            f"Saved explanation at {artifact_path} is incompatible: feature_mode must be verified "
            "against the selected checkpoint."
        )
    artifact["saved_path"] = str(artifact_path)
    return artifact


def list_saved_explanations(
    transaction_id: int,
    condition: str,
    bundle: Optional[RuntimeBundle] = None,
) -> List[Dict[str, Any]]:
    """List existing saved GNNExplainer artifacts for one transaction and condition."""
    if condition not in V3_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")
    directory = EXPLANATIONS_DIR / "live"
    pattern = f"tx_{int(transaction_id)}_{condition}_gnnexplainer_seed*.json"
    artifacts = []
    for path in sorted(directory.glob(pattern)):
        try:
            seed = int(path.stem.rsplit("seed", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Invalid explainer seed in saved artifact name: {path}") from exc
        artifact = load_saved_explanation(transaction_id, condition, seed, bundle=bundle)
        if artifact is not None:
            artifacts.append(artifact)
    return artifacts


def select_dataset_transaction(
    transaction_id: int | str,
    bundle: Optional[RuntimeBundle] = None,
    dataset_ids: Optional[Iterable[int]] = None,
) -> int:
    """Validate a picker selection and return its numeric Elliptic txId."""
    raw_id = str(transaction_id).strip()
    if not re.fullmatch(r"[0-9]{1,20}", raw_id):
        raise ValueError("Enter a numeric Elliptic transaction ID.")
    tx_id = int(raw_id)
    if dataset_ids is not None and tx_id not in dataset_ids:
        raise ValueError("Selected transaction was not found in the processed Elliptic dataset.")
    if bundle is not None and tx_id not in bundle.tx_lookup:
        raise ValueError("Selected transaction was not found in the processed Elliptic dataset.")
    return tx_id


def search_dataset_transactions(
    bundle: Optional[RuntimeBundle] = None,
    id_query: str = "",
    label_filter: str = "All",
    timestep_filter: str | int = "All",
    page: int = 1,
    page_size: int = 20,
    metadata: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Fast, cached, paginated search over genuine processed Elliptic transaction nodes.
    Supports substring ID search, label filter, timestep filter, and bounded page slices.
    Returns exact string formatted IDs, page bounds, and total match counts.
    """
    if metadata is None:
        if bundle is None:
            metadata = load_raw_dataset_metadata()
        else:
            metadata = pd.DataFrame(get_dataset_metadata_index(bundle))

    filtered = metadata
    id_q = str(id_query).strip()
    if id_q:
        filtered = filtered[filtered["tx_id_str"].str.contains(id_q, regex=False)]

    if label_filter != "All":
        if label_filter == "Illicit":
            filtered = filtered[filtered["label"] == 1]
        elif label_filter == "Licit":
            filtered = filtered[filtered["label"] == 0]
        elif label_filter == "Unknown":
            filtered = filtered[filtered["label"] == -1]

    if timestep_filter != "All":
        try:
            ts_val = int(timestep_filter)
            filtered = filtered[filtered["timestep"] == ts_val]
        except (ValueError, TypeError):
            pass

    total_count = len(filtered)
    page_size = max(1, min(100, int(page_size)))
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page = max(1, min(total_pages, int(page)))

    start_idx = (page - 1) * page_size
    end_idx = min(start_idx + page_size, total_count)
    page_items = filtered.iloc[start_idx:end_idx].to_dict(orient="records")

    return {
        "items": page_items,
        "total_count": total_count,
        "page": page,
        "total_pages": total_pages,
        "page_size": page_size,
        "start_idx": start_idx + 1 if total_count > 0 else 0,
        "end_idx": end_idx,
    }



def list_unknown_candidates(
    bundle: RuntimeBundle,
    timesteps: Iterable[int] = range(35, 50),
    minimum_degree: int = 2,
    limit: int = 50,
) -> List[Dict[str, int]]:
    """Deterministically list unknown later-period nodes suitable for a demo."""
    ts_tuple = tuple(sorted(int(v) for v in timesteps))
    cache_key = (ts_tuple, int(minimum_degree), int(limit))
    if cache_key in _UNKNOWN_CANDIDATES_CACHE:
        return _UNKNOWN_CANDIDATES_CACHE[cache_key]

    allowed = set(ts_tuple)
    candidates: List[Dict[str, int]] = []
    for graph in bundle.temporal_graphs:
        timestep = int(graph.timestep)
        if timestep not in allowed:
            continue
        node_count = int(graph.y.numel())
        in_degree = graph.edge_index[1].bincount(minlength=node_count)
        out_degree = graph.edge_index[0].bincount(minlength=node_count)
        total_degree = in_degree + out_degree
        eligible = ((graph.y == -1) & (total_degree >= minimum_degree))
        candidate_indices = eligible.nonzero(as_tuple=False).view(-1).tolist()
        candidate_ids = graph.tx_id.tolist()
        candidate_degrees = total_degree.tolist()
        candidates.extend(
            {
                "tx_id": int(candidate_ids[index]),
                "timestep": timestep,
                "degree": int(candidate_degrees[index]),
            }
            for index in candidate_indices
        )
    candidates.sort(key=lambda row: (row["timestep"], row["tx_id"]))
    res = candidates[:limit]
    _UNKNOWN_CANDIDATES_CACHE[cache_key] = res
    return res


def get_package_versions() -> Dict[str, str]:
    """
    Return runtime package versions for artifact documentation using sys.version
    and importlib.metadata.version(). Handles uninstalled packages gracefully.
    """
    result: Dict[str, str] = {"python": sys.version.split()[0]}
    packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "torch": "torch",
        "torch_geometric": "torch-geometric",
        "streamlit": "streamlit",
        "sklearn": "scikit-learn",
    }
    for output_name, package_name in packages.items():
        try:
            result[output_name] = str(version(package_name))
        except PackageNotFoundError:
            result[output_name] = "not-installed"
        except Exception:
            result[output_name] = "unknown"
    return result


def compute_edge_selection(available_edges: int) -> Tuple[int, float]:
    """
    Documented non-degenerate edge selection rule:
    Let E be the number of edges in the two-hop explanation subgraph.
    Use: selected_edge_count = min(10, max(1, ceil(0.20 * E))) for E > 1
    Explicit boundary cases:
      - E = 0: selected_edge_count = 0, edge_sparsity = 1.0
      - E = 1: selected_edge_count = 1, edge_sparsity = 0.0
    For all E > 1: selected_edge_count < E strictly, and 0.0 < edge_sparsity < 1.0.
    """
    E = int(available_edges)
    if E <= 0:
        return 0, 1.0
    if E == 1:
        return 1, 0.0
    selected = min(10, max(1, int(math.ceil(0.20 * E))))
    sparsity = float(1.0 - (selected / E))
    return selected, sparsity


def compute_feature_selection(available_features: int = 165) -> Tuple[int, float]:
    """
    Documented feature selection rule:
    Select top 10 out of F features (default 165).
    feature_sparsity = 1 - (selected_feature_count / F).
    """
    F = int(available_features)
    if F <= 0:
        return 0, 1.0
    selected = min(10, F)
    sparsity = float(1.0 - (selected / F))
    return selected, sparsity


_PRED_CSV_CACHE: Dict[str, pd.DataFrame] = {}


def _get_cached_pred_csv(condition: str) -> pd.DataFrame:
    if condition not in _PRED_CSV_CACHE:
        from dashboard.utils import load_prediction_data
        _PRED_CSV_CACHE[condition] = load_prediction_data(condition)
    return _PRED_CSV_CACHE[condition]


def get_local_two_hop_probability(bundle: RuntimeBundle, tx_id: int, condition: str) -> float:
    """Compute isolated two-hop subgraph illicit probability in <1ms without GNNExplainer execution."""
    _load_runtime_models(bundle, (condition,))
    torch, k_hop_subgraph, _, _ = _runtime_imports()
    tx_id = int(tx_id)
    if tx_id not in bundle.tx_lookup:
        raise KeyError(f"Transaction {tx_id} is not present in the processed graph.")
    graph_position, local_index = bundle.tx_lookup[tx_id]
    graph = bundle.temporal_graphs[graph_position]
    model = bundle.models[condition]
    model.eval()
    x_full = graph.x.to(bundle.device)
    edge_full = graph.edge_index.to(bundle.device)
    subset, local_edges, mapping, _ = k_hop_subgraph(
        local_index,
        num_hops=2,
        edge_index=edge_full,
        relabel_nodes=True,
        num_nodes=graph.num_nodes,
        flow="source_to_target",
        directed=False,
    )
    local_x = x_full[subset]
    target_local = int(mapping.view(-1)[0].item())
    with torch.inference_mode():
        prob = float(torch.sigmoid(model(local_x, local_edges)[target_local].view(-1)[0]).item())
    return prob


def verify_transaction_alignment(bundle: RuntimeBundle, tx_id: int) -> Dict[str, Any]:
    """
    STEP 1: Verify full temporal-graph probabilities match saved prediction evidence.
    Raises ValueError immediately if live full-graph probability does not match saved evidence.
    """
    tx_id = int(tx_id)
    live = infer_transaction(bundle, tx_id)
    saved = {
        condition: _get_cached_pred_csv(condition)
        for condition in V3_CONDITIONS
    }
    matches = {
        condition: frame[frame["txId"].astype(int) == tx_id]
        for condition, frame in saved.items()
    }

    if any(frame.empty for frame in matches.values()):
        return {
            "tx_id": tx_id,
            "in_test_set": False,
            "status": "UNLABELLED_OR_DEVELOPMENT",
            "message": (
                f"Transaction {tx_id} is outside the saved labeled v3 test-prediction scope "
                "(steps 35–49). Live graph inference is separate."
            ),
            "live_probabilities": {
                condition: float(live["predictions"][condition]["probability"])
                for condition in V3_CONDITIONS
            },
        }

    reference = matches["C0"].iloc[0]
    for condition in V3_CONDITIONS:
        row = matches[condition].iloc[0]
        if (
            int(row["timestep"]) != int(reference["timestep"])
            or int(row["true_label"]) != int(reference["true_label"])
        ):
            raise ValueError(f"Saved {condition} test evidence is not aligned for tx {tx_id}.")
    if (
        int(reference["timestep"]) != int(live["timestep"])
        or int(reference["true_label"]) != int(live["label"])
    ):
        raise ValueError(
            f"Transaction metadata mismatch for tx {tx_id}: saved test period/label does not "
            "match the live temporal graph."
        )

    alignment = {}
    tolerance = 1.1e-6
    for condition in V3_CONDITIONS:
        saved_probability = float(matches[condition]["probability"].iloc[0])
        live_probability = float(live["predictions"][condition]["probability"])
        difference = abs(saved_probability - live_probability)
        alignment[condition] = {
            "saved": saved_probability,
            "live": live_probability,
            "abs_diff": difference,
            "aligned": difference <= tolerance,
        }
    mismatches = {
        condition: values
        for condition, values in alignment.items()
        if not values["aligned"]
    }
    if mismatches:
        raise ValueError(
            f"Transaction alignment mismatch for tx {tx_id}: "
            + "; ".join(
                f"{condition}: live={values['live']:.8f}, saved={values['saved']:.8f}, "
                f"diff={values['abs_diff']:.8e}"
                for condition, values in mismatches.items()
            )
        )

    return {
        "tx_id": tx_id,
        "in_test_set": True,
        "status": "ALIGNED_AND_VERIFIED",
        "tolerance": tolerance,
        "label": int(reference["true_label"]),
        "timestep": int(reference["timestep"]),
        **alignment,
    }


def _target_confidence(probability: float, target_class: int) -> float:
    return float(probability if target_class == 1 else 1.0 - probability)


def explanation_input_fingerprint(bundle, tx_id, condition):
    """Bind cache to actual current weights, graph tensors, threshold and schema.

    Deliberately fail closed if runtime data is absent. Seeds alone are not
    checkpoint identities. Hashing has a cost but prevents stale scientific output.
    """
    _load_runtime_models(bundle, (condition,))
    import torch
    graph_position, _ = bundle.tx_lookup[int(tx_id)]
    graph = bundle.temporal_graphs[graph_position]
    h = hashlib.sha256(b"explanation-cache-v3-feature-fidelity")
    def add_tensor(name, tensor):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    for name, tensor in sorted(bundle.models[condition].state_dict().items()):
        add_tensor("model:" + name, tensor)
    for name in ("x", "edge_index", "y", "tx_id"):
        value = getattr(graph, name, None)
        if value is not None:
            add_tensor("graph:" + name, value)
    h.update(str((int(tx_id), condition, float(bundle.thresholds[condition]))).encode())
    checkpoint = bundle.checkpoints[condition]
    h.update(
        json.dumps(
            {
                "model_version": checkpoint.get("model_version"),
                "model_seed": checkpoint.get("seed"),
                "checkpoint_sha256": checkpoint.get("checkpoint_sha256"),
            },
            sort_keys=True,
        ).encode()
    )
    h.update(json.dumps(get_package_versions(), sort_keys=True).encode())
    return h.hexdigest()


def explain_transaction(
    bundle: RuntimeBundle,
    tx_id: int,
    condition: str,
    explainer_seed: int = 42,
    epochs: int = 200,
    save_artifact: bool = True,
    reuse_existing: bool = True,
) -> Dict[str, Any]:
    """Generate a real two-hop GNNExplainer artifact with non-degenerate edge and feature selection."""
    if condition not in V3_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")

    _load_runtime_models(bundle, (condition,))
    destination = EXPLANATIONS_DIR / "live"
    artifact_path = destination / (
        f"tx_{int(tx_id)}_{condition}_gnnexplainer_seed{int(explainer_seed)}.json"
    )
    input_fingerprint = explanation_input_fingerprint(bundle, tx_id, condition)
    checkpoint = bundle.checkpoints[condition]
    expected_model_seed = int(checkpoint.get("seed", V3_MODEL_SEED))
    expected_checkpoint_sha256 = checkpoint.get("checkpoint_sha256")
    checkpoint_config = checkpoint.get("model_config") or checkpoint.get("config") or {}
    feature_mode = checkpoint_config.get("feature_mode")
    if feature_mode != "all":
        raise ValueError(
            f"The selected {condition} checkpoint is not a verified all-feature v3 model."
        )

    # Requirements 11 & 12: Reuse an artifact only when transaction ID, condition,
    # model seed, explainer seed, epochs and selection rule all match.
    if reuse_existing and artifact_path.exists():
        try:
            cached = json.loads(artifact_path.read_text(encoding="utf-8"))
            cached_rule = cached.get("selection_rule", {})
            rule_formula = cached_rule.get("formula_string", "")
            cached_versions = cached.get("package_versions", {})

            if (
                int(cached.get("tx_id", -1)) == int(tx_id)
                and cached.get("condition") == condition
                and int(cached.get("model_seed", -1)) == expected_model_seed
                and cached.get("model_version")
                == checkpoint.get("model_version", "unspecified")
                and cached.get("checkpoint_sha256") == expected_checkpoint_sha256
                and cached.get("feature_mode", feature_mode) == feature_mode
                and int(cached.get("explainer_seed", -1)) == int(explainer_seed)
                and int(cached.get("epochs", -1)) == int(epochs)
                and rule_formula == "selected_edge_count = min(10, max(1, ceil(0.20 * E)))"
                and "preservation_gap" in cached
                and "streamlit" in cached_versions
                and cached.get("input_fingerprint") == input_fingerprint
            ):
                if "feature_mode" not in cached:
                    cached["feature_mode"] = feature_mode
                    artifact_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
                cached["saved_path"] = str(artifact_path)
                return cached
        except Exception:
            pass  # Fall through to genuine execution if corrupted or mismatch

    torch, k_hop_subgraph, _, GNNExplainerInterface = _runtime_imports()
    tx_id = int(tx_id)
    if tx_id not in bundle.tx_lookup:
        raise KeyError(f"Transaction {tx_id} is not present in the processed graph.")

    graph_position, local_index = bundle.tx_lookup[tx_id]
    graph = bundle.temporal_graphs[graph_position]
    model = bundle.models[condition]
    model.eval()
    x_full = graph.x.to(bundle.device)
    edge_full = graph.edge_index.to(bundle.device)

    # 1. Full temporal-graph probability (STEP 1)
    with torch.no_grad():
        full_probability = float(
            torch.sigmoid(model(x_full, edge_full)[local_index].view(-1)[0]).item()
        )

    # 2. Extract two-hop directed subgraph
    subset, local_edges, mapping, _ = k_hop_subgraph(
        local_index,
        num_hops=2,
        edge_index=edge_full,
        relabel_nodes=True,
        num_nodes=graph.num_nodes,
        flow="source_to_target",
        directed=False,
    )
    local_x = x_full[subset]
    target_local = int(mapping.view(-1)[0].item())

    # 3. Two-hop isolated subgraph probability (STEP 1)
    with torch.no_grad():
        local_probability = float(
            torch.sigmoid(model(local_x, local_edges)[target_local].view(-1)[0]).item()
        )

    # 4. GNNExplainer target native binary class and baseline confidence
    target_class = int(local_probability >= 0.5)
    baseline_confidence = _target_confidence(local_probability, target_class)

    # 5. Deterministic GNNExplainer execution
    from src.train import set_all_seeds
    set_all_seeds(int(explainer_seed))
    torch.manual_seed(int(explainer_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(explainer_seed))
    explainer = GNNExplainerInterface(model=model, epochs=int(epochs), lr=0.01)
    started = perf_counter()
    raw = explainer.explain(local_x, local_edges, target_local)
    runtime_seconds = perf_counter() - started

    feature_mask = np.asarray(raw["feat_mask"], dtype=float).reshape(-1)
    edge_mask = np.asarray(raw["edge_mask"], dtype=float).reshape(-1)

    # STEP 2: Non-degenerate selection rules
    available_feature_count = int(len(feature_mask))
    selected_feature_count, feature_sparsity = compute_feature_selection(available_feature_count)
    feature_order = np.argsort(feature_mask)[::-1].copy()[:selected_feature_count]

    available_edge_count = int(local_edges.shape[1])
    selected_edge_count, edge_sparsity = compute_edge_selection(available_edge_count)
    edge_order = np.argsort(edge_mask)[::-1].copy()[:selected_edge_count]

    subset_cpu = subset.detach().cpu()
    edges_cpu = local_edges.detach().cpu()
    top_features = [
        {
            "feature_index": int(index),
            "feature_name": f"feature_{int(index) + 1}",
            "group": "local" if int(index) < 93 else "aggregated",
            "importance": float(feature_mask[index]),
            "value": float(local_x[target_local, int(index)].detach().cpu().item()),
        }
        for index in feature_order
    ]

    top_edges = []
    for edge_position in edge_order:
        local_src = int(edges_cpu[0, edge_position].item())
        local_dst = int(edges_cpu[1, edge_position].item())
        global_src = int(subset_cpu[local_src].item())
        global_dst = int(subset_cpu[local_dst].item())
        top_edges.append(
            {
                "source_tx_id": int(graph.tx_id[global_src].item()),
                "target_tx_id": int(graph.tx_id[global_dst].item()),
                "importance": float(edge_mask[edge_position]),
            }
        )

    # STEP 3: Genuine edge fidelity (preserved vs removed)
    keep_mask = torch.zeros(available_edge_count, dtype=torch.bool, device=local_edges.device)
    if selected_edge_count > 0:
        selected_edge_positions = torch.as_tensor(
            edge_order, dtype=torch.long, device=local_edges.device
        )
        keep_mask[selected_edge_positions] = True

    kept_edges = local_edges[:, keep_mask]
    removed_edges = local_edges[:, ~keep_mask]
    with torch.no_grad():
        preserved_probability = float(
            torch.sigmoid(model(local_x, kept_edges)[target_local].view(-1)[0]).item()
        )
        removed_probability = float(
            torch.sigmoid(model(local_x, removed_edges)[target_local].view(-1)[0]).item()
        )
    preserved_confidence = _target_confidence(preserved_probability, target_class)
    removed_confidence = _target_confidence(removed_probability, target_class)

    preservation_gap = float(abs(baseline_confidence - preserved_confidence))
    removal_drop = float(baseline_confidence - removed_confidence)

    # Target-node feature perturbation, separate from edge-only fidelity.
    # Zero is an explicit ablation baseline, NOT proof of causal relevance.
    kept_x = local_x.clone()
    removed_x = local_x.clone()
    selected = torch.as_tensor(feature_order, dtype=torch.long, device=local_x.device)
    kept_x[target_local] = 0
    kept_x[target_local, selected] = local_x[target_local, selected]
    removed_x[target_local, selected] = 0
    with torch.no_grad():
        kept_feature_prob = float(torch.sigmoid(model(kept_x, local_edges)[target_local]).item())
        removed_feature_prob = float(torch.sigmoid(model(removed_x, local_edges)[target_local]).item())

    artifact: Dict[str, Any] = {
        "input_fingerprint": input_fingerprint,
        "feature_fidelity": {
            "scope": "target-node features; unchanged neighbours and edges",
            "baseline": "zero ablation; may be out of distribution",
            "preservation_gap": abs(baseline_confidence - _target_confidence(kept_feature_prob, target_class)),
            "removal_drop": baseline_confidence - _target_confidence(removed_feature_prob, target_class),
        },
        "verified": True,
        "method": "GNNExplainer",
        "condition": condition,
        "model_version": checkpoint.get("model_version", "unspecified"),
        "feature_mode": feature_mode,
        "checkpoint_path": checkpoint.get("checkpoint_path"),
        "checkpoint_sha256": expected_checkpoint_sha256,
        "model_seed": expected_model_seed,
        "test_steps": V3_TEST_STEPS,
        "explainer_seed": int(explainer_seed),
        "epochs": int(epochs),
        "tx_id": tx_id,
        "timestep": int(graph.timestep),
        "dataset_label": int(graph.y[local_index].item()),
        "dataset_label_name": {1: "Illicit", 0: "Licit", -1: "Unknown"}.get(
            int(graph.y[local_index].item()), "Unknown"
        ),
        # STEP 1: Probabilities clearly separated
        "full_graph_illicit_probability": full_probability,
        "local_two_hop_illicit_probability": local_probability,
        "local_approximation_absolute_error": abs(full_probability - local_probability),
        "operational_threshold": float(bundle.thresholds[condition]),
        "operational_prediction": int(full_probability >= bundle.thresholds[condition]),
        "explainer_target_native_class": target_class,
        # STEP 3: Confidences and fidelity metrics
        "original_target_confidence": baseline_confidence,
        "retained_evidence_target_confidence": preserved_confidence,
        "removed_evidence_target_confidence": removed_confidence,
        "preservation_gap": preservation_gap,
        "removal_drop": removal_drop,
        "edge_fidelity_preservation_gap": preservation_gap,  # backwards compatibility
        "edge_fidelity_removal_drop": removal_drop,  # backwards compatibility
        # STEP 2: Selection stats
        "two_hop_node_count": int(local_x.shape[0]),
        "two_hop_edge_count": available_edge_count,
        "available_edge_count": available_edge_count,
        "selected_edge_count": selected_edge_count,
        "edge_sparsity": edge_sparsity,
        "available_feature_count": available_feature_count,
        "selected_feature_count": selected_feature_count,
        "feature_sparsity": feature_sparsity,
        "top_k_features": selected_feature_count,
        "top_k_edges": selected_edge_count,
        "feature_mask": [float(value) for value in feature_mask],
        "edge_mask": [float(value) for value in edge_mask],
        "runtime_seconds": float(runtime_seconds),
        "selection_rule": {
            "feature_rule": "Select top 10 out of F features (feature_sparsity = 1 - 10/F)",
            "edge_rule": "selected_edge_count = min(10, max(1, ceil(0.20 * E))) for E > 1; 0 for E=0; 1 for E=1",
            "formula_string": "selected_edge_count = min(10, max(1, ceil(0.20 * E)))",
            "available_edge_count": available_edge_count,
            "selected_edge_count": selected_edge_count,
            "available_feature_count": available_feature_count,
            "selected_feature_count": selected_feature_count,
        },
        "top_features": top_features,
        "top_edges": top_edges,
        "package_versions": get_package_versions(),
        "interpretation_notes": [
            "The operational decision uses the validation-tuned threshold on the full graph.",
            "GNNExplainer targets the model's native binary output boundary at 0.5.",
            "Preservation gap = abs(original target confidence - retained-evidence target confidence). Lower is better.",
            "Removal drop = original target confidence - confidence after removing evidence. A larger positive drop indicates influential evidence.",
            "This single explanation is not a stability or model-seed reproducibility result.",
        ],
    }

    if save_artifact:
        destination = EXPLANATIONS_DIR / "live"
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / (
            f"tx_{tx_id}_{condition}_gnnexplainer_seed{int(explainer_seed)}.json"
        )
        if path.exists():
            # Preserve superseded cache bytes before replacing the live view.
            old_bytes = path.read_bytes()
            history = destination / "_history"
            history.mkdir(exist_ok=True)
            old_path = history / (path.stem + "_" + hashlib.sha256(old_bytes).hexdigest() + ".json")
            if not old_path.exists():
                old_path.write_bytes(old_bytes)
        path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
        artifact["saved_path"] = str(path)
    return artifact


def explanation_run_stability(artifacts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute pairwise top-k Jaccard stability across repeated explainer runs.
    Calculates all pairwise combinations (10 pairs for 5 seeds).
    """
    if not artifacts:
        return {
            "run_count": 0,
            "pair_count": 0,
            "pairwise_comparisons": [],
            "feature_mask_status": "missing",
            "edge_mask_status": "missing",
            "selection_rule": {},
            "available_feature_count": None,
            "selected_feature_count": None,
            "available_edge_count": None,
            "selected_edge_count": None,
            "mean_top_feature_jaccard": None,
            "std_top_feature_jaccard": None,
            "min_top_feature_jaccard": None,
            "max_top_feature_jaccard": None,
            "mean_top_edge_jaccard": None,
            "std_top_edge_jaccard": None,
            "min_top_edge_jaccard": None,
            "max_top_edge_jaccard": None,
            "mean_preservation_gap": None,
            "std_preservation_gap": None,
            "min_preservation_gap": None,
            "max_preservation_gap": None,
            "mean_removal_drop": None,
            "std_removal_drop": None,
            "min_removal_drop": None,
            "max_removal_drop": None,
            "mean_feature_sparsity": None,
            "std_feature_sparsity": None,
            "mean_edge_sparsity": None,
            "std_edge_sparsity": None,
            "mean_runtime_seconds": None,
            "std_runtime_seconds": None,
            "scope": "single-transaction explainer-seed stability on one trained model checkpoint",
            "not_model_seed_reproducibility": True,
        }

    identity_fields = (
        "tx_id",
        "condition",
        "model_seed",
        "model_version",
        "checkpoint_sha256",
        "feature_mode",
        "method",
    )
    expected_identity = tuple(artifacts[0].get(field) for field in identity_fields)
    if any(value is None for value in expected_identity):
        raise ValueError("Explanation artifacts are missing required model provenance.")
    if any(
        tuple(artifact.get(field) for field in identity_fields) != expected_identity
        for artifact in artifacts[1:]
    ):
        raise ValueError("Explanation artifacts do not share transaction/model provenance.")
    if expected_identity[5] != "all" or expected_identity[6] != "GNNExplainer":
        raise ValueError("Reliability requires v3 all-feature GNNExplainer artifacts.")

    seeds = [int(artifact["explainer_seed"]) for artifact in artifacts]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Explanation artifacts contain duplicate explainer seeds.")

    def feature_set(artifact):
        return {int(row["feature_index"]) for row in artifact.get("top_features", [])}

    def edge_set(artifact):
        return {
            (int(row["source_tx_id"]), int(row["target_tx_id"]))
            for row in artifact.get("top_edges", [])
        }

    def jaccard(left, right):
        union = left | right
        return float(len(left & right) / len(union)) if union else None

    feature_sets = [feature_set(artifact) for artifact in artifacts]
    edge_sets = [edge_set(artifact) for artifact in artifacts]
    feature_constant = len({frozenset(mask) for mask in feature_sets}) == 1
    edge_constant = len({frozenset(mask) for mask in edge_sets}) == 1
    feature_status = (
        "missing" if any(not mask for mask in feature_sets)
        else "constant selected masks" if feature_constant
        else "valid"
    )
    edge_status = (
        "missing" if any(not mask for mask in edge_sets)
        else "constant selected masks" if edge_constant
        else "valid"
    )

    pairwise_records = []
    feature_scores = []
    edge_scores = []
    for left_index in range(len(artifacts)):
        for right_index in range(left_index + 1, len(artifacts)):
            feature_score = jaccard(feature_sets[left_index], feature_sets[right_index])
            edge_score = jaccard(edge_sets[left_index], edge_sets[right_index])
            if feature_status == "valid" and feature_score is not None:
                feature_scores.append(feature_score)
            if edge_status == "valid" and edge_score is not None:
                edge_scores.append(edge_score)
            pairwise_records.append(
                {
                    "pair": [seeds[left_index], seeds[right_index]],
                    "feature_jaccard": (
                        feature_score if feature_status == "valid" else None
                    ),
                    "edge_jaccard": edge_score if edge_status == "valid" else None,
                    "feature_status": feature_status,
                    "edge_status": edge_status,
                }
            )

    def stats(values):
        if not values:
            return (None, None, None, None)
        return (
            float(np.mean(values)),
            float(np.std(values)),
            float(np.min(values)),
            float(np.max(values)),
        )

    feature_stats = stats(feature_scores)
    edge_stats = stats(edge_scores)

    def numeric_values(key):
        values = [float(artifact[key]) for artifact in artifacts if artifact.get(key) is not None]
        return [value for value in values if math.isfinite(value)]

    def scalar_stats(key):
        values = numeric_values(key)
        return (float(np.mean(values)), float(np.std(values))) if values else (None, None)

    preservation = numeric_values("preservation_gap")
    removal = numeric_values("removal_drop")
    feature_sparsities = numeric_values("feature_sparsity")
    edge_sparsities = numeric_values("edge_sparsity")
    runtimes = numeric_values("runtime_seconds")

    return {
        "run_count": len(artifacts),
        "pair_count": len(pairwise_records),
        "pairwise_comparisons": pairwise_records,
        "feature_mask_status": feature_status,
        "edge_mask_status": edge_status,
        "undefined_feature_pair_count": sum(
            record["feature_jaccard"] is None for record in pairwise_records
        ),
        "undefined_edge_pair_count": sum(
            record["edge_jaccard"] is None for record in pairwise_records
        ),
        "mean_top_feature_jaccard": feature_stats[0],
        "std_top_feature_jaccard": feature_stats[1],
        "min_top_feature_jaccard": feature_stats[2],
        "max_top_feature_jaccard": feature_stats[3],
        "mean_top_edge_jaccard": edge_stats[0],
        "std_top_edge_jaccard": edge_stats[1],
        "min_top_edge_jaccard": edge_stats[2],
        "max_top_edge_jaccard": edge_stats[3],
        "mean_preservation_gap": scalar_stats("preservation_gap")[0],
        "std_preservation_gap": scalar_stats("preservation_gap")[1],
        "min_preservation_gap": float(np.min(preservation)) if preservation else None,
        "max_preservation_gap": float(np.max(preservation)) if preservation else None,
        "mean_removal_drop": scalar_stats("removal_drop")[0],
        "std_removal_drop": scalar_stats("removal_drop")[1],
        "min_removal_drop": float(np.min(removal)) if removal else None,
        "max_removal_drop": float(np.max(removal)) if removal else None,
        "mean_feature_sparsity": scalar_stats("feature_sparsity")[0],
        "std_feature_sparsity": scalar_stats("feature_sparsity")[1],
        "mean_edge_sparsity": scalar_stats("edge_sparsity")[0],
        "std_edge_sparsity": scalar_stats("edge_sparsity")[1],
        "mean_runtime_seconds": scalar_stats("runtime_seconds")[0],
        "std_runtime_seconds": scalar_stats("runtime_seconds")[1],
        "scope": "single-transaction explainer-seed stability on one trained model checkpoint",
        "not_model_seed_reproducibility": True,
        "selection_rule": artifacts[0].get("selection_rule", {}),
        "available_edge_count": artifacts[0].get("available_edge_count", 0),
        "selected_edge_count": artifacts[0].get("selected_edge_count", 0),
        "available_feature_count": artifacts[0].get("available_feature_count", 0),
        "selected_feature_count": artifacts[0].get("selected_feature_count", 0),
    }


def compute_condition_stability(
    bundle: RuntimeBundle,
    tx_id: int,
    condition: str,
    explainer_seeds: Optional[List[int]] = None,
    epochs: int = 200,
    save_artifact: bool = True,
) -> Dict[str, Any]:
    """
    Run/resume GNNExplainer for one transaction and checkpoint, then summarize valid artifacts.
    Existing provenance-matched runs are reused by explain_transaction.
    """
    if condition not in V3_CONDITIONS:
        raise ValueError("Condition must be one of C0, C1, or C2.")
    if explainer_seeds is None:
        explainer_seeds = [42, 43, 44, 45, 46]

    artifacts: List[Dict[str, Any]] = []
    failed_runs: Dict[str, str] = {}
    for seed in explainer_seeds:
        try:
            artifact = explain_transaction(
                bundle,
                tx_id=tx_id,
                condition=condition,
                explainer_seed=seed,
                epochs=epochs,
                save_artifact=save_artifact,
            )
            artifacts.append(artifact)
        except Exception as exc:
            failed_runs[str(int(seed))] = f"{type(exc).__name__}: {exc}"

    stability = explanation_run_stability(artifacts)
    checkpoint = bundle.checkpoints.get(condition, {})
    summary: Dict[str, Any] = {
        "verified": (
            len(artifacts) == len(explainer_seeds)
            and not failed_runs
            and all(artifact.get("verified") is True for artifact in artifacts)
        ),
        "status": (
            "complete"
            if len(artifacts) == len(explainer_seeds) and not failed_runs
            else "partial" if artifacts else "unavailable"
        ),
        "label": "Single-transaction explainer-seed stability on one trained model checkpoint",
        "scope": "single-transaction explainer-seed stability",
        "not_model_seed_reproducibility": True,
        "tx_id": int(tx_id),
        "condition": condition,
        "feature_mode": (checkpoint.get("model_config") or checkpoint.get("config") or {}).get(
            "feature_mode"
        ),
        "model_seed": int(checkpoint.get("seed", 42)),
        "model_version": checkpoint.get("model_version"),
        "checkpoint_sha256": checkpoint.get("checkpoint_sha256"),
        "explainer_seeds": [int(s) for s in explainer_seeds],
        "completed_seeds": sorted(int(artifact["explainer_seed"]) for artifact in artifacts),
        "missing_seeds": sorted(
            set(int(seed) for seed in explainer_seeds)
            - {int(artifact["explainer_seed"]) for artifact in artifacts}
        ),
        "failed_runs": failed_runs,
        "expected_run_count": len(explainer_seeds),
        "run_count": len(artifacts),
        "pair_count": stability["pair_count"],
        "selection_rule": stability.get("selection_rule", {}),
        "available_feature_count": stability.get("available_feature_count"),
        "selected_feature_count": stability.get("selected_feature_count"),
        "available_edge_count": stability.get("available_edge_count"),
        "selected_edge_count": stability.get("selected_edge_count"),
        "feature_mask_status": stability.get("feature_mask_status", "missing"),
        "edge_mask_status": stability.get("edge_mask_status", "missing"),
        "undefined_feature_pair_count": stability.get("undefined_feature_pair_count", 0),
        "undefined_edge_pair_count": stability.get("undefined_edge_pair_count", 0),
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
        "package_versions": get_package_versions(),
    }

    if save_artifact:
        EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)
        benchmark_dir = EXPLANATIONS_DIR / "reliability"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        live_dir = EXPLANATIONS_DIR / "live"
        live_dir.mkdir(parents=True, exist_ok=True)

        summary_json = json.dumps(summary, indent=2)
        bench_path = benchmark_dir / f"tx_{tx_id}_{condition}_reliability_summary.json"
        bench_path.write_text(summary_json, encoding="utf-8")

        live_path = live_dir / f"tx_{tx_id}_{condition}_reliability_summary.json"
        live_path.write_text(summary_json, encoding="utf-8")

        summary["saved_path"] = str(bench_path)

    summary["artifacts"] = artifacts
    return summary


def _condition_pair_consistency(
    left_summary: Dict[str, Any],
    right_summary: Dict[str, Any],
    tx_id: int,
) -> Dict[str, Any]:
    left_condition = str(left_summary.get("condition", ""))
    right_condition = str(right_summary.get("condition", ""))
    if (
        left_condition not in V3_CONDITIONS
        or right_condition not in V3_CONDITIONS
        or left_condition == right_condition
    ):
        raise ValueError("Cross-condition consistency requires two distinct C0/C1/C2 conditions.")
    if (
        int(left_summary.get("tx_id", -1)) != int(tx_id)
        or int(right_summary.get("tx_id", -1)) != int(tx_id)
    ):
        raise ValueError("Cross-condition summaries must refer to the same selected transaction.")
    if (
        left_summary.get("model_version") != right_summary.get("model_version")
        or int(left_summary.get("model_seed", -1)) != int(right_summary.get("model_seed", -2))
        or left_summary.get("feature_mode") != right_summary.get("feature_mode")
    ):
        raise ValueError(
            "Cross-condition summaries must use the same model version, model seed, and feature mode."
        )

    left_artifacts = left_summary.get("artifacts", [])
    right_artifacts = right_summary.get("artifacts", [])
    for condition, summary, artifacts in (
        (left_condition, left_summary, left_artifacts),
        (right_condition, right_summary, right_artifacts),
    ):
        if summary.get("feature_mode", "all") != "all":
            raise ValueError(f"{condition} stability summary is not all-feature.")
        expected = (
            int(tx_id),
            condition,
            int(summary.get("model_seed", -1)),
            summary.get("model_version"),
            summary.get("checkpoint_sha256"),
        )
        if not expected[4]:
            raise ValueError(f"{condition} stability summary has no checkpoint fingerprint.")
        seen_seeds = set()
        for artifact in artifacts:
            if int(artifact.get("tx_id", -1)) != int(tx_id):
                raise ValueError(
                    "Cross-condition explanations must refer to the same selected transaction."
                )
            identity = (
                int(artifact.get("tx_id", -1)),
                artifact.get("condition"),
                int(artifact.get("model_seed", -1)),
                artifact.get("model_version"),
                artifact.get("checkpoint_sha256"),
            )
            if (
                identity != expected
                or artifact.get("feature_mode") != "all"
                or artifact.get("method") != "GNNExplainer"
            ):
                raise ValueError(
                    f"{condition} explanation metadata is incompatible with its selected checkpoint."
                )
            seed = int(artifact.get("explainer_seed", -1))
            if seed in seen_seeds:
                raise ValueError(f"{condition} has duplicate explanation artifacts for seed {seed}.")
            seen_seeds.add(seed)

    left_by_seed = {int(artifact["explainer_seed"]): artifact for artifact in left_artifacts}
    right_by_seed = {int(artifact["explainer_seed"]): artifact for artifact in right_artifacts}
    matched_seeds = sorted(set(left_by_seed) & set(right_by_seed))

    def jaccard(left: set, right: set) -> Optional[float]:
        union = left | right
        return float(len(left & right) / len(union)) if union else None

    def feature_set(artifact):
        return {int(row["feature_index"]) for row in artifact.get("top_features", [])}

    def edge_set(artifact):
        return {
            (int(row["source_tx_id"]), int(row["target_tx_id"]))
            for row in artifact.get("top_edges", [])
        }

    matched_features = []
    matched_edges = []
    seed_details = []
    for seed in matched_seeds:
        left_artifact = left_by_seed[seed]
        right_artifact = right_by_seed[seed]
        if (
            int(left_artifact.get("timestep", -1)) != int(right_artifact.get("timestep", -2))
            or int(left_artifact.get("dataset_label", -2))
            != int(right_artifact.get("dataset_label", -3))
        ):
            raise ValueError(
                f"Matched {left_condition}/{right_condition} explanations disagree on the "
                f"transaction timestep or label for explainer seed {seed}."
            )
        feature_score = jaccard(feature_set(left_artifact), feature_set(right_artifact))
        edge_score = jaccard(edge_set(left_artifact), edge_set(right_artifact))
        if feature_score is not None:
            matched_features.append(feature_score)
        if edge_score is not None:
            matched_edges.append(edge_score)
        seed_details.append(
            {
                "explainer_seed": seed,
                "feature_consistency": feature_score,
                "edge_consistency": edge_score,
                "feature_status": "valid" if feature_score is not None else "undefined empty masks",
                "edge_status": "valid" if edge_score is not None else "undefined empty masks",
            }
        )

    def stats(values):
        if not values:
            return (None, None, None, None)
        return (
            float(np.mean(values)),
            float(np.std(values)),
            float(np.min(values)),
            float(np.max(values)),
        )

    feature_stats = stats(matched_features)
    edge_stats = stats(matched_edges)
    paired_probabilities = [
        {
            "explainer_seed": seed,
            left_condition: float(left_by_seed[seed]["full_graph_illicit_probability"]),
            right_condition: float(right_by_seed[seed]["full_graph_illicit_probability"]),
            "probability_difference_right_minus_left": float(
                right_by_seed[seed]["full_graph_illicit_probability"]
                - left_by_seed[seed]["full_graph_illicit_probability"]
            ),
            left_condition + "_decision": int(left_by_seed[seed]["operational_prediction"]),
            right_condition + "_decision": int(right_by_seed[seed]["operational_prediction"]),
        }
        for seed in matched_seeds
    ]
    return {
        "condition_pair": [left_condition, right_condition],
        "status": "complete" if matched_seeds else "no matched explainer seeds",
        "matched_seeds": matched_seeds,
        "seed_count": len(matched_seeds),
        "feature_consistency_mean": feature_stats[0],
        "feature_consistency_std": feature_stats[1],
        "feature_consistency_min": feature_stats[2],
        "feature_consistency_max": feature_stats[3],
        "edge_consistency_mean": edge_stats[0],
        "edge_consistency_std": edge_stats[1],
        "edge_consistency_min": edge_stats[2],
        "edge_consistency_max": edge_stats[3],
        "undefined_feature_seed_count": len(matched_seeds) - len(matched_features),
        "undefined_edge_seed_count": len(matched_seeds) - len(matched_edges),
        "seed_details": seed_details,
        "paired_probabilities": paired_probabilities,
        "left_checkpoint_sha256": left_summary.get("checkpoint_sha256"),
        "right_checkpoint_sha256": right_summary.get("checkpoint_sha256"),
    }


def compute_multi_condition_consistency(
    stability_summaries: Dict[str, Dict[str, Any]],
    tx_id: int,
    save_artifact: bool = True,
) -> Dict[str, Any]:
    """Compare every available condition pair only on the same transaction and seed."""
    comparisons = []
    for left_index, left_condition in enumerate(V3_CONDITIONS):
        for right_condition in V3_CONDITIONS[left_index + 1 :]:
            if left_condition not in stability_summaries or right_condition not in stability_summaries:
                comparisons.append(
                    {
                        "condition_pair": [left_condition, right_condition],
                        "status": "missing condition summary",
                        "matched_seeds": [],
                        "seed_count": 0,
                        "feature_consistency_mean": None,
                        "edge_consistency_mean": None,
                    }
                )
                continue
            comparisons.append(
                _condition_pair_consistency(
                    stability_summaries[left_condition],
                    stability_summaries[right_condition],
                    tx_id,
                )
            )

    summary: Dict[str, Any] = {
        "verified": (
            len(comparisons) == 3
            and all(item["status"] == "complete" for item in comparisons)
        ),
        "label": "Cross-condition explanation consistency for matched transactions and explainer seeds",
        "not_stability_or_model_reproducibility": True,
        "tx_id": int(tx_id),
        "feature_mode": "all",
        "model_seed": V3_MODEL_SEED,
        "model_version": V3_MODEL_VERSION,
        "conditions": list(V3_CONDITIONS),
        "comparisons": comparisons,
        "package_versions": get_package_versions(),
    }
    if save_artifact:
        EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)
        for directory in (EXPLANATIONS_DIR / "reliability", EXPLANATIONS_DIR / "live"):
            directory.mkdir(parents=True, exist_ok=True)
        path_name = f"tx_{tx_id}_C0_vs_C1_vs_C2_consistency_summary.json"
        summary_json = json.dumps(summary, indent=2)
        benchmark_path = EXPLANATIONS_DIR / "reliability" / path_name
        live_path = EXPLANATIONS_DIR / "live" / path_name
        benchmark_path.write_text(summary_json, encoding="utf-8")
        live_path.write_text(summary_json, encoding="utf-8")
        summary["saved_path"] = str(benchmark_path)
    return summary


def compute_condition_consistency(
    stability_c0: Dict[str, Any],
    stability_c1: Dict[str, Any],
    tx_id: int,
    save_artifact: bool = True,
) -> Dict[str, Any]:
    """Backward-compatible two-condition consistency API, generalized to any pair."""
    comparison = _condition_pair_consistency(stability_c0, stability_c1, tx_id)
    left_condition, right_condition = comparison["condition_pair"]
    summary: Dict[str, Any] = {
        "verified": comparison["status"] == "complete",
        "label": "Explanation consistency between imbalance conditions",
        "description": (
            f"Cross-condition overlap between {left_condition} and {right_condition} "
            "for matched explainer seeds"
        ),
        "not_stability_or_model_reproducibility": True,
        "tx_id": int(tx_id),
        "model_version": stability_c0.get("model_version"),
        "feature_mode": "all",
        f"{left_condition}_checkpoint_sha256": comparison["left_checkpoint_sha256"],
        f"{right_condition}_checkpoint_sha256": comparison["right_checkpoint_sha256"],
        "condition_pair": comparison["condition_pair"],
        "matched_seeds": comparison["matched_seeds"],
        "seed_count": comparison["seed_count"],
        "feature_consistency_mean": comparison["feature_consistency_mean"],
        "feature_consistency_std": comparison["feature_consistency_std"],
        "feature_consistency_min": comparison["feature_consistency_min"],
        "feature_consistency_max": comparison["feature_consistency_max"],
        "edge_consistency_mean": comparison["edge_consistency_mean"],
        "edge_consistency_std": comparison["edge_consistency_std"],
        "edge_consistency_min": comparison["edge_consistency_min"],
        "edge_consistency_max": comparison["edge_consistency_max"],
        "undefined_feature_seed_count": comparison["undefined_feature_seed_count"],
        "undefined_edge_seed_count": comparison["undefined_edge_seed_count"],
        "seed_details": comparison["seed_details"],
        "paired_probabilities": comparison["paired_probabilities"],
        "package_versions": get_package_versions(),
    }
    if save_artifact:
        EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)
        benchmark_dir = EXPLANATIONS_DIR / "reliability"
        live_dir = EXPLANATIONS_DIR / "live"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        live_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"{left_condition}_vs_{right_condition}_consistency_summary.json"
        summary_json = json.dumps(summary, indent=2)
        benchmark_path = benchmark_dir / f"tx_{tx_id}_{suffix}"
        live_path = live_dir / f"tx_{tx_id}_{suffix}"
        benchmark_path.write_text(summary_json, encoding="utf-8")
        live_path.write_text(summary_json, encoding="utf-8")
        summary["saved_path"] = str(benchmark_path)
    return summary
