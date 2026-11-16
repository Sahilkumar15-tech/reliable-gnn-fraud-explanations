"""
Explainability & Explanation Reliability Module.
Wrappers for GNNExplainer, PGExplainer, and evaluation of quantitative explanation reliability metrics.
"""

from typing import Dict, Any, List, Optional, Tuple
import random
import numpy as np
from scipy.stats import spearmanr

try:
    import torch
    import torch.nn as nn
    from torch_geometric.explain import (
        Explainer,
        GNNExplainer as PyG_GNNExplainer,
        PGExplainer as PyG_PGExplainer
    )
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==========================================
# 1. Model Wrappers for Explainer Compatibility
# ==========================================

if TORCH_AVAILABLE:
    class ModelProbWrapper(nn.Module):
        """
        Wraps a node-level GNN model returning raw logits to output sigmoid probabilities [N, 1].
        
        Rationale:
        PyG Explainer configured with return_type='probs' evaluates cross-entropy loss
        directly on model outputs via log(pred). Passing raw logits results in taking
        the logarithm of negative numbers, producing NaNs. This wrapper guarantees
        the model strictly outputs valid probabilities in (0, 1).
        """
        def __init__(self, base_model: nn.Module):
            super().__init__()
            self.base_model = base_model

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            logits = self.base_model(x, edge_index)
            return torch.sigmoid(logits)
else:
    class ModelProbWrapper:
        pass


# ==========================================
# 2. Production Explainer Functions (Phase 1)
# ==========================================

def run_gnnexplainer(
    model: Any,
    graph: Any,
    node_idx: int,
    model_seed: int,
    explainer_seed: int,
    condition: Optional[str] = None,
    epochs: int = 200,
    lr: float = 0.01,
    model_version: str = "unspecified",
    checkpoint_sha256: Optional[str] = None,
    feature_mode: str = "unspecified",
) -> Dict[str, Any]:
    """
    Run genuine, seeded GNNExplainer on a specific node in a graph.
    
    Requirements & Invariants:
    - Uses PyG Explainer with GNNExplainer(epochs=epochs, lr=lr).
    - node_mask_type='common_attributes' (one shared feature mask).
    - edge_mask_type='object'.
    - model_config: mode='binary_classification', task_level='node', return_type='probs'.
    - Strict seeding: torch, numpy, random seeded immediately before Explainer init
      and immediately before explainer call.
    - Zero caching: fresh optimization every call.
    - Returns 165-dim raw feature mask, top-10 feature indices, and edge mask.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch and PyG are required to run GNNExplainer.")

    model.eval()
    wrapper = ModelProbWrapper(model)
    wrapper.eval()

    # Seed immediately before Explainer initialization
    random.seed(explainer_seed)
    np.random.seed(explainer_seed)
    torch.manual_seed(explainer_seed)

    explainer = Explainer(
        model=wrapper,
        algorithm=PyG_GNNExplainer(epochs=epochs, lr=lr),
        explanation_type="model",
        node_mask_type="common_attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="binary_classification",
            task_level="node",
            return_type="probs"
        )
    )

    x = graph.x.float()
    edge_index = graph.edge_index

    # Seed immediately before running explanation optimization
    random.seed(explainer_seed)
    np.random.seed(explainer_seed)
    torch.manual_seed(explainer_seed)

    exp = explainer(x, edge_index, index=node_idx)

    # Compute probability directly from model for verification
    with torch.no_grad():
        direct_prob = float(torch.sigmoid(model(x, edge_index)[node_idx]).item())

    # Metadata extraction
    timestep = int(graph.timestep.item()) if hasattr(graph.timestep, "item") else int(graph.timestep)
    tx_id = int(graph.tx_id[node_idx].item()) if hasattr(graph, "tx_id") else int(node_idx)
    true_label = int(graph.y[node_idx].item()) if (hasattr(graph, "y") and graph.y is not None) else -1

    # Feature mask: extract 165 floats for node_idx
    if exp.node_mask is not None:
        feat_mask_np = exp.node_mask.detach().cpu().numpy().flatten()
    else:
        feat_mask_np = np.zeros(x.shape[1], dtype=np.float32)

    feat_mask_list = [float(v) for v in feat_mask_np]
    top10_indices = [int(i) for i in np.argsort(feat_mask_np)[::-1][:10]]

    # Edge extraction on 2-hop computational subgraph of target node
    from torch_geometric.utils import k_hop_subgraph
    subset, sub_edge_index, mapping, edge_mask_bool = k_hop_subgraph(
        node_idx, 2, edge_index, relabel_nodes=False, num_nodes=graph.num_nodes
    )

    if exp.edge_mask is not None:
        sub_edge_mask = exp.edge_mask[edge_mask_bool].detach().cpu().numpy().flatten().tolist()
    else:
        sub_edge_mask = []

    src_nodes = [int(s) for s in sub_edge_index[0]]
    dst_nodes = [int(t) for t in sub_edge_index[1]]
    src_tx_ids = [int(graph.tx_id[s].item()) for s in sub_edge_index[0]] if hasattr(graph, "tx_id") else src_nodes
    dst_tx_ids = [int(graph.tx_id[t].item()) for t in sub_edge_index[1]] if hasattr(graph, "tx_id") else dst_nodes

    edge_identifiers = {
        "source_tx_id": src_tx_ids,
        "target_tx_id": dst_tx_ids,
        "source_node_idx": src_nodes,
        "target_node_idx": dst_nodes,
        "edge_index": [src_nodes, dst_nodes]
    }

    return {
        "condition": condition,
        "model_seed": int(model_seed),
        "model_version": str(model_version),
        "checkpoint_sha256": checkpoint_sha256,
        "feature_mode": str(feature_mode),
        "explainer_seed": int(explainer_seed),
        "tx_id": tx_id,
        "node_idx": int(node_idx),
        "timestep": timestep,
        "probability": direct_prob,
        "predicted_probability": direct_prob,
        "true_label": true_label,
        "feature_mask": feat_mask_list,
        "method": "GNNExplainer",
        "target_definition": "model native prediction at 0.5",
        "node_mask_type": "common_attributes",
        "epochs": int(epochs),
        "top10_feature_indices": top10_indices,
        "edge_identifiers": edge_identifiers,
        "edge_mask": [float(v) for v in sub_edge_mask]
    }


def run_pgexplainer(
    model: Any,
    graph: Any,
    node_idx: int,
    explainer_seed: int,
    epochs: int = 30,
    lr: float = 0.003,
    condition: Optional[str] = None,
    model_seed: Optional[int] = None,
    model_version: str = "unspecified",
    checkpoint_sha256: Optional[str] = None,
    feature_mode: str = "unspecified",
) -> Dict[str, Any]:
    """
    Run PGExplainer for edge-level post-hoc explanations.
    
    CRITICAL METHODOLOGICAL DISTINCTION:
    In PyTorch Geometric, PGExplainer produces EDGE MASKS ONLY (edge_mask_type='object')
    under phenomenon explanations. It does NOT produce node feature attributions.
    Any claim of 165-dim feature attributions from PGExplainer is invalid.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch and PyG are required to run PGExplainer.")

    model.eval()
    wrapper = ModelProbWrapper(model)
    wrapper.eval()

    random.seed(explainer_seed)
    np.random.seed(explainer_seed)
    torch.manual_seed(explainer_seed)

    pg_algo = PyG_PGExplainer(epochs=epochs, lr=lr)
    explainer = Explainer(
        model=wrapper,
        algorithm=pg_algo,
        explanation_type="phenomenon",
        node_mask_type=None,
        edge_mask_type="object",
        model_config=dict(
            mode="binary_classification",
            task_level="node",
            return_type="probs"
        )
    )

    x = graph.x.float()
    edge_index = graph.edge_index
    target = graph.y if (hasattr(graph, "y") and graph.y is not None) else torch.zeros(graph.num_nodes, dtype=torch.long)

    # Inductive training of the PGExplainer MLP for the target phenomenon
    for epoch in range(epochs):
        explainer.algorithm.train(epoch, wrapper, x, edge_index, target=target, index=node_idx)

    exp = explainer(x, edge_index, target=target, index=node_idx)
    edge_mask = exp.edge_mask.detach().cpu().numpy().flatten().tolist() if exp.edge_mask is not None else []

    with torch.no_grad():
        direct_prob = float(torch.sigmoid(model(x, edge_index)[node_idx]).item())

    timestep = int(graph.timestep.item()) if hasattr(graph.timestep, "item") else int(graph.timestep)
    tx_id = int(graph.tx_id[node_idx].item()) if hasattr(graph, "tx_id") else int(node_idx)

    return {
        "method": "PGExplainer",
        "condition": condition,
        "model_seed": int(model_seed) if model_seed is not None else None,
        "model_version": str(model_version),
        "checkpoint_sha256": checkpoint_sha256,
        "feature_mode": str(feature_mode),
        "explainer_seed": int(explainer_seed),
        "node_idx": int(node_idx),
        "tx_id": tx_id,
        "timestep": timestep,
        "probability": direct_prob,
        "edge_mask": edge_mask,
        "feature_mask": None,
        "note": "PGExplainer in PyG produces edge masks only; feature attributions are intentionally None."
    }


# ==========================================
# 3. Legacy Class Interfaces (Backward Compatibility)
# ==========================================

class GNNExplainerInterface:
    """
    Interface for instance-level mutual information explanation optimization.
    """
    def __init__(self, model: Any, epochs: int = 200, lr: float = 0.01):
        self.model = model
        self.epochs = epochs
        self.lr = lr
        self.wrapper = ModelProbWrapper(model) if (TORCH_AVAILABLE and model is not None) else None
        self.explainer = None
        
        if TORCH_AVAILABLE and model is not None:
            self.explainer = Explainer(
                model=self.wrapper,
                algorithm=PyG_GNNExplainer(epochs=epochs, lr=lr),
                explanation_type="model",
                node_mask_type="common_attributes",
                edge_mask_type="object",
                model_config=dict(mode="binary_classification", task_level="node", return_type="probs")
            )

    def explain(self, x: Any, edge_index: Any, node_idx: int) -> Dict[str, Any]:
        if not TORCH_AVAILABLE or self.explainer is None:
            raise RuntimeError(
                "GNNExplainer is unavailable. Install PyTorch/PyG and supply a trained model."
            )
            
        exp = self.explainer(x, edge_index, index=node_idx)
        feat_mask = exp.node_mask.detach().cpu().numpy().flatten() if exp.node_mask is not None else np.zeros(x.shape[1], dtype=np.float32)
        return {
            "node_idx": node_idx,
            "edge_mask": exp.edge_mask.detach().cpu().numpy() if exp.edge_mask is not None else np.array([]),
            "feat_mask": feat_mask
        }


class PGExplainerInterface:
    """
    Interface for parameterized global edge importance predictor.
    """
    def __init__(self, model: Any, epochs: int = 30, lr: float = 0.003):
        self.model = model
        self.epochs = epochs
        self.lr = lr
        self.wrapper = ModelProbWrapper(model) if (TORCH_AVAILABLE and model is not None) else None
        self.explainer = None
        
        if TORCH_AVAILABLE and model is not None:
            self.explainer = Explainer(
                model=self.wrapper,
                algorithm=PyG_PGExplainer(epochs=epochs, lr=lr),
                explanation_type="phenomenon",
                edge_mask_type="object",
                model_config=dict(mode="binary_classification", task_level="node", return_type="probs")
            )

    def explain(self, x: Any, edge_index: Any, node_idx: int, target: Optional[Any] = None) -> Dict[str, Any]:
        if not TORCH_AVAILABLE or self.explainer is None:
            raise RuntimeError(
                "PGExplainer is unavailable. Install PyTorch/PyG and supply a trained model."
            )
        if target is None:
            target = torch.zeros(x.shape[0], dtype=torch.long)
        for ep in range(self.epochs):
            self.explainer.algorithm.train(ep, self.wrapper, x, edge_index, target=target, index=node_idx)
        exp = self.explainer(x, edge_index, target=target, index=node_idx)
        return {
            "node_idx": node_idx,
            "edge_mask": exp.edge_mask.detach().cpu().numpy()
        }


# ==========================================
# 4. Explanation Reliability Metrics
# ==========================================

def compute_fidelity_plus(orig_prob: float, subgraph_prob: float) -> float:
    """
    Legacy name retained for compatibility: absolute preservation gap.
    Not the standard removal-based Fidelity+ convention. Lower is better.
    New reports should say preservation_gap rather than Fidelity+.
    """
    return float(np.abs(orig_prob - subgraph_prob))


def compute_fidelity_minus(orig_prob: float, masked_prob: float) -> float:
    """
    Legacy name retained for compatibility: removal drop.
    Not the standard preservation-based Fidelity- convention. Higher is better.
    New reports should say removal_drop rather than Fidelity-.
    """
    return float(orig_prob - masked_prob)


def compute_sparsity(selected_count: int, total_count: int) -> float:
    """
    Sparsity: Fraction of elements omitted from explanation.
    """
    if total_count == 0:
        return 1.0
    return float(1.0 - (selected_count / total_count))


def compute_stability(base_mask: np.ndarray, noisy_mask: np.ndarray) -> float:
    """
    Stability: Cosine similarity of explanation under feature noise perturbation.
    """
    b = np.asarray(base_mask, dtype=float).flatten()
    n = np.asarray(noisy_mask, dtype=float).flatten()
    if b.shape != n.shape:
        raise ValueError("Masks must be aligned")
    if not b.size or not np.isfinite(b).all() or not np.isfinite(n).all():
        return float("nan")
    
    norm_b = np.linalg.norm(b)
    norm_n = np.linalg.norm(n)
    
    if norm_b == 0 or norm_n == 0:
        return float("nan")
        
    cos_sim = np.dot(b, n) / (norm_b * norm_n)
    return float(np.clip(cos_sim, 0.0, 1.0))


def compute_seed_reproducibility(mask_seed_1: np.ndarray, mask_seed_2: np.ndarray, top_k: int = 10) -> float:
    """
    Seed Reproducibility: Jaccard similarity of top-k explanatory elements across model seeds.
    """
    m1 = np.asarray(mask_seed_1).flatten()
    m2 = np.asarray(mask_seed_2).flatten()
    if m1.shape != m2.shape:
        raise ValueError("Masks must be aligned")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if (not m1.size or not np.isfinite(m1).all() or not np.isfinite(m2).all()
            or np.ptp(m1) == 0 or np.ptp(m2) == 0):
        return float("nan")
    
    top_1 = set(np.argsort(m1)[::-1][:top_k])
    top_2 = set(np.argsort(m2)[::-1][:top_k])
    
    inter = len(top_1.intersection(top_2))
    union = len(top_1.union(top_2))
    return float(inter / union) if union > 0 else 1.0
