"""
Reliable Explainable GNN Fraud Detection.
Top-level package imports exposing data loaders, preprocessing, graph building,
models, training, evaluation, and explanation modules.
"""

from .data_loader import load_classes, load_edgelist, load_features, get_dataset_summary
from .preprocessing import encode_labels, temporal_train_test_split, get_rolling_validation_splits
from .graph_builder import build_timestep_graph, extract_ego_subgraph
from .models import GraphSAGEClassifier, get_loss_criterion, get_random_forest_baseline, get_logistic_regression_baseline, get_mlp_baseline
from .train import train_tabular_baseline, save_checkpoint
from .evaluate import compute_metrics, optimize_threshold, run_statistical_tests
from .explain import GNNExplainerInterface, PGExplainerInterface, compute_fidelity_plus, compute_fidelity_minus, compute_stability, compute_sparsity

__all__ = [
    "load_classes",
    "load_edgelist",
    "load_features",
    "get_dataset_summary",
    "encode_labels",
    "temporal_train_test_split",
    "get_rolling_validation_splits",
    "build_timestep_graph",
    "extract_ego_subgraph",
    "GraphSAGEClassifier",
    "get_loss_criterion",
    "get_random_forest_baseline",
    "get_logistic_regression_baseline",
    "get_mlp_baseline",
    "train_tabular_baseline",
    "save_checkpoint",
    "compute_metrics",
    "optimize_threshold",
    "run_statistical_tests",
    "GNNExplainerInterface",
    "PGExplainerInterface",
    "compute_fidelity_plus",
    "compute_fidelity_minus",
    "compute_stability",
    "compute_sparsity"
]

__version__ = "1.0.0"
