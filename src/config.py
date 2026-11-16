"""
Centralized Configuration for Reliable Explainable GNN Fraud Detection.
Implements experimental constants, dataset file paths, temporal splitting rules,
hyperparameters, and loss function settings.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
EXPLANATIONS_DIR = PROJECT_ROOT / "explanations"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
PAPER_DIR = PROJECT_ROOT / "paper"
TESTS_DIR = PROJECT_ROOT / "tests"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Ensure directories exist
for directory in [
    OUTPUTS_DIR,
    OUTPUTS_DIR / "metrics",
    OUTPUTS_DIR / "plots",
    OUTPUTS_DIR / "logs",
    MODELS_DIR,
    MODELS_DIR / "checkpoints",
    MODELS_DIR / "baselines",
    EXPLANATIONS_DIR,
    EXPLANATIONS_DIR / "subgraphs",
    NOTEBOOKS_DIR,
    PAPER_DIR,
    DATA_PROCESSED_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset File Paths
CLASSES_CSV = DATA_DIR / "elliptic_txs_classes.csv"
EDGELIST_CSV = DATA_DIR / "elliptic_txs_edgelist.csv"
FEATURES_CSV = DATA_DIR / "elliptic_txs_features.csv"
PROCESSED_LABELED_FEATURES_PARQUET = DATA_PROCESSED_DIR / "elliptic_labeled_features.parquet"
PROCESSED_LABELED_FEATURES_CSV = DATA_PROCESSED_DIR / "elliptic_labeled_features.csv"

# Baseline Model Directory
BASELINES_MODELS_DIR = MODELS_DIR / "baselines"

# Dataset Characteristics
TOTAL_TIMESTEPS = 49
NUM_FEATURES = 165
LOCAL_FEATURE_INDICES = list(range(0, 93))        # 93 local features (tx fee, inputs/outputs, BTC volume)
AGGREGATE_FEATURE_INDICES = list(range(93, 165))  # 72 aggregated neighbor features (1-hop statistics)

# Output Paths for Metrics
DATASET_EDA_SUMMARY_CSV = OUTPUTS_DIR / "metrics" / "dataset_eda_summary.csv"
CLASS_BY_TIMESTEP_CSV = OUTPUTS_DIR / "metrics" / "class_by_timestep.csv"
DEGREE_BY_CLASS_CSV = OUTPUTS_DIR / "metrics" / "degree_by_class.csv"
TABULAR_BASELINE_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "tabular_baseline_results.csv"
TABULAR_BASELINE_PREDICTIONS_CSV = OUTPUTS_DIR / "metrics" / "tabular_baseline_predictions.csv"
TABULAR_VALIDATION_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "tabular_validation_results.csv"

# Week 6 GraphSAGE C0 Output Paths
GRAPHSAGE_C0_CHECKPOINT = MODELS_DIR / "checkpoints" / "graphsage_C0_seed42.pt"
GRAPHSAGE_C0_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C0_seed42_results.csv"
GRAPHSAGE_C0_PREDICTIONS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C0_seed42_predictions.csv"
GRAPHSAGE_C0_TEMPORAL_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C0_temporal_results.csv"
GRAPHSAGE_C0_TRAINING_LOG_CSV = OUTPUTS_DIR / "logs" / "graphsage_C0_seed42_training.csv"
VERIFIED_MODEL_BENCHMARK_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "verified_model_benchmark_results.csv"

# Week 6 GraphSAGE C0 Plot Paths
GRAPHSAGE_C0_TRAINING_CURVE_PNG = OUTPUTS_DIR / "plots" / "graphsage_C0_training_curve.png"
GRAPHSAGE_C0_CONFUSION_MATRIX_PNG = OUTPUTS_DIR / "plots" / "graphsage_C0_confusion_matrix.png"
GRAPHSAGE_C0_PR_CURVE_PNG = OUTPUTS_DIR / "plots" / "graphsage_C0_pr_curve.png"
GRAPHSAGE_C0_TEMPORAL_PERFORMANCE_PNG = OUTPUTS_DIR / "plots" / "graphsage_C0_temporal_performance.png"

# Week 7 GraphSAGE C1 Output Paths
GRAPHSAGE_C1_CHECKPOINT = MODELS_DIR / "checkpoints" / "graphsage_C1_seed42.pt"
GRAPHSAGE_C1_METADATA_JSON = MODELS_DIR / "checkpoints" / "graphsage_C1_seed42_metadata.json"
GRAPHSAGE_C1_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C1_seed42_results.csv"
GRAPHSAGE_C1_PREDICTIONS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C1_seed42_predictions.csv"
GRAPHSAGE_C1_TEMPORAL_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C1_temporal_results.csv"
GRAPHSAGE_C1_TRAINING_LOG_CSV = OUTPUTS_DIR / "logs" / "graphsage_C1_seed42_training.csv"
C0_VS_C1_COMPARISON_CSV = OUTPUTS_DIR / "metrics" / "C0_vs_C1_comparison.csv"

# Week 7 GraphSAGE C1 & Comparison Plot Paths
GRAPHSAGE_C1_TRAINING_CURVE_PNG = OUTPUTS_DIR / "plots" / "graphsage_C1_training_curve.png"
GRAPHSAGE_C1_CONFUSION_MATRIX_PNG = OUTPUTS_DIR / "plots" / "graphsage_C1_confusion_matrix.png"
C0_VS_C1_PR_CURVES_PNG = OUTPUTS_DIR / "plots" / "C0_vs_C1_pr_curves.png"
C0_VS_C1_PERFORMANCE_COMPARISON_PNG = OUTPUTS_DIR / "plots" / "C0_vs_C1_performance_comparison.png"
C0_VS_C1_TEMPORAL_COMPARISON_PNG = OUTPUTS_DIR / "plots" / "C0_vs_C1_temporal_comparison.png"

# Week 8 GraphSAGE C2 Output Paths
GRAPHSAGE_C2_CHECKPOINT = MODELS_DIR / "checkpoints" / "graphsage_C2_seed42.pt"
GRAPHSAGE_C2_METADATA_JSON = MODELS_DIR / "checkpoints" / "graphsage_C2_seed42_metadata.json"
GRAPHSAGE_C2_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C2_seed42_results.csv"
GRAPHSAGE_C2_PREDICTIONS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C2_seed42_predictions.csv"
GRAPHSAGE_C2_TEMPORAL_RESULTS_CSV = OUTPUTS_DIR / "metrics" / "graphsage_C2_temporal_results.csv"
GRAPHSAGE_C2_TRAINING_LOG_CSV = OUTPUTS_DIR / "logs" / "graphsage_C2_seed42_training.csv"
GRAPHSAGE_C2_TRAINING_CURVE_PNG = OUTPUTS_DIR / "plots" / "graphsage_C2_training_curve.png"
GRAPHSAGE_C2_CONFUSION_MATRIX_PNG = OUTPUTS_DIR / "plots" / "graphsage_C2_confusion_matrix.png"
GRAPHSAGE_C2_PR_CURVE_PNG = OUTPUTS_DIR / "plots" / "graphsage_C2_pr_curve.png"

# Class Label Definitions
# In Elliptic: '1' -> illicit (fraud), '2' -> licit (normal), 'unknown' -> unlabelled
LABEL_MAPPING = {
    "1": 1,        # Illicit
    "2": 0,        # Licit
    "unknown": -1  # Unlabelled (used for message passing)
}
CLASS_NAMES = {1: "Illicit", 0: "Licit", -1: "Unlabelled"}

# Temporal Evaluation Protocol (Strict temporal separation to avoid future-leakage)
TRAIN_TIMESTEPS = list(range(1, 35))   # Time steps 1 to 34
TEST_TIMESTEPS = list(range(35, 50))   # Time steps 35 to 49 (never touched during development)
DEFAULT_TRAIN_STEPS = TRAIN_TIMESTEPS
DEFAULT_TEST_STEPS = TEST_TIMESTEPS

# Rolling Validation Protocol (for hyperparameter selection & threshold tuning)
ROLLING_VALIDATION_FOLDS = [
    {"name": "Fold 1", "train": list(range(1, 25)), "val": list(range(25, 29))},
    {"name": "Fold 2", "train": list(range(1, 29)), "val": list(range(29, 32))},
    {"name": "Fold 3", "train": list(range(1, 32)), "val": list(range(32, 35))},
]

# Random Seeds for Reproducibility Experiments (5 seeds per condition)
RANDOM_SEEDS = [42, 123, 456, 789, 1011]

# Experimental Imbalance Conditions
CONDITIONS = {
    "C0": {
        "name": "Standard Binary Cross-Entropy",
        "description": "Unweighted standard BCE loss (baseline without imbalance correction)",
        "loss_type": "bce"
    },
    "C1": {
        "name": "Class-Weighted BCE",
        "description": "BCE loss inversely weighted by class frequencies to penalize minority false negatives",
        "loss_type": "weighted_bce",
        # No hard-coded ratio: each fitting stage derives its own training ratio.
        "default_pos_weight": None
    },
    "C2": {
        "name": "Focal Loss",
        "description": "Focal loss dynamically scaling down well-classified examples to emphasize hard instances",
        "loss_type": "focal",
        "gamma": 2.0,
        "alpha": 0.75
    }
}

# GraphSAGE Model Hyperparameters
GNN_CONFIG = {
    "model_name": "GraphSAGE",
    "in_channels": 165,
    "hidden_channels": 128,
    "out_channels": 1,
    "num_layers": 2,
    "aggregator": "mean",
    "aggr": "mean",
    "dropout": 0.3,
    "learning_rate": 0.001,
    "weight_decay": 1e-4,
    "max_epochs": 100,
    "early_stopping_patience": 15
}

# Non-graph Baseline Models
BASELINE_CONFIG = {
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 15,
        "class_weight": "balanced",
        "random_state": 42
    },
    "logistic_regression": {
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42
    },
    "mlp": {
        "hidden_layer_sizes": (128, 64),
        "max_iter": 100,
        "random_state": 42
    }
}

# Post-Hoc Explanations Configuration
EXPLAINER_CONFIG = {
    "cohort_sample_size": 400,  # 200 illicit, 200 licit sampled across test steps
    "top_k_edges": [5, 10, 20], # Matched sparsity comparison thresholds
    "gnn_explainer": {
        "epochs": 200,
        "lr": 0.01,
        "feat_mask_type": "feature"
    },
    "pg_explainer": {
        "epochs": 30,
        "lr": 0.003
    },
    "stability_perturbation_noise": 0.05
}
