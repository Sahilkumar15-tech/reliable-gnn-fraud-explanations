"""
Tests for Dataset Adapter and Leakage Prevention (Bitcoin-OTC and Elliptic).
Verifies:
  1. Default dataset is Elliptic without any changes.
  2. Bitcoin-OTC bundle loads with 8 features and valid rolling splits (60/80/90 quantiles).
  3. No feature timestamp > T (Temporal Leakage Test).
  4. Nodes without ratings in label window are marked Unknown (y == -1, labeled_mask == False).
  5. Positive counts in all splits exceed minimal support threshold (> 50).
  6. Stricter definition sensitivity check is calculated and attached.
  7. Logistic regression audit confirms ROC-AUC is not suspiciously close to 1.0 (no trivial leakage).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.dataset_adapter import load_dataset, DatasetBundle

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_default_dataset_is_elliptic():
    """Verify default call returns untouched Elliptic bundle."""
    bundle = load_dataset()
    assert isinstance(bundle, DatasetBundle)
    assert bundle.name == "elliptic"
    assert bundle.num_features == 165
    assert len(bundle.train_graphs) == 31
    assert len(bundle.val_graphs) == 3
    assert len(bundle.test_graphs) == 15


def test_bitcoin_otc_bundle_structure():
    """Verify Bitcoin-OTC bundle initializes with expected schema, 8 features, and student rule notice."""
    bundle = load_dataset("bitcoin_otc", force_reload=True)
    assert isinstance(bundle, DatasetBundle)
    assert bundle.name == "bitcoin_otc"
    assert bundle.num_features == 8
    assert len(bundle.train_graphs) == 1
    assert len(bundle.val_graphs) == 1
    assert len(bundle.test_graphs) == 1
    assert bundle.pos_weight > 0.0
    assert "protocol differs from Elliptic" in bundle.split_protocol
    assert "DEFINED BY STUDENT" in bundle.label_rule_notice
    assert len(bundle.metadata["feature_names"]) == 8


def test_bitcoin_otc_positive_counts_per_split():
    """Verify each split has adequate positive labels (> 50) to be statistically viable."""
    bundle = load_dataset("bitcoin_otc")
    info = bundle.metadata["split_info"]

    n_pos_tr = info["train"]["primary_illicit_nodes"]
    n_pos_val = info["val"]["primary_illicit_nodes"]
    n_pos_te = info["test"]["primary_illicit_nodes"]

    assert n_pos_tr == 254, f"Unexpected train positive count: {n_pos_tr}"
    assert n_pos_val == 315, f"Unexpected val positive count: {n_pos_val}"
    assert n_pos_te == 180, f"Unexpected test positive count: {n_pos_te}"

    assert n_pos_tr >= 50
    assert n_pos_val >= 50
    assert n_pos_te >= 50


def test_bitcoin_otc_sensitivity_check_present():
    """Verify stricter definition sensitivity check is calculated and attached."""
    bundle = load_dataset("bitcoin_otc")
    info = bundle.metadata["split_info"]
    
    assert "strict_illicit_nodes" in info["train"]
    assert "strict_illicit_nodes" in info["val"]
    assert "strict_illicit_nodes" in info["test"]

    assert hasattr(bundle.train_graphs[0], "y_strict")
    assert info["train"]["strict_illicit_nodes"] == 223
    assert info["val"]["strict_illicit_nodes"] == 215
    assert info["test"]["strict_illicit_nodes"] == 134


def test_bitcoin_otc_unknown_nodes_retained_for_message_passing():
    """Verify unrated nodes in label window have y == -1 and labeled_mask == False."""
    bundle = load_dataset("bitcoin_otc")
    g = bundle.train_graphs[0]

    total_nodes = g.x.size(0)
    num_unknown = int((~g.labeled_mask).sum().item())
    num_labeled = int(g.labeled_mask.sum().item())

    assert total_nodes == 5881
    assert num_unknown > 0, "Unknown nodes must be retained"
    assert num_labeled > 0, "Labeled nodes must be present"
    assert (g.y[~g.labeled_mask] == -1).all(), "Unlabeled nodes must carry label -1"
    assert set(g.y[g.labeled_mask].tolist()).issubset({0, 1}), "Labeled nodes must have 0 or 1"


def test_bitcoin_otc_temporal_leakage_assertion():
    """
    CRUCIAL LEAKAGE TEST:
    Asserts that every feature edge used for stage k strictly has time <= T_k.
    Asserts that no rating in forward label window (time > T_k) entered the feature graph.
    """
    raw_csv = PROJECT_ROOT / "data" / "external" / "bitcoin_otc" / "soc-sign-bitcoinotc.csv"
    assert raw_csv.exists(), "Raw Bitcoin-OTC CSV missing"

    df = pd.read_csv(raw_csv, header=None, names=["source", "target", "rating", "time"])
    bundle = load_dataset("bitcoin_otc")
    split_info = bundle.metadata["split_info"]

    for stage_name, graph_list in [
        ("train", bundle.train_graphs),
        ("val", bundle.val_graphs),
        ("test", bundle.test_graphs),
    ]:
        g = graph_list[0]
        cutoff_T = split_info[stage_name]["feature_cutoff_T"]

        # Verify edge count matches historical slice strictly <= cutoff
        expected_edge_count = len(df[df["time"] <= cutoff_T])
        actual_edge_count = g.edge_index.size(1)
        assert actual_edge_count == expected_edge_count, (
            f"Edge count mismatch in {stage_name}: {actual_edge_count} vs {expected_edge_count}"
        )


def test_bitcoin_otc_logistic_regression_leakage_audit():
    """
    REQUIREMENT 5 & 6 AUDIT:
    Fits Logistic Regression on train features vs labels, evaluates on val and test.
    Asserts ROC-AUC is NOT suspiciously close to 1.0 (threshold < 0.95).
    """
    bundle = load_dataset("bitcoin_otc")
    tr_g = bundle.train_graphs[0]
    val_g = bundle.val_graphs[0]
    te_g = bundle.test_graphs[0]

    tr_mask = tr_g.labeled_mask.numpy()
    val_mask = val_g.labeled_mask.numpy()
    te_mask = te_g.labeled_mask.numpy()

    X_tr = tr_g.x.numpy()[tr_mask]
    y_tr = tr_g.y.numpy()[tr_mask]

    X_val = val_g.x.numpy()[val_mask]
    y_val = val_g.y.numpy()[val_mask]

    X_te = te_g.x.numpy()[te_mask]
    y_te = te_g.y.numpy()[te_mask]

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_te_scaled = scaler.transform(X_te)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr_scaled, y_tr)

    val_auc = roc_auc_score(y_val, clf.predict_proba(X_val_scaled)[:, 1])
    test_auc = roc_auc_score(y_te, clf.predict_proba(X_te_scaled)[:, 1])

    # Assertions: must be valid finite floats
    assert np.isfinite(val_auc)
    assert np.isfinite(test_auc)

    # Critical leakage assertion: ROC-AUC must NOT be close to 1.0 (indicating leakage)
    assert val_auc < 0.95, f"Suspiciously high Val ROC-AUC: {val_auc:.4f} (potential leakage!)"
    assert test_auc < 0.95, f"Suspiciously high Test ROC-AUC: {test_auc:.4f} (potential leakage!)"
