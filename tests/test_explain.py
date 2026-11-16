"""
Unit Tests for Phase 1 Explainability Pipeline (GNNExplainer & PGExplainer).
Validates explainer reproducibility, seed sensitivity, probability consistency,
model randomization sensitivity across 10 nodes, structural mask properties,
complete explanation artifact schema (B3), and PGExplainer class provenance (B6).
"""

import json
from pathlib import Path
import pytest
import numpy as np
from scipy.stats import spearmanr
import torch

from src.models import GraphSAGEClassifier
from src.explain import run_gnnexplainer
from src.config import GNN_CONFIG


@pytest.fixture(scope="module")
def shared_context():
    """Load graph 36 and trained C0 model once for all tests in module."""
    graphs_path = Path("data/processed/elliptic_temporal_graphs.pt")
    assert graphs_path.exists(), f"Missing processed graphs: {graphs_path}"

    graphs = torch.load(graphs_path, weights_only=False, map_location="cpu")
    graph36 = None
    for g in graphs:
        ts = int(g.timestep.item()) if hasattr(g.timestep, "item") else int(g.timestep)
        if ts == 36:
            graph36 = g
            break
    assert graph36 is not None, "Timestep 36 graph not found in temporal graphs"

    cfg = GNN_CONFIG
    model = GraphSAGEClassifier(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=cfg["out_channels"],
        dropout=cfg.get("dropout", 0.3),
        aggr=cfg.get("aggregator", "mean")
    )
    ckpt_path = Path("models/checkpoints/graphsage_C0_seed42.pt")
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    node_idx = 145

    # 10 test nodes with labels >= 0 and incoming edges in graph 36
    test_nodes = []
    for idx in range(graph36.num_nodes):
        if graph36.y[idx].item() >= 0:
            deg = (graph36.edge_index[1] == idx).sum().item()
            if deg > 0:
                test_nodes.append(idx)
            if len(test_nodes) == 10:
                break

    return {
        "graph": graph36,
        "model": model,
        "node_idx": node_idx,
        "test_nodes": test_nodes,
        "cfg": cfg
    }


def test_01_seed_reproducibility(shared_context):
    """
    TEST 1 — Seed reproducibility:
    Run GNNExplainer twice with explainer_seed=42 on the same node.
    Assert: feature_mask from run1 == feature_mask from run2 (rtol=1e-5).
    """
    model = shared_context["model"]
    graph = shared_context["graph"]
    node_idx = shared_context["node_idx"]

    res1 = run_gnnexplainer(model, graph, node_idx, model_seed=42, explainer_seed=42, epochs=200)
    res2 = run_gnnexplainer(model, graph, node_idx, model_seed=42, explainer_seed=42, epochs=200)

    m1 = np.array(res1["feature_mask"])
    m2 = np.array(res2["feature_mask"])

    max_diff = np.max(np.abs(m1 - m2))
    assert np.allclose(m1, m2, rtol=1e-5), f"Seed reproducibility failed: max diff = {max_diff}"


def test_02_different_seeds_give_different_results(shared_context):
    """
    TEST 2 — Different seeds give different results:
    Run with explainer_seed=42 and explainer_seed=123.
    Assert: feature_mask from run1 != feature_mask from run2.
    Assert: cosine similarity < 0.9999 (i.e., not identical).
    """
    model = shared_context["model"]
    graph = shared_context["graph"]
    node_idx = shared_context["node_idx"]

    res_seed42 = run_gnnexplainer(model, graph, node_idx, model_seed=42, explainer_seed=42, epochs=200)
    res_seed123 = run_gnnexplainer(model, graph, node_idx, model_seed=42, explainer_seed=123, epochs=200)

    m1 = np.array(res_seed42["feature_mask"])
    m2 = np.array(res_seed123["feature_mask"])

    assert not np.array_equal(m1, m2), "Feature masks across seeds 42 and 123 are unexpectedly identical array-wise"

    denom = np.linalg.norm(m1) * np.linalg.norm(m2)
    assert denom > 0, "Zero norm encountered in feature masks"
    cos_sim = float(np.dot(m1, m2) / denom)
    assert cos_sim < 0.9999, f"Seeding failed: cosine similarity {cos_sim} >= 0.9999"


def test_03_probability_consistency(shared_context):
    """
    TEST 3 — Probability consistency:
    Get probability from explainer output.
    Get probability directly: torch.sigmoid(model(x, edge_index)[node_idx]).
    Assert: abs(explainer_prob - direct_prob) < 0.001.
    """
    model = shared_context["model"]
    graph = shared_context["graph"]
    node_idx = shared_context["node_idx"]

    res = run_gnnexplainer(model, graph, node_idx, model_seed=42, explainer_seed=42, epochs=200)
    explainer_prob = res["probability"]

    with torch.no_grad():
        x = graph.x.float()
        edge_index = graph.edge_index
        direct_prob = float(torch.sigmoid(model(x, edge_index)[node_idx]).item())

    diff = abs(explainer_prob - direct_prob)
    assert diff < 0.001, f"Probability mismatch: explainer={explainer_prob}, direct={direct_prob}"


def test_04_model_randomization_sanity_check(shared_context):
    """
    TEST 4 — Model randomization sanity check (B4):
    Across 10 test nodes, compute top-10 Jaccard and Spearman rank correlation between:
      (a) trained model vs randomly initialised model (seed 9999)
      (b) trained model seed 42 vs trained model seed 123
    
    Pre-defined thresholds defined before running per specification B4:
      - Trained-vs-random similarity < 0.50 in absolute terms
      - Seed-vs-seed similarity - Trained-vs-random similarity >= 0.15
    These are project acceptance criteria, not universal guarantees. A failure must
    be reported and investigated; do not adjust criteria after observing results.
    """
    trained_model = shared_context["model"]
    graph = shared_context["graph"]
    test_nodes = shared_context["test_nodes"]
    cfg = shared_context["cfg"]

    torch.manual_seed(9999)
    random_model = GraphSAGEClassifier(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=cfg["out_channels"],
        dropout=cfg.get("dropout", 0.3),
        aggr=cfg.get("aggregator", "mean")
    )
    random_model.eval()

    def top10_jaccard(m1, m2):
        s1 = set(np.argsort(m1)[::-1][:10])
        s2 = set(np.argsort(m2)[::-1][:10])
        return float(len(s1 & s2) / len(s1 | s2))

    def get_spearman(m1, m2):
        rho, _ = spearmanr(m1, m2)
        return float(rho) if not np.isnan(rho) else 0.0

    # Match the production optimiser budget; preserve the separate 20-epoch failure log.
    epochs = 200
    jac_tr_list, jac_ss_list = [], []
    sp_tr_list, sp_ss_list = [], []

    for n in test_nodes:
        m_tr42 = np.array(run_gnnexplainer(trained_model, graph, n, 42, 42, epochs=epochs)["feature_mask"])
        m_tr123 = np.array(run_gnnexplainer(trained_model, graph, n, 42, 123, epochs=epochs)["feature_mask"])
        m_rand42 = np.array(run_gnnexplainer(random_model, graph, n, 9999, 42, epochs=epochs)["feature_mask"])

        jac_tr_list.append(top10_jaccard(m_tr42, m_rand42))
        jac_ss_list.append(top10_jaccard(m_tr42, m_tr123))
        sp_tr_list.append(get_spearman(m_tr42, m_rand42))
        sp_ss_list.append(get_spearman(m_tr42, m_tr123))

    mean_jac_tr = float(np.mean(jac_tr_list))
    mean_jac_ss = float(np.mean(jac_ss_list))
    mean_sp_tr = float(np.mean(sp_tr_list))
    mean_sp_ss = float(np.mean(sp_ss_list))

    print(f"\n[Test 4] Observed Top-10 Jaccard: Trained-vs-Random = {mean_jac_tr:.4f}, Seed-vs-Seed = {mean_jac_ss:.4f}, Gap = {mean_jac_ss - mean_jac_tr:.4f}")
    print(f"[Test 4] Observed Mean Spearman: Trained-vs-Random = {mean_sp_tr:.4f}, Seed-vs-Seed = {mean_sp_ss:.4f}, Gap = {mean_sp_ss - mean_sp_tr:.4f}")

    # PRE-DEFINED THRESHOLDS:
    # 1. Top-10 Jaccard evaluates explanatory feature selection
    assert mean_jac_tr < 0.50, f"Jaccard sanity check failed: trained-vs-random ({mean_jac_tr:.4f}) >= 0.50"
    assert (mean_jac_ss - mean_jac_tr) >= 0.15, f"Jaccard sensitivity gap failed: {mean_jac_ss - mean_jac_tr:.4f} < 0.15"
    assert np.isfinite(mean_sp_tr) and np.isfinite(mean_sp_ss), "Undefined rank sanity statistic"
    assert mean_sp_tr < 0.50, f"Random-model rank similarity too high: {mean_sp_tr}"
    assert mean_sp_ss - mean_sp_tr >= 0.15, "Rank sensitivity gap below declared acceptance criterion"


def test_05_feature_mask_shape(shared_context):
    """
    TEST 5 — Feature mask shape:
    Assert: len(feature_mask) == 165.
    Assert: all values are finite (no NaN, no inf).
    Assert: not all values are zero (sum > 0).
    Assert: all values >= 0 (GNNExplainer masks are non-negative).
    """
    model = shared_context["model"]
    graph = shared_context["graph"]
    node_idx = shared_context["node_idx"]

    res = run_gnnexplainer(model, graph, node_idx, model_seed=42, explainer_seed=42, epochs=200)
    feature_mask = res["feature_mask"]

    assert len(feature_mask) == 165, f"Expected 165 features, got {len(feature_mask)}"
    arr = np.array(feature_mask)
    assert np.all(np.isfinite(arr)), "Mask contains NaN or Inf values"
    assert np.sum(arr) > 0, "Mask is all zeros"
    assert np.all(arr >= 0), "Mask contains negative values"


def test_06_saved_artifact_schema():
    """
    TEST 6 — Complete Explanation Artifact Schema (B3):
    Loads results/v2/explanations/C0/reference_node_5seeds.json and asserts every
    required field is present with correct shapes:
      - condition, model_seed, explainer_seed, tx_id, node_idx, timestep,
        predicted_probability, true_label, full 165-float feature_mask,
        edge_identifiers, and edge_mask.
    """
    artifact_path = Path("results/v2/explanations/C0/reference_node_5seeds.json")
    assert artifact_path.exists(), f"Missing artifact: {artifact_path}"

    with open(artifact_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Top-level schema checks
    assert data["condition"] == "C0"
    assert data["model_seed"] == 42
    assert data["node_idx"] == 145
    assert data["timestep"] == 36
    assert data["tx_id"] == 199945135
    assert data["true_label"] == 0
    assert "edge_identifiers" in data
    assert "edge_mask" in data
    assert len(data["edge_mask"]) == len(data["edge_identifiers"]["source_tx_id"])

    # Per-explanation schema checks
    explanations = data["explanations"]
    assert len(explanations) == 5, f"Expected 5 seed explanations, got {len(explanations)}"

    for exp in explanations:
        assert exp["condition"] == "C0"
        assert exp["model_seed"] == 42
        assert "explainer_seed" in exp
        assert exp["tx_id"] == 199945135
        assert exp["node_idx"] == 145
        assert exp["timestep"] == 36
        assert "probability" in exp and 0.0 <= exp["probability"] <= 1.0
        assert "predicted_probability" in exp and 0.0 <= exp["predicted_probability"] <= 1.0
        assert exp["true_label"] == 0

        # Feature mask shape: exactly 165 finite floats
        fmask = exp["feature_mask"]
        assert len(fmask) == 165, f"Expected 165 features, got {len(fmask)}"
        fmask_arr = np.array(fmask)
        assert np.all(np.isfinite(fmask_arr)), "Feature mask contains non-finite values"
        assert np.all(fmask_arr >= 0.0), "Feature mask contains negative values"

        # Edge identifiers & edge mask
        edge_ids = exp["edge_identifiers"]
        assert "source_tx_id" in edge_ids
        assert "target_tx_id" in edge_ids
        assert "source_node_idx" in edge_ids
        assert "target_node_idx" in edge_ids
        assert "edge_index" in edge_ids

        emask = exp["edge_mask"]
        assert len(emask) == len(edge_ids["source_tx_id"]), "Edge mask length mismatch with edge identifiers"


def test_07_pgexplainer_class_provenance():
    """
    TEST 7 — PGExplainer Class Provenance & Verification (B6):
    Asserts method == 'PGExplainer' only when PGExplainer class produced the artifact.
    Asserts feature_mask is None (no false claim of 165-dim feature attributions).
    """
    pg_path = Path("results/v2/explanations/pgexplainer/C0_pgexplainer.json")
    assert pg_path.exists(), f"Missing PGExplainer artifact: {pg_path}"

    with open(pg_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["method"] == "PGExplainer", f"Expected method 'PGExplainer', got '{data.get('method')}'"
    ref_exp = data["reference_node_explanation"]
    assert ref_exp["method"] == "PGExplainer"
    assert ref_exp["feature_mask"] is None, "PGExplainer must not claim 165-dim feature attributions"
    assert "edge_mask" in ref_exp
    assert "edge_identifiers" in ref_exp
    assert len(ref_exp["edge_mask"]) == len(ref_exp["edge_identifiers"]["source_tx_id"])
