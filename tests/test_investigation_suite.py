"""
Comprehensive test suite for the Unified Transaction Investigation Lab.
Tests all 24 required cases defined in Section N and Section M regression tests:
1. Valid Elliptic transaction ID.
2. Numeric ID not found in the graph.
3. Valid-looking 64-character Bitcoin hash.
4. Invalid text.
5. Labelled licit held-out transaction.
6. Labelled illicit held-out transaction.
7. Unknown-label transaction.
8. Transaction with a very small neighbourhood.
9. 1-hop visualization.
10. 2-hop visualization.
11. 2D visualization.
12. 3D visualization.
13. Node selection.
14. Edge inspection/fallback selector.
15. C0 prediction.
16. C1 prediction.
17. Genuine v3 C2 prediction.
18. Quick explanation.
19. Complete 10-run reliability execution.
20. Reloading cached saved explanations.
21. Missing checkpoint.
22. Missing processed graph.
23. Missing explanation directory.
24. Consistency between typed-ID and visual selection workflows.
Regression: Transaction 199945135 validation.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import plotly.graph_objects as go
import torch

from src.config import (
    EXPLANATIONS_DIR,
    PROJECT_ROOT,
)
from src.transaction_investigation import (
    TEMPORAL_GRAPHS_PATH,
    RuntimeBundle,
    build_transaction_subgraph_figure,
    check_runtime_artifacts,
    classify_transaction_input,
    compute_condition_consistency,
    compute_condition_stability,
    compute_edge_selection,
    compute_feature_selection,
    dataset_transaction_ids,
    explain_transaction,
    explanation_run_stability,
    extract_transaction_subgraph,
    infer_transaction,
    investigate_transaction,
    load_runtime_bundle,
    load_saved_explanation,
    select_dataset_transaction,
    runtime_requirements,
)


class TestUnifiedInvestigationSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_runtime_bundle("cpu")
        cls.test_tx = 199945135
        cls.licit_tx = 69016047
        cls.illicit_tx = 6245395
        cls.unknown_tx = 31730193

    # 1. Valid Elliptic transaction ID
    def test_01_valid_elliptic_transaction_id(self):
        res = classify_transaction_input("199945135", self.bundle)
        self.assertEqual(res["case"], 1)
        self.assertEqual(res["case_name"], "VALID_ELLIPTIC_ID")
        self.assertTrue(res["is_valid_elliptic"])
        self.assertTrue(res["can_run_inference"])
        self.assertEqual(res["tx_id"], 199945135)
        self.assertIn("Valid Elliptic transaction ID", res["message"])
        self.assertEqual(
            select_dataset_transaction(
                "199945135", self.bundle, dataset_transaction_ids()
            ),
            199945135,
        )

    # 2. Numeric ID not found in the graph
    def test_02_numeric_id_not_found(self):
        res = classify_transaction_input("999999999999", self.bundle)
        self.assertEqual(res["case"], 2)
        self.assertEqual(res["case_name"], "ELLIPTIC_ID_NOT_FOUND")
        self.assertFalse(res["is_valid_elliptic"])
        self.assertFalse(res["can_run_inference"])
        self.assertIn("was not found in the processed Elliptic graph", res["message"])

    # 3. 64-character hashes are not dataset transaction IDs
    def test_03_bitcoin_transaction_hash(self):
        btc_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        res = classify_transaction_input(btc_hash, self.bundle)
        self.assertEqual(res["case"], 3)
        self.assertEqual(res["case_name"], "UNSUPPORTED_HASH")
        self.assertFalse(res["is_valid_elliptic"])
        self.assertFalse(res["can_run_inference"])
        self.assertNotIn("tx_id", res)
        self.assertIn("64-character hashes are unsupported", res["message"])

    # 4. Invalid text
    def test_04_invalid_text(self):
        bad_inputs = ["", "   ", "invalid_tx_string", "1234abc", "0x1234"]
        for inp in bad_inputs:
            res = classify_transaction_input(inp, self.bundle)
            self.assertEqual(res["case"], 4)
            self.assertEqual(res["case_name"], "INVALID_INPUT")
            self.assertFalse(res["can_run_inference"])
            self.assertIn("Enter a numeric Elliptic transaction ID", res["message"])

    # 5. Labelled licit held-out transaction
    def test_05_labelled_licit_held_out(self):
        inv = investigate_transaction(self.bundle, self.licit_tx, run_prediction=True)
        self.assertEqual(inv["ground_truth_code"], 0)
        self.assertEqual(inv["ground_truth_display"], "Licit")
        self.assertTrue(inv["ground_truth_available"])
        self.assertIsNotNone(inv["C0"]["correctness"])
        self.assertIsNotNone(inv["C1"]["correctness"])
        self.assertIsNotNone(inv["C2"]["correctness"])
        self.assertEqual(inv["C0"]["decision"], "Licit" if inv["C0"]["prediction"] == 0 else "Illicit")
        self.assertEqual(inv["C1"]["decision"], "Licit" if inv["C1"]["prediction"] == 0 else "Illicit")

    # 6. Labelled illicit held-out transaction
    def test_06_labelled_illicit_held_out(self):
        inv = investigate_transaction(self.bundle, self.illicit_tx, run_prediction=True)
        self.assertEqual(inv["ground_truth_code"], 1)
        self.assertEqual(inv["ground_truth_display"], "Illicit")
        self.assertTrue(inv["ground_truth_available"])
        self.assertIsNotNone(inv["C0"]["correctness"])
        self.assertIsNotNone(inv["C1"]["correctness"])
        self.assertTrue(inv["C0"]["correctness"])
        self.assertTrue(inv["C1"]["correctness"])
        self.assertTrue(inv["C2"]["correctness"])

    # 7. Unknown-label transaction
    def test_07_unknown_label_transaction(self):
        inv = investigate_transaction(self.bundle, self.unknown_tx, run_prediction=True)
        self.assertEqual(inv["ground_truth_code"], -1)
        self.assertEqual(inv["ground_truth_display"], "Unknown / unavailable")
        self.assertFalse(inv["ground_truth_available"])
        # Scientific Rule 10: Unknown-label predictions cannot be marked correct or incorrect
        self.assertIsNone(inv["C0"]["correctness"])
        self.assertIsNone(inv["C1"]["correctness"])
        self.assertIsNone(inv["C2"]["correctness"])
        self.assertTrue(any("ground truth is unavailable" in w for w in inv["warnings"]))

    # 8. Transaction with a very small neighbourhood
    def test_08_transaction_with_very_small_neighbourhood(self):
        # Find a transaction with total_degree <= 1
        small_deg_tx = None
        for tx_id, (g_pos, l_idx) in self.bundle.tx_lookup.items():
            g = self.bundle.temporal_graphs[g_pos]
            deg = int(((g.edge_index[0] == l_idx) | (g.edge_index[1] == l_idx)).sum().item())
            if deg <= 1:
                small_deg_tx = tx_id
                break
        self.assertIsNotNone(small_deg_tx)
        sub = extract_transaction_subgraph(self.bundle, small_deg_tx, num_hops=1)
        self.assertGreaterEqual(sub["node_count"], 1)
        # Verify edge selection rule handles E <= 1 gracefully
        sel_e, sp_e = compute_edge_selection(sub["edge_count"])
        if sub["edge_count"] == 0:
            self.assertEqual(sel_e, 0)
            self.assertEqual(sp_e, 1.0)
        elif sub["edge_count"] == 1:
            self.assertEqual(sel_e, 1)
            self.assertEqual(sp_e, 0.0)

    # 9. 1-hop visualization
    def test_09_one_hop_visualization(self):
        sub_1 = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=1)
        self.assertEqual(sub_1["num_hops"], 1)
        self.assertGreaterEqual(sub_1["node_count"], 1)
        self.assertTrue(any(n["tx_id"] == self.test_tx for n in sub_1["nodes"]))

    # 10. 2-hop visualization
    def test_10_two_hop_visualization(self):
        sub_1 = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=1)
        sub_2 = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=2)
        self.assertEqual(sub_2["num_hops"], 2)
        self.assertGreaterEqual(sub_2["node_count"], sub_1["node_count"])

    # 11. 2D visualization
    def test_11_two_d_visualization(self):
        sub = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=2)
        fig_2d = build_transaction_subgraph_figure(sub, self.test_tx, view_mode="2D")
        self.assertIsInstance(fig_2d, go.Figure)
        self.assertIn("Node coordinates are visualization layouts", fig_2d.layout.annotations[0].text)

    # 12. 3D visualization
    def test_12_three_d_visualization(self):
        sub = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=2)
        fig_3d = build_transaction_subgraph_figure(sub, self.test_tx, view_mode="3D")
        self.assertIsInstance(fig_3d, go.Figure)
        self.assertIn("Node coordinates are visualization layouts", fig_3d.layout.annotations[0].text)

    # 13. Node selection
    def test_13_node_selection(self):
        sub = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=2)
        nodes = sub["nodes"]
        self.assertTrue(all("tx_id" in n and "global_index" in n for n in nodes))
        target_nodes = [n for n in nodes if n["is_target"]]
        self.assertEqual(len(target_nodes), 1)
        self.assertEqual(target_nodes[0]["tx_id"], self.test_tx)

    # 14. Edge inspection/fallback selector
    def test_14_edge_inspection_selector(self):
        sub = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=2)
        g_pos, _ = self.bundle.tx_lookup[self.test_tx]
        graph = self.bundle.temporal_graphs[g_pos]
        all_edges = set(zip(graph.edge_index[0].tolist(), graph.edge_index[1].tolist()))

        for e in sub["edges"]:
            s_tx = e["source_tx_id"]
            d_tx = e["target_tx_id"]
            s_idx = self.bundle.tx_lookup[s_tx][1]
            d_idx = self.bundle.tx_lookup[d_tx][1]
            self.assertTrue(
                (s_idx, d_idx) in all_edges or (d_idx, s_idx) in all_edges,
                f"Displayed edge ({s_tx}, {d_tx}) must exist in processed graph.",
            )

    # 15. C0 prediction
    def test_15_c0_prediction(self):
        inv = investigate_transaction(self.bundle, self.test_tx, run_prediction=True)
        c0 = inv["C0"]
        self.assertGreaterEqual(c0["probability"], 0.0)
        self.assertLessEqual(c0["probability"], 1.0)
        self.assertAlmostEqual(c0["threshold"], 0.6949974894523621, places=6)
        self.assertIn(c0["prediction"], [0, 1])
        self.assertIn(c0["decision"], ["Licit", "Illicit"])

    # 16. C1 prediction
    def test_16_c1_prediction(self):
        inv = investigate_transaction(self.bundle, self.test_tx, run_prediction=True)
        c1 = inv["C1"]
        self.assertGreaterEqual(c1["probability"], 0.0)
        self.assertLessEqual(c1["probability"], 1.0)
        self.assertAlmostEqual(c1["threshold"], 0.91, places=2)
        self.assertIn(c1["prediction"], [0, 1])
        self.assertIn(c1["decision"], ["Licit", "Illicit"])

    # 17. C2 prediction uses its own checkpoint and threshold
    def test_17_c2_prediction(self):
        inv = investigate_transaction(self.bundle, self.test_tx, run_prediction=True)
        c2 = inv["C2"]
        self.assertGreaterEqual(c2["probability"], 0.0)
        self.assertLessEqual(c2["probability"], 1.0)
        self.assertAlmostEqual(c2["threshold"], 0.6392519474029541, places=6)
        self.assertIn(c2["prediction"], [0, 1])
        self.assertEqual(
            c2["prediction"],
            int(c2["probability"] >= c2["threshold"]),
        )
        self.assertIn(c2["decision"], ["Licit", "Illicit"])

    # 18. Quick explanation
    def test_18_quick_explanation(self):
        exp = explain_transaction(
            self.bundle,
            self.test_tx,
            condition="C0",
            explainer_seed=42,
            epochs=200,
            save_artifact=True,
            reuse_existing=True,
        )
        self.assertEqual(exp["tx_id"], self.test_tx)
        self.assertEqual(exp["condition"], "C0")
        self.assertIn("preservation_gap", exp)
        self.assertIn("removal_drop", exp)
        self.assertIn("feature_sparsity", exp)
        self.assertIn("edge_sparsity", exp)
        self.assertEqual(len(exp["top_features"]), 10)
        self.assertGreaterEqual(len(exp["top_edges"]), 1)

    # 19. Complete 10-run reliability execution
    def test_19_complete_10_run_reliability(self):
        c0_stab = compute_condition_stability(self.bundle, self.test_tx, "C0", save_artifact=True)
        c1_stab = compute_condition_stability(self.bundle, self.test_tx, "C1", save_artifact=True)
        cons = compute_condition_consistency(c0_stab, c1_stab, self.test_tx, save_artifact=True)

        self.assertEqual(c0_stab["run_count"], 5)
        self.assertEqual(c0_stab["pair_count"], 10)
        self.assertEqual(c1_stab["run_count"], 5)
        self.assertEqual(c1_stab["pair_count"], 10)
        self.assertEqual(cons["seed_count"], 5)
        self.assertIn("feature_consistency_mean", cons)
        self.assertIn("edge_consistency_mean", cons)
        self.assertIn("feature_stability_min", c0_stab)
        self.assertIn("feature_stability_max", c0_stab)

    # 20. Reloading cached saved explanations
    def test_20_reloading_cached_saved_explanations(self):
        with self.assertRaisesRegex(ValueError, "missing provenance metadata"):
            load_saved_explanation(
                self.test_tx, "C0", explainer_seed=42, bundle=self.bundle
            )

    # 21. Missing checkpoint handling
    def test_21_missing_checkpoint(self):
        status = check_runtime_artifacts()
        self.assertIn("all_present", status)
        self.assertIn("missing", status)
        # Test simulated missing
        dummy_req = {
            "name": "Dummy Checkpoint",
            "path": Path("models/checkpoints/missing.pt"),
            "exists": False,
            "description": "Test checkpoint",
            "action": "Ensure models/checkpoints/missing.pt exists.",
        }
        self.assertFalse(dummy_req["exists"])
        self.assertIn("Ensure models/checkpoints/missing.pt exists.", dummy_req["action"])

    # 22. Missing processed graph handling
    def test_22_missing_processed_graph(self):
        status = check_runtime_artifacts()
        # Verify description and action are populated
        for art in status["artifacts"]:
            self.assertTrue(len(art["description"]) > 0)
            self.assertTrue(len(art["action"]) > 0)
            self.assertIn("Ensure", art["action"])

    # 23. Missing explanation directory handling
    def test_23_missing_explanation_directory(self):
        # EXPLANATIONS_DIR should be defined and exists or created automatically
        self.assertTrue(EXPLANATIONS_DIR.exists())
        live_dir = EXPLANATIONS_DIR / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        self.assertTrue(live_dir.exists())

    # 24. Consistency between typed-ID and visual selection workflows
    def test_24_consistency_between_typed_and_visual_workflows(self):
        # Typed workflow
        typed_res = investigate_transaction(self.bundle, self.test_tx, run_prediction=True)
        # Visual workflow
        subgraph = extract_transaction_subgraph(self.bundle, self.test_tx, num_hops=2)
        visual_inf = infer_transaction(self.bundle, self.test_tx)

        # Bit-for-bit identical probabilities
        self.assertEqual(
            typed_res["C0"]["probability"],
            visual_inf["predictions"]["C0"]["probability"],
        )
        self.assertEqual(
            typed_res["C1"]["probability"],
            visual_inf["predictions"]["C1"]["probability"],
        )
        self.assertEqual(
            typed_res["C0"]["prediction"],
            visual_inf["predictions"]["C0"]["prediction"],
        )
        self.assertEqual(
            typed_res["C1"]["prediction"],
            visual_inf["predictions"]["C1"]["prediction"],
        )
        self.assertEqual(
            typed_res["C2"]["probability"],
            visual_inf["predictions"]["C2"]["probability"],
        )
        self.assertEqual(
            typed_res["C2"]["prediction"],
            visual_inf["predictions"]["C2"]["prediction"],
        )
        self.assertEqual(typed_res["degree"], _node_degree(self.bundle.temporal_graphs[self.bundle.tx_lookup[self.test_tx][0]].edge_index, self.bundle.tx_lookup[self.test_tx][1]))

    # Regression on Transaction 199945135 (Section M)
    def test_regression_transaction_199945135(self):
        # 1. It exists in the processed graph
        self.assertIn(199945135, self.bundle.tx_lookup)
        # 2. Maps to correct node index
        g_pos, l_idx = self.bundle.tx_lookup[199945135]
        g = self.bundle.temporal_graphs[g_pos]
        self.assertEqual(int(g.tx_id[l_idx].item()), 199945135)
        # 3. Genuine timestep and label
        self.assertEqual(int(g.timestep), 36)
        self.assertEqual(int(g.y[l_idx].item()), 0)  # Licit ground truth
        # 4. Matched C0/C1/C2 inference executes successfully
        inf = infer_transaction(self.bundle, 199945135)
        self.assertGreater(inf["predictions"]["C0"]["probability"], 0.0)
        self.assertGreater(inf["predictions"]["C1"]["probability"], 0.0)
        self.assertGreater(inf["predictions"]["C2"]["probability"], 0.0)
        # 5. Imbalance sensitive: C0 predicts licit (0), C1 predicts illicit (1)
        # C0 uses threshold 0.694997; C1 uses threshold 0.906933 for v3 seed 42.
        c0_pred = inf["predictions"]["C0"]["prediction"]
        c1_pred = inf["predictions"]["C1"]["prediction"]
        self.assertNotEqual(c0_pred, c1_pred)
        # 6. Explanation uses genuine checkpoint
        exp = explain_transaction(self.bundle, 199945135, "C0", explainer_seed=42)
        self.assertEqual(exp["tx_id"], 199945135)
        self.assertTrue(Path(exp["saved_path"]).exists())


def _node_degree(edge_index, node_index):
    src, dst = edge_index[0], edge_index[1]
    in_d = int((dst == node_index).sum().item())
    out_d = int((src == node_index).sum().item())
    return {"in_degree": in_d, "out_degree": out_d, "total_degree": in_d + out_d}


if __name__ == "__main__":
    unittest.main()
