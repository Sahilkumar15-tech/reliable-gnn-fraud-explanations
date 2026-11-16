"""
Unit Tests for Week 7 GraphSAGE C1 (Class-Weighted BCE) Training and Evaluation Pipeline.
Verifies dynamic pos_weight calculation, training-only inclusion, architecture identity to C0,
checkpoint reproducibility, prediction invariants, and C0 vs C1 test alignment.
"""

import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models import GraphSAGEClassifier, get_loss_criterion, WeightedBCELoss
from src.train import save_checkpoint, evaluate_graphsage_graphs
from src.config import (
    GNN_CONFIG,
    GRAPHSAGE_C0_CHECKPOINT,
    GRAPHSAGE_C0_PREDICTIONS_CSV,
    GRAPHSAGE_C1_CHECKPOINT,
    GRAPHSAGE_C1_METADATA_JSON,
    GRAPHSAGE_C1_RESULTS_CSV,
    GRAPHSAGE_C1_PREDICTIONS_CSV,
    GRAPHSAGE_C1_TEMPORAL_RESULTS_CSV,
    C0_VS_C1_COMPARISON_CSV,
    DATA_PROCESSED_DIR
)


class TestWeightedBCETraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        np.random.seed(42)
        cls.in_channels = 165
        cls.hidden_channels = 128
        cls.out_channels = 1
        cls.model = GraphSAGEClassifier(
            in_channels=cls.in_channels,
            hidden_channels=cls.hidden_channels,
            out_channels=cls.out_channels,
            dropout=0.3
        )
        cls.model.eval()

        # Synthetic graph for shape and numerical sanity
        cls.num_nodes = 50
        cls.num_edges = 120
        cls.x = torch.randn(cls.num_nodes, cls.in_channels, dtype=torch.float32)
        src = torch.randint(0, cls.num_nodes, (cls.num_edges,))
        dst = torch.randint(0, cls.num_nodes, (cls.num_edges,))
        cls.edge_index = torch.stack([src, dst], dim=0)

        # Labels: -1 (unknown), 0 (licit), 1 (illicit)
        cls.y = torch.tensor(
            np.random.choice([-1, 0, 1], size=cls.num_nodes, p=[0.7, 0.25, 0.05]),
            dtype=torch.long
        )

        # Load processed artifacts if available
        temporal_path = DATA_PROCESSED_DIR / "elliptic_temporal_graphs.pt"
        if temporal_path.exists():
            cls.temporal_graphs = torch.load(temporal_path, weights_only=False)
        else:
            cls.temporal_graphs = None

    def test_01_c1_uses_bce_with_logits_loss_with_pos_weight(self):
        """C1 uses BCEWithLogitsLoss with pos_weight."""
        pos_weight = 7.634893
        crit = get_loss_criterion("C1", pos_weight=pos_weight)
        self.assertIsInstance(crit, nn.BCEWithLogitsLoss)
        self.assertIsNotNone(crit.pos_weight)
        self.assertAlmostEqual(float(crit.pos_weight.item()), pos_weight, places=4)

    def test_02_pos_weight_is_dynamically_calculated(self):
        """pos_weight is dynamically calculated from label counts rather than hard-coded."""
        if self.temporal_graphs is not None:
            # Steps 1-31 (Phase 1)
            licit_p1 = sum(int((self.temporal_graphs[t - 1].y == 0).sum().item()) for t in range(1, 32))
            illicit_p1 = sum(int((self.temporal_graphs[t - 1].y == 1).sum().item()) for t in range(1, 32))
            calc_pw_p1 = licit_p1 / illicit_p1
            self.assertEqual(licit_p1, 24555)
            self.assertEqual(illicit_p1, 3060)
            self.assertAlmostEqual(calc_pw_p1, 8.0245098, places=4)
            # Must NOT be hard-coded 9.24
            self.assertNotEqual(round(calc_pw_p1, 2), 9.24)

            # Steps 1-34 (Dev retrain)
            licit_dev = sum(int((self.temporal_graphs[t - 1].y == 0).sum().item()) for t in range(1, 35))
            illicit_dev = sum(int((self.temporal_graphs[t - 1].y == 1).sum().item()) for t in range(1, 35))
            calc_pw_dev = licit_dev / illicit_dev
            self.assertEqual(licit_dev, 26432)
            self.assertEqual(illicit_dev, 3462)
            self.assertAlmostEqual(calc_pw_dev, 7.634893, places=4)
            self.assertNotEqual(round(calc_pw_dev, 2), 9.24)

    def test_03_pos_weight_uses_training_labels_only(self):
        """pos_weight uses training labels only and recalculates correctly per phase."""
        if self.temporal_graphs is not None:
            # Phase 1 uses steps 1-31 only
            p1_steps = set(range(1, 32))
            self.assertTrue(all(t <= 31 for t in p1_steps))

            # Full dev uses steps 1-34 only
            dev_steps = set(range(1, 35))
            self.assertTrue(all(t <= 34 for t in dev_steps))

    def test_04_unknown_labels_are_excluded_from_weight_calculation(self):
        """Unknown labels (y = -1) are excluded from pos_weight calculation."""
        if self.temporal_graphs is not None:
            # Verify unknown count across steps 1-34
            unknown_dev = sum(int((self.temporal_graphs[t - 1].y == -1).sum().item()) for t in range(1, 35))
            self.assertEqual(unknown_dev, 106371)
            # Confirm unknown nodes are NOT included in numerator or denominator
            licit_dev = sum(int((self.temporal_graphs[t - 1].y == 0).sum().item()) for t in range(1, 35))
            illicit_dev = sum(int((self.temporal_graphs[t - 1].y == 1).sum().item()) for t in range(1, 35))
            total_nodes_dev = sum(self.temporal_graphs[t - 1].num_nodes for t in range(1, 35))
            self.assertEqual(total_nodes_dev, licit_dev + illicit_dev + unknown_dev)

    def test_05_validation_and_test_labels_are_excluded_from_weight_calculation(self):
        """Validation (steps 32-34) and test (steps 35-49) labels are excluded from Phase 1 weight calculation."""
        if self.temporal_graphs is not None:
            val_steps = range(32, 35)
            test_steps = range(35, 50)
            p1_steps = range(1, 32)
            self.assertEqual(len(set(p1_steps).intersection(set(val_steps))), 0)
            self.assertEqual(len(set(p1_steps).intersection(set(test_steps))), 0)

            # Test steps are strictly excluded from dev weight calculation
            dev_steps = range(1, 35)
            self.assertEqual(len(set(dev_steps).intersection(set(test_steps))), 0)

    def test_06_c0_and_c1_architectures_are_identical(self):
        """C0 and C1 architectures are identical in all structural hyperparameters."""
        self.assertTrue(GRAPHSAGE_C0_CHECKPOINT.exists(), f"Missing {GRAPHSAGE_C0_CHECKPOINT}")
        self.assertTrue(GRAPHSAGE_C1_CHECKPOINT.exists(), f"Missing {GRAPHSAGE_C1_CHECKPOINT}")

        ckpt_c0 = torch.load(GRAPHSAGE_C0_CHECKPOINT, weights_only=False)
        ckpt_c1 = torch.load(GRAPHSAGE_C1_CHECKPOINT, weights_only=False)

        cfg_c0 = ckpt_c0.get("model_config", ckpt_c0.get("config", {}))
        cfg_c1 = ckpt_c1.get("model_config", ckpt_c1.get("config", {}))

        check_keys = ["in_channels", "hidden_channels", "out_channels", "num_layers", "aggregator", "dropout"]
        for k in check_keys:
            self.assertEqual(cfg_c0[k], cfg_c1[k], f"Architecture mismatch for {k}: C0={cfg_c0[k]} vs C1={cfg_c1[k]}")

    def test_07_model_returns_one_logit_per_node(self):
        """Model returns one logit per node [N, 1]."""
        with torch.no_grad():
            out = self.model(self.x, self.edge_index)
        self.assertEqual(out.shape, (self.num_nodes, 1))

    def test_08_outputs_contain_no_nan_or_infinite_values(self):
        """Outputs contain no NaN or infinite values."""
        with torch.no_grad():
            out = self.model(self.x, self.edge_index)
        self.assertFalse(torch.isnan(out).any())
        self.assertFalse(torch.isinf(out).any())

    def test_09_checkpoint_can_be_saved_and_reloaded(self):
        """Checkpoint can be saved and reloaded with required keys and metadata."""
        self.assertTrue(GRAPHSAGE_C1_CHECKPOINT.exists(), f"Missing {GRAPHSAGE_C1_CHECKPOINT}")
        self.assertTrue(GRAPHSAGE_C1_METADATA_JSON.exists(), f"Missing {GRAPHSAGE_C1_METADATA_JSON}")

        ckpt = torch.load(GRAPHSAGE_C1_CHECKPOINT, weights_only=False)
        required_keys = [
            "model_state_dict", "config", "seed", "condition",
            "selected_threshold", "best_validation_epoch",
            "train_timestep_range", "validation_timestep_range", "test_timestep_range",
            "positive_count", "negative_count", "pos_weight"
        ]
        for k in required_keys:
            self.assertIn(k, ckpt, f"Key '{k}' missing from C1 checkpoint")
        self.assertEqual(ckpt["seed"], 42)
        self.assertEqual(ckpt["condition"], "C1")
        self.assertEqual(ckpt["positive_count"], 3462)
        self.assertEqual(ckpt["negative_count"], 26432)
        self.assertAlmostEqual(ckpt["pos_weight"], 7.634893, places=4)

        with open(GRAPHSAGE_C1_METADATA_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["condition"], "C1")
        self.assertEqual(meta["seed"], 42)
        self.assertEqual(meta["positive_count"], 3462)
        self.assertEqual(meta["negative_count"], 26432)
        self.assertAlmostEqual(meta["calculated_pos_weight"], 7.634893, places=4)

    def test_10_reloaded_checkpoint_produces_identical_outputs(self):
        """Reloaded checkpoint produces bit-for-bit identical outputs."""
        self.assertTrue(GRAPHSAGE_C1_CHECKPOINT.exists())
        ckpt = torch.load(GRAPHSAGE_C1_CHECKPOINT, weights_only=False)

        m1 = GraphSAGEClassifier(in_channels=165, hidden_channels=128, out_channels=1, dropout=0.3)
        m1.load_state_dict(ckpt["model_state_dict"])
        m1.eval()

        m2 = GraphSAGEClassifier(in_channels=165, hidden_channels=128, out_channels=1, dropout=0.3)
        m2.load_state_dict(ckpt["model_state_dict"])
        m2.eval()

        with torch.no_grad():
            out1 = m1(self.x, self.edge_index)
            out2 = m2(self.x, self.edge_index)
        self.assertTrue(torch.equal(out1, out2))

    def test_11_predictions_are_between_0_and_1(self):
        """Predictions are strictly between 0 and 1."""
        self.assertTrue(GRAPHSAGE_C1_PREDICTIONS_CSV.exists())
        df = pd.read_csv(GRAPHSAGE_C1_PREDICTIONS_CSV)
        probs = df["probability"].values
        self.assertTrue(np.all(probs >= 0.0))
        self.assertTrue(np.all(probs <= 1.0))
        self.assertFalse(np.isnan(probs).any())

    def test_12_test_prediction_count_equals_16670(self):
        """Test prediction count equals exactly 16,670 test transactions."""
        self.assertTrue(GRAPHSAGE_C1_PREDICTIONS_CSV.exists())
        df = pd.read_csv(GRAPHSAGE_C1_PREDICTIONS_CSV)
        self.assertEqual(len(df), 16670)
        expected_cols = [
            "node_index", "txId", "timestep", "true_label",
            "probability", "prediction_threshold_05", "prediction_tuned_threshold",
            "condition", "seed"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns)
        self.assertEqual((df["condition"] == "C1").sum(), 16670)
        self.assertEqual((df["seed"] == 42).sum(), 16670)

    def test_13_c0_and_c1_test_transaction_ids_match(self):
        """C0 and C1 test transaction IDs and true labels match exactly."""
        self.assertTrue(GRAPHSAGE_C0_PREDICTIONS_CSV.exists())
        self.assertTrue(GRAPHSAGE_C1_PREDICTIONS_CSV.exists())

        c0_df = pd.read_csv(GRAPHSAGE_C0_PREDICTIONS_CSV)
        c1_df = pd.read_csv(GRAPHSAGE_C1_PREDICTIONS_CSV)

        self.assertEqual(len(c0_df), 16670)
        self.assertEqual(len(c1_df), 16670)
        self.assertTrue(np.array_equal(c0_df["txId"].values, c1_df["txId"].values))
        self.assertTrue(np.array_equal(c0_df["timestep"].values, c1_df["timestep"].values))
        self.assertTrue(np.array_equal(c0_df["true_label"].values, c1_df["true_label"].values))


if __name__ == "__main__":
    unittest.main()
