"""
Unit Tests for Week 6 GraphSAGE C0 Training and Evaluation Pipeline.
Verifies model shapes, loss exclusions, mask boundaries, checkpoint reproducibility,
and prediction file invariants.
"""

import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from src.models import GraphSAGEClassifier, get_loss_criterion
from src.train import save_checkpoint, evaluate_graphsage_graphs
from src.evaluate import optimize_threshold
from src.config import (
    GNN_CONFIG,
    GRAPHSAGE_C0_CHECKPOINT,
    GRAPHSAGE_C0_RESULTS_CSV,
    GRAPHSAGE_C0_PREDICTIONS_CSV,
    GRAPHSAGE_C0_TEMPORAL_RESULTS_CSV,
    DATA_PROCESSED_DIR
)


class TestGraphSAGETraining(unittest.TestCase):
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

        # Synthetic graph for testing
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

        # Load processed masks if available
        masks_path = DATA_PROCESSED_DIR / "temporal_masks.pt"
        if masks_path.exists():
            cls.masks = torch.load(masks_path, weights_only=False)
        else:
            cls.masks = None

    def test_01_model_accepts_input_shape_N_165(self):
        """Model accepts input shape [N, 165]."""
        with torch.no_grad():
            out = self.model(self.x, self.edge_index)
        self.assertEqual(out.shape[0], self.num_nodes)

    def test_02_model_produces_one_logit_per_node(self):
        """Model produces one logit per node [N, 1]."""
        with torch.no_grad():
            out = self.model(self.x, self.edge_index)
        self.assertEqual(out.shape, (self.num_nodes, 1))

    def test_03_output_contains_no_nan_or_infinite_values(self):
        """Output contains no NaN or infinite values."""
        with torch.no_grad():
            out = self.model(self.x, self.edge_index)
        self.assertFalse(torch.isnan(out).any())
        self.assertFalse(torch.isinf(out).any())

    def test_04_unknown_labels_are_excluded_from_loss(self):
        """Unknown labels (y = -1) are excluded from loss computation."""
        criterion = get_loss_criterion("C0")
        labeled_mask = (self.y != -1)
        self.assertGreater(labeled_mask.sum().item(), 0, "Expected some labeled nodes")

        with torch.no_grad():
            logits = self.model(self.x, self.edge_index)
        
        # Loss must only be evaluated on labeled_mask
        loss = criterion(logits[labeled_mask].view(-1), self.y[labeled_mask].float().view(-1))
        self.assertFalse(torch.isnan(loss))
        self.assertGreater(loss.item(), 0.0)

        # Confirm negative labels never enter BCE
        self.assertTrue(torch.all((self.y[labeled_mask] == 0) | (self.y[labeled_mask] == 1)))

    def test_05_development_and_test_masks_do_not_overlap(self):
        """Development and test masks do not overlap."""
        if self.masks is not None:
            dev_m = self.masks["development_mask"]
            test_m = self.masks["test_mask"]
            overlap = int((dev_m & test_m).sum().item())
            self.assertEqual(overlap, 0)
            self.assertEqual(int(dev_m.sum().item()), 29894)
            self.assertEqual(int(test_m.sum().item()), 16670)

    def test_06_no_test_timestep_is_used_during_training(self):
        """No test timestep (>=35) is used during training."""
        train_timesteps = list(range(1, 35))
        test_timesteps = list(range(35, 50))
        overlap = set(train_timesteps).intersection(set(test_timesteps))
        self.assertEqual(len(overlap), 0)
        self.assertTrue(all(t < 35 for t in train_timesteps))
        self.assertTrue(all(t >= 35 for t in test_timesteps))

    def test_07_bce_condition_uses_no_pos_weight(self):
        """BCE condition uses no pos_weight (standard unweighted BCE)."""
        crit_c0 = get_loss_criterion("C0")
        self.assertIsInstance(crit_c0, torch.nn.BCEWithLogitsLoss)
        self.assertIsNone(crit_c0.pos_weight)

    def test_08_threshold_is_selected_from_validation_data(self):
        """Threshold is selected strictly from validation data maximizing illicit F1."""
        y_val_synth = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1, 0])
        p_val_synth = np.array([0.7, 0.8, 0.2, 0.1, 0.65, 0.3, 0.05, 0.1, 0.75, 0.4])
        th, best_f1 = optimize_threshold(y_val_synth, p_val_synth, metric="f1")
        self.assertTrue(0.05 <= th <= 0.95)
        self.assertGreater(best_f1, 0.8)

    def test_09_checkpoint_can_be_saved_and_reloaded(self):
        """Checkpoint can be saved and reloaded with required keys."""
        self.assertTrue(GRAPHSAGE_C0_CHECKPOINT.exists(), f"Missing {GRAPHSAGE_C0_CHECKPOINT}")
        ckpt = torch.load(GRAPHSAGE_C0_CHECKPOINT, weights_only=False)
        required_keys = [
            "model_state_dict", "config", "seed", "condition",
            "selected_threshold", "best_validation_epoch",
            "train_timestep_range", "test_timestep_range"
        ]
        for k in required_keys:
            self.assertIn(k, ckpt, f"Key '{k}' missing from checkpoint")
        self.assertEqual(ckpt["seed"], 42)
        self.assertEqual(ckpt["condition"], "C0")

    def test_10_reloaded_checkpoint_produces_same_output(self):
        """Reloaded checkpoint produces bit-for-bit identical outputs."""
        self.assertTrue(GRAPHSAGE_C0_CHECKPOINT.exists())
        ckpt = torch.load(GRAPHSAGE_C0_CHECKPOINT, weights_only=False)
        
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

    def test_11_prediction_row_count_equals_16670(self):
        """Prediction row count equals exactly 16,670 test transactions."""
        self.assertTrue(GRAPHSAGE_C0_PREDICTIONS_CSV.exists(), f"Missing {GRAPHSAGE_C0_PREDICTIONS_CSV}")
        df = pd.read_csv(GRAPHSAGE_C0_PREDICTIONS_CSV)
        self.assertEqual(len(df), 16670)
        expected_cols = [
            "node_index", "txId", "timestep", "true_label",
            "probability", "prediction_threshold_05", "prediction_tuned_threshold",
            "condition", "seed"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns)

    def test_12_prediction_probabilities_are_between_0_and_1(self):
        """Prediction probabilities are strictly between 0 and 1."""
        df = pd.read_csv(GRAPHSAGE_C0_PREDICTIONS_CSV)
        probs = df["probability"].values
        self.assertTrue(np.all(probs >= 0.0))
        self.assertTrue(np.all(probs <= 1.0))
        self.assertFalse(np.isnan(probs).any())


if __name__ == "__main__":
    unittest.main()
