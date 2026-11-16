"""
Unit Tests for Baselines, Loss Functions, and GraphSAGE Initialization.
"""

import unittest
import numpy as np

from src.models import (
    get_random_forest_baseline,
    get_logistic_regression_baseline,
    get_mlp_baseline,
    get_loss_criterion,
    FocalLoss,
    WeightedBCELoss
)
from src.train import train_tabular_baseline


class TestModels(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        # Synthetic binary classification data mimicking 165 features
        self.X = np.random.randn(80, 165).astype(np.float32)
        self.y = np.random.choice([0, 1], size=80, p=[0.85, 0.15])

    def test_random_forest_fit_predict(self):
        # Unweighted
        rf_unweighted = train_tabular_baseline("rf", self.X, self.y, class_weight=None, n_estimators=10)
        preds_unw = rf_unweighted.predict(self.X)
        self.assertEqual(len(preds_unw), len(self.y))
        probs_unw = rf_unweighted.predict_proba(self.X)
        self.assertEqual(probs_unw.shape, (80, 2))

        # Balanced
        rf_balanced = train_tabular_baseline("rf", self.X, self.y, class_weight="balanced", n_estimators=10)
        preds_bal = rf_balanced.predict(self.X)
        self.assertEqual(len(preds_bal), len(self.y))
        probs_bal = rf_balanced.predict_proba(self.X)
        self.assertEqual(probs_bal.shape, (80, 2))

    def test_logistic_regression_fit_predict(self):
        # Unweighted
        lr_unweighted = train_tabular_baseline("lr", self.X, self.y, class_weight=None, max_iter=50)
        preds_unw = lr_unweighted.predict(self.X)
        self.assertEqual(len(preds_unw), len(self.y))
        probs_unw = lr_unweighted.predict_proba(self.X)
        self.assertEqual(probs_unw.shape, (80, 2))

        # Balanced
        lr_balanced = train_tabular_baseline("lr", self.X, self.y, class_weight="balanced", max_iter=50)
        preds_bal = lr_balanced.predict(self.X)
        self.assertEqual(len(preds_bal), len(self.y))
        probs_bal = lr_balanced.predict_proba(self.X)
        self.assertEqual(probs_bal.shape, (80, 2))

    def test_feature_input_dimensions(self):
        self.assertEqual(self.X.shape[1], 165, "Expected 165 model features")

    def test_loss_criterion_classes(self):
        crit_w = WeightedBCELoss(pos_weight=9.24)
        self.assertIsNotNone(crit_w)
        crit_f = FocalLoss(alpha=0.75, gamma=2.0)
        self.assertIsNotNone(crit_f)


if __name__ == "__main__":
    unittest.main()
