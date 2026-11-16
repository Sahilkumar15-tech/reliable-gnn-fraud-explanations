"""
Unit Tests for Predictive Evaluation Metrics and Reliability Functions.
"""

import unittest
import numpy as np

from src.evaluate import compute_metrics, optimize_threshold, run_statistical_tests
from src.explain import (
    compute_fidelity_plus,
    compute_fidelity_minus,
    compute_sparsity,
    compute_stability,
    compute_seed_reproducibility
)


class TestEvaluate(unittest.TestCase):
    def test_compute_metrics(self):
        y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        y_probs = np.array([0.9, 0.8, 0.1, 0.2, 0.4, 0.3, 0.05, 0.1])
        
        metrics = compute_metrics(y_true, y_probs, threshold=0.5)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertIn("roc_auc", metrics)
        self.assertIn("mcc", metrics)
        self.assertIn("balanced_accuracy", metrics)
        self.assertIn("tp", metrics)
        self.assertIn("fp", metrics)
        self.assertIn("fn", metrics)
        self.assertIn("tn", metrics)
        self.assertGreater(metrics["f1"], 0.0)
        self.assertGreater(metrics["balanced_accuracy"], 0.5)

    def test_threshold_optimization(self):
        y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        y_probs = np.array([0.9, 0.8, 0.1, 0.2, 0.4, 0.3, 0.05, 0.1])
        
        best_th, best_f1 = optimize_threshold(y_true, y_probs, metric="f1")
        self.assertTrue(0.05 <= best_th <= 0.95)
        self.assertGreater(best_f1, 0.5)

    def test_threshold_selection_improves_or_matches_f1(self):
        y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0])
        y_probs = np.array([0.45, 0.42, 0.1, 0.2, 0.48, 0.3, 0.05, 0.1])
        # At 0.5, all 1s would be missed -> F1=0
        m_def = compute_metrics(y_true, y_probs, threshold=0.5)
        self.assertEqual(m_def["f1"], 0.0)

        best_th, best_f1 = optimize_threshold(y_true, y_probs, metric="f1")
        self.assertGreater(best_f1, 0.0)
        self.assertLess(best_th, 0.5)

    def test_statistical_tests(self):
        c0 = [0.61, 0.62, 0.60, 0.63, 0.61]
        c1 = [0.70, 0.72, 0.71, 0.69, 0.71]
        c2 = [0.74, 0.75, 0.73, 0.76, 0.74]
        
        res = run_statistical_tests(c0, c1, c2)
        self.assertIn("friedman", res)
        self.assertIn("pairwise", res)

    def test_reliability_metrics(self):
        fid_p = compute_fidelity_plus(0.9, 0.85)
        self.assertAlmostEqual(fid_p, 0.05)
        
        fid_m = compute_fidelity_minus(0.9, 0.2)
        self.assertAlmostEqual(fid_m, 0.7)
        
        sparsity = compute_sparsity(selected_count=5, total_count=20)
        self.assertEqual(sparsity, 0.75)
        
        m1 = np.array([1.0, 2.0, 3.0])
        stab = compute_stability(m1, m1)
        self.assertAlmostEqual(stab, 1.0)
        
        repro = compute_seed_reproducibility(m1, m1, top_k=2)
        self.assertAlmostEqual(repro, 1.0)


if __name__ == "__main__":
    unittest.main()
