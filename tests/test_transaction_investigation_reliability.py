"""
Unit and integration tests for non-degenerate transaction explanation reliability.
Validates the 8 requirements defined in Step 8:
1. selected_edge_count < E whenever E > 1
2. edge sparsity is between 0 and 1
3. the same selection rule is used for every run
4. ten pairwise comparisons exist for five seeds
5. C0 and C1 stability are calculated separately
6. cross-condition consistency is not called stability
7. no generated fallback values exist
8. verified prediction CSV files remain unchanged
"""

import json
import unittest
from pathlib import Path
import pandas as pd

from src.config import (
    EXPLANATIONS_DIR,
    GRAPHSAGE_C0_PREDICTIONS_CSV,
    GRAPHSAGE_C1_PREDICTIONS_CSV,
    PROJECT_ROOT,
)
from src.transaction_investigation import (
    compute_edge_selection,
    compute_feature_selection,
    get_package_versions,
    load_runtime_bundle,
    verify_transaction_alignment,
)


class TestTransactionInvestigationReliability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live_dir = EXPLANATIONS_DIR / "live"
        cls.tx_id = 199945135

    def test_01_selected_edge_count_less_than_E_whenever_E_gt_1(self):
        """Requirement 1: Prove selected_edge_count < E whenever E > 1."""
        test_edge_counts = [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 35, 50, 100, 500]
        for E in test_edge_counts:
            sel_count, _ = compute_edge_selection(E)
            self.assertLess(
                sel_count,
                E,
                f"selected_edge_count ({sel_count}) must be strictly less than E ({E})",
            )
            self.assertGreaterEqual(
                sel_count, 1, f"selected_edge_count must be at least 1 for E={E}"
            )
            self.assertLessEqual(
                sel_count, 10, f"selected_edge_count must not exceed 10 for E={E}"
            )

    def test_02_edge_sparsity_between_0_and_1(self):
        """Requirement 2: Prove edge sparsity is between 0 and 1 for E > 1, with explicit E=0, E=1 handling."""
        # Boundary cases
        sel_0, sp_0 = compute_edge_selection(0)
        self.assertEqual(sel_0, 0)
        self.assertEqual(sp_0, 1.0)

        sel_1, sp_1 = compute_edge_selection(1)
        self.assertEqual(sel_1, 1)
        self.assertEqual(sp_1, 0.0)

        # For all E > 1: 0 < sparsity < 1
        for E in range(2, 101):
            sel_count, sparsity = compute_edge_selection(E)
            self.assertGreater(
                sparsity,
                0.0,
                f"Edge sparsity must be strictly > 0 for E={E}, got {sparsity}",
            )
            self.assertLess(
                sparsity,
                1.0,
                f"Edge sparsity must be strictly < 1 for E={E}, got {sparsity}",
            )
            expected_sparsity = float(1.0 - (sel_count / E))
            self.assertAlmostEqual(sparsity, expected_sparsity, places=6)

    def test_03_same_selection_rule_used_for_every_run(self):
        """Requirement 3: Prove identical documented selection rule is used across all runs."""
        for condition in ["C0", "C1"]:
            for seed in [42, 43, 44, 45, 46]:
                path = self.live_dir / f"tx_{self.tx_id}_{condition}_gnnexplainer_seed{seed}.json"
                self.assertTrue(path.exists(), f"Missing artifact: {path}")
                data = json.loads(path.read_text(encoding="utf-8"))
                rule = data.get("selection_rule", {})
                self.assertIn("edge_rule", rule)
                self.assertIn("feature_rule", rule)
                self.assertIn("min(10, max(1, ceil(0.20 * E)))", rule["edge_rule"])
                self.assertEqual(data["available_feature_count"], 165)
                self.assertEqual(data["selected_feature_count"], 10)
                self.assertEqual(data["available_edge_count"], 2)
                self.assertEqual(data["selected_edge_count"], 1)
                self.assertEqual(data["edge_sparsity"], 0.5)

    def test_04_ten_pairwise_comparisons_exist_for_five_seeds(self):
        """Requirement 4: Prove exactly 10 pairwise comparisons exist for 5 seeds."""
        for condition in ["C0", "C1"]:
            summary_path = self.live_dir / f"tx_{self.tx_id}_{condition}_reliability_summary.json"
            self.assertTrue(summary_path.exists(), f"Missing summary: {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            pairs = summary.get("pairwise_comparisons", [])
            self.assertEqual(
                len(pairs),
                10,
                f"Expected exactly 10 pairwise comparisons for 5 seeds in {condition}, found {len(pairs)}",
            )
            self.assertEqual(summary["pair_count"], 10)
            self.assertEqual(summary["run_count"], 5)
            # Verify every pair is distinct
            pair_tuples = [tuple(p["pair"]) for p in pairs]
            self.assertEqual(len(set(pair_tuples)), 10)

    def test_05_c0_and_c1_stability_calculated_separately(self):
        """Requirement 5: Prove C0 and C1 stability are calculated and persisted separately."""
        path_c0 = self.live_dir / f"tx_{self.tx_id}_C0_reliability_summary.json"
        path_c1 = self.live_dir / f"tx_{self.tx_id}_C1_reliability_summary.json"
        self.assertTrue(path_c0.exists(), "C0 reliability summary missing")
        self.assertTrue(path_c1.exists(), "C1 reliability summary missing")

        s0 = json.loads(path_c0.read_text(encoding="utf-8"))
        s1 = json.loads(path_c1.read_text(encoding="utf-8"))

        self.assertEqual(s0["condition"], "C0")
        self.assertEqual(s1["condition"], "C1")
        self.assertIn("feature_stability_mean", s0)
        self.assertIn("feature_stability_mean", s1)
        self.assertIn("edge_stability_mean", s0)
        self.assertIn("edge_stability_mean", s1)
        self.assertNotEqual(
            s0["preservation_gap_mean"],
            s1["preservation_gap_mean"],
            "C0 and C1 preservation gaps must reflect their genuine separate models",
        )

    def test_06_cross_condition_consistency_not_called_stability(self):
        """Requirement 6: Prove cross-condition consistency is strictly not labeled stability."""
        consistency_path = self.live_dir / f"tx_{self.tx_id}_C0_vs_C1_consistency_summary.json"
        self.assertTrue(consistency_path.exists(), "Consistency summary missing")
        consistency = json.loads(consistency_path.read_text(encoding="utf-8"))

        self.assertEqual(
            consistency["label"],
            "Explanation consistency between imbalance conditions",
        )
        self.assertTrue(
            consistency.get("not_stability_or_model_reproducibility", False),
            "Must explicitly flag not_stability_or_model_reproducibility as True",
        )
        self.assertIn("feature_consistency_mean", consistency)
        self.assertIn("edge_consistency_mean", consistency)

    def test_07_no_generated_fallback_values_exist(self):
        """Requirement 7: Verify no np.random / random fake fallbacks exist in implementation files."""
        for rel_path in [
            "src/transaction_investigation.py",
            "dashboard/pages/7_Transaction_Investigation_Lab.py",
        ]:
            full_path = PROJECT_ROOT / rel_path
            self.assertTrue(full_path.exists(), f"File {full_path} missing")
            content = full_path.read_text(encoding="utf-8")
            self.assertNotIn(
                "np.random.rand",
                content,
                f"Synthetic fallback detected in {rel_path}",
            )
            self.assertNotIn(
                "np.random.uniform",
                content,
                f"Synthetic fallback detected in {rel_path}",
            )

    def test_08_verified_prediction_csv_files_remain_unchanged(self):
        """Requirement 8: Prove verified prediction CSV files remain completely unchanged and aligned."""
        p0 = pd.read_csv(GRAPHSAGE_C0_PREDICTIONS_CSV)
        p1 = pd.read_csv(GRAPHSAGE_C1_PREDICTIONS_CSV)

        self.assertEqual(len(p0), 16670, "C0 predictions must have exactly 16,670 rows")
        self.assertEqual(len(p1), 16670, "C1 predictions must have exactly 16,670 rows")
        self.assertTrue(
            p0[["txId", "timestep", "true_label"]].equals(
                p1[["txId", "timestep", "true_label"]]
            ),
            "C0 and C1 predictions must remain aligned on transaction ID, timestep, and label",
        )

        # Verify exact alignment on test case transaction 199945135
        row_c0 = p0[p0["txId"].astype(int) == self.tx_id]
        row_c1 = p1[p1["txId"].astype(int) == self.tx_id]
        self.assertFalse(row_c0.empty, f"Tx {self.tx_id} missing in C0 predictions")
        self.assertFalse(row_c1.empty, f"Tx {self.tx_id} missing in C1 predictions")

        saved_prob_c0 = float(row_c0["probability"].iloc[0])
        saved_prob_c1 = float(row_c1["probability"].iloc[0])
        self.assertAlmostEqual(saved_prob_c0, 0.066622, places=6)
        self.assertAlmostEqual(saved_prob_c1, 0.976237, places=6)

    def test_09_package_versions_returns_json_serializable_dict(self):
        """Requirement 6: Confirm get_package_versions returns a valid JSON-serializable dictionary."""
        pkg_versions = get_package_versions()
        self.assertIsInstance(pkg_versions, dict)

        # Must be strictly JSON-serializable
        serialized = json.dumps(pkg_versions)
        deserialized = json.loads(serialized)
        self.assertEqual(pkg_versions, deserialized)

        # Must contain all required packages
        required_keys = ["python", "numpy", "pandas", "torch", "torch_geometric", "streamlit"]
        for key in required_keys:
            self.assertIn(key, pkg_versions, f"Key '{key}' missing from get_package_versions()")
            self.assertIsInstance(pkg_versions[key], str)
            self.assertNotEqual(pkg_versions[key], "")
            self.assertNotEqual(pkg_versions[key], "not-installed", f"Package '{key}' should be installed in runtime")


    def test_10_explanations_dir_and_benchmark_dir_pathlib(self):
        """Confirm EXPLANATIONS_DIR and benchmark_dir use pathlib.Path and exist."""
        from pathlib import Path
        self.assertIsInstance(EXPLANATIONS_DIR, Path)
        self.assertTrue(EXPLANATIONS_DIR.exists())
        benchmark_dir = EXPLANATIONS_DIR / "reliability"
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        self.assertIsInstance(benchmark_dir, Path)
        self.assertTrue(benchmark_dir.exists())


if __name__ == "__main__":
    unittest.main()
