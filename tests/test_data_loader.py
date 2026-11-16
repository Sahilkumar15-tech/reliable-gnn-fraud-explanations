"""
Unit Tests for Data Ingestion and Dataset Integrity.
"""

import unittest
from pathlib import Path
import pandas as pd
import numpy as np

from src.data_loader import (
    load_classes,
    load_edgelist,
    load_features,
    get_dataset_summary,
    validate_dataset_integrity,
    compute_degree_distributions,
    compute_temporal_class_breakdown,
    CLASSES_PATH,
    EDGELIST_PATH,
    FEATURES_PATH
)
from src.config import (
    LOCAL_FEATURE_INDICES,
    AGGREGATE_FEATURE_INDICES,
    TRAIN_TIMESTEPS,
    TEST_TIMESTEPS
)
from src.preprocessing import encode_labels, temporal_train_test_split, extract_tabular_arrays


class TestDataLoader(unittest.TestCase):
    def test_raw_files_exist(self):
        self.assertTrue(CLASSES_PATH.exists(), f"Classes file missing at {CLASSES_PATH}")
        self.assertTrue(EDGELIST_PATH.exists(), f"Edgelist file missing at {EDGELIST_PATH}")
        self.assertTrue(FEATURES_PATH.exists(), f"Features file missing at {FEATURES_PATH}")

    def test_load_classes_shape_and_values(self):
        df_classes = load_classes()
        self.assertEqual(len(df_classes), 203769, "Expected 203,769 transaction rows")
        self.assertIn("class", df_classes.columns)
        self.assertIn("txId", df_classes.columns)
        
        encoded = encode_labels(df_classes)
        self.assertIn("label", encoded.columns)
        unique_labels = set(encoded["label"].unique())
        self.assertTrue(unique_labels.issubset({1, 0, -1}))

    def test_dataset_summary_metrics(self):
        summary = get_dataset_summary()
        self.assertEqual(summary["total_nodes"], 203769)
        self.assertEqual(summary["total_edges"], 234355)
        self.assertEqual(summary["illicit_count"], 4545)
        self.assertEqual(summary["licit_count"], 42019)
        self.assertEqual(summary["unknown_count"], 157205)
        self.assertAlmostEqual(summary["imbalance_ratio"], 9.24, places=1)

    def test_dataset_validation_integrity(self):
        report = validate_dataset_integrity(check_features_chunks=False)
        self.assertEqual(report["total_nodes"], 203769)
        self.assertEqual(report["total_edges"], 234355)
        self.assertEqual(report["duplicate_tx_ids"], 0)
        self.assertEqual(report["duplicate_feat_tx_ids"], 0)
        self.assertEqual(report["duplicate_edges"], 0)
        self.assertEqual(report["self_loops"], 0)
        self.assertEqual(report["cross_timestep_edges"], 0)
        self.assertEqual(report["total_timesteps"], 49)
        self.assertEqual(report["timestep_range"], (1, 49))

    def test_feature_dimensions(self):
        self.assertEqual(len(LOCAL_FEATURE_INDICES), 93, "Expected 93 local features")
        self.assertEqual(len(AGGREGATE_FEATURE_INDICES), 72, "Expected 72 aggregated features")
        self.assertEqual(len(LOCAL_FEATURE_INDICES) + len(AGGREGATE_FEATURE_INDICES), 165)

    def test_load_features_memory_efficient(self):
        feat_sample = load_features(usecols=[0, 1], nrows=100)
        self.assertEqual(feat_sample.shape, (100, 2))
        self.assertEqual(list(feat_sample.columns), [0, 1])

    def test_temporal_split_integrity(self):
        self.assertEqual(len(TRAIN_TIMESTEPS), 34)
        self.assertEqual(len(TEST_TIMESTEPS), 15)
        self.assertTrue(set(TRAIN_TIMESTEPS).isdisjoint(set(TEST_TIMESTEPS)))
        self.assertEqual(min(TRAIN_TIMESTEPS), 1)
        self.assertEqual(max(TRAIN_TIMESTEPS), 34)
        self.assertEqual(min(TEST_TIMESTEPS), 35)
        self.assertEqual(max(TEST_TIMESTEPS), 49)

    def test_unknown_label_exclusion(self):
        from src.preprocessing import load_or_create_labeled_dataset
        df = load_or_create_labeled_dataset()
        self.assertEqual(len(df), 46564, "Expected 46,564 labeled transactions")
        self.assertTrue(set(df["label"].unique()).issubset({0, 1}), "Unknown labels (-1) must be excluded")
        feat_cols = [c for c in df.columns if c.startswith("feat_")]
        self.assertEqual(len(feat_cols), 165, "Expected 165 model features")
        self.assertIn("timestep", df.columns)
        self.assertIn("txId", df.columns)

    def test_prepare_temporal_arrays(self):
        from src.preprocessing import load_or_create_labeled_dataset, prepare_temporal_arrays
        df = load_or_create_labeled_dataset()
        train_df = df[df["timestep"].isin(TRAIN_TIMESTEPS)]
        test_df = df[df["timestep"].isin(TEST_TIMESTEPS)]
        X_train, y_train, ids_train, X_test, y_test, ids_test, scaler = prepare_temporal_arrays(train_df, test_df)
        self.assertEqual(X_train.shape, (29894, 165))
        self.assertEqual(X_test.shape, (16670, 165))
        self.assertEqual(len(y_train), 29894)
        self.assertEqual(len(y_test), 16670)
        self.assertIsNotNone(scaler)


if __name__ == "__main__":
    unittest.main()
