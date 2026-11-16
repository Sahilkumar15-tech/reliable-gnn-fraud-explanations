"""
Unit Tests for PyTorch Geometric Graph Construction & Temporal Masks (Week 5).
Validates full graph tensor shapes, mask isolation, temporal subgraphs, and topological integrity.
"""

import unittest
from pathlib import Path
import json
import torch
from torch_geometric.data import Data

from src.config import (
    DATA_PROCESSED_DIR,
    OUTPUTS_DIR,
    TRAIN_TIMESTEPS,
    TEST_TIMESTEPS,
    LOCAL_FEATURE_INDICES,
    AGGREGATE_FEATURE_INDICES
)
from src.graph_builder import (
    NODE_ID_MAPPING_CSV,
    TEMPORAL_MASKS_PT,
    ELLIPTIC_FULL_GRAPH_PT,
    ELLIPTIC_TEMPORAL_GRAPHS_PT,
    GRAPH_METADATA_JSON,
    GRAPH_CONSTRUCTION_SUMMARY_CSV
)


class TestGraphBuilder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Ensure processed artifacts exist before testing
        assert ELLIPTIC_FULL_GRAPH_PT.exists(), f"Missing {ELLIPTIC_FULL_GRAPH_PT}"
        assert TEMPORAL_MASKS_PT.exists(), f"Missing {TEMPORAL_MASKS_PT}"
        assert ELLIPTIC_TEMPORAL_GRAPHS_PT.exists(), f"Missing {ELLIPTIC_TEMPORAL_GRAPHS_PT}"
        assert GRAPH_METADATA_JSON.exists(), f"Missing {GRAPH_METADATA_JSON}"

        cls.full_data = torch.load(ELLIPTIC_FULL_GRAPH_PT, weights_only=False)
        cls.masks = torch.load(TEMPORAL_MASKS_PT, weights_only=False)
        cls.temporal_graphs = torch.load(ELLIPTIC_TEMPORAL_GRAPHS_PT, weights_only=False)
        with open(GRAPH_METADATA_JSON, "r", encoding="utf-8") as f:
            cls.metadata = json.load(f)

    def test_node_count_equals_203769(self):
        self.assertEqual(self.full_data.num_nodes, 203769)
        self.assertEqual(self.full_data.x.shape[0], 203769)
        self.assertEqual(self.full_data.y.shape[0], 203769)
        self.assertEqual(self.full_data.tx_id.shape[0], 203769)
        self.assertEqual(self.full_data.timestep.shape[0], 203769)

    def test_edge_count_equals_234355(self):
        self.assertEqual(self.full_data.num_edges, 234355)
        self.assertEqual(self.full_data.edge_index.shape, (2, 234355))

    def test_feature_shape_equals_203769_165(self):
        self.assertEqual(self.full_data.x.shape, (203769, 165))
        self.assertEqual(len(LOCAL_FEATURE_INDICES), 93)
        self.assertEqual(len(AGGREGATE_FEATURE_INDICES), 72)

    def test_x_dtype_is_float32(self):
        self.assertEqual(self.full_data.x.dtype, torch.float32)

    def test_edge_index_dtype_is_long(self):
        self.assertEqual(self.full_data.edge_index.dtype, torch.long)

    def test_label_values_are_only_minus1_0_1(self):
        unique_labels = set(torch.unique(self.full_data.y).tolist())
        self.assertEqual(unique_labels, {-1, 0, 1})

    def test_unknown_nodes_are_preserved(self):
        unknown_count = int((self.full_data.y == -1).sum().item())
        self.assertEqual(unknown_count, 157205)
        self.assertEqual(int(self.masks["unknown_mask"].sum().item()), 157205)

    def test_unknown_nodes_are_excluded_from_supervised_masks(self):
        y = self.full_data.y
        dev_mask = self.masks["development_mask"]
        test_mask = self.masks["test_mask"]
        labeled_mask = self.masks["labeled_mask"]

        # No unknown nodes in any supervised mask
        self.assertEqual(int((dev_mask & (y == -1)).sum().item()), 0)
        self.assertEqual(int((test_mask & (y == -1)).sum().item()), 0)
        self.assertEqual(int((labeled_mask & (y == -1)).sum().item()), 0)

        for i in range(1, 4):
            tr_m = self.masks[f"fold{i}_train_mask"]
            val_m = self.masks[f"fold{i}_val_mask"]
            self.assertEqual(int((tr_m & (y == -1)).sum().item()), 0)
            self.assertEqual(int((val_m & (y == -1)).sum().item()), 0)

    def test_development_and_test_masks_do_not_overlap(self):
        dev_mask = self.masks["development_mask"]
        test_mask = self.masks["test_mask"]
        overlap = int((dev_mask & test_mask).sum().item())
        self.assertEqual(overlap, 0)
        self.assertEqual(int(dev_mask.sum().item()), 29894)
        self.assertEqual(int(test_mask.sum().item()), 16670)
        self.assertEqual(int(dev_mask.sum().item()) + int(test_mask.sum().item()), 46564)

    def test_final_test_steps_are_only_35_to_49(self):
        test_mask = self.masks["test_mask"]
        test_timesteps = self.full_data.timestep[test_mask]
        min_ts = int(test_timesteps.min().item())
        max_ts = int(test_timesteps.max().item())
        self.assertEqual(min_ts, 35)
        self.assertEqual(max_ts, 49)
        self.assertTrue(torch.all(test_timesteps >= 35))
        self.assertTrue(torch.all(test_timesteps <= 49))

    def test_every_edge_endpoint_is_valid(self):
        src = self.full_data.edge_index[0]
        dst = self.full_data.edge_index[1]
        n_nodes = self.full_data.num_nodes
        self.assertTrue(torch.all(src >= 0) and torch.all(src < n_nodes))
        self.assertTrue(torch.all(dst >= 0) and torch.all(dst < n_nodes))

    def test_cross_timestep_edge_count_equals_zero(self):
        src = self.full_data.edge_index[0]
        dst = self.full_data.edge_index[1]
        ts = self.full_data.timestep
        cross_edges = int((ts[src] != ts[dst]).sum().item())
        self.assertEqual(cross_edges, 0)

    def test_all_49_temporal_graphs_exist(self):
        self.assertEqual(len(self.temporal_graphs), 49)
        for idx, g in enumerate(self.temporal_graphs, start=1):
            self.assertIsInstance(g, Data)
            self.assertEqual(g.timestep, idx)
            self.assertEqual(g.x.shape[1], 165)
            self.assertEqual(g.x.dtype, torch.float32)
            self.assertEqual(g.edge_index.dtype, torch.long)
            self.assertEqual(g.y.dtype, torch.long)
            self.assertEqual(g.tx_id.dtype, torch.long)
            self.assertEqual(len(g.global_node_index), g.num_nodes)

    def test_sum_of_temporal_graph_node_counts_equals_203769(self):
        total_temporal_nodes = sum(g.num_nodes for g in self.temporal_graphs)
        self.assertEqual(total_temporal_nodes, 203769)

    def test_sum_of_temporal_graph_edge_counts_equals_234355(self):
        total_temporal_edges = sum(g.num_edges for g in self.temporal_graphs)
        self.assertEqual(total_temporal_edges, 234355)


if __name__ == "__main__":
    unittest.main()
