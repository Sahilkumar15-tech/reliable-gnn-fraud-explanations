"""
Rebuild Damaged Elliptic Cache Files Safely.
Writes ONLY to data/processed_rebuild/ without touching data/processed/.

Targets:
  1. data/processed_rebuild/elliptic_labeled_features.parquet
  2. data/processed_rebuild/elliptic_full_graph.pt

Verification:
  - Checks node count (203,769), edge count (234,355), timesteps (49), feature dim (165), label counts.
  - Decomposes rebuilt full graph in-memory and performs exact tensor-by-tensor equality check
    against data/processed/elliptic_temporal_graphs.pt.
"""

import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["MPLCONFIGDIR"] = str(PROJECT_ROOT / "data" / "tmp_mpl")

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.config import (
    CLASSES_CSV,
    FEATURES_CSV,
    EDGELIST_CSV,
    DATA_DIR
)
from src.preprocessing import load_or_create_labeled_dataset
from src.graph_builder import (
    load_raw_features_single_pass,
    build_deterministic_node_mapping,
    build_edge_index,
    generate_temporal_masks,
    decompose_temporal_graphs
)


def run_rebuild_and_verify():
    rebuild_dir = PROJECT_ROOT / "data" / "processed_rebuild"
    rebuild_dir.mkdir(parents=True, exist_ok=True)
    
    out_parquet = rebuild_dir / "elliptic_labeled_features.parquet"
    out_full_pt = rebuild_dir / "elliptic_full_graph.pt"
    
    print("=" * 70)
    print("SAFE REBUILD OF DAMAGED ARTIFACTS")
    print(f"Target Directory: {rebuild_dir}")
    print(f"Output 1: {out_parquet}")
    print(f"Output 2: {out_full_pt}")
    print("=" * 70)
    
    # -------------------------------------------------------------
    # Step 1: Rebuild elliptic_labeled_features.parquet
    # -------------------------------------------------------------
    print("\n1. Rebuilding elliptic_labeled_features.parquet from data/raw/...")
    t0 = time.time()
    df_labeled = load_or_create_labeled_dataset(
        classes_path=CLASSES_CSV,
        features_path=FEATURES_CSV,
        parquet_path=out_parquet
    )
    t_parquet = time.time() - t0
    print(f"   -> Saved: {out_parquet} ({out_parquet.stat().st_size} bytes, {t_parquet:.2f}s)")
    print(f"   -> Labeled rows: {len(df_labeled)}, Columns: {len(df_labeled.columns)}")
    assert len(df_labeled) == 46564, f"Expected 46,564 labeled transactions, got {len(df_labeled)}"
    assert len(df_labeled.columns) == 168, f"Expected 168 columns, got {len(df_labeled.columns)}"
    
    # Check loading parquet
    df_check = pd.read_parquet(out_parquet)
    assert len(df_check) == 46564
    print("   -> Read-back verification: SUCCESS (Parquet valid)")

    # -------------------------------------------------------------
    # Step 2: Rebuild elliptic_full_graph.pt
    # -------------------------------------------------------------
    print("\n2. Rebuilding elliptic_full_graph.pt from data/raw/...")
    t1 = time.time()
    tx_ids, timesteps, x_matrix = load_raw_features_single_pass(FEATURES_CSV)
    mapping_df, tx_to_idx, y_arr = build_deterministic_node_mapping(tx_ids, timesteps, CLASSES_CSV)
    edge_index = build_edge_index(EDGELIST_CSV, tx_to_idx, timesteps)
    
    x_tensor = torch.tensor(x_matrix, dtype=torch.float32)
    y_tensor = torch.tensor(y_arr, dtype=torch.long)
    tx_id_tensor = torch.tensor(tx_ids, dtype=torch.long)
    ts_tensor = torch.tensor(timesteps, dtype=torch.long)
    masks = generate_temporal_masks(y_tensor, ts_tensor)
    
    full_graph = Data(
        x=x_tensor,
        edge_index=edge_index,
        y=y_tensor,
        tx_id=tx_id_tensor,
        timestep=ts_tensor,
        labeled_mask=masks["labeled_mask"],
        unknown_mask=masks["unknown_mask"],
        development_mask=masks["development_mask"],
        test_mask=masks["test_mask"]
    )
    
    torch.save(full_graph, out_full_pt)
    t_full = time.time() - t1
    print(f"   -> Saved: {out_full_pt} ({out_full_pt.stat().st_size} bytes, {t_full:.2f}s)")
    
    # -------------------------------------------------------------
    # Step 3: Invariants Verification
    # -------------------------------------------------------------
    num_nodes = full_graph.x.size(0)
    num_edges = full_graph.edge_index.size(1)
    num_features = full_graph.x.size(1)
    unique_timesteps = int(full_graph.timestep.unique().numel())
    
    num_licit = int((full_graph.y == 0).sum().item())
    num_illicit = int((full_graph.y == 1).sum().item())
    num_unknown = int((full_graph.y == -1).sum().item())
    
    print("\n3. Verifying Invariants:")
    print(f"   - Nodes: {num_nodes} (expected: 203,769) -> {'EQUAL' if num_nodes == 203769 else 'MISMATCH'}")
    print(f"   - Edges: {num_edges} (expected: 234,355) -> {'EQUAL' if num_edges == 234355 else 'MISMATCH'}")
    print(f"   - Features: {num_features} (expected: 165) -> {'EQUAL' if num_features == 165 else 'MISMATCH'}")
    print(f"   - Timesteps: {unique_timesteps} (expected: 49) -> {'EQUAL' if unique_timesteps == 49 else 'MISMATCH'}")
    print(f"   - Class counts: Licit={num_licit} (expected 42,019), Illicit={num_illicit} (expected 4,545), Unknown={num_unknown} (expected 157,205)")
    
    assert num_nodes == 203769
    assert num_edges == 234355
    assert num_features == 165
    assert unique_timesteps == 49
    assert num_licit == 42019
    assert num_illicit == 4545
    assert num_unknown == 157205

    # -------------------------------------------------------------
    # Step 4: In-Memory Tensor-by-Tensor Comparison with Temporal Graphs
    # -------------------------------------------------------------
    print("\n4. In-Memory Tensor-by-Tensor Comparison:")
    print("   Decomposing rebuilt full graph in-memory into 49 temporal graphs...")
    rebuilt_temporal_graphs = decompose_temporal_graphs(full_graph)
    
    existing_temporal_path = PROJECT_ROOT / "data" / "processed" / "elliptic_temporal_graphs.pt"
    print(f"   Loading existing healthy temporal graphs from {existing_temporal_path}...")
    existing_temporal_graphs = torch.load(existing_temporal_path, weights_only=False, map_location="cpu")
    
    assert len(rebuilt_temporal_graphs) == len(existing_temporal_graphs) == 49
    
    all_equal = True
    mismatches = []
    
    for t_idx in range(49):
        g_rebuilt = rebuilt_temporal_graphs[t_idx]
        g_exist = existing_temporal_graphs[t_idx]
        
        # Compare x
        if not torch.equal(g_rebuilt.x, g_exist.x):
            all_equal = False
            mismatches.append(f"timestep {t_idx+1}: x tensor mismatch")
            
        # Compare edge_index
        if not torch.equal(g_rebuilt.edge_index, g_exist.edge_index):
            all_equal = False
            mismatches.append(f"timestep {t_idx+1}: edge_index mismatch")
            
        # Compare y
        if not torch.equal(g_rebuilt.y, g_exist.y):
            all_equal = False
            mismatches.append(f"timestep {t_idx+1}: y mismatch")
            
        # Compare labeled_mask
        if not torch.equal(g_rebuilt.labeled_mask, g_exist.labeled_mask):
            all_equal = False
            mismatches.append(f"timestep {t_idx+1}: labeled_mask mismatch")
            
        # Compare tx_id
        if hasattr(g_rebuilt, "tx_id") and hasattr(g_exist, "tx_id"):
            if not torch.equal(g_rebuilt.tx_id, g_exist.tx_id):
                all_equal = False
                mismatches.append(f"timestep {t_idx+1}: tx_id mismatch")
                
    if all_equal:
        print("   -> TENSOR-BY-TENSOR COMPARISON: ALL 49 TIMESTEPS ARE 100% IDENTICAL (EQUAL)")
    else:
        print(f"   -> TENSOR COMPARISON FAILED: {len(mismatches)} mismatches: {mismatches[:3]}")
        
    return all_equal


if __name__ == "__main__":
    success = run_rebuild_and_verify()
    sys.exit(0 if success else 1)
