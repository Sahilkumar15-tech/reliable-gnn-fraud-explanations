"""Execute and verify complete 10-run explanation benchmark for transaction 199945135."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.transaction_investigation import (
    load_runtime_bundle,
    verify_transaction_alignment,
    compute_condition_stability,
    compute_condition_consistency,
)


def main():
    tx_id = 199945135
    print(f"Loading runtime bundle for transaction {tx_id}...")
    bundle = load_runtime_bundle("cpu")

    # STEP 1: Verify transaction alignment
    print("Verifying full-graph prediction alignment against saved test evidence...")
    alignment = verify_transaction_alignment(bundle, tx_id)
    print("Alignment status:", alignment["status"])
    print(f"C0: live={alignment['C0']['live']:.8f}, saved={alignment['C0']['saved']:.8f}, diff={alignment['C0']['abs_diff']:.8e}")
    print(f"C1: live={alignment['C1']['live']:.8f}, saved={alignment['C1']['saved']:.8f}, diff={alignment['C1']['abs_diff']:.8e}")

    # STEP 4: Run C0 stability (5 seeds: 42..46)
    print("\nExecuting C0 GNNExplainer across seeds 42..46 (5 runs)...")
    stability_c0 = compute_condition_stability(
        bundle=bundle,
        tx_id=tx_id,
        condition="C0",
        explainer_seeds=[42, 43, 44, 45, 46],
        epochs=200,
        save_artifact=True,
    )
    print(f"C0 Feature Stability: {stability_c0['feature_stability_mean']:.4f} ± {stability_c0['feature_stability_std']:.4f}")
    print(f"C0 Edge Stability:    {stability_c0['edge_stability_mean']:.4f} ± {stability_c0['edge_stability_std']:.4f}")
    print(f"C0 Preservation Gap:  {stability_c0['preservation_gap_mean']:.4f} ± {stability_c0['preservation_gap_std']:.4f}")
    print(f"C0 Removal Drop:      {stability_c0['removal_drop_mean']:.4f} ± {stability_c0['removal_drop_std']:.4f}")
    print(f"C0 Edge Sparsity:     {stability_c0['edge_sparsity_mean']:.4f}")
    print("C0 Reliability summary saved:", stability_c0["saved_path"])

    # STEP 4: Run C1 stability (5 seeds: 42..46)
    print("\nExecuting C1 GNNExplainer across seeds 42..46 (5 runs)...")
    stability_c1 = compute_condition_stability(
        bundle=bundle,
        tx_id=tx_id,
        condition="C1",
        explainer_seeds=[42, 43, 44, 45, 46],
        epochs=200,
        save_artifact=True,
    )
    print(f"C1 Feature Stability: {stability_c1['feature_stability_mean']:.4f} ± {stability_c1['feature_stability_std']:.4f}")
    print(f"C1 Edge Stability:    {stability_c1['edge_stability_mean']:.4f} ± {stability_c1['edge_stability_std']:.4f}")
    print(f"C1 Preservation Gap:  {stability_c1['preservation_gap_mean']:.4f} ± {stability_c1['preservation_gap_std']:.4f}")
    print(f"C1 Removal Drop:      {stability_c1['removal_drop_mean']:.4f} ± {stability_c1['removal_drop_std']:.4f}")
    print(f"C1 Edge Sparsity:     {stability_c1['edge_sparsity_mean']:.4f}")
    print("C1 Reliability summary saved:", stability_c1["saved_path"])

    # STEP 4c: Run C2 stability (5 seeds: 42..46)
    print("\nExecuting C2 GNNExplainer across seeds 42..46 (5 runs)...")
    stability_c2 = compute_condition_stability(
        bundle=bundle,
        tx_id=tx_id,
        condition="C2",
        explainer_seeds=[42, 43, 44, 45, 46],
        epochs=200,
        save_artifact=True,
    )
    print(f"C2 Feature Stability: {stability_c2['feature_stability_mean']:.4f} ± {stability_c2['feature_stability_std']:.4f}")
    print(f"C2 Edge Stability:    {stability_c2['edge_stability_mean']:.4f} ± {stability_c2['edge_stability_std']:.4f}")
    print(f"C2 Preservation Gap:  {stability_c2['preservation_gap_mean']:.4f} ± {stability_c2['preservation_gap_std']:.4f}")
    print(f"C2 Removal Drop:      {stability_c2['removal_drop_mean']:.4f} ± {stability_c2['removal_drop_std']:.4f}")
    print(f"C2 Edge Sparsity:     {stability_c2['edge_sparsity_mean']:.4f}")
    print("C2 Reliability summary saved:", stability_c2["saved_path"])

    # STEP 5: Compute cross-condition consistency
    print("\nComputing explanation consistency between C0 and C1...")
    consistency = compute_condition_consistency(
        stability_c0=stability_c0,
        stability_c1=stability_c1,
        tx_id=tx_id,
        save_artifact=True,
    )
    print(f"Feature Consistency (C0 vs C1): {consistency['feature_consistency_mean']:.4f} ± {consistency['feature_consistency_std']:.4f}")
    print(f"Edge Consistency (C0 vs C1):    {consistency['edge_consistency_mean']:.4f} ± {consistency['edge_consistency_std']:.4f}")
    print("Consistency summary saved:", consistency["saved_path"])

    # Compute multi-condition consistency across C0, C1, and C2
    from src.transaction_investigation import compute_multi_condition_consistency
    all_stability = {"C0": stability_c0, "C1": stability_c1, "C2": stability_c2}
    multi_consistency = compute_multi_condition_consistency(all_stability, tx_id, save_artifact=True)
    print("Multi-condition consistency across C0, C1, C2 completed.")

    print("\nALL 15 EXPLANATION RUNS AND SUMMARIES (C0, C1, C2) COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
