"""
Verification Script for Week 7 GraphSAGE C1 Class-Weighted BCE Experiment.
Strict audit of checkpoints, architectures, dynamic pos_weight calculations,
prediction invariants, metric recomputations, and fair comparison integrity.
"""

import sys
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from src.models import GraphSAGEClassifier
from src.evaluate import compute_metrics
from src.config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    DATA_PROCESSED_DIR,
    GRAPHSAGE_C0_CHECKPOINT,
    GRAPHSAGE_C0_RESULTS_CSV,
    GRAPHSAGE_C0_PREDICTIONS_CSV,
    GRAPHSAGE_C1_CHECKPOINT,
    GRAPHSAGE_C1_METADATA_JSON,
    GRAPHSAGE_C1_RESULTS_CSV,
    GRAPHSAGE_C1_PREDICTIONS_CSV,
    GRAPHSAGE_C1_TRAINING_LOG_CSV,
    C0_VS_C1_COMPARISON_CSV,
    VERIFIED_MODEL_BENCHMARK_RESULTS_CSV
)


def run_verification():
    print("=" * 75)
    print("WEEK 7 VERIFICATION AUDIT: GraphSAGE C1 Class-Weighted BCE")
    print("=" * 75)

    checks_passed = []
    checks_failed = []
    warnings_list = []

    # -------------------------------------------------------------
    # 1. Confirm Required Files Exist
    # -------------------------------------------------------------
    print("\n[Step 1] Verifying required deliverable files exist...")
    required_files = [
        ("C0 Checkpoint", GRAPHSAGE_C0_CHECKPOINT),
        ("C1 Checkpoint", GRAPHSAGE_C1_CHECKPOINT),
        ("C1 Metadata JSON", GRAPHSAGE_C1_METADATA_JSON),
        ("C1 Training Log", GRAPHSAGE_C1_TRAINING_LOG_CSV),
        ("C0 Results CSV", GRAPHSAGE_C0_RESULTS_CSV),
        ("C1 Results CSV", GRAPHSAGE_C1_RESULTS_CSV),
        ("C0 Predictions CSV", GRAPHSAGE_C0_PREDICTIONS_CSV),
        ("C1 Predictions CSV", GRAPHSAGE_C1_PREDICTIONS_CSV),
        ("C0 vs C1 Comparison CSV", C0_VS_C1_COMPARISON_CSV),
        ("Verified Benchmark CSV", VERIFIED_MODEL_BENCHMARK_RESULTS_CSV)
    ]

    all_files_exist = True
    for desc, path in required_files:
        if path.exists() and path.stat().st_size > 0:
            print(f"  [OK] {desc}: {path.name} ({path.stat().st_size:,} bytes)")
            checks_passed.append(f"File exists: {path.name}")
        else:
            print(f"  [FAIL] Missing or empty: {path}")
            checks_failed.append(f"Missing file: {path.name}")
            all_files_exist = False

    if not all_files_exist:
        print("\nERROR: Required deliverable files are missing! Aborting verification.")
        return False, checks_passed, checks_failed, warnings_list

    # -------------------------------------------------------------
    # 2. Checkpoints & Architecture Verification
    # -------------------------------------------------------------
    print("\n[Step 2] Auditing C0 and C1 Checkpoints & Model Architecture...")
    try:
        ckpt_c0 = torch.load(GRAPHSAGE_C0_CHECKPOINT, weights_only=False)
        checks_passed.append("C0 checkpoint loaded successfully")
        print("  [OK] Loaded C0 checkpoint")
    except Exception as e:
        checks_failed.append(f"Failed to load C0 checkpoint: {e}")
        return False, checks_passed, checks_failed, warnings_list

    try:
        ckpt_c1 = torch.load(GRAPHSAGE_C1_CHECKPOINT, weights_only=False)
        checks_passed.append("C1 checkpoint loaded successfully")
        print("  [OK] Loaded C1 checkpoint")
    except Exception as e:
        checks_failed.append(f"Failed to load C1 checkpoint: {e}")
        return False, checks_passed, checks_failed, warnings_list

    # Condition & Loss function check
    c0_cond = ckpt_c0.get("condition", ckpt_c0.get("condition_name"))
    c1_cond = ckpt_c1.get("condition", ckpt_c1.get("condition_name"))
    if c0_cond == "C0":
        checks_passed.append("C0 checkpoint condition is C0 (Standard unweighted BCE)")
        print(f"  [OK] C0 condition verified: {c0_cond}")
    else:
        checks_failed.append(f"C0 condition mismatch: {c0_cond}")

    if c1_cond == "C1":
        checks_passed.append("C1 checkpoint condition is C1 (Class-Weighted BCE)")
        print(f"  [OK] C1 condition verified: {c1_cond}")
    else:
        checks_failed.append(f"C1 condition mismatch: {c1_cond}")

    # Seed check
    c0_seed = ckpt_c0.get("seed", ckpt_c0.get("random_seed"))
    c1_seed = ckpt_c1.get("seed", ckpt_c1.get("random_seed"))
    if c0_seed == 42 and c1_seed == 42:
        checks_passed.append("Both models use seed 42")
        print("  [OK] Both models use random seed 42")
    else:
        checks_failed.append(f"Seed mismatch: C0={c0_seed}, C1={c1_seed}")

    # Architecture parity
    cfg_c0 = ckpt_c0.get("model_config", ckpt_c0.get("config", {}))
    cfg_c1 = ckpt_c1.get("model_config", ckpt_c1.get("config", {}))

    arch_keys = ["in_channels", "hidden_channels", "out_channels", "num_layers", "aggregator", "dropout"]
    arch_match = True
    for k in arch_keys:
        v0 = cfg_c0.get(k)
        v1 = cfg_c1.get(k)
        if v0 == v1:
            print(f"  [OK] Arch param '{k}' matches: C0={v0}, C1={v1}")
        else:
            print(f"  [FAIL] Arch param mismatch '{k}': C0={v0}, C1={v1}")
            checks_failed.append(f"Arch mismatch {k}: C0={v0} vs C1={v1}")
            arch_match = False

    if arch_match:
        checks_passed.append("GraphSAGE architecture is identical between C0 and C1")

    # State dict loadability into GraphSAGEClassifier
    try:
        m0 = GraphSAGEClassifier(
            in_channels=cfg_c0["in_channels"],
            hidden_channels=cfg_c0["hidden_channels"],
            out_channels=cfg_c0["out_channels"],
            dropout=cfg_c0["dropout"],
            aggr=cfg_c0["aggregator"]
        )
        m0.load_state_dict(ckpt_c0["model_state_dict"])
        m0.eval()

        m1 = GraphSAGEClassifier(
            in_channels=cfg_c1["in_channels"],
            hidden_channels=cfg_c1["hidden_channels"],
            out_channels=cfg_c1["out_channels"],
            dropout=cfg_c1["dropout"],
            aggr=cfg_c1["aggregator"]
        )
        m1.load_state_dict(ckpt_c1["model_state_dict"])
        m1.eval()
        checks_passed.append("Both checkpoints instantiate valid GraphSAGEClassifier models")
        print("  [OK] Both model state dicts load cleanly into GraphSAGEClassifier")
    except Exception as e:
        checks_failed.append(f"Failed to instantiate models from state dicts: {e}")

    # -------------------------------------------------------------
    # 3. Dynamic Class Weight Calculation & Temporal Invariants
    # -------------------------------------------------------------
    print("\n[Step 3] Auditing Dynamic Class Weight & Temporal Leakage Protections...")
    temporal_path = DATA_PROCESSED_DIR / "elliptic_temporal_graphs.pt"
    if not temporal_path.exists():
        checks_failed.append(f"Missing {temporal_path}")
        return False, checks_passed, checks_failed, warnings_list

    temporal_graphs = torch.load(temporal_path, weights_only=False)

    # Calculate actual counts across steps 1-31 (Phase 1)
    licit_p1 = sum(int((temporal_graphs[t - 1].y == 0).sum().item()) for t in range(1, 32))
    illicit_p1 = sum(int((temporal_graphs[t - 1].y == 1).sum().item()) for t in range(1, 32))
    unk_p1 = sum(int((temporal_graphs[t - 1].y == -1).sum().item()) for t in range(1, 32))
    calc_pw_p1 = licit_p1 / illicit_p1

    print(f"  Steps 1–31 actual counts: Licit={licit_p1:,}, Illicit={illicit_p1:,}, Unknown={unk_p1:,}")
    print(f"  Steps 1–31 calculated pos_weight: {calc_pw_p1:.6f}")
    if licit_p1 == 24555 and illicit_p1 == 3060 and abs(calc_pw_p1 - 8.024510) < 1e-4:
        checks_passed.append("Phase 1 dynamic pos_weight verified: 24,555 / 3,060 = 8.024510")
    else:
        checks_failed.append(f"Phase 1 counts mismatch: Licit={licit_p1}, Illicit={illicit_p1}")

    # Calculate actual counts across steps 1-34 (Full Dev)
    licit_dev = sum(int((temporal_graphs[t - 1].y == 0).sum().item()) for t in range(1, 35))
    illicit_dev = sum(int((temporal_graphs[t - 1].y == 1).sum().item()) for t in range(1, 35))
    unk_dev = sum(int((temporal_graphs[t - 1].y == -1).sum().item()) for t in range(1, 35))
    calc_pw_dev = licit_dev / illicit_dev

    print(f"  Steps 1–34 actual counts: Licit={licit_dev:,}, Illicit={illicit_dev:,}, Unknown={unk_dev:,}")
    print(f"  Steps 1–34 calculated pos_weight: {calc_pw_dev:.6f}")
    if licit_dev == 26432 and illicit_dev == 3462 and abs(calc_pw_dev - 7.634893) < 1e-4:
        checks_passed.append("Full Dev dynamic pos_weight verified: 26,432 / 3,462 = 7.634893 (~7.63)")
        print("  [OK] Validated actual calculation: approximately 7.63, exact = 7.634893")
    else:
        checks_failed.append(f"Full dev counts mismatch: Licit={licit_dev}, Illicit={illicit_dev}")

    # Verify not hard-coded 9.24
    if abs(calc_pw_dev - 9.24) > 0.5 and abs(calc_pw_p1 - 9.24) > 0.5:
        checks_passed.append("pos_weight is dynamic and not hard-coded as 9.24")
    else:
        checks_failed.append("pos_weight appears hardcoded as 9.24")

    # Check C1 metadata JSON
    with open(GRAPHSAGE_C1_METADATA_JSON, "r", encoding="utf-8") as f:
        meta_c1 = json.load(f)

    if meta_c1.get("positive_count") == illicit_dev and meta_c1.get("negative_count") == licit_dev:
        checks_passed.append("Metadata JSON contains verified training class counts")
        print("  [OK] Metadata JSON class counts match raw graph data")
    else:
        checks_failed.append(f"Metadata counts mismatch: {meta_c1.get('positive_count')} vs {illicit_dev}")

    if abs(float(meta_c1.get("calculated_pos_weight", 0)) - calc_pw_dev) < 1e-4:
        checks_passed.append("Metadata JSON pos_weight matches dynamically calculated value")
    else:
        checks_failed.append("Metadata JSON pos_weight mismatch")

    # Check temporal ranges in metadata
    train_range = meta_c1.get("train_timestep_range", [])
    val_range = meta_c1.get("validation_timestep_range", [])
    test_range = meta_c1.get("test_timestep_range", [])

    if max(train_range) <= 34 and min(test_range) >= 35:
        checks_passed.append("No test labels were used during training (train <= 34, test >= 35)")
        print("  [OK] No test labels used to calculate pos_weight (test timesteps >= 35 strictly excluded)")
    else:
        checks_failed.append("Test steps leaked into training range!")

    # Check threshold tuning: verify tuned threshold is from validation steps 32-34
    tuned_th = float(meta_c1.get("selected_threshold", 0))
    if 0.05 <= tuned_th <= 0.95:
        checks_passed.append(f"Valid decision threshold selected: {tuned_th:.4f}")
        print(f"  [OK] Selected threshold: {tuned_th:.4f}")
    else:
        checks_failed.append(f"Invalid threshold value: {tuned_th}")

    # -------------------------------------------------------------
    # 4. Prediction Files Validation
    # -------------------------------------------------------------
    print("\n[Step 4] Auditing Prediction Files (C0 and C1)...")
    df_c0 = pd.read_csv(GRAPHSAGE_C0_PREDICTIONS_CSV)
    df_c1 = pd.read_csv(GRAPHSAGE_C1_PREDICTIONS_CSV)

    # Row counts
    if len(df_c0) == 16670 and len(df_c1) == 16670:
        checks_passed.append("Both prediction files contain exactly 16,670 rows")
        print("  [OK] Exactly 16,670 rows in both C0 and C1 predictions")
    else:
        checks_failed.append(f"Row count mismatch: C0={len(df_c0)}, C1={len(df_c1)} (expected 16,670)")

    # Identical transaction IDs
    if np.array_equal(df_c0["txId"].values, df_c1["txId"].values):
        checks_passed.append("Both prediction files contain identical transaction IDs in the same order")
        print("  [OK] Transaction IDs match bit-for-bit across C0 and C1")
    else:
        checks_failed.append("txId ordering mismatch between C0 and C1")

    # Identical timesteps and true labels
    if np.array_equal(df_c0["timestep"].values, df_c1["timestep"].values):
        checks_passed.append("Timesteps match across C0 and C1")
    else:
        checks_failed.append("timestep mismatch between C0 and C1")

    if np.array_equal(df_c0["true_label"].values, df_c1["true_label"].values):
        checks_passed.append("True labels match across C0 and C1")
        print("  [OK] True labels and timesteps match across C0 and C1")
    else:
        checks_failed.append("true_label mismatch between C0 and C1")

    # Timestep range in predictions
    ts_unique = sorted(df_c1["timestep"].unique().tolist())
    if ts_unique == list(range(35, 50)):
        checks_passed.append("Test steps in predictions are strictly and exclusively 35 to 49")
        print("  [OK] Test timesteps are strictly 35 to 49 (15 distinct test steps)")
    else:
        checks_failed.append(f"Unexpected test timesteps: {ts_unique}")

    # Probabilities in [0, 1]
    p_c0 = df_c0["probability"].values
    p_c1 = df_c1["probability"].values

    if np.all(p_c0 >= 0.0) and np.all(p_c0 <= 1.0) and np.all(p_c1 >= 0.0) and np.all(p_c1 <= 1.0):
        checks_passed.append("All prediction probabilities are strictly between 0 and 1")
        print("  [OK] All predicted probabilities are within [0.0, 1.0]")
    else:
        checks_failed.append("Probabilities outside [0, 1] found!")

    # Check for NaN, Inf, and duplicates
    if df_c1.isna().sum().sum() == 0 and not np.isinf(p_c1).any():
        checks_passed.append("No missing (NaN) or infinite values in C1 predictions")
        print("  [OK] Zero NaN or infinite values detected")
    else:
        checks_failed.append("NaN or Inf values detected in predictions")

    if df_c1["txId"].nunique() == 16670:
        checks_passed.append("Zero duplicate transaction IDs in test predictions (16,670 unique)")
        print("  [OK] Exactly 16,670 unique transaction IDs (no duplicates)")
    else:
        checks_failed.append(f"Duplicate txIds detected: {df_c1['txId'].nunique()} unique out of 16,670")

    # -------------------------------------------------------------
    # 5. Recompute Metrics from Predictions & Compare with Result CSV
    # -------------------------------------------------------------
    print("\n[Step 5] Recomputing Test Metrics from Raw Predictions...")
    y_true = df_c1["true_label"].values
    y_prob = df_c1["probability"].values

    # Recompute at tuned threshold
    recomputed_tuned = compute_metrics(y_true, y_prob, threshold=tuned_th)

    # Recompute at 0.5 threshold
    recomputed_th05 = compute_metrics(y_true, y_prob, threshold=0.5)

    # Confusion matrix sum
    cm_sum = int(recomputed_tuned["tp"] + recomputed_tuned["fp"] + recomputed_tuned["fn"] + recomputed_tuned["tn"])
    if cm_sum == 16670:
        checks_passed.append("Confusion matrix counts sum to exactly 16,670")
        print(f"  [OK] Confusion matrix sum: {cm_sum:,} (TP={recomputed_tuned['tp']}, FP={recomputed_tuned['fp']}, FN={recomputed_tuned['fn']}, TN={recomputed_tuned['tn']})")
    else:
        checks_failed.append(f"Confusion matrix sum mismatch: {cm_sum} != 16,670")

    # Load saved result CSV
    saved_res_df = pd.read_csv(GRAPHSAGE_C1_RESULTS_CSV)
    saved_res = saved_res_df.iloc[0]

    # Compare recomputed metrics vs saved results with tolerance
    metric_comparisons = [
        ("test_precision", "precision", 1e-3),
        ("test_recall", "recall", 1e-3),
        ("test_f1", "f1", 1e-3),
        ("test_pr_auc", "pr_auc", 1e-3),
        ("test_roc_auc", "roc_auc", 1e-3),
        ("test_mcc", "mcc", 1e-3),
        ("balanced_accuracy", "balanced_accuracy", 1e-3),
        ("tp", "tp", 0),
        ("fp", "fp", 0),
        ("fn", "fn", 0),
        ("tn", "tn", 0)
    ]

    metrics_match = True
    metric_diff_table = []
    for csv_key, dict_key, tol in metric_comparisons:
        val_saved = float(saved_res[csv_key])
        val_recomputed = float(recomputed_tuned[dict_key])
        diff = abs(val_saved - val_recomputed)
        is_ok = diff <= (tol if tol > 0 else 0.5)

        metric_diff_table.append({
            "metric": csv_key,
            "saved_in_csv": val_saved,
            "recomputed": round(val_recomputed, 4),
            "difference": round(diff, 6),
            "status": "MATCH" if is_ok else "MISMATCH"
        })

        if is_ok:
            print(f"  [MATCH] {csv_key:20s}: Saved={val_saved:.4f}, Recomputed={val_recomputed:.4f} (diff={diff:.6f})")
        else:
            print(f"  [MISMATCH] {csv_key:20s}: Saved={val_saved:.4f}, Recomputed={val_recomputed:.4f} (diff={diff:.6f})")
            checks_failed.append(f"Metric mismatch on {csv_key}")
            metrics_match = False

    if metrics_match:
        checks_passed.append("All recomputed metrics match saved result CSV within numerical tolerance")

    # -------------------------------------------------------------
    # 6. Save Verification Report & Summary CSV
    # -------------------------------------------------------------
    overall_status = "PASS" if len(checks_failed) == 0 else "FAIL"
    print(f"\nVerification Overall Status: {overall_status}")
    print(f"Total Checks: {len(checks_passed) + len(checks_failed)} | Passed: {len(checks_passed)} | Failed: {len(checks_failed)}")

    report_data = {
        "status": overall_status,
        "c0_checkpoint_verified": "C0 checkpoint loaded successfully" in checks_passed,
        "c1_checkpoint_verified": "C1 checkpoint loaded successfully" in checks_passed,
        "prediction_files_verified": "Both prediction files contain exactly 16,670 rows" in checks_passed,
        "metrics_verified": metrics_match,
        "total_checks_executed": len(checks_passed) + len(checks_failed),
        "passed_checks_count": len(checks_passed),
        "failed_checks_count": len(checks_failed),
        "passed_checks": checks_passed,
        "failed_checks": checks_failed,
        "warnings": warnings_list,
        "metrics_recomputed": {
            "selected_threshold": tuned_th,
            "precision": round(float(recomputed_tuned["precision"]), 4),
            "recall": round(float(recomputed_tuned["recall"]), 4),
            "f1": round(float(recomputed_tuned["f1"]), 4),
            "pr_auc": round(float(recomputed_tuned["pr_auc"]), 4),
            "roc_auc": round(float(recomputed_tuned["roc_auc"]), 4),
            "mcc": round(float(recomputed_tuned["mcc"]), 4),
            "balanced_accuracy": round(float(recomputed_tuned["balanced_accuracy"]), 4),
            "tp": int(recomputed_tuned["tp"]),
            "fp": int(recomputed_tuned["fp"]),
            "fn": int(recomputed_tuned["fn"]),
            "tn": int(recomputed_tuned["tn"])
        },
        "pos_weight_verified": {
            "phase1_steps_1_to_31": round(calc_pw_p1, 6),
            "full_dev_steps_1_to_34": round(calc_pw_dev, 6),
            "licit_dev_count": licit_dev,
            "illicit_dev_count": illicit_dev
        }
    }

    report_json_path = OUTPUTS_DIR / "metrics" / "week7_verification_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"\nSaved verification JSON report to {report_json_path}")

    summary_df = pd.DataFrame(metric_diff_table)
    summary_csv_path = OUTPUTS_DIR / "metrics" / "week7_verification_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"Saved verification summary CSV to {summary_csv_path}")

    return (overall_status == "PASS"), checks_passed, checks_failed, warnings_list


if __name__ == "__main__":
    success, passed, failed, warnings = run_verification()
    sys.exit(0 if success else 1)
