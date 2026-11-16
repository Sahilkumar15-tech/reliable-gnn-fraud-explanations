"""
Unified Training Pipeline for GraphSAGE Conditions (C0, C1, C2) and Local-Only Ablation across Seeds.
Strictly adheres to:
  - Phase 1: Training on Timesteps 1-31, Early Stopping on Timesteps 32-34 (Val PR-AUC, patience=15, max_epochs=100)
  - Phase 2: Threshold Tuning on Validation Split (Timesteps 32-34)
  - Phase 3: Final Retraining on Full Dev Split (Timesteps 1-34) for best_epoch
  - Phase 4: Test Evaluation on Untouched Split (Timesteps 35-49, 16,670 nodes)
"""

import sys
import os
import time
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score, f1_score, precision_score, recall_score, matthews_corrcoef, confusion_matrix

from src.config import GNN_CONFIG, CONDITIONS
from src.models import GraphSAGEClassifier, get_loss_criterion
from src.evaluate import compute_metrics, optimize_threshold
from src.train import (
    train_graphsage_epoch,
    evaluate_graphsage_graphs,
    set_all_seeds,
    save_checkpoint
)


def load_temporal_graphs(feature_mode: str = "all") -> Tuple[List[Any], List[Any], List[Any], List[Any]]:
    graphs_path = PROJECT_ROOT / "data" / "processed" / "elliptic_temporal_graphs.pt"
    assert graphs_path.exists(), f"Processed graphs missing: {graphs_path}"
    temporal_graphs = torch.load(graphs_path, weights_only=False, map_location="cpu")

    # If local_only feature mode, slice features to 0..93
    if feature_mode == "local":
        for g in temporal_graphs:
            g.x = g.x[:, :93].clone()

    train_graphs_p1 = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(1, 32)]
    val_graphs_p1   = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(32, 35)]
    dev_graphs_full = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(1, 35)]
    test_graphs     = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(35, 50)]

    return train_graphs_p1, val_graphs_p1, dev_graphs_full, test_graphs


def compute_pos_weight(dev_graphs: List[Any]) -> float:
    n_pos = sum(int((g.y == 1).sum().item()) for g in dev_graphs)
    n_neg = sum(int((g.y == 0).sum().item()) for g in dev_graphs)
    assert n_pos > 0, "No positive nodes in development graphs"
    return float(n_neg / n_pos)


def train_single_run(
    condition: str = "C0",
    seed: int = 42,
    feature_mode: str = "all",
    device: Optional[torch.device] = None,
    save_ckpt: bool = True,
    output_root: Optional[Path] = None,
) -> Dict[str, Any]:
    if condition not in CONDITIONS or feature_mode not in {"all", "local"}:
        raise ValueError("Unknown condition or feature mode")
    output_root = Path(output_root) if output_root else PROJECT_ROOT / "results" / "v3"
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    run_id = f"{condition}_{feature_mode}_seed{seed}"
    run_dir = output_root / "training" / run_id
    ckpt_name = f"graphsage_{condition}_{feature_mode}_seed{seed}.pt"
    ckpt_path = output_root / "checkpoints" / ckpt_name
    pred_path = output_root / "predictions" / f"{run_id}.npz"
    if run_dir.exists() or ckpt_path.exists() or pred_path.exists():
        raise FileExistsError(f"Refusing to overwrite run {run_id}; use a new output root")
    t0_total = time.time()
    set_all_seeds(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_p1, val_p1, dev_full, test_graphs = load_temporal_graphs(feature_mode=feature_mode)

    # 1. Loss Criterion
    pos_weight = None
    if condition == "C1":
        pos_weight = compute_pos_weight(train_p1)
        criterion = get_loss_criterion("C1", pos_weight=pos_weight, device=device)
    else:
        criterion = get_loss_criterion(condition)

    # 2. Model Initialization
    in_channels = 93 if feature_mode == "local" else GNN_CONFIG["in_channels"]
    model = GraphSAGEClassifier(
        in_channels=in_channels,
        hidden_channels=GNN_CONFIG["hidden_channels"],
        out_channels=GNN_CONFIG["out_channels"],
        dropout=GNN_CONFIG["dropout"],
        aggr=GNN_CONFIG["aggregator"]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=GNN_CONFIG["learning_rate"],
        weight_decay=float(GNN_CONFIG["weight_decay"])
    )

    max_epochs = GNN_CONFIG["max_epochs"]
    patience = GNN_CONFIG["early_stopping_patience"]

    # --- Phase 1: Train on steps 1-31, early stop on val 32-34 ---
    best_val_pr_auc = -1.0
    best_epoch = 0
    best_model_state = None
    epochs_no_improve = 0
    training_log = []

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.time()
        tr_loss = train_graphsage_epoch(model, optimizer, criterion, train_p1, device=device)
        val_eval = evaluate_graphsage_graphs(model, criterion, val_p1, device=device)
        val_loss = val_eval["loss"]
        val_probs = val_eval["probs"]
        val_y = val_eval["y_true"]

        val_m = compute_metrics(val_y, val_probs, threshold=0.5)
        val_pr_auc = float(val_m["pr_auc"])

        training_log.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "val_pr_auc": val_pr_auc,
            "epoch_sec": time.time() - ep_t0
        })

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    # --- Phase 2: Validation threshold optimization ---
    model.load_state_dict(best_model_state)
    val_eval = evaluate_graphsage_graphs(model, criterion, val_p1, device=device)
    val_probs = val_eval["probs"]
    val_y = val_eval["y_true"]
    tuned_threshold, best_val_f1 = optimize_threshold(val_y, val_probs, metric="f1")

    # --- Phase 3: Retraining on full dev split (steps 1-34) for best_epoch ---
    set_all_seeds(seed)
    final_model = GraphSAGEClassifier(
        in_channels=in_channels,
        hidden_channels=GNN_CONFIG["hidden_channels"],
        out_channels=GNN_CONFIG["out_channels"],
        dropout=GNN_CONFIG["dropout"],
        aggr=GNN_CONFIG["aggregator"]
    ).to(device)

    final_optimizer = torch.optim.AdamW(
        final_model.parameters(),
        lr=GNN_CONFIG["learning_rate"],
        weight_decay=float(GNN_CONFIG["weight_decay"])
    )
    # Selection-stage labels and validation labels must remain separate.
    final_pos_weight = compute_pos_weight(dev_full) if condition == "C1" else None
    final_criterion = get_loss_criterion("C1", pos_weight=final_pos_weight, device=device) if condition == "C1" else criterion

    for ep in range(1, best_epoch + 1):
        train_graphsage_epoch(final_model, final_optimizer, final_criterion, dev_full, device=device)

    train_seconds = time.time() - t0_total

    # --- Phase 4: Evaluation on untouched test split (steps 35-49) ---
    test_eval = evaluate_graphsage_graphs(final_model, final_criterion, test_graphs, device=device)
    test_probs = test_eval["probs"]
    test_y = test_eval["y_true"]
    test_tx_ids = test_eval["tx_ids"]
    test_timesteps = test_eval["timesteps"]

    assert len(test_y) == 16670, f"Expected 16,670 test nodes, got {len(test_y)}"
    assert len(np.unique(test_tx_ids)) == len(test_tx_ids), "Duplicate test transaction IDs"
    assert np.isfinite(test_probs).all(), "Nonfinite predictions"
    m_tuned = compute_metrics(test_y, test_probs, threshold=tuned_threshold)

    # Save checkpoint
    if save_ckpt:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(
            model=final_model,
            save_path=ckpt_path,
            epoch=best_epoch,
            optimizer=final_optimizer,
            metrics=m_tuned,
            config={**GNN_CONFIG, "feature_mode": feature_mode, "in_channels": in_channels},
            seed=seed,
            condition=condition,
            selected_threshold=tuned_threshold,
            pos_weight=final_pos_weight,
            validation_metrics=compute_metrics(val_y, val_probs, tuned_threshold),
        )

    # Save test predictions for Phase 3 cohort selection
    pred_dir = output_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pred_path,
        tx_id=test_tx_ids,
        timestep=test_timesteps,
        y_true=test_y,
        prob=test_probs
    )

    # Per-timestep metrics calculation
    per_step_records = []
    for ts in range(35, 50):
        mask = (test_timesteps == ts)
        ts_y = test_y[mask]
        ts_probs = test_probs[mask]
        n_labeled = len(ts_y)
        n_illicit = int((ts_y == 1).sum())

        # Low positive support is a warning, not mathematical undefinedness.
        ts_m = compute_metrics(ts_y, ts_probs, threshold=tuned_threshold)
        ts_prec, ts_rec, ts_f1, ts_prauc = (ts_m[k] for k in ("precision", "recall", "f1", "pr_auc"))

        per_step_records.append({
            "condition": condition,
            "seed": seed,
            "feature_mode": feature_mode,
            "timestep": ts,
            "labeled_nodes": n_labeled,
            "illicit_nodes": n_illicit,
            "low_positive_support": n_illicit < 5,
            "precision": float(ts_prec),
            "recall": float(ts_rec),
            "f1": float(ts_f1),
            "pr_auc": float(ts_prauc)
        })

    summary_record = {
        "condition": condition,
        "seed": seed,
        "feature_mode": feature_mode,
        "tuned_threshold": float(tuned_threshold),
        "precision": float(m_tuned["precision"]),
        "recall": float(m_tuned["recall"]),
        "f1": float(m_tuned["f1"]),
        "pr_auc": float(m_tuned["pr_auc"]),
        "roc_auc": float(m_tuned["roc_auc"]),
        "mcc": float(m_tuned["mcc"]),
        "tp": int(m_tuned["tp"]),
        "fp": int(m_tuned["fp"]),
        "fn": int(m_tuned["fn"]),
        "tn": int(m_tuned["tn"]),
        "training_seconds": round(float(train_seconds), 2),
        "best_epoch": int(best_epoch)
    }

    summary_record.update(protocol="v3_exact_threshold_train_only_weight",
                          selection_pos_weight=pos_weight, final_pos_weight=final_pos_weight,
                          threshold_source="validation steps 32-34 on selection model",
                          threshold_transfer_limitation="threshold transferred to full-development refit; not calibrated on test")
    run_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame([summary_record]).to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(per_step_records).to_csv(run_dir / "per_timestep.csv", index=False)
    pd.DataFrame(training_log).to_csv(run_dir / "training_curve.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps({"gnn": GNN_CONFIG, "condition": condition,
        "seed": seed, "feature_mode": feature_mode, "selection_steps": [1,31],
        "validation_steps": [32,34], "test_steps": [35,49],
        "threshold_search": "exact", "selection_pos_weight": pos_weight,
        "final_pos_weight": final_pos_weight}, indent=2))
    (run_dir / "COMPLETE").write_text("Completed after artifacts were written. No existing run overwritten.\n")
    return {
        "summary": summary_record,
        "per_step": per_step_records,
        "training_log": training_log
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="C0", choices=["C0", "C1", "C2"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--feature_mode", default="all", choices=["all", "local"])
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "v3")
    args = parser.parse_args()

    print(f"Executing trial run for Condition={args.condition}, Seed={args.seed}, FeatureMode={args.feature_mode}...")
    res = train_single_run(condition=args.condition, seed=args.seed, feature_mode=args.feature_mode, output_root=args.output_root)
    print("\nTrial Run Complete:")
    for k, v in res["summary"].items():
        print(f"  {k}: {v}")
