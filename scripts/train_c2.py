"""
Week 8 Task 1: Training GraphSAGE under Condition C2 (Focal Loss).
Focal Loss parameters: alpha=0.75, gamma=2.0.
Seed: 42.
Pipeline strictly follows C0 and C1:
  - Phase 1: Training on Timesteps 1–31, Early Stopping on Timesteps 32–34 (Val PR-AUC, patience=15)
  - Phase 2: Threshold Tuning on Validation Split (Timesteps 32–34)
  - Phase 3: Final Retraining on Full Development Split (Timesteps 1–34) for best_epoch
  - Phase 4: Test Evaluation on Untouched Split (Timesteps 35–49, exactly 16,670 nodes)
"""

import sys
import os
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Set working directory to project root if running from within presentation2_safe
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc

from src.config import (
    GNN_CONFIG,
    CONDITIONS,
    GRAPHSAGE_C2_CHECKPOINT,
    GRAPHSAGE_C2_METADATA_JSON,
    GRAPHSAGE_C2_RESULTS_CSV,
    GRAPHSAGE_C2_PREDICTIONS_CSV,
    GRAPHSAGE_C2_TEMPORAL_RESULTS_CSV,
    GRAPHSAGE_C2_TRAINING_LOG_CSV,
    GRAPHSAGE_C2_TRAINING_CURVE_PNG,
    GRAPHSAGE_C2_CONFUSION_MATRIX_PNG,
    GRAPHSAGE_C2_PR_CURVE_PNG
)
from src.models import GraphSAGEClassifier, get_loss_criterion
from src.evaluate import compute_metrics, optimize_threshold
from src.train import (
    train_graphsage_epoch,
    evaluate_graphsage_graphs,
    save_checkpoint
)


def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_c2_training():
    print("=" * 75)
    print("WEEK 8 TASK 1: Training GraphSAGE C2 (Focal Loss: alpha=0.75, gamma=2.0)")
    print("=" * 75)

    seed = 42
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {seed}")

    # 1. Load Preprocessed Temporal Graphs
    graphs_path = PROJECT_ROOT / "data" / "processed" / "elliptic_temporal_graphs.pt"
    print(f"Loading temporal graphs from {graphs_path}...")
    temporal_graphs = torch.load(graphs_path, weights_only=False)
    print(f"Loaded {len(temporal_graphs)} timestep graphs.")

    # Graph subsets by timestep
    train_graphs_phase1 = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(1, 32)]
    val_graphs_phase1   = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(32, 35)]
    dev_graphs_full     = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(1, 35)]
    test_graphs         = [g for g in temporal_graphs if (g.timestep if isinstance(g.timestep, int) else g.timestep.item()) in range(35, 50)]

    print(f"Phase 1 Train Graphs: {len(train_graphs_phase1)} (steps 1–31)")
    print(f"Phase 1 Val Graphs:   {len(val_graphs_phase1)} (steps 32–34)")
    print(f"Dev Full Graphs:      {len(dev_graphs_full)} (steps 1–34)")
    print(f"Test Graphs:          {len(test_graphs)} (steps 35–49)")

    # 2. Build C2 Loss Criterion
    criterion = get_loss_criterion("C2")
    c2_cfg = CONDITIONS["C2"]
    print(f"\nCondition C2 Loss: {criterion.__class__.__name__} (alpha={c2_cfg['alpha']}, gamma={c2_cfg['gamma']})")

    # 3. Model Architecture
    model = GraphSAGEClassifier(
        in_channels=GNN_CONFIG["in_channels"],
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

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Max Epochs: {max_epochs} | Early Stopping Patience: {patience}")

    # =========================================================================
    # Phase 1: Training & Early Stopping on Timesteps 1–31 / Val 32–34
    # =========================================================================
    print("\n--- PHASE 1: Training & Validation Loop ---")
    best_val_pr_auc = -1.0
    best_epoch = 0
    best_model_state = None
    epochs_no_improve = 0
    training_log_records = []
    t_start_phase1 = time.time()

    for epoch in range(1, max_epochs + 1):
        t_ep_start = time.time()
        train_loss = train_graphsage_epoch(model, optimizer, criterion, train_graphs_phase1, device=device)

        val_eval = evaluate_graphsage_graphs(model, criterion, val_graphs_phase1, device=device)
        val_loss = val_eval["loss"]
        val_probs = val_eval["probs"]
        val_y = val_eval["y_true"]

        val_m = compute_metrics(val_y, val_probs, threshold=0.5)
        val_pr_auc = val_m["pr_auc"]
        val_roc_auc = val_m["roc_auc"]
        val_f1_th05 = val_m["f1"]

        ep_runtime = time.time() - t_ep_start
        gpu_mem = float(torch.cuda.memory_allocated(0) / (1024**2)) if torch.cuda.is_available() else 0.0

        training_log_records.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6),
            "validation_loss": round(float(val_loss), 6),
            "validation_pr_auc": round(float(val_pr_auc), 6),
            "validation_roc_auc": round(float(val_roc_auc), 6),
            "validation_f1_threshold_05": round(float(val_f1_th05), 6),
            "epoch_runtime_seconds": round(float(ep_runtime), 4),
            "gpu_memory_mb": round(float(gpu_mem), 2)
        })

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            tag = "*"
        else:
            epochs_no_improve += 1
            tag = " "

        if epoch % 5 == 0 or tag == "*":
            print(f"Epoch {epoch:03d}{tag} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Val PR-AUC: {val_pr_auc:.4f} (Best: {best_val_pr_auc:.4f} @ Ep {best_epoch}) | "
                  f"Val F1@0.5: {val_f1_th05:.4f} | Time: {ep_runtime:.2f}s")

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping triggered: no improvement for {patience} consecutive epochs.")
            break

    total_p1_time = time.time() - t_start_phase1
    print(f"\nPhase 1 Complete in {total_p1_time:.2f}s. Best Epoch: {best_epoch} with Val PR-AUC: {best_val_pr_auc:.4f}")

    log_df = pd.DataFrame(training_log_records)
    GRAPHSAGE_C2_TRAINING_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(GRAPHSAGE_C2_TRAINING_LOG_CSV, index=False)
    print(f"Saved training log to {GRAPHSAGE_C2_TRAINING_LOG_CSV}")

    # =========================================================================
    # Phase 2: Threshold Optimization on Validation Set (Timesteps 32–34)
    # =========================================================================
    print("\n--- PHASE 2: Validation-Only Threshold Optimization ---")
    model.load_state_dict(best_model_state)
    val_eval = evaluate_graphsage_graphs(model, criterion, val_graphs_phase1, device=device)
    val_probs = val_eval["probs"]
    val_y = val_eval["y_true"]

    tuned_threshold, best_val_f1 = optimize_threshold(val_y, val_probs, metric="f1")
    val_m_tuned = compute_metrics(val_y, val_probs, threshold=tuned_threshold)

    print(f"Validation Illicit Support:        {int(np.sum(val_y == 1)):,} / {len(val_y):,}")
    print(f"Selected Validation Threshold:     {tuned_threshold:.4f}")
    print(f"Validation F1 at Tuned Threshold:  {val_m_tuned['f1']:.4f}")
    print(f"Validation Precision:              {val_m_tuned['precision']:.4f}")
    print(f"Validation Recall:                 {val_m_tuned['recall']:.4f}")
    print(f"Validation PR-AUC:                 {val_m_tuned['pr_auc']:.4f}")

    # =========================================================================
    # Phase 3: Final Retraining on Full Development Period (Timesteps 1–34)
    # =========================================================================
    print(f"\n--- PHASE 3: Retraining on Full Dev Period (Steps 1–34 for {best_epoch} epochs) ---")
    set_seed(seed)
    final_model = GraphSAGEClassifier(
        in_channels=GNN_CONFIG["in_channels"],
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

    t0_dev = time.time()
    for ep in range(1, best_epoch + 1):
        d_loss = train_graphsage_epoch(final_model, final_optimizer, criterion, dev_graphs_full, device=device)
        if ep % 5 == 0 or ep == best_epoch:
            print(f"Dev Epoch {ep:03d}/{best_epoch:03d} | Loss: {d_loss:.4f}")
    dev_time = time.time() - t0_dev
    print(f"Dev Retraining Complete in {dev_time:.2f}s.")

    # Save checkpoint and metadata
    try:
        import torch_geometric
        pyg_version = torch_geometric.__version__
    except Exception:
        pyg_version = "N/A"

    save_checkpoint(
        model=final_model,
        save_path=GRAPHSAGE_C2_CHECKPOINT,
        epoch=best_epoch,
        optimizer=final_optimizer,
        metrics=val_m_tuned,
        config=GNN_CONFIG,
        seed=seed,
        condition="C2",
        selected_threshold=tuned_threshold,
        train_timesteps=list(range(1, 35)),
        validation_timesteps=list(range(32, 35)),
        test_timesteps=list(range(35, 50)),
        package_versions={"python": sys.version.split()[0], "torch": torch.__version__, "pyg": pyg_version},
        metadata_path=GRAPHSAGE_C2_METADATA_JSON
    )
    print(f"Saved checkpoint: {GRAPHSAGE_C2_CHECKPOINT}")
    print(f"Saved metadata:   {GRAPHSAGE_C2_METADATA_JSON}")

    # =========================================================================
    # Phase 4: Test Evaluation on Untouched Split (Timesteps 35–49)
    # =========================================================================
    print("\n--- PHASE 4: Untouched Final Test Evaluation (Steps 35–49) ---")
    t0_inf = time.time()
    test_eval = evaluate_graphsage_graphs(final_model, criterion, test_graphs, device=device)
    inf_time = time.time() - t0_inf

    test_probs = test_eval["probs"]
    test_y = test_eval["y_true"]
    test_tx_ids = test_eval["tx_ids"]
    test_timesteps = test_eval["timesteps"]
    test_global_indices = test_eval["global_indices"]

    assert len(test_y) == 16670, f"Expected 16,670 test nodes, got {len(test_y)}"
    m_tuned = compute_metrics(test_y, test_probs, threshold=tuned_threshold)
    m_def = compute_metrics(test_y, test_probs, threshold=0.5)

    print("\n" + "=" * 50)
    print("=== FINAL TEST RESULTS (GraphSAGE C2, Seed 42) ===")
    print("=" * 50)
    print(f"Selected Threshold: {tuned_threshold:.4f}")
    print(f"Test Precision:     {m_tuned['precision']:.4f}")
    print(f"Test Recall:        {m_tuned['recall']:.4f}")
    print(f"Test F1-Score:      {m_tuned['f1']:.4f}")
    print(f"Test PR-AUC:        {m_tuned['pr_auc']:.4f}")
    print(f"Test ROC-AUC:       {m_tuned['roc_auc']:.4f}")
    print(f"Test MCC:           {m_tuned['mcc']:.4f}")
    print(f"Balanced Accuracy:  {m_tuned['balanced_accuracy']:.4f}")
    print(f"Confusion Matrix:   TP={m_tuned['tp']}, FP={m_tuned['fp']}, FN={m_tuned['fn']}, TN={m_tuned['tn']}")
    print(f"Inference Time:     {inf_time:.4f}s")
    print("=" * 50)

    # 4a. Save results CSV
    results_record = [{
        "condition": "C2",
        "model": "GraphSAGE",
        "seed": seed,
        "training_steps": "1-31",
        "validation_steps": "32-34",
        "test_steps": "35-49",
        "best_epoch": int(best_epoch),
        "selected_threshold": round(float(tuned_threshold), 4),
        "test_precision": round(float(m_tuned["precision"]), 4),
        "test_recall": round(float(m_tuned["recall"]), 4),
        "test_f1": round(float(m_tuned["f1"]), 4),
        "test_pr_auc": round(float(m_tuned["pr_auc"]), 4),
        "test_roc_auc": round(float(m_tuned["roc_auc"]), 4),
        "test_mcc": round(float(m_tuned["mcc"]), 4),
        "balanced_accuracy": round(float(m_tuned["balanced_accuracy"]), 4),
        "tp": int(m_tuned["tp"]),
        "fp": int(m_tuned["fp"]),
        "fn": int(m_tuned["fn"]),
        "tn": int(m_tuned["tn"]),
        "test_precision_th05": round(float(m_def["precision"]), 4),
        "test_recall_th05": round(float(m_def["recall"]), 4),
        "test_f1_th05": round(float(m_def["f1"]), 4),
        "test_mcc_th05": round(float(m_def["mcc"]), 4),
        "test_balanced_acc_th05": round(float(m_def["balanced_accuracy"]), 4),
        "tp_th05": int(m_def["tp"]),
        "fp_th05": int(m_def["fp"]),
        "fn_th05": int(m_def["fn"]),
        "tn_th05": int(m_def["tn"]),
        "training_runtime": round(float(dev_time), 4),
        "inference_runtime": round(float(inf_time), 4)
    }]
    GRAPHSAGE_C2_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results_record).to_csv(GRAPHSAGE_C2_RESULTS_CSV, index=False)
    print(f"Saved main results to {GRAPHSAGE_C2_RESULTS_CSV}")

    # 4b. Save predictions CSV
    pred_df = pd.DataFrame({
        "node_index": test_global_indices,
        "txId": test_tx_ids,
        "timestep": test_timesteps,
        "true_label": test_y,
        "probability": np.round(test_probs, 6),
        "prediction_threshold_05": (test_probs >= 0.5).astype(int),
        "prediction_tuned_threshold": (test_probs >= tuned_threshold).astype(int),
        "condition": "C2",
        "seed": seed
    })
    GRAPHSAGE_C2_PREDICTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(GRAPHSAGE_C2_PREDICTIONS_CSV, index=False)
    print(f"Saved predictions to {GRAPHSAGE_C2_PREDICTIONS_CSV} ({len(pred_df):,} rows)")

    # 4c. Temporal breakdown across test timesteps (35–49)
    temporal_records = []
    for ts in sorted(np.unique(test_timesteps)):
        mask = (test_timesteps == ts)
        y_ts = test_y[mask]
        probs_ts = test_probs[mask]
        m_ts = compute_metrics(y_ts, probs_ts, threshold=tuned_threshold)
        temporal_records.append({
            "timestep": int(ts),
            "total_nodes": int(len(y_ts)),
            "illicit_count": int(np.sum(y_ts == 1)),
            "licit_count": int(np.sum(y_ts == 0)),
            "precision": round(float(m_ts["precision"]), 4),
            "recall": round(float(m_ts["recall"]), 4),
            "f1": round(float(m_ts["f1"]), 4),
            "pr_auc": round(float(m_ts["pr_auc"]), 4),
            "roc_auc": round(float(m_ts["roc_auc"]), 4),
            "mcc": round(float(m_ts["mcc"]), 4),
            "balanced_accuracy": round(float(m_ts["balanced_accuracy"]), 4),
            "tp": int(m_ts["tp"]),
            "fp": int(m_ts["fp"]),
            "fn": int(m_ts["fn"]),
            "tn": int(m_ts["tn"])
        })
    temporal_df = pd.DataFrame(temporal_records)
    temporal_df.to_csv(GRAPHSAGE_C2_TEMPORAL_RESULTS_CSV, index=False)
    print(f"Saved temporal results to {GRAPHSAGE_C2_TEMPORAL_RESULTS_CSV}")

    # =========================================================================
    # Phase 5: Generate and Save Diagnostic Plots
    # =========================================================================
    print("\n--- PHASE 5: Generating Diagnostic Plots ---")
    GRAPHSAGE_C2_TRAINING_CURVE_PNG.parent.mkdir(parents=True, exist_ok=True)

    # 1. Training Curve
    epochs_axis = log_df["epoch"].values
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    ax1.plot(epochs_axis, log_df["train_loss"], "b-", label="Train Loss (Focal)")
    ax1.plot(epochs_axis, log_df["validation_loss"], "r--", label="Val Loss (Focal)")
    ax2.plot(epochs_axis, log_df["validation_pr_auc"], "g-", label="Val PR-AUC")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Focal Loss", color="b")
    ax2.set_ylabel("Validation PR-AUC", color="g")
    ax1.set_title(f"GraphSAGE C2 (Focal Loss) Training Curve — Best Ep {best_epoch}")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(GRAPHSAGE_C2_TRAINING_CURVE_PNG, dpi=200)
    plt.close()
    print(f"Saved training curve to {GRAPHSAGE_C2_TRAINING_CURVE_PNG}")

    # 2. Confusion Matrix
    cm = np.array([
        [int(m_tuned["tn"]), int(m_tuned["fp"])],
        [int(m_tuned["fn"]), int(m_tuned["tp"])]
    ])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    classes = ["Licit (0)", "Illicit (1)"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes,
           title=f"GraphSAGE C2 Confusion Matrix (th={tuned_threshold:.2f})",
           ylabel="True Label", xlabel="Predicted Label")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontweight="bold")
    fig.tight_layout()
    plt.savefig(GRAPHSAGE_C2_CONFUSION_MATRIX_PNG, dpi=200)
    plt.close()
    print(f"Saved confusion matrix to {GRAPHSAGE_C2_CONFUSION_MATRIX_PNG}")

    # 3. PR Curve
    prec_pts, rec_pts, _ = precision_recall_curve(test_y, test_probs)
    pr_auc_val = auc(rec_pts, prec_pts)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec_pts, prec_pts, "b-", lw=2, label=f"C2 Focal Loss (AUC={pr_auc_val:.4f})")
    ax.scatter([m_tuned["recall"]], [m_tuned["precision"]], color="red", zorder=5,
               label=f"Selected th={tuned_threshold:.2f} (P={m_tuned['precision']:.3f}, R={m_tuned['recall']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("GraphSAGE C2 Test Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(GRAPHSAGE_C2_PR_CURVE_PNG, dpi=200)
    plt.close()
    print(f"Saved PR curve to {GRAPHSAGE_C2_PR_CURVE_PNG}")

    print("\n" + "=" * 75)
    print("GRAPH SAGE C2 (FOCAL LOSS) TRAINING AND ARTIFACT GENERATION COMPLETE! ✅")
    print("=" * 75)


if __name__ == "__main__":
    run_c2_training()
