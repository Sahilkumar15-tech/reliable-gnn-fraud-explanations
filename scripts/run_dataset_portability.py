"""
Portability Smoke Run Script for Bitcoin-OTC Dataset.
Implements Phase 3 - Node Classification Smoke Run.

DISCLAIMER:
"smoke run, student-defined labels, not for claims"

Protocol:
1. Loads Bitcoin-OTC bundle using src.dataset_adapter.load_dataset('bitcoin_otc').
2. Trains C0, C1 (class-weighted BCE), C2 (focal loss) on seed 42.
   If fast (< 2 min), repeats for seeds 123 and 456 to report mean and spread.
3. Baselines: Logistic Regression (StandardScaler on train only) and "Predict All Licit".
4. Decision threshold tuned strictly on validation split, then applied to test split.
5. Evaluates metrics: PR-AUC (primary), Precision, Recall, F1, MCC, ROC-AUC, and Accuracy.
6. Reports both Primary and Strict label definitions in separate tables.
7. Saves all artifacts to results/bitcoin_otc/ with required metadata notice.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
    matthews_corrcoef,
    accuracy_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from src.dataset_adapter import load_dataset
from src.models import GraphSAGEClassifier, get_loss_criterion
from src.train import set_all_seeds, train_graphsage_step
from src.evaluate import optimize_threshold

SMOKE_RUN_NOTICE = "smoke run, student-defined labels, not for claims"


def compute_all_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float) -> Dict[str, float]:
    """Calculate evaluation metrics for binary classification."""
    preds = (y_probs >= threshold).astype(int)
    
    prec = float(precision_score(y_true, preds, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, preds, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, preds))
    acc = float(accuracy_score(y_true, preds))
    
    # PR-AUC
    p_curve, r_curve, _ = precision_recall_curve(y_true, y_probs)
    pr_auc_val = float(auc(r_curve, p_curve)) if np.any(y_true == 1) else float("nan")
    
    # ROC-AUC
    roc_auc_val = float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else float("nan")
    
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    
    return {
        "pr_auc": round(pr_auc_val, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mcc": round(mcc, 4),
        "roc_auc": round(roc_auc_val, 4),
        "accuracy": round(acc, 4),
        "threshold": round(float(threshold), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "total": len(y_true)
    }


def train_single_gnn(
    condition_key: str,
    seed: int,
    train_graph: Any,
    val_graph: Any,
    test_graph: Any,
    pos_weight: float,
    max_epochs: int = 50,
    patience: int = 10,
    hidden_dim: int = 64,
    lr: float = 0.01
) -> Dict[str, Any]:
    """Train GraphSAGE under condition C0, C1, or C2 with validation early-stopping."""
    set_all_seeds(seed)
    
    in_channels = train_graph.x.size(1)
    model = GraphSAGEClassifier(
        in_channels=in_channels,
        hidden_channels=hidden_dim,
        out_channels=1,
        dropout=0.2
    )
    
    criterion = get_loss_criterion(condition_key, pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = None
    no_improve = 0
    epochs_used = 0
    
    val_mask = val_graph.labeled_mask
    val_y = val_graph.y[val_mask].float().view(-1)
    
    for epoch in range(1, max_epochs + 1):
        epochs_used = epoch
        loss_val = train_graphsage_step(model, optimizer, criterion, train_graph)
        
        # Validation loss for early stopping
        model.eval()
        with torch.no_grad():
            v_logits = model(val_graph.x, val_graph.edge_index)
            v_loss = criterion(v_logits[val_mask].view(-1), val_y).item()
            
        if v_loss < best_val_loss - 1e-4:
            best_val_loss = v_loss
            best_epoch = epoch
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
                
    # Restore best weights
    model.load_state_dict(best_weights)
    model.eval()
    
    with torch.no_grad():
        v_logits = model(val_graph.x, val_graph.edge_index)
        v_probs = torch.sigmoid(v_logits[val_mask].view(-1)).cpu().numpy()
        v_true = val_graph.y[val_mask].cpu().numpy()
        
        t_mask = test_graph.labeled_mask
        t_logits = model(test_graph.x, test_graph.edge_index)
        t_probs = torch.sigmoid(t_logits[t_mask].view(-1)).cpu().numpy()
        t_true_prim = test_graph.y[t_mask].cpu().numpy()
        t_true_strict = test_graph.y_strict[t_mask].cpu().numpy()
        
    # Validation threshold tuning (strictly on val)
    chosen_th, _ = optimize_threshold(v_true, v_probs, metric="f1")
    
    # Evaluate on test with validation-chosen threshold
    metrics_primary = compute_all_metrics(t_true_prim, t_probs, chosen_th)
    metrics_strict = compute_all_metrics(t_true_strict, t_probs, chosen_th)
    
    return {
        "condition": condition_key,
        "seed": seed,
        "epochs_used": epochs_used,
        "best_epoch": best_epoch,
        "chosen_threshold": chosen_th,
        "metrics_primary": metrics_primary,
        "metrics_strict": metrics_strict,
        "test_probs": t_probs,
        "test_labels_primary": t_true_prim,
        "test_labels_strict": t_true_strict
    }


def evaluate_baselines(
    train_graph: Any,
    val_graph: Any,
    test_graph: Any
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit Logistic Regression and Predict-All-Licit baselines."""
    tr_mask = train_graph.labeled_mask.numpy()
    val_mask = val_graph.labeled_mask.numpy()
    te_mask = test_graph.labeled_mask.numpy()
    
    X_tr = train_graph.x.numpy()[tr_mask]
    y_tr = train_graph.y.numpy()[tr_mask]
    
    X_val = val_graph.x.numpy()[val_mask]
    y_val = val_graph.y.numpy()[val_mask]
    
    X_te = test_graph.x.numpy()[te_mask]
    y_te_prim = test_graph.y.numpy()[te_mask]
    y_te_strict = test_graph.y_strict.numpy()[te_mask]
    
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_te)
    
    # 1. Logistic Regression
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr_s, y_tr)
    
    val_probs_lr = clf.predict_proba(X_val_s)[:, 1]
    th_lr, _ = optimize_threshold(y_val, val_probs_lr, metric="f1")
    
    te_probs_lr = clf.predict_proba(X_te_s)[:, 1]
    lr_prim = compute_all_metrics(y_te_prim, te_probs_lr, th_lr)
    lr_strict = compute_all_metrics(y_te_strict, te_probs_lr, th_lr)
    
    lr_res = {
        "model": "Logistic Regression (Balanced)",
        "chosen_threshold": th_lr,
        "metrics_primary": lr_prim,
        "metrics_strict": lr_strict,
        "test_probs": te_probs_lr
    }
    
    # 2. Predict All Licit
    te_probs_all_licit = np.zeros(len(y_te_prim), dtype=float)
    licit_prim = compute_all_metrics(y_te_prim, te_probs_all_licit, threshold=0.5)
    licit_strict = compute_all_metrics(y_te_strict, te_probs_all_licit, threshold=0.5)
    
    all_licit_res = {
        "model": "Predict All Licit",
        "chosen_threshold": 0.5,
        "metrics_primary": licit_prim,
        "metrics_strict": licit_strict,
        "test_probs": te_probs_all_licit
    }
    
    return lr_res, all_licit_res


def main():
    print("=" * 70)
    print("PHASE 3 - SMOKE RUN: BITCOIN-OTC NODE CLASSIFICATION PORTABILITY")
    print(f"NOTICE: {SMOKE_RUN_NOTICE}")
    print("=" * 70)
    
    start_total_time = time.time()
    
    bundle = load_dataset("bitcoin_otc")
    tr_g = bundle.train_graphs[0]
    val_g = bundle.val_graphs[0]
    te_g = bundle.test_graphs[0]
    pos_weight = bundle.pos_weight
    
    out_dir = PROJECT_ROOT / "results" / "bitcoin_otc"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Evaluate Baselines
    print("\n1. Fitting Non-Graph Baselines (Logistic Regression & Predict-All-Licit)...")
    lr_res, all_licit_res = evaluate_baselines(tr_g, val_g, te_g)
    
    # Train GNNs on seed 42 first
    print("\n2. Training GraphSAGE C0, C1, C2 on seed 42...")
    t0_start = time.time()
    c0_s42 = train_single_gnn("C0", 42, tr_g, val_g, te_g, pos_weight)
    c1_s42 = train_single_gnn("C1", 42, tr_g, val_g, te_g, pos_weight)
    c2_s42 = train_single_gnn("C2", 42, tr_g, val_g, te_g, pos_weight)
    single_seed_duration = time.time() - t0_start
    print(f"Seed 42 (C0, C1, C2) completed in {single_seed_duration:.2f} seconds.")
    
    gnn_runs = {
        "C0": [c0_s42],
        "C1": [c1_s42],
        "C2": [c2_s42]
    }
    
    # Check if run takes under 2 minutes -> repeat with seeds 123 and 456
    multi_seed_used = False
    if single_seed_duration < 60.0:
        print("\nSingle seed finished quickly (< 1 min). Repeating with seeds 123 and 456 for mean/spread...")
        multi_seed_used = True
        for cond in ["C0", "C1", "C2"]:
            for s in [123, 456]:
                res = train_single_gnn(cond, s, tr_g, val_g, te_g, pos_weight)
                gnn_runs[cond].append(res)
                
    total_time = time.time() - start_total_time
    print(f"\nAll models trained in {total_time:.2f} seconds total.")
    
    # Compile Summary Tables
    def format_row(name, m_list, is_gnn=True):
        if is_gnn and multi_seed_used:
            pr_auc_vals = [r["pr_auc"] for r in m_list]
            f1_vals = [r["f1"] for r in m_list]
            rec_vals = [r["recall"] for r in m_list]
            prec_vals = [r["precision"] for r in m_list]
            mcc_vals = [r["mcc"] for r in m_list]
            roc_vals = [r["roc_auc"] for r in m_list]
            acc_vals = [r["accuracy"] for r in m_list]
            
            return {
                "Model": name,
                "PR-AUC (Primary)": f"{np.mean(pr_auc_vals):.4f} +/- {np.std(pr_auc_vals):.4f}",
                "F1": f"{np.mean(f1_vals):.4f} +/- {np.std(f1_vals):.4f}",
                "Precision": f"{np.mean(prec_vals):.4f} +/- {np.std(prec_vals):.4f}",
                "Recall": f"{np.mean(rec_vals):.4f} +/- {np.std(rec_vals):.4f}",
                "MCC": f"{np.mean(mcc_vals):.4f} +/- {np.std(mcc_vals):.4f}",
                "ROC-AUC": f"{np.mean(roc_vals):.4f} +/- {np.std(roc_vals):.4f}",
                "Accuracy (Misleading)": f"{np.mean(acc_vals):.4f} +/- {np.std(acc_vals):.4f}",
            }
        else:
            m = m_list[0] if isinstance(m_list, list) else m_list
            return {
                "Model": name,
                "PR-AUC (Primary)": f"{m['pr_auc']:.4f}",
                "F1": f"{m['f1']:.4f}",
                "Precision": f"{m['precision']:.4f}",
                "Recall": f"{m['recall']:.4f}",
                "MCC": f"{m['mcc']:.4f}",
                "ROC-AUC": f"{m['roc_auc']:.4f}",
                "Accuracy (Misleading)": f"{m['accuracy']:.4f}",
            }
            
    rows_primary = []
    rows_strict = []
    
    # Baselines
    rows_primary.append(format_row("Predict All Licit", all_licit_res["metrics_primary"], is_gnn=False))
    rows_primary.append(format_row("Logistic Regression (Balanced)", lr_res["metrics_primary"], is_gnn=False))
    
    rows_strict.append(format_row("Predict All Licit", all_licit_res["metrics_strict"], is_gnn=False))
    rows_strict.append(format_row("Logistic Regression (Balanced)", lr_res["metrics_strict"], is_gnn=False))
    
    for cond_key, label in [
        ("C0", "GraphSAGE C0 (Unweighted BCE)"),
        ("C1", "GraphSAGE C1 (Class-Weighted BCE)"),
        ("C2", "GraphSAGE C2 (Focal Loss)")
    ]:
        prim_list = [r["metrics_primary"] for r in gnn_runs[cond_key]]
        strict_list = [r["metrics_strict"] for r in gnn_runs[cond_key]]
        rows_primary.append(format_row(label, prim_list, is_gnn=True))
        rows_strict.append(format_row(label, strict_list, is_gnn=True))
        
    df_primary = pd.DataFrame(rows_primary)
    df_strict = pd.DataFrame(rows_strict)
    
    print("\n" + "=" * 90)
    print("RESULTS TABLE 1: PRIMARY LABEL DEFINITION (Net Rating < 0)")
    print("=" * 90)
    print(df_primary.to_string(index=False))
    
    print("\n" + "=" * 90)
    print("RESULTS TABLE 2: STRICT SENSITIVITY CHECK (Net Rating < 0 AND Min Rating <= -5)")
    print("=" * 90)
    print(df_strict.to_string(index=False))
    
    # Save artifacts to results/bitcoin_otc/
    df_primary.to_csv(out_dir / "summary_primary_labels.csv", index=False)
    df_strict.to_csv(out_dir / "summary_strict_labels.csv", index=False)
    
    manifest_smoke = {
        "disclaimer": SMOKE_RUN_NOTICE,
        "task": "node classification",
        "dataset": "bitcoin_otc",
        "seeds": [42, 123, 456] if multi_seed_used else [42],
        "epochs_used": {
            cond: [r["epochs_used"] for r in gnn_runs[cond]] for cond in ["C0", "C1", "C2"]
        },
        "chosen_thresholds": {
            cond: [round(float(r["chosen_threshold"]), 4) for r in gnn_runs[cond]] for cond in ["C0", "C1", "C2"]
        },
        "logistic_regression_threshold": round(float(lr_res["chosen_threshold"]), 4),
        "total_runtime_seconds": round(total_time, 2),
        "results_primary": df_primary.to_dict(orient="records"),
        "results_strict": df_strict.to_dict(orient="records"),
    }
    
    with open(out_dir / "smoke_run_metrics.json", "w", encoding="utf-8") as f:
        json.dump(manifest_smoke, f, indent=2)
        
    # Save test predictions npz
    save_dict = {
        "notice": np.array([SMOKE_RUN_NOTICE]),
        "y_true_primary": gnn_runs["C0"][0]["test_labels_primary"],
        "y_true_strict": gnn_runs["C0"][0]["test_labels_strict"],
        "lr_probs": lr_res["test_probs"],
        "all_licit_probs": all_licit_res["test_probs"],
    }
    for cond in ["C0", "C1", "C2"]:
        for idx, r in enumerate(gnn_runs[cond]):
            s = r["seed"]
            save_dict[f"{cond}_seed{s}_probs"] = r["test_probs"]
            
    np.savez_compressed(out_dir / "test_predictions.npz", **save_dict)
    
    print(f"\nAll artifacts successfully written to: {out_dir}")
    print("Saved files:")
    print(f"  - {out_dir / 'summary_primary_labels.csv'}")
    print(f"  - {out_dir / 'summary_strict_labels.csv'}")
    print(f"  - {out_dir / 'smoke_run_metrics.json'}")
    print(f"  - {out_dir / 'test_predictions.npz'}")


if __name__ == "__main__":
    main()
