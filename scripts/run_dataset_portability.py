"""
Portability Smoke Run Script for Bitcoin-OTC Dataset.
Implements Phase 3 - Node Classification Smoke Run.

DISCLAIMER:
"smoke run, student-defined labels, not for claims"

Protocol:
1. Loads Bitcoin-OTC bundle using src.dataset_adapter.load_dataset('bitcoin_otc').
2. Trains C0, C1 (class-weighted BCE), C2 (focal loss) on seed 42.
   Repeats for seeds 123 and 456 to report mean and spread.
   Max epochs: 200, early-stopping patience: 10 on validation loss.
3. Baselines:
   - Prevalence baseline
   - Predict All Licit (constant 0.0)
   - Predict All Illicit (constant 1.0)
   - Seeded Random Baseline (uniform random U(0,1), seed 42)
   - Logistic Regression (StandardScaler on train only, tuned threshold on val)
4. Decision threshold tuned strictly on validation split, then applied to test split.
5. Evaluates metrics:
   - PR-AUC (primary, using sklearn.metrics.average_precision_score for EVERY model)
   - Precision, Recall, F1, MCC, ROC-AUC
   - Accuracy (reported only to demonstrate why it is misleading under severe imbalance)
   - Precision@top-10% and Recall@top-10%
   - Share of test nodes flagged (%)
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
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    accuracy_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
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
    
    if len(np.unique(preds)) > 1 and len(np.unique(y_true)) > 1:
        mcc = float(matthews_corrcoef(y_true, preds))
    else:
        mcc = 0.0
        
    acc = float(accuracy_score(y_true, preds))
    
    # Primary metric: average_precision_score for EVERY model (including constant baselines)
    pr_auc_val = float(average_precision_score(y_true, y_probs)) if np.any(y_true == 1) else float("nan")
    
    # ROC-AUC (fallback to 0.5 for degenerate/constant probability predictions)
    if len(np.unique(y_probs)) > 1 and len(np.unique(y_true)) > 1:
        roc_auc_val = float(roc_auc_score(y_true, y_probs))
    else:
        roc_auc_val = 0.5000
    
    # Top-10% metrics
    n_total = len(y_true)
    k = max(1, int(round(0.10 * n_total)))
    top_indices = np.argsort(-y_probs)[:k]
    top_y = y_true[top_indices]
    prec_at_10 = float(np.mean(top_y == 1))
    total_pos = int(np.sum(y_true == 1))
    rec_at_10 = float(np.sum(top_y == 1) / total_pos) if total_pos > 0 else 0.0
    
    # Share of test nodes flagged
    flagged_pct = float(np.mean(preds == 1) * 100.0)
    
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
        "prec_at_10": round(prec_at_10, 4),
        "rec_at_10": round(rec_at_10, 4),
        "flagged_pct": round(flagged_pct, 2),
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
    max_epochs: int = 200,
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
) -> Dict[str, Dict[str, Any]]:
    """Fit Logistic Regression, Predict-All-Licit, Predict-All-Illicit, and Seeded Random baselines."""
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
    
    # 2. Predict All Licit (constant 0.0)
    te_probs_all_licit = np.zeros(len(y_te_prim), dtype=float)
    licit_prim = compute_all_metrics(y_te_prim, te_probs_all_licit, threshold=0.5)
    licit_strict = compute_all_metrics(y_te_strict, te_probs_all_licit, threshold=0.5)
    
    # 3. Predict All Illicit (constant 1.0)
    te_probs_all_illicit = np.ones(len(y_te_prim), dtype=float)
    illicit_prim = compute_all_metrics(y_te_prim, te_probs_all_illicit, threshold=0.5)
    illicit_strict = compute_all_metrics(y_te_strict, te_probs_all_illicit, threshold=0.5)
    
    # 4. Seeded Random Baseline (uniform U(0,1), seed 42)
    rng_val = np.random.RandomState(42)
    val_probs_rand = rng_val.uniform(0.0, 1.0, len(y_val))
    th_rand, _ = optimize_threshold(y_val, val_probs_rand, metric="f1")
    
    rng_te = np.random.RandomState(42)
    te_probs_rand = rng_te.uniform(0.0, 1.0, len(y_te_prim))
    rand_prim = compute_all_metrics(y_te_prim, te_probs_rand, th_rand)
    rand_strict = compute_all_metrics(y_te_strict, te_probs_rand, th_rand)
    
    return {
        "lr": {
            "model": "Logistic Regression (Balanced)",
            "chosen_threshold": th_lr,
            "metrics_primary": lr_prim,
            "metrics_strict": lr_strict,
            "test_probs": te_probs_lr
        },
        "all_licit": {
            "model": "Predict All Licit",
            "chosen_threshold": 0.5,
            "metrics_primary": licit_prim,
            "metrics_strict": licit_strict,
            "test_probs": te_probs_all_licit
        },
        "all_illicit": {
            "model": "Predict All Illicit",
            "chosen_threshold": 0.5,
            "metrics_primary": illicit_prim,
            "metrics_strict": illicit_strict,
            "test_probs": te_probs_all_illicit
        },
        "random": {
            "model": "Random Baseline (Seeded)",
            "chosen_threshold": th_rand,
            "metrics_primary": rand_prim,
            "metrics_strict": rand_strict,
            "test_probs": te_probs_rand
        }
    }


def main():
    print("=" * 80)
    print("PHASE 3 - SMOKE RUN: BITCOIN-OTC NODE CLASSIFICATION PORTABILITY")
    print(f"NOTICE: {SMOKE_RUN_NOTICE}")
    print("=" * 80)
    
    start_total_time = time.time()
    
    bundle = load_dataset("bitcoin_otc")
    tr_g = bundle.train_graphs[0]
    val_g = bundle.val_graphs[0]
    te_g = bundle.test_graphs[0]
    pos_weight = bundle.pos_weight
    
    out_dir = PROJECT_ROOT / "results" / "bitcoin_otc"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Evaluate Baselines
    print("\n1. Fitting Non-Graph Baselines (LR, Predict-All-Licit, Predict-All-Illicit, Random)...")
    baselines = evaluate_baselines(tr_g, val_g, te_g)
    
    # 2. Train GNNs on seed 42 first
    print("\n2. Training GraphSAGE C0, C1, C2 on seed 42 (max_epochs=200, patience=10)...")
    t0_start = time.time()
    c0_s42 = train_single_gnn("C0", 42, tr_g, val_g, te_g, pos_weight, max_epochs=200, patience=10)
    c1_s42 = train_single_gnn("C1", 42, tr_g, val_g, te_g, pos_weight, max_epochs=200, patience=10)
    c2_s42 = train_single_gnn("C2", 42, tr_g, val_g, te_g, pos_weight, max_epochs=200, patience=10)
    single_seed_duration = time.time() - t0_start
    print(f"Seed 42 (C0, C1, C2) completed in {single_seed_duration:.2f} seconds.")
    
    gnn_runs = {
        "C0": [c0_s42],
        "C1": [c1_s42],
        "C2": [c2_s42]
    }
    
    # Repeat for seeds 123 and 456
    multi_seed_used = True
    print("\nRepeating with seeds 123 and 456 to report mean and spread (no significance claims)...")
    for cond in ["C0", "C1", "C2"]:
        for s in [123, 456]:
            res = train_single_gnn(cond, s, tr_g, val_g, te_g, pos_weight, max_epochs=200, patience=10)
            gnn_runs[cond].append(res)
            
    total_time = time.time() - start_total_time
    print(f"\nAll models completed in {total_time:.2f} seconds total.")
    
    # 3. Prevalence row calculation
    t_mask = te_g.labeled_mask.numpy()
    y_te_prim = te_g.y.numpy()[t_mask]
    y_te_strict = te_g.y_strict.numpy()[t_mask]
    
    prev_prim = float(np.mean(y_te_prim == 1))
    prev_strict = float(np.mean(y_te_strict == 1))
    
    def format_row(name, m_list, is_gnn=True):
        if is_gnn and multi_seed_used:
            pr_auc_vals = [r["pr_auc"] for r in m_list]
            f1_vals = [r["f1"] for r in m_list]
            prec_vals = [r["precision"] for r in m_list]
            rec_vals = [r["recall"] for r in m_list]
            mcc_vals = [r["mcc"] for r in m_list]
            roc_vals = [r["roc_auc"] for r in m_list]
            acc_vals = [r["accuracy"] for r in m_list]
            p10_vals = [r["prec_at_10"] for r in m_list]
            r10_vals = [r["rec_at_10"] for r in m_list]
            flag_vals = [r["flagged_pct"] for r in m_list]
            
            return {
                "Model": name,
                "PR-AUC (Primary)": f"{np.mean(pr_auc_vals):.4f} +/- {np.std(pr_auc_vals):.4f}",
                "F1": f"{np.mean(f1_vals):.4f} +/- {np.std(f1_vals):.4f}",
                "Precision": f"{np.mean(prec_vals):.4f} +/- {np.std(prec_vals):.4f}",
                "Recall": f"{np.mean(rec_vals):.4f} +/- {np.std(rec_vals):.4f}",
                "MCC": f"{np.mean(mcc_vals):.4f} +/- {np.std(mcc_vals):.4f}",
                "ROC-AUC": f"{np.mean(roc_vals):.4f} +/- {np.std(roc_vals):.4f}",
                "Accuracy (Misleading)": f"{np.mean(acc_vals):.4f} +/- {np.std(acc_vals):.4f}",
                "P@10%": f"{np.mean(p10_vals):.4f} +/- {np.std(p10_vals):.4f}",
                "R@10%": f"{np.mean(r10_vals):.4f} +/- {np.std(r10_vals):.4f}",
                "Flagged (%)": f"{np.mean(flag_vals):.1f}% +/- {np.std(flag_vals):.1f}%",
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
                "P@10%": f"{m['prec_at_10']:.4f}",
                "R@10%": f"{m['rec_at_10']:.4f}",
                "Flagged (%)": f"{m['flagged_pct']:.1f}%",
            }
            
    rows_primary = []
    rows_strict = []
    
    # Prevalence row
    rows_primary.append({
        "Model": "Prevalence (Class Baseline)",
        "PR-AUC (Primary)": f"{prev_prim:.4f}",
        "F1": f"{2*prev_prim/(1+prev_prim):.4f}",
        "Precision": f"{prev_prim:.4f}",
        "Recall": "1.0000",
        "MCC": "0.0000",
        "ROC-AUC": "0.5000",
        "Accuracy (Misleading)": f"{1.0 - prev_prim:.4f}",
        "P@10%": f"{prev_prim:.4f}",
        "R@10%": "0.1000",
        "Flagged (%)": "100.0%",
    })
    rows_strict.append({
        "Model": "Prevalence (Class Baseline)",
        "PR-AUC (Primary)": f"{prev_strict:.4f}",
        "F1": f"{2*prev_strict/(1+prev_strict):.4f}",
        "Precision": f"{prev_strict:.4f}",
        "Recall": "1.0000",
        "MCC": "0.0000",
        "ROC-AUC": "0.5000",
        "Accuracy (Misleading)": f"{1.0 - prev_strict:.4f}",
        "P@10%": f"{prev_strict:.4f}",
        "R@10%": "0.1000",
        "Flagged (%)": "100.0%",
    })
    
    # Baselines
    rows_primary.append(format_row("Predict All Licit", baselines["all_licit"]["metrics_primary"], is_gnn=False))
    rows_primary.append(format_row("Predict All Illicit", baselines["all_illicit"]["metrics_primary"], is_gnn=False))
    rows_primary.append(format_row("Random Baseline (Seeded)", baselines["random"]["metrics_primary"], is_gnn=False))
    rows_primary.append(format_row("Logistic Regression (Balanced)", baselines["lr"]["metrics_primary"], is_gnn=False))
    
    rows_strict.append(format_row("Predict All Licit", baselines["all_licit"]["metrics_strict"], is_gnn=False))
    rows_strict.append(format_row("Predict All Illicit", baselines["all_illicit"]["metrics_strict"], is_gnn=False))
    rows_strict.append(format_row("Random Baseline (Seeded)", baselines["random"]["metrics_strict"], is_gnn=False))
    rows_strict.append(format_row("Logistic Regression (Balanced)", baselines["lr"]["metrics_strict"], is_gnn=False))
    
    # GNNs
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
    
    print("\n" + "=" * 115)
    print("RESULTS TABLE 1: PRIMARY LABEL DEFINITION (Net Rating < 0)")
    print(f"NOTICE: {SMOKE_RUN_NOTICE}")
    print("=" * 115)
    print(df_primary.to_string(index=False))
    
    print("\n" + "=" * 115)
    print("RESULTS TABLE 2: STRICT SENSITIVITY CHECK (Net Rating < 0 AND Min Rating <= -5)")
    print(f"NOTICE: {SMOKE_RUN_NOTICE}")
    print("=" * 115)
    print(df_strict.to_string(index=False))
    
    # Plain language assessment
    lr_pr_auc = float(baselines["lr"]["metrics_primary"]["pr_auc"])
    c0_mean_pr = float(np.mean([r["metrics_primary"]["pr_auc"] for r in gnn_runs["C0"]]))
    c1_mean_pr = float(np.mean([r["metrics_primary"]["pr_auc"] for r in gnn_runs["C1"]]))
    c2_mean_pr = float(np.mean([r["metrics_primary"]["pr_auc"] for r in gnn_runs["C2"]]))
    best_gnn_pr = max(c0_mean_pr, c1_mean_pr, c2_mean_pr)
    
    print("\n" + "=" * 80)
    print("PLAIN COMPARISON TO LOGISTIC REGRESSION (NO TUNING TO MAKE GNN WIN):")
    if best_gnn_pr < lr_pr_auc:
        print(f"PLAIN FINDING: GraphSAGE DOES NOT beat Logistic Regression on this dataset.")
        print(f"  Logistic Regression PR-AUC: {lr_pr_auc:.4f}")
        print(f"  Best GraphSAGE Mean PR-AUC: {best_gnn_pr:.4f} (diff = {best_gnn_pr - lr_pr_auc:+.4f})")
    else:
        print(f"GraphSAGE Mean PR-AUC: {best_gnn_pr:.4f} vs Logistic Regression: {lr_pr_auc:.4f}")
    print("=" * 80)
    
    # Save artifacts to results/bitcoin_otc/
    df_primary.to_csv(out_dir / "summary_primary_labels.csv", index=False)
    df_strict.to_csv(out_dir / "summary_strict_labels.csv", index=False)
    
    manifest_smoke = {
        "disclaimer": SMOKE_RUN_NOTICE,
        "task": "node classification",
        "dataset": "bitcoin_otc",
        "prevalence_primary": round(prev_prim, 4),
        "prevalence_strict": round(prev_strict, 4),
        "seeds": [42, 123, 456],
        "max_epochs": 200,
        "patience": 10,
        "epochs_used": {
            cond: [r["epochs_used"] for r in gnn_runs[cond]] for cond in ["C0", "C1", "C2"]
        },
        "chosen_thresholds": {
            cond: [round(float(r["chosen_threshold"]), 4) for r in gnn_runs[cond]] for cond in ["C0", "C1", "C2"]
        },
        "logistic_regression_threshold": round(float(baselines["lr"]["chosen_threshold"]), 4),
        "random_baseline_threshold": round(float(baselines["random"]["chosen_threshold"]), 4),
        "total_runtime_seconds": round(total_time, 2),
        "gnn_beats_logistic_regression": bool(best_gnn_pr >= lr_pr_auc),
        "plain_finding": "GraphSAGE does not beat Logistic Regression on this dataset." if best_gnn_pr < lr_pr_auc else "GraphSAGE beats Logistic Regression on this dataset.",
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
        "lr_probs": baselines["lr"]["test_probs"],
        "all_licit_probs": baselines["all_licit"]["test_probs"],
        "all_illicit_probs": baselines["all_illicit"]["test_probs"],
        "random_probs": baselines["random"]["test_probs"],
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
