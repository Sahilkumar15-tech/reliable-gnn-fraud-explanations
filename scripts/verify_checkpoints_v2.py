import sys
from pathlib import Path
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import json
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, '.')
from src.models import GraphSAGEClassifier, get_loss_criterion
from src.train import evaluate_graphsage_graphs
from src.evaluate import compute_metrics
from src.config import GNN_CONFIG

def main():
    print("=" * 65)
    print("CHECKPOINT METRIC REPRODUCTION — Phase 0 Step 6")
    print("=" * 65)

    graphs_path = Path("data/processed/elliptic_temporal_graphs.pt")
    if not graphs_path.exists():
        print(f"ERROR: Processed graphs file not found at {graphs_path}")
        sys.exit(1)

    print("Loading processed temporal graphs...")
    graphs = torch.load(graphs_path, weights_only=False, map_location="cpu")
    print(f"Loaded {len(graphs)} graphs.")

    # Filter test graphs: timesteps 35 to 49
    test_graphs = []
    for g in graphs:
        ts = int(g.timestep.item()) if hasattr(g.timestep, 'item') else int(g.timestep)
        if 35 <= ts <= 49:
            test_graphs.append(g)
    print(f"Filtered {len(test_graphs)} test graphs (timesteps 35 to 49).")

    configs = [
        {
            "condition": "C0",
            "checkpoint": "models/checkpoints/graphsage_C0_seed42.pt",
            "threshold": 0.66,
            "recorded_f1": 0.6522,
            "recorded_roc_auc": 0.9083,
        },
        {
            "condition": "C1",
            "checkpoint": "models/checkpoints/graphsage_C1_seed42.pt",
            "threshold": 0.91,
            "recorded_f1": 0.6173,
            "recorded_roc_auc": 0.9065,
        },
        {
            "condition": "C2",
            "checkpoint": "models/checkpoints/graphsage_C2_seed42.pt",
            "threshold": 0.64,
            "recorded_f1": 0.6229,
            "recorded_roc_auc": 0.9082,
        },
    ]

    cfg = GNN_CONFIG
    all_passed = True
    results = []

    for item in configs:
        cond = item["condition"]
        ckpt_path = Path(item["checkpoint"])
        thresh = item["threshold"]
        rec_f1 = item["recorded_f1"]
        rec_auc = item["recorded_roc_auc"]

        print(f"\n--- Evaluating {cond} ---")
        if not ckpt_path.exists():
            print(f"FAIL ❌: Checkpoint {ckpt_path} missing!")
            all_passed = False
            continue

        model = GraphSAGEClassifier(
            in_channels=cfg["in_channels"],
            hidden_channels=cfg["hidden_channels"],
            out_channels=cfg["out_channels"],
            dropout=cfg.get("dropout", 0.3),
            aggr=cfg.get("aggregator", "mean")
        )
        ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        if cond == "C1":
            criterion = get_loss_criterion(cond, pos_weight=torch.tensor([7.634893]))
        else:
            criterion = get_loss_criterion(cond)
        eval_res = evaluate_graphsage_graphs(model, criterion, test_graphs)
        y_true = eval_res["y_true"]
        y_probs = eval_res["probs"]

        metrics = compute_metrics(y_true, y_probs, threshold=thresh)

        recomputed_f1 = metrics["f1"]
        recomputed_auc = metrics["roc_auc"]
        recomputed_prec = metrics["precision"]
        recomputed_rec = metrics["recall"]

        diff_f1 = abs(recomputed_f1 - rec_f1)
        diff_auc = abs(recomputed_auc - rec_auc)
        tol = 0.005

        f1_ok = diff_f1 <= tol
        auc_ok = diff_auc <= tol

        status_f1 = "MATCH ✅" if f1_ok else "MISMATCH ❌"
        status_auc = "MATCH ✅" if auc_ok else "MISMATCH ❌"

        if not (f1_ok and auc_ok):
            all_passed = False

        print(f"Total labeled test nodes evaluated: {len(y_true)} (pos: {int((y_true==1).sum())}, neg: {int((y_true==0).sum())})")
        print(f"Threshold: {thresh}")
        print(f"F1 Score:   Recorded={rec_f1:.4f} | Recomputed={recomputed_f1:.4f} | Diff={diff_f1:.4f} -> {status_f1}")
        print(f"ROC-AUC:    Recorded={rec_auc:.4f} | Recomputed={recomputed_auc:.4f} | Diff={diff_auc:.4f} -> {status_auc}")
        print(f"Precision:  {recomputed_prec:.4f} | Recall: {recomputed_rec:.4f} | PR-AUC: {metrics['pr_auc']:.4f} | MCC: {metrics['mcc']:.4f}")

        results.append({
            "condition": cond,
            "threshold": thresh,
            "recorded_f1": rec_f1,
            "recomputed_f1": round(recomputed_f1, 4),
            "diff_f1": round(diff_f1, 4),
            "status_f1": status_f1,
            "recorded_auc": rec_auc,
            "recomputed_auc": round(recomputed_auc, 4),
            "diff_auc": round(diff_auc, 4),
            "status_auc": status_auc,
            "recomputed_precision": round(recomputed_prec, 4),
            "recomputed_recall": round(recomputed_rec, 4),
            "recomputed_pr_auc": round(metrics["pr_auc"], 4),
            "recomputed_mcc": round(metrics["mcc"], 4),
        })

    print("\n" + "=" * 65)
    print(f"OVERALL CHECKPOINT REPRODUCTION: {'PASS ✅' if all_passed else 'FAIL ❌'}")
    print("=" * 65)

    df_res = pd.DataFrame(results)
    out_csv = Path("outputs/metrics/checkpoint_reproduction_v2.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"Saved reproduction table to {out_csv}")

if __name__ == "__main__":
    main()
