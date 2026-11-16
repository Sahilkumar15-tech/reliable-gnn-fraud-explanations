"""
Training Module for GraphSAGE and Tabular Baselines.
Supports controlled conditions C0, C1, and C2 across multiple random seeds with checkpointing.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import os
from pathlib import Path

from src.models import (
    GraphSAGEClassifier,
    get_loss_criterion,
    get_random_forest_baseline,
    get_logistic_regression_baseline,
    get_mlp_baseline
)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def set_all_seeds(seed: int = 42) -> None:
    """
    Enforce deterministic execution across Python, NumPy, and PyTorch.
    """
    import random
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False



def train_tabular_baseline(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
    **kwargs
) -> Any:
    """
    Fit tabular baseline model (rf, lr, mlp).
    """
    name = model_name.lower()
    if name in ["rf", "random_forest"]:
        model = get_random_forest_baseline(random_state=random_state, **kwargs)
    elif name in ["lr", "logistic_regression"]:
        model = get_logistic_regression_baseline(random_state=random_state, **kwargs)
    elif name in ["mlp", "neural_net"]:
        model = get_mlp_baseline(random_state=random_state, **kwargs)
    else:
        raise ValueError(f"Unknown baseline: {model_name}")
        
    model.fit(X_train, y_train)
    return model


def train_graphsage_step(
    model: Any,
    optimizer: Any,
    criterion: Any,
    data: Any,
    device: Optional[Any] = None
) -> float:
    """
    Perform single forward-backward optimization step for a time step graph.
    Unknown nodes (y = -1) are kept in the graph purely for neighborhood aggregation,
    while loss is calculated strictly on labeled nodes (y in {0, 1}).
    """
    if not TORCH_AVAILABLE:
        return 0.0
        
    model.train()
    optimizer.zero_grad()
    
    if device is not None:
        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        labeled = data.labeled_mask.to(device)
        y = data.y.to(device)
    else:
        x = data.x
        edge_index = data.edge_index
        labeled = data.labeled_mask
        y = data.y

    if labeled.sum() == 0:
        return 0.0

    # Forward pass returning raw logits
    logits = model(x, edge_index)
    loss = criterion(logits[labeled].view(-1), y[labeled].float().view(-1))
    loss.backward()
    optimizer.step()
    
    return float(loss.item())


def train_graphsage_epoch(
    model: Any,
    optimizer: Any,
    criterion: Any,
    train_graphs: List[Any],
    device: Optional[Any] = None
) -> float:
    """
    Train model across all time step graphs in the training split.
    """
    total_loss = 0.0
    valid_steps = 0
    
    for graph in train_graphs:
        if graph is not None:
            loss = train_graphsage_step(model, optimizer, criterion, graph, device=device)
            total_loss += loss
            valid_steps += 1
            
    return total_loss / valid_steps if valid_steps > 0 else 0.0


def evaluate_graphsage_graphs(
    model: Any,
    criterion: Any,
    graphs: List[Any],
    device: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Evaluate GraphSAGE across a list of temporal graphs.
    Returns pooled loss, probabilities, true labels, global node indices, tx_ids, and timesteps.
    """
    if not TORCH_AVAILABLE:
        return {}

    model.eval()
    all_losses = []
    all_probs = []
    all_y = []
    all_global_idx = []
    all_tx_id = []
    all_timesteps = []
    
    with torch.no_grad():
        for g in graphs:
            if g is None:
                continue
            if device is not None:
                x = g.x.to(device)
                edge_index = g.edge_index.to(device)
                labeled = g.labeled_mask.to(device)
                y = g.y.to(device)
                tx_id = g.tx_id.to(device)
                global_idx = g.global_node_index.to(device)
            else:
                x = g.x
                edge_index = g.edge_index
                labeled = g.labeled_mask
                y = g.y
                tx_id = g.tx_id
                global_idx = g.global_node_index
                
            logits = model(x, edge_index)
            if labeled.sum() > 0:
                loss = criterion(logits[labeled].view(-1), y[labeled].float().view(-1))
                all_losses.append(loss.item())
                probs = torch.sigmoid(logits[labeled].view(-1))
                all_probs.append(probs.cpu().numpy())
                all_y.append(y[labeled].cpu().numpy())
                all_global_idx.append(global_idx[labeled].cpu().numpy())
                all_tx_id.append(tx_id[labeled].cpu().numpy())
                all_timesteps.append(np.full(int(labeled.sum().item()), g.timestep, dtype=np.int64))

    pooled_loss = float(np.mean(all_losses)) if all_losses else 0.0
    pooled_probs = np.concatenate(all_probs) if all_probs else np.array([])
    pooled_y = np.concatenate(all_y) if all_y else np.array([])
    pooled_global_idx = np.concatenate(all_global_idx) if all_global_idx else np.array([])
    pooled_tx_id = np.concatenate(all_tx_id) if all_tx_id else np.array([])
    pooled_timesteps = np.concatenate(all_timesteps) if all_timesteps else np.array([])
    
    return {
        "loss": pooled_loss,
        "probs": pooled_probs,
        "y_true": pooled_y,
        "global_indices": pooled_global_idx,
        "tx_ids": pooled_tx_id,
        "timesteps": pooled_timesteps
    }


def save_checkpoint(
    model: Any,
    save_path: Path,
    epoch: int = 0,
    optimizer: Optional[Any] = None,
    metrics: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    condition: str = "C0",
    selected_threshold: Optional[float] = None,
    train_timesteps: Optional[List[int]] = None,
    validation_timesteps: Optional[List[int]] = None,
    test_timesteps: Optional[List[int]] = None,
    package_versions: Optional[Dict[str, str]] = None,
    positive_count: Optional[int] = None,
    negative_count: Optional[int] = None,
    pos_weight: Optional[float] = None,
    metadata_path: Optional[Path] = None,
    validation_metrics: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save trained model checkpoint to disk with comprehensive metadata.
    """
    from datetime import datetime, timezone
    import json
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if TORCH_AVAILABLE and isinstance(model, torch.nn.Module):
        timestamp_str = datetime.now(timezone.utc).isoformat()
        payload = {
            "epoch": epoch,
            "best_validation_epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "metrics": metrics or {},
            "validation_metrics": validation_metrics or {},
            "model_config": config or {},
            "config": config or {},
            "random_seed": seed,
            "seed": seed,
            "condition_name": condition,
            "condition": condition,
            "selected_threshold": selected_threshold,
            "train_timestep_range": train_timesteps or list(range(1, 35)),
            "validation_timestep_range": validation_timesteps or list(range(32, 35)),
            "test_timestep_range": test_timesteps or list(range(35, 50)),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "pos_weight": float(pos_weight) if pos_weight is not None else None,
            "package_versions": package_versions or {},
            "creation_timestamp": timestamp_str
        }
        torch.save(payload, save_path)

        if metadata_path is not None:
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            meta_dict = {
                "condition": condition,
                "seed": seed,
                "model_architecture": config or {},
                "train_timestep_range": train_timesteps or list(range(1, 35)),
                "validation_timestep_range": validation_timesteps or list(range(32, 35)),
                "test_timestep_range": test_timesteps or list(range(35, 50)),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "calculated_pos_weight": float(pos_weight) if pos_weight is not None else None,
                "best_epoch": epoch,
                "selected_threshold": selected_threshold,
                "validation_metrics": validation_metrics or {},
                "package_versions": package_versions or {},
                "creation_timestamp": timestamp_str
            }
            with open(metadata_path, "w", encoding="utf-8") as mf:
                json.dump(meta_dict, mf, indent=2)
    else:
        # Save as joblib for sklearn models
        import joblib
        joblib.dump(model, save_path)


def train_and_evaluate_baselines(
    df_labeled: Any,
    models_to_train: Optional[Dict[str, Dict[str, Any]]] = None,
    save_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Comprehensive pipeline for training and evaluating feature-based baseline models:
      1. Rolling temporal validation (Folds 1, 2, 3) for threshold tuning and model selection.
      2. Strictly fit preprocessing (StandardScaler) on training portions only.
      3. Fit models on the full development period (steps 1–34).
      4. Save trained models to models/baselines/ using joblib.
      5. Evaluate on the untouched final test split (steps 35–49).
      6. Return structured DataFrames for metrics, validation results, and test predictions.
    """
    import time
    import joblib
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from src.evaluate import compute_metrics, optimize_threshold
    from src.preprocessing import (
        DEFAULT_TRAIN_STEPS,
        DEFAULT_TEST_STEPS,
        extract_tabular_arrays,
        prepare_temporal_arrays,
        ROLLING_FOLDS
    )
    from src.config import BASELINES_MODELS_DIR

    out_models_dir = save_dir or BASELINES_MODELS_DIR
    out_models_dir.mkdir(parents=True, exist_ok=True)

    if models_to_train is None:
        models_to_train = {
            "logistic_unweighted": {
                "display_name": "Logistic Regression (Unweighted)",
                "model_type": "lr",
                "class_weight": None,
                "scale_features": True,
                "joblib_name": "logistic_unweighted.joblib"
            },
            "logistic_balanced": {
                "display_name": "Logistic Regression (Balanced)",
                "model_type": "lr",
                "class_weight": "balanced",
                "scale_features": True,
                "joblib_name": "logistic_balanced.joblib"
            },
            "random_forest_unweighted": {
                "display_name": "Random Forest (Unweighted)",
                "model_type": "rf",
                "class_weight": None,
                "scale_features": False,
                "joblib_name": "random_forest_unweighted.joblib"
            },
            "random_forest_balanced": {
                "display_name": "Random Forest (Balanced)",
                "model_type": "rf",
                "class_weight": "balanced",
                "scale_features": False,
                "joblib_name": "random_forest_balanced.joblib"
            }
        }

    train_df = df_labeled[df_labeled["timestep"].isin(DEFAULT_TRAIN_STEPS)].reset_index(drop=True)
    test_df = df_labeled[df_labeled["timestep"].isin(DEFAULT_TEST_STEPS)].reset_index(drop=True)

    feat_cols = [c for c in df_labeled.columns if c.startswith("feat_")]
    X_train_raw = train_df[feat_cols].values.astype(np.float32)
    y_train = train_df["label"].values.astype(np.int64)
    ids_train = train_df["txId"].values

    X_test_raw = test_df[feat_cols].values.astype(np.float32)
    y_test = test_df["label"].values.astype(np.int64)
    ids_test = test_df["txId"].values
    ts_test = test_df["timestep"].values

    # Pre-fit standard scaler strictly on development data (steps 1-34)
    dev_scaler = StandardScaler()
    X_train_scaled = dev_scaler.fit_transform(X_train_raw)
    X_test_scaled = dev_scaler.transform(X_test_raw)

    validation_records = []
    test_records = []
    trained_models = {}

    predictions_df = pd.DataFrame({
        "txId": ids_test,
        "timestep": ts_test,
        "true_label": y_test
    })

    for model_key, cfg in models_to_train.items():
        m_type = cfg["model_type"]
        c_weight = cfg["class_weight"]
        scale = cfg["scale_features"]
        disp_name = cfg["display_name"]

        # ----------------------------------------------------
        # Phase 1: Rolling Temporal Cross-Validation (Folds 1-3)
        # ----------------------------------------------------
        fold_val_preds_list = []
        fold_val_trues_list = []

        for fold in ROLLING_FOLDS:
            f_train_df = train_df[train_df["timestep"].isin(fold["train"])].reset_index(drop=True)
            f_val_df = train_df[train_df["timestep"].isin(fold["val"])].reset_index(drop=True)

            X_ftrain = f_train_df[feat_cols].values.astype(np.float32)
            y_ftrain = f_train_df["label"].values.astype(np.int64)
            X_fval = f_val_df[feat_cols].values.astype(np.float32)
            y_fval = f_val_df["label"].values.astype(np.int64)

            # Fit scaler strictly on fold train data
            if scale:
                fold_scaler = StandardScaler()
                X_ftrain = fold_scaler.fit_transform(X_ftrain)
                X_fval = fold_scaler.transform(X_fval)

            # Train fold model
            fold_model = train_tabular_baseline(
                model_name=m_type,
                X_train=X_ftrain,
                y_train=y_ftrain,
                class_weight=c_weight,
                random_state=42
            )

            # Predict probabilities on validation fold
            val_probs = fold_model.predict_proba(X_fval)[:, 1]
            fold_val_preds_list.append(val_probs)
            fold_val_trues_list.append(y_fval)

            # Fold-level default threshold metrics
            fold_m_05 = compute_metrics(y_fval, val_probs, threshold=0.5)
            # Fold-level optimal threshold
            f_best_th, f_best_f1 = optimize_threshold(y_fval, val_probs, metric="f1")
            fold_m_opt = compute_metrics(y_fval, val_probs, threshold=f_best_th)

            validation_records.append({
                "model_key": model_key,
                "model_name": disp_name,
                "fold": fold["name"],
                "train_steps": f"{min(fold['train'])}-{max(fold['train'])}",
                "val_steps": f"{min(fold['val'])}-{max(fold['val'])}",
                "train_samples": len(y_ftrain),
                "val_samples": len(y_fval),
                "val_illicit_samples": int(y_fval.sum()),
                "val_f1_th05": fold_m_05["f1"],
                "val_prec_th05": fold_m_05["precision"],
                "val_rec_th05": fold_m_05["recall"],
                "val_pr_auc": fold_m_05["pr_auc"],
                "val_roc_auc": fold_m_05["roc_auc"],
                "val_best_threshold": f_best_th,
                "val_best_f1": f_best_f1,
                "val_best_prec": fold_m_opt["precision"],
                "val_best_rec": fold_m_opt["recall"]
            })

        # Out-of-fold pooled validation predictions (Time Steps 25-34)
        oof_probs = np.concatenate(fold_val_preds_list)
        oof_trues = np.concatenate(fold_val_trues_list)
        optimal_th, oof_best_f1 = optimize_threshold(oof_trues, oof_probs, metric="f1")

        # ----------------------------------------------------
        # Phase 2: Retrain Model on Full Development Period (1-34)
        # ----------------------------------------------------
        X_tr = X_train_scaled if scale else X_train_raw
        X_te = X_test_scaled if scale else X_test_raw

        t_start_train = time.time()
        final_model = train_tabular_baseline(
            model_name=m_type,
            X_train=X_tr,
            y_train=y_train,
            class_weight=c_weight,
            random_state=42
        )
        train_runtime = time.time() - t_start_train

        # ----------------------------------------------------
        # Phase 3: Inference on Untouched Test Set (35-49)
        # ----------------------------------------------------
        t_start_infer = time.time()
        test_probs = final_model.predict_proba(X_te)[:, 1]
        inference_runtime = time.time() - t_start_infer

        # Save model artifact
        save_path = out_models_dir / cfg["joblib_name"]
        joblib.dump(final_model, save_path)
        trained_models[model_key] = final_model

        # Also save scaler if scaled
        if scale:
            joblib.dump(dev_scaler, out_models_dir / f"{model_key}_scaler.joblib")

        # Compute metrics at default threshold 0.5
        m_def = compute_metrics(y_test, test_probs, threshold=0.5)

        # Compute metrics at validation-tuned threshold
        m_tuned = compute_metrics(y_test, test_probs, threshold=optimal_th)

        # Store predictions in predictions_df
        predictions_df[f"{model_key}_prob"] = test_probs
        predictions_df[f"{model_key}_pred_th05"] = (test_probs >= 0.5).astype(int)
        predictions_df[f"{model_key}_pred_tuned"] = (test_probs >= optimal_th).astype(int)

        test_records.append({
            "model_key": model_key,
            "model_name": disp_name,
            "val_tuned_threshold": round(float(optimal_th), 4),
            # Tuned threshold test metrics
            "test_precision_tuned": round(float(m_tuned["precision"]), 4),
            "test_recall_tuned": round(float(m_tuned["recall"]), 4),
            "test_f1_tuned": round(float(m_tuned["f1"]), 4),
            "test_mcc_tuned": round(float(m_tuned["mcc"]), 4),
            "test_balanced_acc_tuned": round(float(m_tuned["balanced_accuracy"]), 4),
            "tp_tuned": int(m_tuned["tp"]),
            "fp_tuned": int(m_tuned["fp"]),
            "fn_tuned": int(m_tuned["fn"]),
            "tn_tuned": int(m_tuned["tn"]),
            # Threshold 0.5 test metrics (for standard reference)
            "test_precision_th05": round(float(m_def["precision"]), 4),
            "test_recall_th05": round(float(m_def["recall"]), 4),
            "test_f1_th05": round(float(m_def["f1"]), 4),
            "test_mcc_th05": round(float(m_def["mcc"]), 4),
            "test_balanced_acc_th05": round(float(m_def["balanced_accuracy"]), 4),
            "tp_th05": int(m_def["tp"]),
            "fp_th05": int(m_def["fp"]),
            "fn_th05": int(m_def["fn"]),
            "tn_th05": int(m_def["tn"]),
            # Global curve metrics (independent of threshold)
            "test_pr_auc": round(float(m_tuned["pr_auc"]), 4),
            "test_roc_auc": round(float(m_tuned["roc_auc"]), 4),
            # Runtimes
            "train_runtime_seconds": round(float(train_runtime), 4),
            "inference_runtime_seconds": round(float(inference_runtime), 4),
            "test_samples": len(y_test),
            "test_illicit_samples": int(y_test.sum())
        })

    validation_df = pd.DataFrame(validation_records)
    results_df = pd.DataFrame(test_records)

    return {
        "validation_df": validation_df,
        "results_df": results_df,
        "predictions_df": predictions_df,
        "trained_models": trained_models,
        "scaler": dev_scaler
    }

