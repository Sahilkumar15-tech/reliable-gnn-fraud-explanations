"""
Data Preprocessing & Splitting Module.
Implements label mapping, strict temporal train/test split, and rolling cross-validation folds.
"""

from typing import Dict, List, Tuple, Generator, Any, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

LABEL_MAPPING = {
    "1": 1,        # Illicit
    "2": 0,        # Licit
    "unknown": -1  # Unlabelled
}

DEFAULT_TRAIN_STEPS = list(range(1, 35))   # Time steps 1–34
DEFAULT_TEST_STEPS = list(range(35, 50))   # Time steps 35–49

ROLLING_FOLDS = [
    {"name": "Fold 1", "train": list(range(1, 25)), "val": list(range(25, 29))},
    {"name": "Fold 2", "train": list(range(1, 29)), "val": list(range(29, 32))},
    {"name": "Fold 3", "train": list(range(1, 32)), "val": list(range(32, 35))},
]


def encode_labels(classes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode class strings into integers:
      '1' -> 1 (Illicit)
      '2' -> 0 (Licit)
      'unknown' -> -1 (Unlabelled)
    """
    df = classes_df.copy()
    df["label"] = df["class"].map(LABEL_MAPPING).fillna(-1).astype(int)
    return df


def merge_features_and_labels(
    features_df: pd.DataFrame,
    classes_df: pd.DataFrame,
    drop_unlabelled: bool = True
) -> pd.DataFrame:
    """
    Join transaction features with encoded class labels.
    """
    if "label" not in classes_df.columns:
        classes_df = encode_labels(classes_df)
        
    merged = pd.merge(features_df, classes_df[["txId", "label"]], on="txId", how="inner")
    if drop_unlabelled:
        merged = merged[merged["label"] != -1].reset_index(drop=True)
    return merged


def temporal_train_test_split(
    df: pd.DataFrame,
    train_steps: List[int] = DEFAULT_TRAIN_STEPS,
    test_steps: List[int] = DEFAULT_TEST_STEPS
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Partition transactions strictly by time step to prevent future-to-past data leakage.
    """
    train_df = df[df["timestep"].isin(train_steps)].reset_index(drop=True)
    test_df = df[df["timestep"].isin(test_steps)].reset_index(drop=True)
    return train_df, test_df


from pathlib import Path
from src.config import (
    CLASSES_CSV,
    FEATURES_CSV,
    PROCESSED_LABELED_FEATURES_PARQUET,
    DATA_PROCESSED_DIR
)


def load_or_create_labeled_dataset(
    classes_path: Optional[Path] = None,
    features_path: Optional[Path] = None,
    parquet_path: Optional[Path] = None,
    chunksize: int = 50000
) -> pd.DataFrame:
    """
    Load or create the labeled Elliptic dataset.
    Memory-efficient: uses chunked reading so the entire 690 MB features file is never loaded at once.
    Extracts the 165 model features, keeps timestep separate, and filters out unlabelled ('unknown') nodes.
    Caches the resulting 46,564 labeled transactions to data/processed/ for fast subsequent loads.
    """
    out_parquet = parquet_path or PROCESSED_LABELED_FEATURES_PARQUET
    if out_parquet.exists():
        return pd.read_parquet(out_parquet)

    cls_path = classes_path or CLASSES_CSV
    feat_path = features_path or FEATURES_CSV

    classes_df = pd.read_csv(cls_path)
    classes_df = encode_labels(classes_df)
    labeled_classes = classes_df[classes_df["label"] != -1].copy()
    labeled_id_set = set(labeled_classes["txId"].values)

    chunks = []
    for chunk in pd.read_csv(feat_path, header=None, chunksize=chunksize):
        filtered_chunk = chunk[chunk[0].isin(labeled_id_set)]
        if not filtered_chunk.empty:
            chunks.append(filtered_chunk)

    features_labeled = pd.concat(chunks, ignore_index=True)
    col_names = ["txId", "timestep"] + [f"feat_{i}" for i in range(165)]
    features_labeled.columns = col_names

    merged = pd.merge(features_labeled, labeled_classes[["txId", "label"]], on="txId", how="inner")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_parquet, index=False)
    return merged


def extract_tabular_arrays(
    df: pd.DataFrame,
    scale_features: bool = False,
    scaler: Optional[StandardScaler] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract feature matrix X, binary targets y, and transaction IDs.
    Optionally standardizes features using z-score normalization.
    If an existing scaler is provided, applies scaler.transform(X) to prevent data leakage.
    """
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    X = df[feat_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.int64) if "label" in df.columns else np.zeros(len(df), dtype=np.int64)
    tx_ids = df["txId"].values
    
    if scaler is not None:
        X = scaler.transform(X)
    elif scale_features:
        fit_scaler = StandardScaler()
        X = fit_scaler.fit_transform(X)
        
    return X, y, tx_ids


def prepare_temporal_arrays(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scale_features: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[StandardScaler]]:
    """
    Extract arrays for train and test splits, fitting the scaler strictly on train_df.
    Returns: (X_train, y_train, ids_train, X_test, y_test, ids_test, scaler)
    """
    X_train, y_train, ids_train = extract_tabular_arrays(train_df, scale_features=False)
    X_test, y_test, ids_test = extract_tabular_arrays(test_df, scale_features=False)

    scaler = None
    if scale_features:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, y_train, ids_train, X_test, y_test, ids_test, scaler


def get_rolling_validation_splits(
    df: pd.DataFrame,
    scale_features: bool = True
) -> Generator[Dict[str, Any], None, None]:
    """
    Yield rolling temporal folds for hyperparameter tuning & threshold selection.
    Scalers are strictly fit on the fold's training set to prevent leakage.
    """
    for fold in ROLLING_FOLDS:
        train_df = df[df["timestep"].isin(fold["train"])].reset_index(drop=True)
        val_df = df[df["timestep"].isin(fold["val"])].reset_index(drop=True)
        
        X_train, y_train, ids_train = extract_tabular_arrays(train_df, scale_features=False)
        X_val, y_val, ids_val = extract_tabular_arrays(val_df, scale_features=False)

        scaler = None
        if scale_features:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)
        
        yield {
            "name": fold["name"],
            "train_steps": fold["train"],
            "val_steps": fold["val"],
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "ids_train": ids_train,
            "ids_val": ids_val,
            "scaler": scaler
        }

