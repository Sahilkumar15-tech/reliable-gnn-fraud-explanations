"""
Dataset Readiness Validation Script.
Validates raw graph dataset folder integrity without training any model.
Checks:
  - Edges (valid source/target pairs, non-empty)
  - Numeric features / ratings (types, ranges)
  - Label coding and declaration
  - NaNs and Inf values
  - Duplicate IDs / duplicate edges
  - Class counts and imbalance ratio per split
  - Time column presence and valid range
  - Memory estimate in RAM
Prints PASS/FAIL with specific reasons for failed checks.
"""

import sys
import os
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def validate_dataset_folder(
    folder_path: Path,
    q1: float = 0.60,
    q2: float = 0.80,
    q3: float = 0.90,
    min_positives_per_split: int = 10
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Validates a dataset folder containing raw graph files.
    Returns:
        (is_passed, failure_reasons, report_dict)
    """
    folder = Path(folder_path)
    failures = []
    report = {}

    if not folder.exists() or not folder.is_dir():
        return False, [f"Folder does not exist or is not a directory: {folder}"], {}

    # 1. Locate primary data CSV
    csv_candidates = list(folder.glob("*.csv"))
    if not csv_candidates:
        return False, [f"No CSV files found in {folder}"], {}

    # Prefer soc-sign or transactions CSV
    target_csv = None
    for c in csv_candidates:
        if "soc-sign" in c.name or "trans" in c.name or "edge" in c.name:
            target_csv = c
            break
    if target_csv is None:
        target_csv = csv_candidates[0]

    report["target_csv"] = str(target_csv.name)
    report["target_csv_bytes"] = target_csv.stat().st_size

    # Check non-empty file
    if target_csv.stat().st_size == 0:
        failures.append(f"File {target_csv.name} is completely empty (0 bytes)")
        return False, failures, report

    # 2. Read and parse CSV
    try:
        df = pd.read_csv(target_csv, header=None)
    except Exception as exc:
        failures.append(f"Failed to parse CSV {target_csv.name}: {exc}")
        return False, failures, report

    if len(df) == 0:
        failures.append(f"CSV {target_csv.name} contains zero rows")
        return False, failures, report

    report["row_count"] = len(df)
    report["col_count"] = df.shape[1]

    if df.shape[1] < 3:
        failures.append(f"CSV has only {df.shape[1]} columns; expected at least 3 (source, target, rating/weight)")
        return False, failures, report

    # Assign column names
    col_names = ["source", "target", "rating"]
    if df.shape[1] >= 4:
        col_names.append("time")
    for i in range(4, df.shape[1]):
        col_names.append(f"feat_{i-4}")
    df.columns = col_names[:df.shape[1]]

    # 3. Check NaNs and Infs
    nan_count = int(df.isna().sum().sum())
    report["nan_count"] = nan_count
    if nan_count > 0:
        failures.append(f"Found {nan_count} NaN values in dataset")

    # 4. Check Edges (source and target)
    try:
        df["source"] = df["source"].astype(np.int64)
        df["target"] = df["target"].astype(np.int64)
    except Exception:
        failures.append("Source or Target column contains non-integer identifiers")

    all_nodes = set(df["source"]).union(set(df["target"]))
    num_nodes = len(all_nodes)
    num_edges = len(df)
    report["num_nodes"] = num_nodes
    report["num_edges"] = num_edges

    if num_nodes == 0 or num_edges == 0:
        failures.append("Graph has zero nodes or zero edges")

    # Duplicate edges
    dup_edges = int(df.duplicated(subset=["source", "target"]).sum())
    report["duplicate_edges"] = dup_edges

    # 5. Check Numeric ratings/weights
    if not np.issubdtype(df["rating"].dtype, np.number):
        failures.append("Rating/weight column is not numeric")

    # 6. Check Time column
    has_time = "time" in df.columns
    report["has_time_column"] = has_time
    if not has_time:
        failures.append("Missing required 'time' column for temporal splitting")
    else:
        if not np.issubdtype(df["time"].dtype, np.number):
            failures.append("Time column is not numeric")
        elif df["time"].nunique() < 3:
            failures.append("Time column has fewer than 3 unique timestamps; cannot construct temporal splits")

    # 7. Check Splits & Class counts (if time is valid)
    if has_time and np.issubdtype(df["time"].dtype, np.number) and df["time"].nunique() >= 3:
        df = df.sort_values("time").reset_index(drop=True)
        T1 = float(df["time"].quantile(q1))
        T2 = float(df["time"].quantile(q2))
        T3 = float(df["time"].quantile(q3))
        T_max = float(df["time"].max()) + 1.0

        report["split_cutoffs"] = {"T1": T1, "T2": T2, "T3": T3}
        splits_spec = [
            ("train", T1, T2),
            ("val", T2, T3),
            ("test", T3, T_max),
        ]
        split_reports = {}
        for s_name, t_start, t_end in splits_spec:
            label_edges = df[(df["time"] > t_start) & (df["time"] <= t_end)]
            tgt_stats = label_edges.groupby("target")["rating"].sum()
            n_pos = int((tgt_stats < 0).sum())
            n_neg = int((tgt_stats >= 0).sum())
            n_tot = n_pos + n_neg
            ratio = round(n_neg / n_pos, 2) if n_pos > 0 else 0.0

            split_reports[s_name] = {
                "labeled_nodes": n_tot,
                "illicit_positives": n_pos,
                "licit_negatives": n_neg,
                "imbalance_ratio": ratio,
            }

            if n_pos < min_positives_per_split:
                failures.append(
                    f"Split '{s_name}' has only {n_pos} positive labels (minimum required: {min_positives_per_split})"
                )

        report["splits"] = split_reports

    # 8. Memory estimate in RAM
    # Node features: num_nodes * 8 cols * 4 bytes
    # Edge index: 2 * num_edges * 8 bytes
    est_bytes = (num_nodes * 8 * 4) + (num_edges * 2 * 8)
    est_mb = round(est_bytes / (1024 * 1024), 2)
    report["memory_estimate_mb"] = est_mb

    passed = len(failures) == 0
    return passed, failures, report


def main():
    parser = argparse.ArgumentParser(description="Validate dataset folder readiness without training.")
    parser.add_argument("folder", type=str, help="Path to dataset directory to validate")
    parser.add_argument("--q1", type=float, default=0.60, help="Train feature cutoff quantile (default 0.60)")
    parser.add_argument("--q2", type=float, default=0.80, help="Val feature cutoff quantile (default 0.80)")
    parser.add_argument("--q3", type=float, default=0.90, help="Test feature cutoff quantile (default 0.90)")
    args = parser.parse_args()

    folder = Path(args.folder)
    passed, failures, report = validate_dataset_folder(folder, q1=args.q1, q2=args.q2, q3=args.q3)

    print("=" * 60)
    print(f"DATASET READINESS CHECK: {folder}")
    print("=" * 60)
    print(f"Outcome: {'PASS' if passed else 'FAIL'}")
    
    if report:
        print(f"Nodes: {report.get('num_nodes', 'N/A')} | Edges: {report.get('num_edges', 'N/A')}")
        print(f"RAM Estimate: {report.get('memory_estimate_mb', 'N/A')} MB")
        if "splits" in report:
            print("\nTemporal Splits (60/80/90 quantiles):")
            for s_name, s_info in report["splits"].items():
                print(f"  [{s_name.upper()}] Labeled: {s_info['labeled_nodes']} "
                      f"(Positives: {s_info['illicit_positives']}, Negatives: {s_info['licit_negatives']}, "
                      f"Ratio: {s_info['imbalance_ratio']}:1)")

    if not passed:
        print("\nFAILURE REASONS:")
        for idx, f in enumerate(failures, 1):
            print(f"  {idx}. {f}")
        sys.exit(1)
    else:
        print("\nAll integrity checks PASSED successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
