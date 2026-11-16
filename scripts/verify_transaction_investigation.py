"""Verify live C0/C1 inference against the saved labelled test predictions."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.transaction_investigation import infer_transaction, load_runtime_bundle


def main():
    bundle = load_runtime_bundle("cpu")
    checks = {
        "C0": pd.read_csv(
            ROOT / "outputs/metrics/graphsage_C0_seed42_predictions.csv"
        ),
        "C1": pd.read_csv(
            ROOT / "outputs/metrics/graphsage_C1_seed42_predictions.csv"
        ),
    }
    transaction_ids = [6245395, 199945135, 69016047]
    errors = []
    for tx_id in transaction_ids:
        live = infer_transaction(bundle, tx_id)
        for condition, frame in checks.items():
            saved = float(
                frame.loc[frame["txId"].astype(int) == tx_id, "probability"].iloc[0]
            )
            actual = float(live["predictions"][condition]["probability"])
            difference = abs(saved - actual)
            print(
                f"{tx_id} {condition}: live={actual:.8f}, "
                f"saved={saved:.8f}, abs_diff={difference:.8f}"
            )
            if difference > 1.1e-6:
                errors.append(
                    f"{tx_id} {condition} live/saved probability mismatch: {difference}"
                )
    print(
        "TRANSACTION INVESTIGATION VERIFICATION:",
        "PASS" if not errors else "FAIL",
    )
    for error in errors:
        print("ERROR:", error)
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
