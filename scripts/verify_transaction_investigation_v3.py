"""Verify live C0/C1/C2 inference against verified v3 predictions.

Read-only verification; does not modify any source code or saved results.
"""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.transaction_investigation import infer_transaction, load_runtime_bundle


def main():
    print("=" * 70)
    print("STEP 1: INSPECT results/v3/predictions/*.npz ARTIFACTS")
    print("=" * 70)
    
    pred_dir = ROOT / "results/v3/predictions"
    conditions = ["C0", "C1", "C2"]
    predictions = {}
    
    for c in conditions:
        npz_path = pred_dir / f"{c}_all_seed42.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing v3 prediction file: {npz_path}")
        data = np.load(npz_path)
        predictions[c] = data
        keys = list(data.keys())
        shapes = {k: data[k].shape for k in keys}
        print(f"Condition {c}: {npz_path.name}")
        print(f"  Keys:   {keys}")
        print(f"  Shapes: {shapes}")
    
    print("\n" + "=" * 70)
    print("STEP 2: COMPARE LIVE INFERENCE WITH v3 PREDICTIONS (9 COMBINATIONS)")
    print("=" * 70)
    
    bundle = load_runtime_bundle("cpu")
    transaction_ids = [6245395, 199945135, 69016047]
    differences = []
    
    for tx_id in transaction_ids:
        live = infer_transaction(bundle, tx_id)
        label_name = live["label_name"]
        print(f"\n--- Transaction {tx_id} (True Label: {label_name}) ---")
        
        for condition in conditions:
            data = predictions[condition]
            indices = np.where(data["tx_id"] == tx_id)[0]
            if len(indices) == 0:
                raise ValueError(f"Tx {tx_id} not found in {condition} predictions.")
            idx = indices[0]
            
            saved_prob = float(data["prob"][idx])
            live_prob = float(live["predictions"][condition]["probability"])
            thresh = float(live["predictions"][condition]["threshold"])
            diff = abs(live_prob - saved_prob)
            differences.append(diff)
            
            live_pred = int(live_prob >= thresh)
            saved_pred = int(saved_prob >= thresh)
            flipped = (live_pred != saved_pred)
            
            print(f"  {condition}: live={live_prob:.8f}, v3_saved={saved_prob:.8f}, abs_diff={diff:.8e}, thresh={thresh:.4f} | live_pred={live_pred}, saved_pred={saved_pred}, flipped={flipped}")
    
    max_diff = max(differences)
    print("\n" + "=" * 70)
    print(f"MAXIMUM ABSOLUTE DIFFERENCE ACROSS ALL 9 COMBINATIONS: {max_diff:.8e}")
    match = bool(max_diff <= 1e-6)
    print(f"MATCH (within 1e-6 tolerance): {match}")
    print("=" * 70)
    
    if not match:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
