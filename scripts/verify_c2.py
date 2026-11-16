import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd, numpy as np
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

print("\n" + "="*55)
print("TASK 2: C2 VERIFICATION")
print("="*55)

# File checks
files = {
    'C2 Checkpoint':       'models/checkpoints/graphsage_C2_seed42.pt',
    'C2 Training Log':     'outputs/logs/graphsage_C2_seed42_training.csv',
    'C2 Results CSV':      'outputs/metrics/graphsage_C2_seed42_results.csv',
    'C2 Predictions CSV':  'outputs/metrics/graphsage_C2_seed42_predictions.csv',
}
all_exist = True
for name, f in files.items():
    p = Path(f)
    ok = p.exists() and p.stat().st_size > 0
    print(f'{name}: {"EXISTS ✅" if ok else "MISSING ❌"} ({p.stat().st_size/1024:.1f} KB)' if p.exists() else f'{name}: MISSING ❌')
    if not ok: all_exist = False

# Prediction integrity
pred_df = pd.read_csv('outputs/metrics/graphsage_C2_seed42_predictions.csv')
res_df  = pd.read_csv('outputs/metrics/graphsage_C2_seed42_results.csv')
print(f'\nRows: {len(pred_df)} → {"PASS ✅" if len(pred_df)==16670 else "WARN ⚠️ (expected 16670, check if txId col present)"}')
print(f'NaN count: {pred_df.isna().sum().sum()} → {"PASS ✅" if pred_df.isna().sum().sum()==0 else "FAIL ❌"}')
print(f'Duplicate txIds: {pred_df["txId"].duplicated().sum()} → {"PASS ✅" if pred_df["txId"].duplicated().sum()==0 else "FAIL ❌"}')
probs = pred_df['probability'].values
print(f'Probs in [0,1]: {"✅" if (probs>=0).all() and (probs<=1).all() else "❌"}')

# Metric recompute
threshold = float(res_df.iloc[0]['selected_threshold'])
y_true = pred_df['true_label'].values
y_prob = pred_df['probability'].values
y_pred = (y_prob >= threshold).astype(int)
p = precision_score(y_true, y_pred, zero_division=0)
r = recall_score(y_true, y_pred, zero_division=0)
f = f1_score(y_true, y_pred, zero_division=0)
saved_p = float(res_df.iloc[0]['test_precision'])
saved_r = float(res_df.iloc[0]['test_recall'])
saved_f = float(res_df.iloc[0]['test_f1'])
print(f'\nPrecision: saved={saved_p:.4f} recomputed={p:.4f} → {"MATCH ✅" if abs(p-saved_p)<0.002 else "MISMATCH ❌"}')
print(f'Recall:    saved={saved_r:.4f} recomputed={r:.4f} → {"MATCH ✅" if abs(r-saved_r)<0.002 else "MISMATCH ❌"}')
print(f'F1:        saved={saved_f:.4f} recomputed={f:.4f} → {"MATCH ✅" if abs(f-saved_f)<0.002 else "MISMATCH ❌"}')
print(f'C2 ROC-AUC: {res_df.iloc[0]["test_roc_auc"]:.4f} | Threshold: {threshold:.4f}')
print("C2 VERIFICATION: COMPLETE ✅")
