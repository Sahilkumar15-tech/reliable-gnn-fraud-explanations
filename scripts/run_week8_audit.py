import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import torch, pandas as pd, numpy as np
from pathlib import Path
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef)
from scipy.stats import wilcoxon

print("="*60)
print("WEEK 8 COMPLETE AUDIT — Sahil Kumar (PES1PG25CA423)")
print("="*60)

results = []

def check(label, passed, detail=''):
    status = "PASS ✅" if passed else "FAIL ❌"
    print(f"  [{status}] {label}" + (f" | {detail}" if detail else ""))
    results.append(passed)

# ─── CHECK 8.1: All files exist ───
print("\n[8.1] Deliverable Files")
files = {
    'C2 checkpoint':        'models/checkpoints/graphsage_C2_seed42.pt',
    'C2 training log':      'outputs/logs/graphsage_C2_seed42_training.csv',
    'C2 results CSV':       'outputs/metrics/graphsage_C2_seed42_results.csv',
    'C2 predictions CSV':   'outputs/metrics/graphsage_C2_seed42_predictions.csv',
    '3-way comparison':     'outputs/metrics/C0_vs_C1_vs_C2_comparison.csv',
    'Wilcoxon results':     'outputs/metrics/wilcoxon_test_results.csv',
    'Updated benchmark':    'outputs/metrics/verified_model_benchmark_results.csv',
}
for name, f in files.items():
    p = Path(f)
    ok = p.exists() and p.stat().st_size > 0
    check(name, ok, f'{p.stat().st_size/1024:.1f} KB' if p.exists() else 'MISSING')

# ─── CHECK 8.2: C2 predictions integrity ───
print("\n[8.2] C2 Predictions Integrity")
pred = pd.read_csv('outputs/metrics/graphsage_C2_seed42_predictions.csv')
check('Row count = 16670', len(pred) == 16670, f'got {len(pred)}')
check('No NaN values', pred.isna().sum().sum() == 0, f'NaNs={pred.isna().sum().sum()}')
check('No duplicate txIds', pred['txId'].duplicated().sum() == 0, f'dups={pred["txId"].duplicated().sum()}')
check('Probabilities in [0,1]', (pred['probability']>=0).all() and (pred['probability']<=1).all())
check('Has illicit samples', pred['true_label'].sum() >= 900, f'illicit={pred["true_label"].sum()}')

# ─── CHECK 8.3: C2 metrics recompute ───
print("\n[8.3] C2 Metric Recomputation")
res = pd.read_csv('outputs/metrics/graphsage_C2_seed42_results.csv').iloc[0]
threshold = float(res['selected_threshold'])
y_true = pred['true_label'].values
y_prob = pred['probability'].values
y_pred = (y_prob >= threshold).astype(int)
p_r = precision_score(y_true, y_pred, zero_division=0)
r_r = recall_score(y_true, y_pred, zero_division=0)
f_r = f1_score(y_true, y_pred, zero_division=0)
roc_r = roc_auc_score(y_true, y_prob)
check('Precision matches saved', abs(p_r - float(res['test_precision'])) < 0.002, f'saved={float(res["test_precision"]):.4f} recomputed={p_r:.4f}')
check('Recall matches saved',    abs(r_r - float(res['test_recall']))    < 0.002, f'saved={float(res["test_recall"]):.4f} recomputed={r_r:.4f}')
check('F1 matches saved',        abs(f_r - float(res['test_f1']))        < 0.002, f'saved={float(res["test_f1"]):.4f} recomputed={f_r:.4f}')
check('ROC-AUC matches saved',   abs(roc_r - float(res['test_roc_auc'])) < 0.002, f'saved={float(res["test_roc_auc"]):.4f} recomputed={roc_r:.4f}')
check('F1 > 0.40 (reasonable model)', f_r > 0.40, f'F1={f_r:.4f}')
check('ROC-AUC > 0.85',               roc_r > 0.85, f'ROC-AUC={roc_r:.4f}')
check('Threshold in [0.05, 0.95]', 0.05 < threshold < 0.95, f'threshold={threshold:.4f}')

# ─── CHECK 8.4: Benchmark table updated ───
print("\n[8.4] Benchmark Table Updated")
bench = pd.read_csv('outputs/metrics/verified_model_benchmark_results.csv')
check('C0 row exists in benchmark', bench['model_key'].str.contains('c0').any())
check('C1 row exists in benchmark', bench['model_key'].str.contains('c1').any())
check('C2 row exists in benchmark', bench['model_key'].str.contains('c2').any())
check('Benchmark has ≥3 rows', len(bench) >= 3, f'rows={len(bench)}')

# ─── CHECK 8.5: Three-way comparison ───
print("\n[8.5] Three-Way Comparison (C0 vs C1 vs C2)")
comp = pd.read_csv('outputs/metrics/C0_vs_C1_vs_C2_comparison.csv')
check('Has C0 values column', 'C0_value' in comp.columns)
check('Has C1 values column', 'C1_value' in comp.columns)
check('Has C2 values column', 'C2_value' in comp.columns)
check('Has ≥6 metric rows', len(comp) >= 6, f'rows={len(comp)}')
# Print the comparison table
print()
print(comp[['metric','C0_value','C1_value','C2_value']].to_string(index=False))

# ─── CHECK 8.6: Wilcoxon results ───
print("\n[8.6] Wilcoxon Statistical Tests")
wilc = pd.read_csv('outputs/metrics/wilcoxon_test_results.csv')
expected_comparisons = ['C1_vs_C0','C2_vs_C0','C2_vs_C1']
for comp_name in expected_comparisons:
    row = wilc[wilc['comparison']==comp_name]
    exists = len(row) > 0
    check(f'Wilcoxon {comp_name} present', exists,
          f'p={float(row["p_value"].values[0]):.4f}' if exists else 'MISSING')
check('All 3 comparisons present', len(wilc) >= 3, f'got {len(wilc)}')

# ─── CHECK 8.7: Checkpoint integrity ───
print("\n[8.7] Checkpoint Integrity")
try:
    ckpt = torch.load('models/checkpoints/graphsage_C2_seed42.pt', map_location='cpu', weights_only=False)
    check('condition = C2',     ckpt.get('condition') == 'C2',    f'got {ckpt.get("condition")}')
    check('seed = 42',          ckpt.get('seed') == 42 or ckpt.get('random_seed') == 42, f'seed={ckpt.get("seed")}')
    check('model_state_dict present', 'model_state_dict' in ckpt)
    check('Has threshold saved', 'selected_threshold' in ckpt, f'thresh={ckpt.get("selected_threshold")}')
    check('Saved threshold matches CSV', abs(float(ckpt.get('selected_threshold',0)) - threshold) < 0.001)
except Exception as e:
    check('Checkpoint loadable', False, str(e))

# ─── FINAL SUMMARY ───
total = len(results)
passed = sum(results)
failed = total - passed
print()
print("="*60)
print(f"WEEK 8 AUDIT RESULTS: {passed}/{total} checks passed")
print()

c0 = pd.read_csv('outputs/metrics/graphsage_C0_seed42_results.csv').iloc[0]
c1 = pd.read_csv('outputs/metrics/graphsage_C1_seed42_results.csv').iloc[0]
c2 = pd.read_csv('outputs/metrics/graphsage_C2_seed42_results.csv').iloc[0]
print(f'{"Model":<22} {"Precision":>10} {"Recall":>10} {"F1":>10} {"ROC-AUC":>10}')
print('-'*55)
for label, r in [('C0 (BCE)',c0),('C1 (Weighted BCE)',c1),('C2 (Focal Loss)',c2)]:
    print(f'{label:<22} {float(r["test_precision"]):>10.4f} {float(r["test_recall"]):>10.4f} {float(r["test_f1"]):>10.4f} {float(r["test_roc_auc"]):>10.4f}')

if failed == 0:
    print("\n✅ WEEK 8 COMPLETE — All checks PASS. Ready for Week 9!")
elif failed <= 2:
    print(f"\n⚠️  WEEK 8 MOSTLY DONE — {failed} minor issue(s). Review FAIL items above.")
else:
    print(f"\n❌ WEEK 8 INCOMPLETE — {failed} checks failed. Fix and re-run.")
print("="*60)
