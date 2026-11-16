import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from pathlib import Path

print("\n")
print("═"*60)
print("WEEK 8 COMPLETION REPORT — Sahil Kumar (PES1PG25CA423)")
print("═"*60)

deliverables = {
    'C2 checkpoint (.pt)':          'models/checkpoints/graphsage_C2_seed42.pt',
    'C2 training log':              'outputs/logs/graphsage_C2_seed42_training.csv',
    'C2 results CSV':               'outputs/metrics/graphsage_C2_seed42_results.csv',
    'C2 predictions CSV':           'outputs/metrics/graphsage_C2_seed42_predictions.csv',
    '3-way comparison CSV':         'outputs/metrics/C0_vs_C1_vs_C2_comparison.csv',
    'Wilcoxon test results':        'outputs/metrics/wilcoxon_test_results.csv',
    'Updated benchmark CSV':        'outputs/metrics/verified_model_benchmark_results.csv',
}
all_ok = True
for name, path in deliverables.items():
    p = Path(path)
    ok = p.exists() and p.stat().st_size > 0
    print(f'  {name}: {"✅" if ok else "❌ MISSING"}')
    if not ok: all_ok = False

print()
c0 = pd.read_csv('outputs/metrics/graphsage_C0_seed42_results.csv').iloc[0]
c1 = pd.read_csv('outputs/metrics/graphsage_C1_seed42_results.csv').iloc[0]
c2 = pd.read_csv('outputs/metrics/graphsage_C2_seed42_results.csv').iloc[0]

print(f'{"Model":<22} {"Precision":>10} {"Recall":>10} {"F1":>10} {"ROC-AUC":>10} {"Threshold":>10}')
print('-'*72)
print(f'{"C0 (Standard BCE)":<22} {float(c0["test_precision"]):>10.4f} {float(c0["test_recall"]):>10.4f} {float(c0["test_f1"]):>10.4f} {float(c0["test_roc_auc"]):>10.4f} {float(c0["selected_threshold"]):>10.4f}')
print(f'{"C1 (Weighted BCE)":<22} {float(c1["test_precision"]):>10.4f} {float(c1["test_recall"]):>10.4f} {float(c1["test_f1"]):>10.4f} {float(c1["test_roc_auc"]):>10.4f} {float(c1["selected_threshold"]):>10.4f}')
print(f'{"C2 (Focal Loss)":<22} {float(c2["test_precision"]):>10.4f} {float(c2["test_recall"]):>10.4f} {float(c2["test_f1"]):>10.4f} {float(c2["test_roc_auc"]):>10.4f} {float(c2["selected_threshold"]):>10.4f}')

wilcoxon_df = pd.read_csv('outputs/metrics/wilcoxon_test_results.csv')
print()
print('Wilcoxon Test Summary:')
for _, row in wilcoxon_df.iterrows():
    print(f'  {row["comparison"]}: p={row["p_value"]:.4f} → {"significant ✅" if row["significant_p05"] else "not significant"}')

print()
print('WEEK 8 STATUS:', '✅ FULLY COMPLETE — READY FOR WEEK 9 (XAI + Paper)' if all_ok else '⚠️ CHECK MISSING FILES ABOVE')
print('═'*60)
