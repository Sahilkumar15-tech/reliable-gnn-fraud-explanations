import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

print("\n" + "="*55)
print("TASK 4: THREE-WAY COMPARISON")
print("="*55)

c0 = pd.read_csv('outputs/metrics/graphsage_C0_seed42_results.csv').iloc[0]
c1 = pd.read_csv('outputs/metrics/graphsage_C1_seed42_results.csv').iloc[0]
c2 = pd.read_csv('outputs/metrics/graphsage_C2_seed42_results.csv').iloc[0]

metrics = ['test_precision','test_recall','test_f1','test_pr_auc','test_roc_auc','test_mcc']
labels  = ['Precision','Recall','F1','PR-AUC','ROC-AUC','MCC']

print(f'\n{"Metric":<15} {"C0 (BCE)":>12} {"C1 (WBCE)":>12} {"C2 (Focal)":>12}')
print('-'*55)
for m, l in zip(metrics, labels):
    v0 = float(c0.get(m, 0))
    v1 = float(c1.get(m, 0))
    v2 = float(c2.get(m, 0))
    best = max(v0, v1, v2)
    print(f'{l:<15} {v0:>12.4f} {v1:>12.4f} {v2:>12.4f}  ← best={best:.4f}')
print(f'{"Threshold":<15} {float(c0["selected_threshold"]):>12.4f} {float(c1["selected_threshold"]):>12.4f} {float(c2["selected_threshold"]):>12.4f}')

comparison = pd.DataFrame({
    'metric': labels + ['threshold'],
    'C0_value': [float(c0.get(m,0)) for m in metrics] + [float(c0['selected_threshold'])],
    'C1_value': [float(c1.get(m,0)) for m in metrics] + [float(c1['selected_threshold'])],
    'C2_value': [float(c2.get(m,0)) for m in metrics] + [float(c2['selected_threshold'])],
})
comparison.to_csv('outputs/metrics/C0_vs_C1_vs_C2_comparison.csv', index=False)
print('\n3-way comparison saved ✅')
