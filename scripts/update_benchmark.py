import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from pathlib import Path

print("\n" + "="*55)
print("TASK 3: UPDATE BENCHMARK TABLE")
print("="*55)

benchmark = pd.read_csv('outputs/metrics/verified_model_benchmark_results.csv')
c2_res = pd.read_csv('outputs/metrics/graphsage_C2_seed42_results.csv').iloc[0]

c2_row = {col: None for col in benchmark.columns}
c2_row.update({
    'model_key': 'graphsage_c2',
    'model_name': 'GraphSAGE (C2: Focal Loss)',
    'val_tuned_threshold': float(c2_res['selected_threshold']),
    'test_precision_tuned': float(c2_res['test_precision']),
    'test_recall_tuned': float(c2_res['test_recall']),
    'test_f1_tuned': float(c2_res['test_f1']),
    'test_mcc_tuned': float(c2_res.get('test_mcc', 0)),
    'test_balanced_acc_tuned': float(c2_res.get('balanced_accuracy', 0)),
    'tp_tuned': int(c2_res.get('tp', 0)),
    'fp_tuned': int(c2_res.get('fp', 0)),
    'fn_tuned': int(c2_res.get('fn', 0)),
    'tn_tuned': int(c2_res.get('tn', 0)),
    # Default threshold (0.5) metrics
    'test_precision_th05': float(c2_res.get('test_precision_th05', 0)),
    'test_recall_th05': float(c2_res.get('test_recall_th05', 0)),
    'test_f1_th05': float(c2_res.get('test_f1_th05', 0)),
    'test_mcc_th05': float(c2_res.get('test_mcc_th05', 0)),
    'test_balanced_acc_th05': float(c2_res.get('test_balanced_acc_th05', 0)),
    'tp_th05': int(c2_res.get('tp_th05', 0)),
    'fp_th05': int(c2_res.get('fp_th05', 0)),
    'fn_th05': int(c2_res.get('fn_th05', 0)),
    'tn_th05': int(c2_res.get('tn_th05', 0)),
    # Global metrics & runtimes
    'test_pr_auc': float(c2_res.get('test_pr_auc', 0)),
    'test_roc_auc': float(c2_res['test_roc_auc']),
    'train_runtime_seconds': float(c2_res.get('train_runtime_seconds', c2_res.get('training_runtime', 0))),
    'inference_runtime_seconds': float(c2_res.get('inference_runtime_seconds', c2_res.get('inference_runtime', 0))),
    'test_samples': 16670,
    'test_illicit_samples': 1083,
})

benchmark = benchmark[benchmark['model_key'] != 'graphsage_c2']
benchmark = pd.concat([benchmark, pd.DataFrame([c2_row])], ignore_index=True)
benchmark.to_csv('outputs/metrics/verified_model_benchmark_results.csv', index=False)

print("Benchmark updated ✅")
print(benchmark[['model_key','test_precision_tuned','test_recall_tuned','test_f1_tuned','test_roc_auc']].to_string(index=False))
