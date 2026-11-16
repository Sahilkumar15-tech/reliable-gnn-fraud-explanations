import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon, friedmanchisquare

t0 = pd.read_csv('outputs/metrics/graphsage_C0_temporal_results.csv')
t1 = pd.read_csv('outputs/metrics/graphsage_C1_temporal_results.csv')
t2 = pd.read_csv('outputs/metrics/graphsage_C2_temporal_results.csv')

def compute_pairwise(s1, s2):
    diff = np.array(s1) - np.array(s2)
    if np.all(diff == 0):
        return 0.0, 1.0
    stat, p = wilcoxon(s1, s2)
    return float(stat), float(p)

pairs = [
    ("C0 vs C1", t0['f1'], t1['f1']),
    ("C0 vs C2", t0['f1'], t2['f1']),
    ("C1 vs C2", t1['f1'], t2['f1']),
]

records = []
for name, a, b in pairs:
    stat, p = compute_pairwise(a, b)
    records.append({
        "comparison": name,
        "statistic": round(stat, 4),
        "p_value": round(p, 4),
        "significant_p05": bool(p < 0.05),
        "metric": "f1_score"
    })

df = pd.DataFrame(records)
out_path = Path('outputs/metrics/wilcoxon_test_results.csv')
df.to_csv(out_path, index=False)
print("Saved wilcoxon test results to", out_path)
print(df)
