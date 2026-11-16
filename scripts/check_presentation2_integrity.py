"""Fast Presentation-2 evidence and dashboard integrity check; does not require raw data."""
from pathlib import Path
import json, sys
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
M=ROOT/'outputs'/'metrics'
errors=[]; notes=[]
required=['verified_model_benchmark_results.csv','graphsage_C0_seed42_results.csv','graphsage_C1_seed42_results.csv','graphsage_C0_seed42_predictions.csv','graphsage_C1_seed42_predictions.csv','week7_verification_report.json','presentation2_demo_transactions.csv']
for name in required:
 p=M/name
 if not p.exists() or p.stat().st_size==0: errors.append(f'Missing/empty: {p}')
p0=pd.read_csv(M/'graphsage_C0_seed42_predictions.csv');p1=pd.read_csv(M/'graphsage_C1_seed42_predictions.csv')
if len(p0)!=16670 or len(p1)!=16670: errors.append('Prediction row count is not 16,670 for both conditions.')
if not p0[['txId','timestep','true_label']].equals(p1[['txId','timestep','true_label']]): errors.append('C0/C1 prediction rows are not aligned.')
if sorted(p0.timestep.unique().tolist())!=list(range(35,50)): errors.append('Test timesteps are not exactly 35–49.')
for name in ['4_Transaction_Explorer.py','5_Explanation_Comparison.py','6_Reliability_Analytics.py']:
 text=(ROOT/'dashboard'/'pages'/name).read_text(encoding='utf-8')
 if 'np.random' in text or 'random.' in text: errors.append(f'Generated/random demo content remains in {name}.')
explain_text=(ROOT/'src'/'explain.py').read_text(encoding='utf-8')
if 'np.random' in explain_text or 'random.' in explain_text:
 errors.append('Generated explainer fallback masks remain in src/explain.py.')
cohort=json.loads((ROOT/'explanations'/'sample_cohort.json').read_text(encoding='utf-8'))
if cohort.get('verified') is not False or cohort.get('selected_count') != 0:
 errors.append('Explanation cohort is incorrectly presented as verified or complete.')
app=(ROOT/'dashboard'/'app.py').read_text(encoding='utf-8')
for false_claim in ['0.743','Condition C2 (Focal Loss)']:
 if false_claim in app: errors.append(f'Unverified main-dashboard claim remains: {false_claim}')
report=json.loads((M/'week7_verification_report.json').read_text(encoding='utf-8'))
if report.get('status')!='PASS': errors.append('Saved Week 7 verification report is not PASS.')
print('PRESENTATION-2 INTEGRITY:', 'PASS' if not errors else 'FAIL')
for e in errors: print('ERROR:',e)
print(f'C0/C1 rows: {len(p0):,}/{len(p1):,}; test steps: {p0.timestep.min()}–{p0.timestep.max()}; aligned: {p0.txId.equals(p1.txId)}')
sys.exit(1 if errors else 0)
