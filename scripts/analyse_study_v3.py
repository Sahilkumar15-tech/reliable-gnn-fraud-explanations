"""Summarise actual completed v3 runs; no estimates substituted for missing runs."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import t
from src.evaluate import run_statistical_tests


def bootstrap_mean(values, seed=42, repetitions=10000):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError('Bootstrap requires at least two finite observations')
    rng=np.random.default_rng(seed)
    means=x[rng.integers(0,len(x),size=(repetitions,len(x)))].mean(axis=1)
    return tuple(map(float,np.quantile(means,[.025,.975])))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT/'results/v3');args=ap.parse_args()
    path=args.root/'training/runs.csv'
    if not path.exists():raise SystemExit('BLOCKED: no completed v3 runs.csv. No analysis generated.')
    df=pd.read_csv(path)
    if df.duplicated(['condition','seed','feature_mode']).any():raise ValueError('Duplicate run keys')
    rows=[]
    for (condition,mode),g in df.groupby(['condition','feature_mode']):
        for metric in ['pr_auc','roc_auc','f1','mcc']:
            x=g[metric].to_numpy(float)
            if not np.isfinite(x).all():raise ValueError('Undefined aggregate metric; inspect runs')
            n=len(x); mean=float(x.mean());sd=float(x.std(ddof=1)) if n>1 else np.nan
            half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
            lo,hi=bootstrap_mean(x) if n>1 else (np.nan,np.nan)
            rows.append(dict(condition=condition,feature_mode=mode,metric=metric,n_seeds=n,mean=mean,sd=sd,
                             t_ci_low=mean-half,t_ci_high=mean+half,bootstrap_low=lo,bootstrap_high=hi))
    summary=pd.DataFrame(rows)
    pairs=[]
    omnibus=[]
    gnn=df[(df.feature_mode=='all') & df.condition.isin(['C0','C1','C2'])]
    for metric in ['pr_auc','roc_auc','f1','mcc']:
        wide=gnn.pivot(index='seed',columns='condition',values=metric)
        if set(wide.columns)!={'C0','C1','C2'} or wide.isna().any().any():
            raise ValueError('Incomplete condition pairing; finish all requested runs before inferential analysis')
        if len(wide)<3:continue
        tests=run_statistical_tests(wide.C0,wide.C1,wide.C2)
        omnibus.append(dict(metric=metric,n_seeds=len(wide),**tests['friedman']))
        for pair,row in tests['pairwise'].items():
            a,b=pair.split('_vs_'); delta=(wide[a]-wide[b]).to_numpy()
            lo,hi=bootstrap_mean(delta)
            pairs.append(dict(metric=metric,comparison=f'{a} minus {b}',mean_difference=delta.mean(),
                              bootstrap_low=lo,bootstrap_high=hi,**row))
    dest=args.root/'analysis'
    dest.mkdir(exist_ok=False) # Do not overwrite a prior analysis.
    summary.to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(pairs).to_csv(dest/'paired_comparisons.csv',index=False)
    pd.DataFrame(omnibus).to_csv(dest/'friedman_omnibus.csv',index=False)
    (dest/'README.md').write_text('# Actual v3 analysis\n\nPrimary endpoint: trapezoidal PR-AUC. Other endpoints are secondary.\n'
      'Bootstrap resamples model seeds, not transactions. Paired differences resample paired seeds.\n'
      'Holm controls the three condition comparisons separately within each metric, not all endpoints together.\n'
      'Tiny seed counts make inference weak; descriptive intervals do not prove equivalence.\n'
      'No additional test-selected best-model hypothesis is introduced. No independence of temporal steps is assumed.\n'
      'If fewer than three paired seeds exist, no paired test is emitted.\n')
    print('Saved actual completed-run summaries:',dest)
if __name__=='__main__':main()
