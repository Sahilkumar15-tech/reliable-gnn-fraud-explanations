"""Window metrics from completed prediction files; do not average per-step F1."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.evaluate import compute_metrics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT/'results/v3');args=ap.parse_args()
    csv=args.root/'training/runs.csv'
    if not csv.exists():raise SystemExit('BLOCKED: completed run table missing')
    runs=pd.read_csv(csv);rows=[]
    for _,r in runs.iterrows():
        run=f'{r.condition}_{r.feature_mode}_seed{int(r.seed)}'
        path=args.root/'predictions'/f'{run}.npz'
        if not path.exists():path=args.root/'training'/run/'predictions.npz'
        a=np.load(path)
        for name,lo,hi in [('35-42',35,42),('43-49',43,49)]:
            mask=(a['timestep']>=lo)&(a['timestep']<=hi)
            metrics=compute_metrics(a['y_true'][mask],a['prob'][mask],float(r.tuned_threshold))
            rows.append(dict(condition=r.condition,feature_mode=r.feature_mode,seed=int(r.seed),window=name,
                             illicit_nodes=int(a['y_true'][mask].sum()),**metrics))
    path=args.root/'analysis/temporal_windows.csv'
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():raise FileExistsError('Refusing to overwrite temporal evidence')
    pd.DataFrame(rows).to_csv(path,index=False);print('Saved actual temporal window metrics:',path)
if __name__=='__main__':main()
