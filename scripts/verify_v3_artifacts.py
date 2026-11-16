"""Read-only independent sklearn recomputation of completed v3 prediction metrics."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve,auc,roc_auc_score,f1_score,matthews_corrcoef
ROOT=Path(__file__).resolve().parents[1]
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT/'results/v3');args=ap.parse_args()
    r=args.root; runs=pd.read_csv(r/'training/runs.csv'); manifest=json.loads((r/'study_manifest.json').read_text())
    seeds=manifest['seeds']; expected={(c,m,s) for m in (['all','local'] if manifest['ablation'] else ['all']) for c in (['C0','C1','C2'] if m=='all' else ['C0']) for s in seeds}
    if manifest['baselines']:
        expected|={(c,m,s) for m in (['all','local'] if manifest['ablation'] else ['all']) for c in (['rf_unweighted','rf_balanced','lr_balanced'] if m=='all' else ['rf_unweighted']) for s in (seeds[:1] if c=='lr_balanced' else seeds)}
    keys={(x.condition,x.feature_mode,int(x.seed)) for x in runs.itertuples()}
    if len(runs)!=len(keys) or keys!=expected:raise ValueError('Missing, duplicate or unexpected runs')
    maximum=0.;reference=None
    for x in runs.itertuples():
        run=f'{x.condition}_{x.feature_mode}_seed{int(x.seed)}';dest=r/'training'/run
        if not (dest/'COMPLETE').is_file():raise ValueError('Missing completion marker')
        p=r/'predictions'/f'{run}.npz'
        if not p.exists():p=dest/'predictions.npz'
        a=np.load(p);y=a['y_true'];prob=a['prob'];ids=a['tx_id'];ts=a['timestep']
        if len(ids)!=16670 or len(np.unique(ids))!=len(ids) or int(y.sum())!=1083:raise ValueError('Bad prediction population')
        if not np.isfinite(prob).all() or not np.isin(y,[0,1]).all() or (prob<0).any() or (prob>1).any() or not np.isin(ts,range(35,50)).all():raise ValueError('Invalid labels, probabilities or timesteps')
        ordered=np.argsort(ids); aligned=np.column_stack([ids[ordered],y[ordered],ts[ordered]])
        if reference is None:reference=aligned
        elif not np.array_equal(reference,aligned):raise ValueError('Run populations differ')
        pred=prob>=float(x.tuned_threshold);pr,re,_=precision_recall_curve(y,prob)
        actual=dict(pr_auc=auc(re,pr),roc_auc=roc_auc_score(y,prob),f1=f1_score(y,pred),mcc=matthews_corrcoef(y,pred))
        delta=max(abs(float(getattr(x,k))-v) for k,v in actual.items());maximum=max(maximum,delta)
        if delta>1e-12:raise ValueError(f'Metric mismatch: {run} {delta}')
        for k,v in dict(tp=int(((y==1)&pred).sum()),fp=int(((y==0)&pred).sum()),fn=int(((y==1)&~pred).sum()),tn=int(((y==0)&~pred).sum())).items():
            if int(getattr(x,k))!=v:raise ValueError(f'Confusion mismatch {run}')
        if x.condition in ['C0','C1','C2'] and not (r/'checkpoints'/f'graphsage_{run}.pt').is_file():raise ValueError('GNN checkpoint missing')
    for name,expected_hash in manifest['sources'].items():
        if name=='processed_graph_sha256':continue
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected_hash:raise ValueError('Study source changed: '+name)
    print(json.dumps(dict(status='PASS',completed_runs=len(runs),prediction_rows_per_run=16670,maximum_metric_difference=maximum,independent_metric_implementation='sklearn directly; no project metric function imported',scope='saved v3 predictions, not a second forward pass of every new checkpoint'),indent=2))
if __name__=='__main__':main()
