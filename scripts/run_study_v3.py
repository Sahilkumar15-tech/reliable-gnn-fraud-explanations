"""Explicit, sequential, resumable v3 experiments. Never launch on import.

Default is preflight only. --execute is required for expensive training.
No old checkpoint reuse: protocol corrections require separately labelled runs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.preflight_release import inspect


def source_manifest():
    paths=['scripts/train_gnn_condition.py','scripts/run_study_v3.py','src/train.py','src/models.py','src/evaluate.py','src/config.py']
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}
    h = hashlib.sha256()
    with (ROOT/'data/processed/elliptic_temporal_graphs.pt').open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    hashes['processed_graph_sha256'] = h.hexdigest()
    return hashes


def baseline_run(model_key,seed,mode,out):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scripts.train_gnn_condition import load_temporal_graphs
    from src.evaluate import compute_metrics,optimize_threshold
    import joblib
    run_id=f'{model_key}_{mode}_seed{seed}'
    dest=out/'training'/run_id
    if (dest/'COMPLETE').exists(): return
    if dest.exists(): raise FileExistsError(f'Incomplete baseline {dest}; preserve it and select a new output root')
    train,val,dev,test=load_temporal_graphs(mode)
    def arrays(graphs):
        return tuple(np.concatenate(parts) for parts in [
            [g.x[g.y>=0].numpy() for g in graphs],
            [g.y[g.y>=0].numpy() for g in graphs],
            [g.tx_id[g.y>=0].numpy() for g in graphs],
            [np.full(int((g.y>=0).sum()),int(g.timestep)) for g in graphs]])
    def make_model():
        if model_key=='lr_balanced':
            return make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=seed))
        return RandomForestClassifier(n_estimators=100,max_depth=15,class_weight='balanced' if model_key=='rf_balanced' else None,random_state=seed,n_jobs=1)
    start=time.perf_counter(); xt,yt,_,_=arrays(train); xv,yv,_,_=arrays(val)
    selection=make_model().fit(xt,yt); threshold,_=optimize_threshold(yv,selection.predict_proba(xv)[:,1])
    xd,yd,_,_=arrays(dev); final=make_model().fit(xd,yd)
    xx,yy,ids,steps=arrays(test); probs=final.predict_proba(xx)[:,1]
    assert len(ids)==16670 and len(np.unique(ids))==len(ids)
    summary=dict(model=model_key,condition=model_key,seed=seed,feature_mode=mode,
                 tuned_threshold=threshold,training_seconds=time.perf_counter()-start,
                 protocol='v3_exact_threshold_train_only_weight',**compute_metrics(yy,probs,threshold))
    dest.mkdir(parents=True,exist_ok=False)
    pd.DataFrame([summary]).to_csv(dest/'summary.csv',index=False)
    records=[]
    for step in range(35,50):
        m=steps==step
        records.append(dict(timestep=step,labeled_nodes=int(m.sum()),illicit_nodes=int(yy[m].sum()),
                            low_positive_support=bool(yy[m].sum()<5),**compute_metrics(yy[m],probs[m],threshold)))
    pd.DataFrame(records).to_csv(dest/'per_timestep.csv',index=False)
    np.savez_compressed(dest/'predictions.npz',tx_id=ids,timestep=steps,y_true=yy,prob=probs)
    joblib.dump(final,dest/'model.joblib'); (dest/'COMPLETE').write_text('complete\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute',action='store_true');ap.add_argument('--seeds',type=int,nargs='+',default=[42,123,456,789,1011])
    ap.add_argument('--output-root',type=Path,default=ROOT/'results/v3')
    ap.add_argument('--baselines',action='store_true');ap.add_argument('--ablation',action='store_true')
    args=ap.parse_args(); status=inspect(); print(json.dumps(status,indent=2))
    if not args.execute: return
    if not status['training_prerequisites_present']: raise SystemExit('BLOCKED: processed graph or required packages missing; no training started')
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 for s in args.seeds): raise SystemExit('Seeds must be distinct nonnegative integers')
    out=args.output_root.resolve();out.mkdir(parents=True,exist_ok=True)
    manifest={'sources':source_manifest(),'seeds':args.seeds,'baselines':args.baselines,'ablation':args.ablation,'environment':status['packages']}
    mf=out/'study_manifest.json'
    if mf.exists() and json.loads(mf.read_text())!=manifest: raise SystemExit('Manifest changed: use a new output root; cannot mix protocols')
    if not mf.exists(): mf.write_text(json.dumps(manifest,indent=2))
    from scripts.train_gnn_condition import train_single_run
    for mode in (['all','local'] if args.ablation else ['all']):
        for condition in (['C0','C1','C2'] if mode=='all' else ['C0']):
            for seed in args.seeds:
                marker=out/'training'/f'{condition}_{mode}_seed{seed}'/'COMPLETE'
                if marker.exists(): print('Resume: skipping',marker.parent.name);continue
                print('Training',condition,mode,seed,flush=True)
                train_single_run(condition,seed,mode,output_root=out)
        if args.baselines:
            keys=['rf_unweighted','rf_balanced','lr_balanced'] if mode=='all' else ['rf_unweighted']
            for key in keys:
                for seed in (args.seeds[:1] if key=='lr_balanced' else args.seeds):baseline_run(key,seed,mode,out)
    frames=[]; temporal=[]
    for done in sorted((out/'training').glob('*/COMPLETE')):
        frames.append(pd.read_csv(done.parent/'summary.csv'))
        x=pd.read_csv(done.parent/'per_timestep.csv');x['run_id']=done.parent.name;temporal.append(x)
    pd.concat(frames,ignore_index=True).to_csv(out/'training/runs.csv',index=False)
    pd.concat(temporal,ignore_index=True).to_csv(out/'training/per_timestep.csv',index=False)
    print('Completed requested runs. No old v2 result was overwritten. Run scripts/analyse_study_v3.py next.')
if __name__=='__main__': main()
