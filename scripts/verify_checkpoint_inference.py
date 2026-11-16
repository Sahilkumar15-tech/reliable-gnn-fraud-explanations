"""Actual historical checkpoint forward passes, with saved-CSV comparison.

Requires matching real processed graphs. Never selects thresholds on test data.
No existing output is overwritten. Only load trusted checkpoints/graphs.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.models import GraphSAGEClassifier
from src.evaluate import compute_metrics


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probability-atol", type=float, default=1e-6,
                    help="Absolute probability tolerance: CSV rounding plus cross-environment FP32 drift")
    ap.add_argument("--output", type=Path, default=ROOT/'results/revision_review/checkpoint_inference_cross_environment.csv')
    args = ap.parse_args()
    if not 0 < args.probability_atol <= 1e-5:
        raise ValueError("Use a small explicit numerical tolerance, not a permissive fit threshold")
    path=ROOT/'data/processed/elliptic_temporal_graphs.pt'
    if not path.exists():raise SystemExit('BLOCKED: matching real processed graphs are absent; inference not verified')
    graphs=torch.load(path,weights_only=False,map_location='cpu')
    graphs=[g for g in graphs if 35<=int(g.timestep)<=49]
    if len(graphs)!=15:raise ValueError('Expected all 15 test time steps')
    rows=[]
    for c in ['C0','C1','C2']:
        ck=torch.load(ROOT/f'models/checkpoints/graphsage_{c}_seed42.pt',weights_only=False,map_location='cpu')
        cfg=ck.get('config',{})
        model=GraphSAGEClassifier(cfg.get('in_channels',165),cfg.get('hidden_channels',128),cfg.get('out_channels',1),cfg.get('dropout',.3),cfg.get('aggregator',cfg.get('aggr','mean'))).eval()
        model.load_state_dict(ck['model_state_dict'])
        if 'selected_threshold' not in ck:raise ValueError(f'{c} checkpoint threshold missing; no fallback allowed')
        records=[]
        with torch.no_grad():
            for g in graphs:
                probs=torch.sigmoid(model(g.x.float(),g.edge_index)).view(-1)
                m=g.y>=0
                records.extend(zip(g.tx_id[m].tolist(),g.y[m].tolist(),probs[m].tolist()))
        recomputed=pd.DataFrame(records,columns=['txId','true_label','prob_recomputed'])
        saved=pd.read_csv(ROOT/f'outputs/metrics/graphsage_{c}_seed42_predictions.csv')
        aligned=saved.merge(recomputed,on='txId',validate='one_to_one',suffixes=('_saved','_new'))
        assert len(aligned)==len(saved)==len(recomputed)==16670
        assert (aligned.true_label_saved==aligned.true_label_new).all()
        diffs=np.abs(aligned.probability-aligned.prob_recomputed)
        strict_rounding_match=bool(np.all(diffs<=5.1e-7))
        matching=bool(np.all(diffs<=args.probability_atol))
        metrics=compute_metrics(aligned.true_label_new.to_numpy(),aligned.prob_recomputed.to_numpy(),float(ck['selected_threshold']))
        rows.append(dict(condition=c,within_csv_rounding_only=strict_rounding_match,
                         compatible_within_declared_tolerance=matching,probability_atol=args.probability_atol,
                         max_abs_probability_difference=float(diffs.max()),**metrics))
    dest=args.output
    if dest.exists():raise FileExistsError('Refusing to overwrite prior checkpoint inference evidence')
    dest.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(dest,index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    if not all(r['compatible_within_declared_tolerance'] for r in rows):raise SystemExit('FAIL: inspect environment, graphs and checkpoints before trusting reproduction')
if __name__=='__main__':main()
