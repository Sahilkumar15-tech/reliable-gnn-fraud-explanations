"""Recompute historical saved-prediction metrics; never re-tune on test data.

This does NOT perform checkpoint inference. Outputs live in a separate review namespace.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import hashlib
import json
import numpy as np
import pandas as pd
from src.evaluate import compute_metrics


def main():
    out=ROOT/'results/revision_review';out.mkdir(parents=True,exist_ok=True)
    records=[];hashes={}
    for c in ['C0','C1','C2']:
        path=ROOT/f'outputs/metrics/graphsage_{c}_seed42_predictions.csv'
        old=ROOT/f'outputs/metrics/graphsage_{c}_seed42_results.csv'
        df=pd.read_csv(path); recorded=pd.read_csv(old).iloc[0]
        assert len(df)==16670 and df.txId.nunique()==16670 and not df.isna().any().any()
        threshold=float(recorded.selected_threshold)
        m=compute_metrics(df.true_label.to_numpy(),df.probability.to_numpy(),threshold)
        pred=df.probability.to_numpy()>=threshold; y=df.true_label.to_numpy()
        tp=np.sum((y==1)&pred);fp=np.sum((y==0)&pred);fn=np.sum((y==1)&~pred)
        assert abs(m['f1']-2*tp/(2*tp+fp+fn))<1e-12
        match=all(round(m[k],4)==round(float(recorded[f'test_{k}']),4) for k in ['precision','recall','f1','pr_auc','roc_auc','mcc'])
        assert match, f'{c}: recorded summaries do not match'
        records.append(dict(condition=c,seed=42,positive_count=int((y==1).sum()),recorded_match_4dp=match,**m))
        for x in [path,old]:hashes[str(x.relative_to(ROOT))]=hashlib.sha256(x.read_bytes()).hexdigest()
    pd.DataFrame(records).to_csv(out/'saved_prediction_verification.csv',index=False)
    (out/'evidence_manifest.json').write_text(json.dumps({'scope':'saved prediction arithmetic only; no real-data model forward pass','input_sha256':hashes,'historical_thresholds_preserved':True,'independent_check':'F1 recomputed directly from boolean TP/FP/FN'},indent=2))
    print(pd.DataFrame(records)[['condition','f1','pr_auc','roc_auc','recorded_match_4dp']].to_string(index=False))
if __name__=='__main__':main()
