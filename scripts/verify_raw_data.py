"""Independent pandas count check, not dependent on project data-loader code."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    raw=ROOT/'data/raw'
    labels=pd.read_csv(raw/'elliptic_txs_classes.csv',dtype={'class':str})
    edge=pd.read_csv(raw/'elliptic_txs_edgelist.csv')
    feature_path=raw/'elliptic_txs_features.csv'
    raw_columns=pd.read_csv(feature_path,header=None,nrows=1).shape[1]
    f=pd.read_csv(feature_path,header=None,usecols=[0,1],names=['txId','timestep'])
    assert f.txId.is_unique and labels.txId.is_unique
    joined=f.merge(labels,on='txId',validate='one_to_one')
    assert len(joined)==len(f)==len(labels)
    test=joined[joined.timestep.between(35,49)]
    result={'nodes':len(f),'edges':len(edge),'timesteps':int(f.timestep.nunique()),'model_feature_columns':raw_columns-2,
            'class_counts':labels['class'].value_counts().to_dict(),'test_labelled':int(test['class'].isin(['1','2']).sum()),
            'test_illicit':int((test['class']=='1').sum()),
            'feature_semantics_note':'93 local / 72 aggregated is dataset documentation/schema; column counts alone do not establish semantic meaning'}
    steps=test.groupby('timestep')['class'].agg(labelled=lambda x:int(x.isin(['1','2']).sum()),illicit=lambda x:int((x=='1').sum()))
    out=ROOT/'results/revision_review';out.mkdir(exist_ok=True,parents=True)
    (out/'raw_data_counts.json').write_text(json.dumps(result,indent=2));steps.to_csv(out/'raw_test_timestep_counts.csv')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
