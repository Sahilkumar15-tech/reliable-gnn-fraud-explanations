"""Rebuild historical graph schema from user-supplied official raw CSVs.

Does not download data, fit a new scaler, plot, train or overwrite old artifacts.
Provider features are retained as supplied to preserve checkpoint compatibility.
Graph-file equivalence with an author's original file must still be verified.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import hashlib
import torch
from torch_geometric.data import Data
from src.graph_builder import (load_raw_features_single_pass, build_deterministic_node_mapping,
                              build_edge_index, generate_temporal_masks, decompose_temporal_graphs)

def main():
    raw=ROOT/'data/raw'; out=ROOT/'data/processed'
    names=['elliptic_txs_features.csv','elliptic_txs_classes.csv','elliptic_txs_edgelist.csv']
    missing=[n for n in names if not (raw/n).is_file()]
    if missing: raise FileNotFoundError('Provide official raw CSVs in data/raw: '+', '.join(missing))
    if out.exists() and any(out.iterdir()): raise FileExistsError('Refusing to overwrite nonempty data/processed. Restore matching graphs or use a clean copy.')
    ids,ts,x=load_raw_features_single_pass(raw/names[0])
    mapping,lookup,y=build_deterministic_node_mapping(ids,ts,raw/names[1])
    if len(set(map(int,ids))) != len(ids): raise ValueError('Duplicate transaction IDs')
    edge=build_edge_index(raw/names[2],lookup,ts)
    yt=torch.as_tensor(y); tt=torch.as_tensor(ts)
    masks=generate_temporal_masks(yt,tt)
    full=Data(x=torch.as_tensor(x),y=yt,tx_id=torch.as_tensor(ids),timestep=tt,
              edge_index=edge,labeled_mask=yt>=0)
    graphs=decompose_temporal_graphs(full)
    assert len(graphs)==49
    assert sum(int(((g.y==0)|(g.y==1)).sum()) for g in graphs if g.timestep>=35)==16670
    out.mkdir(parents=True,exist_ok=True)
    torch.save(full,out/'elliptic_full_graph.pt'); torch.save(graphs,out/'elliptic_temporal_graphs.pt')
    torch.save(masks,out/'temporal_masks.pt'); mapping.to_csv(out/'node_id_mapping.csv',index=False)
    hashes={}
    for name in names:
        h=hashlib.sha256()
        with (raw/name).open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        hashes[name]=h.hexdigest()
    (out/'preparation_manifest.json').write_text(json.dumps({'raw_sha256':hashes,'feature_transform':'provider features unchanged; no additional scaler','status':'rebuilt; checkpoint compatibility must be checked','nodes':len(ids),'edges':edge.shape[1],'timesteps':49},indent=2))
    print('Graphs prepared without overwriting prior artifacts. Now verify checkpoint forward passes.')
if __name__=='__main__': main()
