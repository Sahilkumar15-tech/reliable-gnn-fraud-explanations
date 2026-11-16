"""Inspect prerequisites without training, downloading or changing results."""
from pathlib import Path
import importlib.metadata as md
import json
import sys
ROOT=Path(__file__).resolve().parents[1]

def inspect():
    required=['data/raw/elliptic_txs_classes.csv','data/raw/elliptic_txs_edgelist.csv','data/raw/elliptic_txs_features.csv']
    packages={}
    for name in ['numpy','pandas','scikit-learn','scipy','torch','torch-geometric','streamlit','pytest','pyarrow']:
        try: packages[name]=md.version(name)
        except md.PackageNotFoundError: packages[name]=None
    graph=ROOT/'data/processed/elliptic_temporal_graphs.pt'
    return {'packages':packages,'raw_files':{p:(ROOT/p).exists() for p in required},
            'processed_graph_present':graph.exists(),
            'training_prerequisites_present':graph.exists() and all(packages[n] for n in ['numpy','pandas','scikit-learn','scipy','torch','torch-geometric']),
            'warning':'Presence is not validation. No data-dependent experiments executed by preflight.'}
if __name__=='__main__':
    result=inspect(); print(json.dumps(result,indent=2))
    sys.exit(0 if result['training_prerequisites_present'] else 2)
