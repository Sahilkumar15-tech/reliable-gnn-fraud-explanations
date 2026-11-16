import sys
import os
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch, numpy as np

print("\n" + "="*55)
print("TASK 5: SEED REPRODUCIBILITY")
print("="*55)

graphs = torch.load('data/processed/elliptic_temporal_graphs.pt', weights_only=False)
g_test = graphs[34]

from src.models import GraphSAGEClassifier

all_ok = True
for seed in [42, 123, 456]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    m1 = GraphSAGEClassifier(in_channels=165, hidden_channels=128, out_channels=1, dropout=0.3, aggr='mean')
    m1.eval()
    with torch.no_grad():
        o1 = torch.sigmoid(m1(g_test.x.float(), g_test.edge_index)).mean().item()

    torch.manual_seed(seed)
    np.random.seed(seed)
    m2 = GraphSAGEClassifier(in_channels=165, hidden_channels=128, out_channels=1, dropout=0.3, aggr='mean')
    m2.eval()
    with torch.no_grad():
        o2 = torch.sigmoid(m2(g_test.x.float(), g_test.edge_index)).mean().item()

    ok = abs(o1 - o2) < 1e-6
    if not ok: all_ok = False
    print(f'Seed {seed}: run1={o1:.6f} run2={o2:.6f} → {"REPRODUCIBLE ✅" if ok else "NOT REPRODUCIBLE ❌"}')

print('Overall seed reproducibility:', '✅ CONFIRMED' if all_ok else '❌ ISSUES FOUND')
