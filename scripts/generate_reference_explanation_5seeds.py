import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, '.')

import json
from pathlib import Path
from itertools import combinations
import numpy as np
import torch

from src.models import GraphSAGEClassifier
from src.explain import run_gnnexplainer
from src.config import GNN_CONFIG

def main():
    print("=" * 65)
    print("PHASE 1 STEP 4: VERIFIED 5-SEED EXPLANATION GENERATION")
    print("=" * 65)

    graphs_path = Path("data/processed/elliptic_temporal_graphs.pt")
    ckpt_path = Path("models/checkpoints/graphsage_C0_seed42.pt")
    out_dir = Path("results/v2/explanations/C0")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "reference_node_5seeds.json"

    print(f"Loading graph 36 from {graphs_path}...")
    graphs = torch.load(graphs_path, weights_only=False, map_location="cpu")
    graph36 = None
    for g in graphs:
        ts = int(g.timestep.item()) if hasattr(g.timestep, "item") else int(g.timestep)
        if ts == 36:
            graph36 = g
            break
    assert graph36 is not None, "Graph 36 missing"

    print(f"Loading C0 model from {ckpt_path}...")
    cfg = GNN_CONFIG
    model = GraphSAGEClassifier(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=cfg["out_channels"],
        dropout=cfg.get("dropout", 0.3),
        aggr=cfg.get("aggregator", "mean")
    )
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    node_idx = 145
    seeds = [42, 123, 456, 789, 1011]
    explanations = []
    masks_dict = {}

    print(f"Running GNNExplainer across 5 seeds: {seeds} for node {node_idx}...")
    tx_id_val = None
    prob_val = None

    for seed in seeds:
        print(f"  Executing explainer_seed={seed}...")
        res = run_gnnexplainer(
            model=model,
            graph=graph36,
            node_idx=node_idx,
            model_seed=42,
            explainer_seed=seed,
            condition="C0",
            epochs=200
        )
        tx_id_val = res["tx_id"]
        prob_val = res["probability"]
        fmask = res["feature_mask"]
        top10 = res["top10_feature_indices"]

        masks_dict[seed] = np.array(fmask)
        explanations.append(res)
        print(f"    Seed {seed} top-5 features: {top10[:5]}")

    # Pairwise Cosine & Jaccard@10
    pairwise_cosine = {}
    pairwise_jaccard = {}

    for s1, s2 in combinations(seeds, 2):
        m1 = masks_dict[s1]
        m2 = masks_dict[s2]
        denom = float(np.linalg.norm(m1) * np.linalg.norm(m2))
        cos = float(np.dot(m1, m2) / denom) if denom > 0 else 0.0

        top1 = set(np.argsort(m1)[::-1][:10])
        top2 = set(np.argsort(m2)[::-1][:10])
        jac = float(len(top1 & top2) / len(top1 | top2)) if (top1 | top2) else 1.0

        pair_key = f"{s1}_vs_{s2}"
        pairwise_cosine[pair_key] = round(cos, 4)
        pairwise_jaccard[pair_key] = round(jac, 4)

    mean_cos = round(float(np.mean(list(pairwise_cosine.values()))), 4)
    mean_jac = round(float(np.mean(list(pairwise_jaccard.values()))), 4)

    output_payload = {
        "condition": "C0",
        "node_idx": node_idx,
        "timestep": 36,
        "tx_id": tx_id_val,
        "true_label": explanations[0]["true_label"],
        "model_seed": 42,
        "explainer_seeds_used": seeds,
        "edge_identifiers": explanations[0]["edge_identifiers"],
        "edge_mask": explanations[0]["edge_mask"],
        "explanations": explanations,
        "pairwise_cosine": pairwise_cosine,
        "pairwise_jaccard_top10": pairwise_jaccard,
        "mean_pairwise_cosine": mean_cos,
        "mean_pairwise_jaccard_top10": mean_jac,
        "null_expected_jaccard_top10": 0.0303
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nSaved verified 5-seed explanation to {out_file}")
    print(f"Mean Pairwise Cosine:     {mean_cos:.4f}")
    print(f"Mean Pairwise Jaccard@10: {mean_jac:.4f}")
    print(f"Null Expected Jaccard@10: 0.0303")

if __name__ == "__main__":
    main()
