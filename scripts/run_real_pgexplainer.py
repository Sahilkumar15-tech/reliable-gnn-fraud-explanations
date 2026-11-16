"""
Genuine PyG PGExplainer Training and Edge Explanation Pipeline.
Executes real PGExplainer (phenomenon mode, edge_mask_type='object') on GraphSAGE models.
Trained inductively on background nodes from timesteps 1-34 ONLY.
Evaluates reference node (tx 199945135) and up to 25 other test nodes across timesteps 35-49.
Compares edge importance rankings against GNNExplainer.
"""

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, '.')

import json
import random
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from torch_geometric.explain import Explainer, PGExplainer
from torch_geometric.utils import k_hop_subgraph

from src.models import GraphSAGEClassifier
from src.explain import ModelProbWrapper, run_gnnexplainer
from src.config import GNN_CONFIG


def get_trained_model(condition: str, seed: int = 42) -> GraphSAGEClassifier:
    cfg = GNN_CONFIG
    model = GraphSAGEClassifier(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=cfg["out_channels"],
        dropout=cfg.get("dropout", 0.3),
        aggr=cfg.get("aggregator", "mean")
    )
    ckpt_path = Path(f"models/checkpoints/graphsage_{condition}_seed{seed}.pt")
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def train_pgexplainer_on_background(
    model: torch.nn.Module,
    graphs: List[Any],
    epochs: int = 20,
    lr: float = 0.005,
    sample_size: int = 20,
    seed: int = 42
) -> Explainer:
    """
    Train PGExplainer inductively on nodes from timesteps 1-34 ONLY.
    Strictly forbids access to test timesteps 35-49.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    wrapper = ModelProbWrapper(model)
    wrapper.eval()

    pg_algo = PGExplainer(epochs=epochs, lr=lr)
    explainer = Explainer(
        model=wrapper,
        algorithm=pg_algo,
        explanation_type="phenomenon",
        node_mask_type=None,
        edge_mask_type="object",
        model_config=dict(
            mode="binary_classification",
            task_level="node",
            return_type="probs"
        )
    )

    # Collect eligible background nodes from timesteps 1-34 with >= 1 incoming edge
    train_candidates = []
    for g_idx, g in enumerate(graphs):
        ts = int(g.timestep.item()) if hasattr(g.timestep, "item") else int(g.timestep)
        if not 1 <= ts <= 34:
            continue
        for n_idx in range(g.num_nodes):
            if g.y[n_idx].item() >= 0: # labeled node
                # Check incoming edges in 2-hop computation graph
                _, hard_edge_mask = explainer.algorithm._get_hard_masks(
                    wrapper, n_idx, g.edge_index, num_nodes=g.x.size(0)
                )
                if hard_edge_mask.sum().item() >= 1:
                    train_candidates.append((g_idx, n_idx))

    rng = random.Random(seed)
    sampled_train_nodes = rng.sample(train_candidates, min(sample_size, len(train_candidates)))
    print(f"  Training on {len(sampled_train_nodes)} nodes sampled from timesteps 1-34 across {epochs} epochs...")

    for epoch in range(epochs):
        epoch_losses = []
        for g_idx, n_idx in sampled_train_nodes:
            g = graphs[g_idx]
            x = g.x.float()
            edge_index = g.edge_index
            with torch.no_grad():
                target = (wrapper(x, edge_index) >= 0.5).long()
            loss = explainer.algorithm.train(
                epoch, wrapper, x, edge_index, target=target, index=n_idx
            )
            epoch_losses.append(loss)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:02d}/{epochs} - Mean Loss: {np.mean(epoch_losses):.4f}")

    return explainer


def explain_node_pgexplainer(
    explainer: Explainer,
    model: torch.nn.Module,
    graph: Any,
    node_idx: int,
    condition: str = "C0"
) -> Dict[str, Any]:
    """
    Run trained PGExplainer inference on a specific node.
    Extracts edge mask on the 2-hop computational subgraph.
    """
    x = graph.x.float()
    edge_index = graph.edge_index
    with torch.no_grad():
        target = (torch.sigmoid(model(x, edge_index)) >= 0.5).long()

    exp = explainer(x, edge_index, target=target, index=node_idx)

    with torch.no_grad():
        direct_prob = float(torch.sigmoid(model(x, edge_index)[node_idx]).item())

    timestep = int(graph.timestep.item()) if hasattr(graph.timestep, "item") else int(graph.timestep)
    tx_id = int(graph.tx_id[node_idx].item()) if hasattr(graph, "tx_id") else int(node_idx)
    true_label = int(graph.y[node_idx].item()) if (hasattr(graph, "y") and graph.y is not None) else -1

    # Extract 2-hop computation graph edges
    subset, sub_edge_index, mapping, edge_mask_bool = k_hop_subgraph(
        node_idx, 2, edge_index, relabel_nodes=False, num_nodes=graph.num_nodes
    )

    if exp.edge_mask is not None and edge_mask_bool.sum() > 0:
        sub_edge_mask = exp.edge_mask[edge_mask_bool].detach().cpu().numpy().flatten().tolist()
    else:
        sub_edge_mask = []

    src_nodes = [int(s) for s in sub_edge_index[0]]
    dst_nodes = [int(t) for t in sub_edge_index[1]]
    src_tx_ids = [int(graph.tx_id[s].item()) for s in sub_edge_index[0]] if hasattr(graph, "tx_id") else src_nodes
    dst_tx_ids = [int(graph.tx_id[t].item()) for t in sub_edge_index[1]] if hasattr(graph, "tx_id") else dst_nodes

    return {
        "target_definition": "model native prediction at 0.5; not operational threshold",
        "method": explainer.algorithm.__class__.__name__, # Strictly 'PGExplainer'
        "condition": condition,
        "model_seed": 42,
        "tx_id": tx_id,
        "node_idx": int(node_idx),
        "timestep": timestep,
        "probability": direct_prob,
        "predicted_probability": direct_prob,
        "true_label": true_label,
        "num_subgraph_edges": len(sub_edge_mask),
        "edge_identifiers": {
            "source_tx_id": src_tx_ids,
            "target_tx_id": dst_tx_ids,
            "source_node_idx": src_nodes,
            "target_node_idx": dst_nodes,
            "edge_index": [src_nodes, dst_nodes]
        },
        "edge_mask": [float(v) for v in sub_edge_mask],
        "feature_mask": None,
        "note": "PGExplainer in PyG produces edge masks only; node feature attributions are intentionally None."
    }


def main():
    print("=" * 70)
    print("PHASE 1 TASK 2.5: REAL PGEXPLAINER PIPELINE & COMPARISON")
    print("=" * 70)

    graphs_path = Path("data/processed/elliptic_temporal_graphs.pt")
    assert graphs_path.exists(), "Processed graphs missing"
    graphs = torch.load(graphs_path, weights_only=False, map_location="cpu")

    out_dir = Path("results/v3/explanations/pgexplainer")
    if out_dir.exists():
        raise FileExistsError("Refusing to overwrite PG run: results/v3/explanations/pgexplainer")
    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Define evaluation test set: Reference node + up to 50 test nodes from steps 35-49
    # Stated Rule: Labeled nodes from steps 35-49 with >= 1 incoming edge, sampled with seed 42
    eval_candidates = []
    for g_idx in range(34, 49): # timesteps 35 to 49
        g = graphs[g_idx]
        ts = int(g.timestep.item()) if hasattr(g.timestep, "item") else int(g.timestep)
        for n_idx in range(g.num_nodes):
            if g.y[n_idx].item() >= 0:
                deg = (g.edge_index[1] == n_idx).sum().item()
                if deg >= 1:
                    eval_candidates.append((g_idx, n_idx, ts))

    rng = random.Random(42)
    # Reference node: graph index 35 (ts 36), node 145 (tx 199945135)
    ref_item = (35, 145, 36)
    sampled_test_nodes = [ref_item]
    remaining_candidates = [c for c in eval_candidates if c != ref_item]
    num_eval_sample = 25  # Up to 50 test nodes per specification
    sampled_test_nodes.extend(rng.sample(remaining_candidates, num_eval_sample))
    print(f"Selected reference node + {num_eval_sample} test nodes (total {len(sampled_test_nodes)} nodes) across timesteps 35-49.")

    conditions = ["C0", "C1", "C2"]
    comparison_records = []

    for cond in conditions:
        print(f"\nProcessing Condition {cond}...")
        model = get_trained_model(cond, seed=42)

        # Train real PGExplainer on background steps 1-34
        explainer = train_pgexplainer_on_background(model, graphs, epochs=20, lr=0.005, sample_size=20, seed=42)

        # Explain reference node and test nodes
        cond_explanations = []
        for g_idx, n_idx, ts in sampled_test_nodes:
            g = graphs[g_idx]
            pg_res = explain_node_pgexplainer(explainer, model, g, n_idx, condition=cond)
            cond_explanations.append(pg_res)

            # Also run GNNExplainer to compare edge masks
            gnn_res = run_gnnexplainer(model, g, n_idx, model_seed=42, explainer_seed=42, condition=cond, epochs=200)
            
            # Compare edge masks
            pg_edges = np.array(pg_res["edge_mask"])
            gnn_edges = np.array(gnn_res["edge_mask"])

            num_edges = len(pg_edges)
            assert len(gnn_edges) == num_edges, "Edge count mismatch between PGExplainer and GNNExplainer"

            if num_edges >= 2:
                sp_val, _ = spearmanr(pg_edges, gnn_edges)
                spearman_edge = float(sp_val) if np.isfinite(sp_val) else np.nan
            else:
                spearman_edge = np.nan

            top1_match = (int(np.argmax(pg_edges)) == int(np.argmax(gnn_edges))) if num_edges >= 2 else np.nan

            comparison_records.append({
                "condition": cond,
                "timestep": ts,
                "node_idx": n_idx,
                "tx_id": pg_res["tx_id"],
                "num_edges": num_edges,
                "has_ge_3_edges": bool(num_edges >= 3),
                "spearman_edge_rank": round(spearman_edge, 4),
                "top1_edge_match": top1_match,
                "rank_metric_defined": bool(np.isfinite(spearman_edge))
            })

        # Save condition artifact
        out_cond_file = out_dir / f"{cond}_pgexplainer.json"
        with open(out_cond_file, "w", encoding="utf-8") as f:
            json.dump({
                "condition": cond,
                "method": "PGExplainer",
                "training_timesteps": "1-34",
                "target_definition": "model native prediction at 0.5",
                "gnnexplainer_epochs": 200,
                "pgexplainer_epochs": 20,
                "background_sample_size": 20,
                "scope": "pilot; background adequacy not established",
                "evaluation_timesteps": "35-49",
                "total_nodes_explained": len(cond_explanations),
                "reference_node_explanation": cond_explanations[0],
                "all_explanations": cond_explanations
            }, f, indent=2)
        print(f"Saved {cond} PGExplainer artifacts to {out_cond_file}")

    # Save comparison dataframe
    df_comp = pd.DataFrame(comparison_records)
    csv_comp_file = out_dir / "pgexplainer_vs_gnnexplainer_edge_comparison.csv"
    df_comp.to_csv(csv_comp_file, index=False)
    print(f"\nSaved edge mask comparison CSV to {csv_comp_file}")

    # Summary statistics
    total_evaluated = len(df_comp)
    ge_3_count = int(df_comp["has_ge_3_edges"].sum())
    top1_agreement = float(df_comp["top1_edge_match"].mean())
    mean_spearman = float(df_comp[df_comp["num_edges"] >= 2]["spearman_edge_rank"].mean())

    print("\n" + "=" * 50)
    print("EDGE MASK ANALYSIS SUMMARY:")
    print("=" * 50)
    print(f"Total Explained Node Instances: {total_evaluated}")
    print(f"Instances with >= 3 Edges in Subgraph: {ge_3_count} / {total_evaluated} ({ge_3_count/total_evaluated*100:.1f}%)")
    print(f"Overall Top-1 Edge Agreement (GNN vs PG): {top1_agreement:.4f} ({top1_agreement*100:.1f}%)")
    print(f"Mean Edge Rank Spearman (for edges >= 2): {mean_spearman:.4f}")

    # Print summary per condition
    for cond in conditions:
        sub = df_comp[df_comp["condition"] == cond]
        sub_ge3 = sub["has_ge_3_edges"].sum()
        sub_top1 = sub["top1_edge_match"].mean()
        sub_sp = sub[sub["num_edges"] >= 2]["spearman_edge_rank"].mean()
        print(f"  {cond}: ge_3_edges={sub_ge3}/{len(sub)}, top1_match={sub_top1:.4f}, mean_spearman={sub_sp:.4f}")


if __name__ == "__main__":
    main()
