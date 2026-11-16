# Quarantined Legacy Unverified Results

**Date of Quarantine:** 2026-10-18  
**Auditor:** ML Research Engineer / Sahil Kumar (PES1PG25CA423)  
**Status:** UNVERIFIED & CONTRADICTED — QUARANTINED FROM EXPERIMENTAL PAPERS

---

## 1. Overview

Per MCA Capstone Research Integrity Protocol, no invalid, fabricated, or mathematically misrepresented artifacts may be cited as empirical evidence in research publications. During the Phase 0 audit of repository `presentation2_safe`, four critical artifacts were identified as invalid and quarantined to this directory:

1. `explanations/pgexplainer/C0_pgexplainer.json`, `C1_pgexplainer.json`, `C2_pgexplainer.json`
2. `metrics/gnnexplainer_vs_pgexplainer_comparison.csv`
3. `metrics/explanation_seed_stability.csv`
4. `plots/gnn_vs_pg_comparison.png`

---

## 2. Root Cause Analysis & Justification for Quarantine

### A. Misbranded PGExplainer Outputs
- **Original Claim:** PGExplainer was executed across C0, C1, and C2 on reference transaction `199945135`, producing 165-dimensional node feature importances with high fidelity.
- **Audit Findings:**
  1. The files contain `"method": "GNNExplainer_validated"`.
  2. In PyTorch Geometric (`torch_geometric.explain.algorithm.PGExplainer`), PGExplainer is configured with `edge_mask_type="object"` and does not produce node feature attributions.
  3. The generation script (`scratch/execute_week10_task1.py` and `scratch/week10_task1.py`) substituted a second run of `GNNExplainer` under the PGExplainer file path.
- **Verdict:** CONTRADICTED. This is not PGExplainer data.

### B. Cross-Method Agreement (Cosine > 0.997)
- **Original Claim:** Cross-method agreement between GNNExplainer and PGExplainer yielded Cosine Similarity > 0.997 and Spearman $\rho > 0.92$.
- **Audit Findings:**
  - `gnnexplainer_vs_pgexplainer_comparison.csv` reveals the comparison columns: `gnn_method: GNNExplainer_new_api` vs `pgx_method: GNNExplainer_validated`.
  - The comparison was conducted between two GNNExplainer runs on the same model with different seeds, not between two distinct post-hoc explanation algorithms.
- **Verdict:** INVALID / CONTRADICTED.

### C. "1.0000 Perfect Seed Stability"
- **Original Claim:** Post-hoc explanation seed stability across random seeds (42, 123, 456) was claimed to be a perfect 1.0000 (Cosine = 1.0000, Jaccard@10 = 1.0000).
- **Audit Findings:**
  - Code inspection of `scratch/task3.py` (lines 40–50) showed:
    ```python
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = GraphSAGEClassifier(...)
        ckpt = torch.load('models/checkpoints/graphsage_C0_seed42.pt', ...)
        m.load_state_dict(ckpt['model_state_dict'])
        fi = get_feat_importance_gradient(m, x, edge_index, ref_node_idx)
    ```
  - `m.load_state_dict` overwrote model weights with the identical checkpoint every iteration.
  - `get_feat_importance_gradient` simply executed `x_req.grad[node_idx].abs()`, which is a deterministic gradient evaluation.
  - It did not run GNNExplainer or PGExplainer.
- **Verdict:** INVALID METHODOLOGY. Measuring deterministic gradients of fixed weights yields 1.0000 by mathematical definition, not explainer stability.

### D. Deprecated Node Mask Type ("attributes" vs "common_attributes")
- **Quarantined Artifact:** `explanations/old_mask_type_reference_node_5seeds.json` (SHA-256: `726ba1f0e8f546b7359e1fc7b31f486e7456a510156fea24dd8279bc4d8deaf9`)
- **Reason for Quarantine:** Generated using PyG `node_mask_type='attributes'` which optimized a per-node feature matrix `[N, 165]` across the graph and sliced `exp.node_mask[node_idx]`, and omitted edge masks and true label metadata from the JSON payload. Replaced by `common_attributes` (shared 165-dim feature mask matching Phase 4 subgraph masking) with full artifact schema (B1, B3).

---

## 3. Preservation Notice
Per Rule 2 of the MCA Research Protocol, these files are strictly preserved for historical transparency and audit trail verification, but MUST NOT be utilized for any publication, evaluation table, or thesis claims.

