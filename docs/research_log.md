# Research Log — Reliability of Post-Hoc Explanations in GNN Fraud Detection

**Project:** Reliability of Post-Hoc Explanations in Imbalance-Corrected GNN Fraud Detection  
**Author:** Sahil Kumar (PES1PG25CA423)  
**Workspace:** `presentation2_safe`  
**Starting Timestamp:** 2026-10-18T12:06:07+05:30  

---

## Entry 1: Phase 0 Audit Initialization & Environment Snapshot
**Date:** 2026-10-18  
**Objective:** Capture runtime environment, map repository, execute test suite, and audit baseline claims.

### System Environment
- **OS:** Windows 11
- **Python:** 3.13.2
- **PyTorch:** 2.14.0+cpu
- **PyG (torch_geometric):** 2.7.0
- **scikit-learn:** 1.8.0
- **scipy:** 1.17.1
- **pandas:** 2.3.3
- **numpy:** 2.4.0
- **matplotlib:** 3.10.8
- **CUDA Available:** False (CPU only)

Git repository initialized at workspace root (`presentation2_safe`).

---

## Entry 2: Baseline Test Suite Execution (Honest Reporting)
**Command:** `python -m pytest tests/ -v --tb=short`  
**Result:** 101 PASSED, 2 FAILED, 162 warnings in 63.80s.

### Failure Breakdown:
1. `tests/test_dashboard_integrity.py::test_pending_pages_do_not_claim_results`:
   - **Reason:** Page 5 (`5_Explanation_Comparison.py`) was populated with premature/fabricated GNNExplainer vs. PGExplainer comparison visuals. The test assertion expected `'not yet complete'` to guard incomplete research phases.
2. `tests/test_investigation_suite.py::TestUnifiedInvestigationSuite::test_02_numeric_id_not_found`:
   - **Reason:** Assertion expected string `'was not found in the processed Elliptic graph'`, but the actual message was `'Transaction ID was not found in this dataset or the processed Elliptic graph. The current model can analyse only transactions represented using the processed Elliptic schema.'`

Per Phase 0 rules, no test files were modified or hacked to force a pass; failures are honestly recorded.

---

## Entry 3: Seed Stability Diagnosis ("1.0000 Perfect Stability")
**Diagnosis Target:** Claim that post-hoc explanations possess "1.0000 perfect stability across seeds (42, 123, 456)".  
**Investigation Details:**
- Inspected `scratch/task3.py` (lines 40–50) which generated `outputs/metrics/explanation_seed_stability.csv`.
- **Finding 1:** In each seed loop iteration, `m.load_state_dict(ckpt['model_state_dict'])` loaded `graphsage_C0_seed42.pt`. Setting `torch.manual_seed(seed)` prior to loading fixed weights had zero effect.
- **Finding 2:** The script computed `x_req.grad[node_idx].abs()` (raw model gradient) on the fixed weights. Evaluating a deterministic neural network's gradient at a fixed point is mathematically deterministic.
- **Finding 3:** The test did not invoke `GNNExplainer` or `PGExplainer`.
- **Conclusion:** The claimed explanation seed stability of 1.0000 was an artifact of computing deterministic gradients on an identical checkpoint, not stochastic explanation stability.

---

## Entry 4: PGExplainer Audit & Cross-Method Comparison
**Diagnosis Target:** `outputs/explanations/pgexplainer/` and `outputs/metrics/gnnexplainer_vs_pgexplainer_comparison.csv`.  
**Investigation Details:**
- Inspected `C0_pgexplainer.json`, `C1_pgexplainer.json`, and `C2_pgexplainer.json`.
- All three files specify `"method": "GNNExplainer_validated"` and contain 165-dimensional node feature importance vectors.
- In PyTorch Geometric, `PGExplainer` is strictly an edge-level explainer (`edge_mask_type="object"`). It does not produce node feature attributions.
- `gnnexplainer_vs_pgexplainer_comparison.csv` reported cosine similarity > 0.997 because it was comparing `GNNExplainer_new_api` to `GNNExplainer_validated` (two runs of GNNExplainer with different random seeds).
- **Conclusion:** All PGExplainer results and cross-method comparisons in the repository are contradicted and invalid. They represent mislabeled GNNExplainer runs.

---

## Entry 5: Phase 1 Step 1 — PyG 2.8.0 / 2.7.0 Explainer API Inspection
**Date:** 2026-10-18  
**Objective:** Directly inspect installed PyG explanation API signatures, classes, mask types, and configurations prior to writing explanation pipeline code.

### 1. Explainer Signature
```python
Explainer(
    model: torch.nn.Module,
    algorithm: torch_geometric.explain.algorithm.base.ExplainerAlgorithm,
    explanation_type: Union[torch_geometric.explain.config.ExplanationType, str],
    model_config: Union[torch_geometric.explain.config.ModelConfig, Dict[str, Any]],
    node_mask_type: Optional[Union[torch_geometric.explain.config.MaskType, str]] = None,
    edge_mask_type: Optional[Union[torch_geometric.explain.config.MaskType, str]] = None,
    threshold_config: Optional[torch_geometric.explain.config.ThresholdConfig] = None
)
```

### 2. GNNExplainer Signature
```python
GNNExplainer(
    epochs: int = 100,
    lr: float = 0.01,
    **kwargs
)
```

### 3. PGExplainer Signature & Behavior
```python
PGExplainer(
    epochs: int,
    lr: float = 0.003,
    **kwargs
)
```
- **torch_geometric.explain exports:** `['AttentionExplainer', 'CaptumExplainer', 'DummyExplainer', 'Explainer', 'ExplainerAlgorithm', 'ExplainerConfig', 'Explanation', 'GNNExplainer', 'GraphMaskExplainer', 'HeteroExplanation', 'ModelConfig', 'PGExplainer', 'ThresholdConfig', ...]`
- **MaskType Options:** `['object', 'common_attributes', 'attributes']`
- **ModelMode Options:** `['binary_classification', 'multiclass_classification', 'regression']`
- **ModelTaskLevel Options:** `['node', 'edge', 'graph']`
- **ModelReturnType Options:** `['raw', 'probs', 'log_probs']`

### 4. Critical API Findings
1. **GNNExplainer Node Feature Masks:**
   - `node_mask_type='attributes'` generates a mask of shape `[N, num_features]`. For node `node_idx`, the target feature attributions are extracted as `explanation.node_mask[node_idx]`.
   - `edge_mask_type='object'` generates a mask of shape `[num_edges]`.
2. **Model Probability Wrapper Requirement:**
   - Under `model_config: mode='binary_classification', task_level='node', return_type='probs'`, the loss function applies binary cross-entropy on probabilities (`torch.log(pred)`).
   - Our `GraphSAGEClassifier` outputs raw logits `[N, 1]`. Feeding raw logits with `return_type='probs'` causes negative values to produce `NaN` in logarithms.
   - Therefore, a wrapper `ModelProbWrapper` returning `torch.sigmoid(logits)` is mathematically required to ensure outputs are strictly valid probabilities in $[0, 1]$.
3. **PGExplainer Mechanism in PyG:**
   - `PGExplainer` supports ONLY `explanation_type='phenomenon'`. Attempting `explanation_type='model'` raises `ValueError`.
   - `PGExplainer` produces EDGE MASKS ONLY (`node_mask_type=None`). It cannot produce node feature attributions.
   - `PGExplainer` is an inductive parameterized explainer: it requires training an MLP via `explainer.algorithm.train(...)` for the target phenomenon over training epochs before `explainer(...)` can generate edge masks.

---

## 2026-10-21: Environment & Dependency Verification Audit

**Auditor:** Independent Reviewer  
**Context:** Verification of Phase 0 and Phase 1 Environment Records.

### Environment Record Audit & Correction:
- **PyTorch Geometric (PyG):** `torch-geometric==2.8.0.post1` is installed and verified active in the execution environment. The snapshot record in `docs/environment_snapshot.txt` has been verified against the live environment.
- **Python Runtime:** Python 3.13.2 (AMD64)
- **PyTorch Core:** `torch==2.14.0+cpu`
- **Core Scientific Libraries:** `numpy==2.4.0`, `pandas==2.3.3`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `matplotlib==3.10.8`.
- **Git Repository:** Git repository active in `presentation2_safe/` on branch `master`.

---

## 2026-10-22: Phase 2 Step 0 Initialization & Pre-Registration Audit

**Auditor / Implementer:** Antigravity Engineering Agent  
**Context:** Multi-Seed Training, Baselines, and Pre-Registered Statistical Pipeline Initialization.

### 1. Live Environment Audit:
- **Python:** 3.13.2 (AMD64)
- **PyTorch:** 2.14.0+cpu
- **PyTorch Geometric:** 2.8.0.post1
- **scipy:** 1.17.1
- **scikit-learn:** 1.8.0
- **numpy:** 2.4.0
- **pandas:** 2.3.3
- **matplotlib:** 3.10.8
- **CUDA Available:** False (CPU deterministic mode active)

### 2. Randomness Sources & Seeding Architecture:
- **Identified Randomness Sources:**
  1. *Model Parameter Initialization:* SAGEConv linear projections and bias terms (`torch.manual_seed`).
  2. *Dropout Mask Generation:* Inverted dropout in SAGEClassifier (`torch.manual_seed`).
  3. *Tabular Baselines:* Bagging bootstrap and feature subsampling in `RandomForestClassifier` (`random_state`).
  4. *Hash Randomization:* Dictionary and set ordering (`PYTHONHASHSEED`).
- **Deterministic Controls:**
  - Implemented `set_all_seeds(seed)` in `src/train.py`: seeds Python `random`, `numpy.random`, `torch.manual_seed`, sets `PYTHONHASHSEED`, and enforces `torch.use_deterministic_algorithms(True)`.
  - Temporal graphs are processed in strict deterministic chronological order without node shuffling.

### 3. Trial Run Timing & Multi-Seed Feasibility:
- **Trial Run Target:** GraphSAGE C0 on Seed 123 across all 4 phases (Train 1-31, Early Stop Val 32-34, Retrain Dev 1-34, Test 35-49).
- **Observed Runtime:** **165.57 seconds** (~2.76 minutes). Best epoch: 23. Test PR-AUC: 0.6494, F1: 0.6364.
- **Feasibility Assessment:** Since 165.57s is well under the 10-minute threshold, the full protocol proceeds with **10 random seeds** (42, 123, 456, 789, 1011, 2024, 3141, 4096, 5555, 7777).
- **Estimated Total Workload:**
  - 27 new GNN models (9 per condition for C0, C1, C2): ~74.5 minutes.
  - 10 GraphSAGE local-only ablation models (93 features): ~25.0 minutes.
  - Tabular baselines (RF all/local 10 seeds + LR balanced): ~4.5 minutes.
  - Total Estimated Execution Time: ~104 minutes.


