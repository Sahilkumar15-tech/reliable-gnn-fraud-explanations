# v3 Explanation Reliability & Cohort Pipeline

## 1. Overview
This pipeline provides offline, reproducible explanation generation and cohort reliability analysis for GraphSAGE models evaluated under three controlled loss conditions:
- **C0**: Standard Binary Cross-Entropy (Baseline)
- **C1**: Class-Weighted BCE
- **C2**: Focal Loss

All explanation artifacts are strictly fingerprinted against current `v3 all-feature` model checkpoints (`results/v3/checkpoints/graphsage_{C0,C1,C2}_all_seed{seed}.pt`) using SHA-256 digests. Stale legacy files lacking matching hashes are rejected from current evidence.

---

## 2. Command Reference

### A. Preflight Dry-Run (Fast Check)
Inspects dependencies, target cohort size, planned run count, and time estimate without executing runs or writing files:
```powershell
python scripts/run_cohort_v3.py --smoke-test --dry-run
```
For a planned full cohort:
```powershell
python scripts/run_cohort_v3.py --dry-run --size 100 --model-seeds 42 123 456 789 1011 --explainer-seeds 42 123 --epochs 200
```

### B. Smoke-Test Execution
Runs a minimal verified cohort (2 held-out transactions: 1 licit, 1 illicit; 2 model seeds: 42, 123; 1 explainer seed: 42; 30 epochs = 12 total explanation runs, ~30–45 seconds):
```powershell
python scripts/run_cohort_v3.py --smoke-test --execute
```

### C. Target Minimal / Full Cohort Execution
To run a larger stratified cohort across all 5 model seeds:
```powershell
# 10 transactions (5 licit, 5 illicit) across all 5 model seeds and 2 explainer seeds (300 runs, ~15-20 min):
python scripts/run_cohort_v3.py --execute --size 10 --model-seeds 42 123 456 789 1011 --explainer-seeds 42 123 --epochs 200

# Full default cohort (100 transactions, 3,000 runs, ~2.5-4 hours):
python scripts/run_cohort_v3.py --execute --size 100 --model-seeds 42 123 456 789 1011 --explainer-seeds 42 123 --epochs 200
```

### D. Single-Transaction 15-Run Alignment (Transaction 199945135)
Runs all 5 explainer seeds (42..46) across C0, C1, and C2 on model seed 42:
```powershell
python scripts/run_transaction_investigation_reliability.py
```

---

## 3. Artifact Locations & File Schemas

| Artifact | Location | Description |
|---|---|---|
| **Cohort Manifest** | `results/v3/cohort/manifest.json` | Run configuration, transactions, stratum class counts, checkpoint SHA-256 digests, and completion status. |
| **Explanation Artifacts** | `results/v3/cohort/{condition}_{model_seed}_{tx_id}_{explainer_seed}.json` | Individual GNNExplainer outputs containing 165-dim feature mask, top-10 indices, 2-hop edge mask, and full provenance. |
| **Pairwise Metrics** | `results/v3/cohort/pairwise_feature_metrics.csv` | Pairwise cosine similarity and top-10 Jaccard similarity across within-model, within-condition, and cross-condition seed pairs. |
| **Node Metrics** | `results/v3/cohort/node_level_descriptive_metrics.csv` | Node-aggregated mean and std of stability metrics. |
| **Completion Marker** | `results/v3/cohort/COMPLETE` | Written atomically only when 100% of planned runs exist and validate. |
| **Single-Tx Live Runs** | `explanations/live/tx_{tx_id}_{cond}_gnnexplainer_seed{es}.json` | Per-transaction live runs for the Transaction Investigation Lab. |
| **Single-Tx Summaries** | `explanations/reliability/tx_{tx_id}_{cond}_reliability_summary.json` | 10-pair explainer stability summary for single transactions. |

### Explanation JSON Schema (12 Required Provenance Fields)
```json
{
  "project_version": "v3",
  "model_version": "v3 all-feature",
  "condition": "C0",
  "model_seed": 42,
  "explainer_seed": 42,
  "method": "GNNExplainer",
  "tx_id": 67546875,
  "node_idx": 4126,
  "timestep": 35,
  "data_split": "test",
  "test_steps": [35, ..., 49],
  "checkpoint_path": ".../graphsage_C0_all_seed42.pt",
  "checkpoint_sha256": "c091077a33bb...",
  "feature_mode": "all",
  "probability": 0.000134,
  "feature_mask": [0.474, ...],
  "top10_feature_indices": [27, 38, ...],
  "edge_identifiers": {"source_tx_id": [...], "target_tx_id": [...]},
  "edge_mask": [0.420, 0.581],
  "feature_fidelity": {"preservation_gap": 0.0008, "removal_drop": 0.155},
  "generation_config": {"epochs": 30, "lr": 0.01, "node_mask_type": "common_attributes"},
  "timestamp": "2026-11-03T...",
  "output_path": ".../results/v3/cohort/C0_42_67546875_42.json",
  "validation_status": "valid"
}
```

---

## 4. Resumption and Fail-Closed Verification

- **Resumption**: Re-running `run_cohort_v3.py` validates each existing artifact file. If the cached JSON exists, contains valid masks, and its `checkpoint_sha256` exactly matches the current model checkpoint, it is reused immediately without re-optimizing.
- **Fail-Closed**: If a run is interrupted or any artifact fails schema validation, the `COMPLETE` file is not created, `manifest.json` marks `"status": "in_progress"` or `"failed"`, and the Overview page reports `"Partial — X/Y expected artifacts validated"`.
- **Atomic Writes**: Each explanation file is written to `.tmp` first, then renamed atomically using filesystem replace to prevent corrupted partial files upon interruption.

---

## 5. Criteria for "Complete"

The dashboard Overview page computes its status dynamically via `load_v3_explanation_status()`. It will display **“Complete”** only when:
1. `results/v3/cohort/manifest.json` exists and declares expected counts.
2. Every expected artifact `{condition}_{model_seed}_{tx_id}_{explainer_seed}.json` exists.
3. Every artifact's `checkpoint_sha256` matches the current checkpoint SHA-256 on disk.
4. `pairwise_feature_metrics.csv` exists and is non-empty.
5. The `results/v3/cohort/COMPLETE` marker file exists.

If any of these conditions fails, the status will show `"Partial — X/Y"` or `"Pending"`.

---

## 6. Methodological Scope & Limitations

1. **Descriptive, not causal**: Explanation stability and cross-condition consistency are descriptive metrics of optimization variability, not causal proof or deployment reliability.
2. **PGExplainer Distinction**: PyG's PGExplainer implementation under phenomenon explanation only predicts **edge masks** (`node_mask_type=None`). It cannot produce 165-dim feature attributions. It is quarantined as an edge pilot.
3. **No Claim from Tiny Cohort**: The 2-transaction smoke test confirms technical pipeline integrity across C0/C1/C2; it does not establish broad population reliability.
4. **Unknown Labels Excluded**: Elliptic transactions with unknown labels ($y = -1$) participate in message passing but are strictly excluded from evaluation and explanation cohort selection.

