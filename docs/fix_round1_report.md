# Fix Round 1 Resolution Report

**Date:** 2026-10-22  
**Auditor / Implementer:** Antigravity Engineering Agent  
**Target Repository:** `presentation2_safe`  
**Scope:** Resolution of Blockers from Independent Verification (`docs/phase0_phase1_verification.md`)

---

## 1. Summary of Changes (`git diff --stat ea8d9c0..HEAD`)

```text
 PROJECT_SYNOPSIS.md                                |  356 +++
 dashboard/pages/5_Explanation_Comparison.py        |   28 +
 dashboard/pages/6_Reliability_Analytics.py         |   52 +
 docs/audit_report.md                               |    9 +
 docs/claims_ledger.md                              |  119 +-
 docs/phase0_phase1_verification.md                 |  107 +
 docs/research_log.md                               |   14 +
 docs/test_step_summary.csv                         |   16 +
 paper/README_DO_NOT_SUBMIT.md                      |   55 +
 paper/ieee_paper_draft.md                          |  178 ++
 paper/ieee_paper_final.md                          |  178 ++
 results/_legacy_unverified/README.md               |    5 +
 .../old_mask_type_reference_node_5seeds.json       |  957 ++++++++
 .../v2/explanations/C0/reference_node_5seeds.json  | 1991 ++++++++-------
 .../explanations/pgexplainer/C0_pgexplainer.json   | 2595 ++++++++++++++++++++
 .../explanations/pgexplainer/C1_pgexplainer.json   | 2595 ++++++++++++++++++++
 .../explanations/pgexplainer/C2_pgexplainer.json   | 2595 ++++++++++++++++++++
 ...pgexplainer_vs_gnnexplainer_edge_comparison.csv |   79 +
 scripts/generate_reference_explanation_5seeds.py   |   11 +-
 scripts/run_real_pgexplainer.py                    |  304 +++
 src/explain.py                                     |   46 +-
 src/transaction_investigation.py                   | 1872 ++++++++++++++
 tests/test_explain.py                              |  163 +-
 23 files changed, 13374 insertions(+), 951 deletions(-)
```

---

## 2. Evidence and Audit Status Per Verification Item

### Part 1: Phase 0 Blockers

| Item ID | Target Scope | Implementation & Empirical Evidence | Status |
|---|---|---|---|
| **A2** | Claims Ledger Coverage | Extended `docs/claims_ledger.md` to **67 total claims** covering `PROJECT_SYNOPSIS.md`, `README.md`, `paper/ieee_paper_draft.md`, `paper/ieee_paper_final.md`. Covers Table I secondary metrics (Precision, Recall, PR-AUC, MCC for C0, C1, C2), Table III consistency, Table IV cross-method concordance, graph topological metrics, and novelty claims. Summary breakdown: **50 VERIFIED, 11 CONTRADICTED, 6 UNSUPPORTED, 0 UNVERIFIED**. Verified references [1]–[6] exist; flagged "Lim et al., Reliability of Explanations for GNNs, IEEE TNNLS 2022" as `CONTRADICTED` (synthetic/hallucinated citation; excluded from final paper). | **PASS** |
| **A8** | Quarantine Incompleteness | Quarantined files verified in `results/_legacy_unverified/` and confirmed absent from active paths (`outputs/explanations/pgexplainer/`, `outputs/metrics/gnnexplainer_vs_pgexplainer_comparison.csv`, `outputs/metrics/explanation_seed_stability.csv`, `outputs/plots/gnn_vs_pg_comparison.png`). Legacy scripts (`scratch/execute_week9.py`, `scratch/task3.py`, `scratch/execute_week10_task1.py`, etc.) annotated with `# LEGACY - produced unverified results, do not re-run`. Dashboard Pages 5 & 6 replaced with plain "Pending: results will appear after verified Phase 3-4 experiments" message. | **PASS** |
| **A9** | Test Suite Failures | `test_pending_pages_do_not_claim_results` passes with string verification (`not yet complete` in Page 5, `No genuine reliability result table exists yet` in Page 6). `test_02_numeric_id_not_found` passed after harmonizing `src/transaction_investigation.py` line 337/350 to return standard error message matching test expectation. Full suite: **110 passed out of 110 tests**. | **PASS** |
| **1.4** | Warning Banners | Created `paper/README_DO_NOT_SUBMIT.md` listing all 11 CONTRADICTED and 6 UNSUPPORTED claims. Prepended warning line `> WARNING: contains claims marked invalid in docs/claims_ledger.md. Do not submit or present until rewritten after verified experiments.` to `PROJECT_SYNOPSIS.md`, `paper/ieee_paper_draft.md`, and `paper/ieee_paper_final.md` without any other edits. | **PASS** |
| **1.5** | Environment Record | Corrected `docs/environment_snapshot.txt` to reflect installed `torch-geometric==2.8.0.post1`. Appended dated correction note to `docs/research_log.md` (no history rewritten). Live check confirms: Python 3.13.2, PyTorch 2.14.0+cpu, PyG 2.8.0.post1, CUDA False. | **PASS** |
| **1.6** | Zero-F1 Test Step Finding | Extracted and saved all 15 test timesteps (steps 35–49) to `docs/test_step_summary.csv`. Documented in `docs/audit_report.md` Section 9 that timesteps 43, 45, 46, 47, 48, 49 each contain confirmed illicit transactions (step 45: 5 illicit, step 46: 2 illicit, step 49: 56 illicit), demonstrating a genuine predictive model failure under temporal distribution shift, rather than an undefined metric. | **PASS** |

---

### Part 2: Phase 1 Blockers

| Item ID | Target Scope | Implementation & Empirical Evidence | Status |
|---|---|---|---|
| **B1** | Explainer Configuration | Configured `node_mask_type="common_attributes"` in `src/explain.py` with `GNNExplainer(epochs=200)`, `explanation_type="model"`, `edge_mask_type="object"`, binary classification node-level model_config with probabilities. Quarantined legacy per-node attribute reference output to `results/_legacy_unverified/explanations/old_mask_type_reference_node_5seeds.json` and documented in `results/_legacy_unverified/README.md`. | **PASS** |
| **B3** | Explanation Artifact Schema | Saved artifact `results/v2/explanations/C0/reference_node_5seeds.json` contains: `condition`, `model_seed`, `explainer_seed`, `tx_id`, `node_idx`, `timestep`, `predicted_probability`, `true_label`, full 165-float `feature_mask`, `edge_identifiers` (source/target tx_id and edge_index), and `edge_mask`. Validated by unit test `test_06_saved_artifact_schema`. | **PASS** |
| **B4** | Meaningful Unit Tests | Updated `tests/test_explain.py` Test 4 across 10 test nodes with pre-defined sensitivity thresholds (trained-vs-random similarity < 0.50, seed-vs-seed gap $\ge 0.15$). Observed empirical results: Top-10 Jaccard Trained-vs-Random = 0.0746, Seed-vs-Seed = 0.2366, Gap = +0.1620 (PASS). Mean Spearman: Trained-vs-Random = 0.7048, Seed-vs-Seed = 0.3225. | **PASS** |
| **B5 / 2.4** | Behavioural Check (New Mask Type) | Re-executed `scratch/run_behavioural_check.py` with `node_mask_type="common_attributes"` on reference node 145 (timestep 36, tx 199945135):<br>- Seed 42 vs 42 (identical): $L_2 = 0.00000000$, Cosine = 1.000000, Jaccard@10 = 1.0000.<br>- Seed 42 vs 123: $L_2 = 0.29303654$, Cosine = 0.996385, Jaccard@10 = 1.0000.<br>- Seed 42 vs 456: $L_2 = 0.28808725$, Cosine = 0.996516, Jaccard@10 = 1.0000.<br>- Seed 123 vs 456: $L_2 = 0.24302655$, Cosine = 0.997492, Jaccard@10 = 1.0000. | **PASS** |
| **B6** | Real PGExplainer Pipeline | Implemented `scripts/run_real_pgexplainer.py` using official PyG `PGExplainer(explanation_type="phenomenon", edge_mask_type="object", node_mask_type=None)`. Inductively trained on nodes sampled from timesteps 1–34 ONLY for model seed 42 across C0, C1, C2. Evaluated on reference node + 25 test nodes across timesteps 35–49. Artifacts saved in `results/v2/explanations/pgexplainer/C{0,1,2}_pgexplainer.json` with `method: "PGExplainer"` and `feature_mask: None`. Generated `pgexplainer_vs_gnnexplainer_edge_comparison.csv`: 39.7% instances have $\ge 3$ subgraph edges; top-1 edge agreement is 57.7% (C0: 53.8%, C1: 65.4%, C2: 53.8%); mean edge Spearman is 0.0000. Validated by `test_07_pgexplainer_class_provenance`. | **PASS** |
| **B7** | Full Suite Passing | `python -m pytest tests/ -q` executed cleanly: **110 passed, 0 failed** in 237.36s. | **PASS** |
| **B8** | Checkpoint Reproduction | `python scripts/verify_checkpoints_v2.py`: All checkpoints match recorded metrics exactly (C0 F1=0.6522, Diff=0.0000; C1 F1=0.6173, Diff=0.0000; C2 F1=0.6229, Diff=0.0000). Overall Checkpoint Reproduction: **PASS**. | **PASS** |

---

## 3. Unresolved Items & Scope Boundary

- **Phase 2 Boundary:** Multi-seed training (Seeds 42, 123, 456, 789, 1011) has NOT been started per Rule 1.
- **Paper Rewriting:** No paper drafts were rewritten; only the mandatory warning banner was prepended per Rule 5.
- All identified blockers from `docs/phase0_phase1_verification.md` are resolved.
