# Claims Ledger — Empirical Verification Matrix

**Project:** Reliability of Post-Hoc Explanations in Imbalance-Corrected GNN Fraud Detection  
**Author:** Sahil Kumar (PES1PG25CA423)  
**Date:** 2026-10-21 (Updated Round 1)  
**Audit Stage:** Forensic Audit & Verification  

---

## Status Classification Taxonomy
- `VERIFIED`: Reproducible from saved code, checkpoints, and datasets within ±0.005 tolerance.
- `UNVERIFIED`: Plausible but lacking multi-seed verification, provenance, or automated test replication.
- `CONTRADICTED`: Directly falsified by code inspection, mathematical contradiction, or invalid methodology.
- `UNSUPPORTED`: Broad speculative assertion, novelty claim, or generalization unsupported by experimental data.

---

## Comprehensive Claims Ledger

| # | File & Line | Claim Description / Text | Claimed Value | Output Artifact / Target | Verification Method / Script | Status | Notes & Evidence |
|---|-------------|--------------------------|---------------|--------------------------|------------------------------|--------|------------------|
| **1** | `PROJECT_SYNOPSIS.md:158` | Elliptic Total Transaction Nodes | 203,769 | `data/raw/elliptic_txs_features.csv` | Direct pandas row count | **VERIFIED** | Matches raw features and classes CSVs exactly. |
| **2** | `PROJECT_SYNOPSIS.md:159` | Total Directed Payment Flow Edges | 234,355 | `data/raw/elliptic_txs_edgelist.csv` | Direct pandas edgelist row count | **VERIFIED** | Exact row count of directed payment edges. |
| **3** | `PROJECT_SYNOPSIS.md:160` | Total Illicit Nodes (Class 1) | 4,545 | `data/raw/elliptic_txs_classes.csv` | Value count on classes CSV | **VERIFIED** | Exactly 4,545 nodes with label '1'. |
| **4** | `PROJECT_SYNOPSIS.md:161` | Total Licit Nodes (Class 2) | 42,019 | `data/raw/elliptic_txs_classes.csv` | Value count on classes CSV | **VERIFIED** | Exactly 42,019 nodes with label '2'. |
| **5** | `PROJECT_SYNOPSIS.md:162` | Total Unknown / Unlabeled Nodes | 157,205 | `data/raw/elliptic_txs_classes.csv` | Value count on classes CSV | **VERIFIED** | Exactly 157,205 nodes with label 'unknown'. |
| **6** | `PROJECT_SYNOPSIS.md:163` | Total Labeled Nodes | 46,564 | `data/raw/elliptic_txs_classes.csv` | Sum of class '1' and '2' | **VERIFIED** | 4,545 + 42,019 = 46,564. |
| **7** | `PROJECT_SYNOPSIS.md:164` | Illicit Percentage of Labeled Nodes | 9.76% | `data/raw/elliptic_txs_classes.csv` | Ratio calculation: 4545 / 46564 | **VERIFIED** | 4,545 / 46,564 = 9.7607% (~9.76%). |
| **8** | `PROJECT_SYNOPSIS.md:165` | Licit-to-Illicit Ratio | 9.25:1 (or 9.24:1) | `data/raw/elliptic_txs_classes.csv` | Ratio calculation: 42019 / 4545 | **VERIFIED** | 42,019 / 4,545 = 9.2451:1 (~9.25:1). |
| **9** | `PROJECT_SYNOPSIS.md:166` | Discrete Blockchain Time Steps | 49 | `data/raw/elliptic_txs_features.csv` | Column 1 unique count | **VERIFIED** | Spans integers 1 through 49 inclusive. |
| **10** | `PROJECT_SYNOPSIS.md:167` | Weakly Connected Components | 49 components | `data/processed/elliptic_temporal_graphs.pt` | Graph slice component inspection | **VERIFIED** | Zero cross-timestep edges; 49 isolated temporal graphs. |
| **11** | `PROJECT_SYNOPSIS.md:168` | Average Total Node Degree | 2.30 | `data/raw/elliptic_txs_edgelist.csv` | Formula: $2 \times |E| / |V|$ | **VERIFIED** | $2 \times 234,355 / 203,769 = 2.29969 \approx 2.30$. |
| **12** | `PROJECT_SYNOPSIS.md:169` | Median Total Node Degree | 2 | `outputs/metrics/degree_by_class.csv` | `src/data_loader.py` degree stats | **VERIFIED** | Confirmed by EDA degree calculation. |
| **13** | `PROJECT_SYNOPSIS.md:170` | Maximum Total Node Degree | 473 | `outputs/metrics/degree_by_class.csv` | `src/data_loader.py` max degree | **VERIFIED** | Max combined in/out degree in network. |
| **14** | `PROJECT_SYNOPSIS.md:176-179` | Feature Structure (Local vs Aggregate) | 93 local + 72 aggregate = 165 features | `data/raw/elliptic_txs_features.csv` | Schema verification in `data_loader.py` | **VERIFIED** | 165 model features (cols 2..166), excluding txId & timestep. |
| **15** | `PROJECT_SYNOPSIS.md:183` | Edges Touching Unlabeled Nodes | ~84.37% of all edges | `data/raw/elliptic_txs_edgelist.csv` | Edge incident node lookup in classes | **VERIFIED** | 197,734 / 234,355 = 84.3737% touch an unlabeled node. |
| **16** | `PROJECT_SYNOPSIS.md:193` | Timesteps 1–34 Labeled Illicit Rate | 11.58% | `data/processed/temporal_masks.pt` | Ratio in dev split (3462 / 29894) | **VERIFIED** | 3,462 / 29,894 = 11.5809% (~11.58%). |
| **17** | `PROJECT_SYNOPSIS.md:194` | Timesteps 35–49 Labeled Illicit Rate | 6.50% | `data/processed/temporal_masks.pt` | Ratio in test split (1083 / 16670) | **VERIFIED** | 1,083 / 16,670 = 6.4967% (~6.50%). |
| **18** | `PROJECT_SYNOPSIS.md:195` | Highest Illicit Rate (Timestep 13) | 35.97% | `outputs/metrics/class_by_timestep.csv` | Timestep 13 class ratio | **VERIFIED** | 291 illicit out of 809 labeled = 35.9703%. |
| **19** | `PROJECT_SYNOPSIS.md:196` | Lowest Illicit Rate (Timestep 46) | 0.28% | `outputs/metrics/class_by_timestep.csv` | Timestep 46 class ratio | **VERIFIED** | 2 illicit out of 712 labeled = 0.2809%. |
| **20** | `PROJECT_SYNOPSIS.md:204-205` | Strict Temporal Split Definition | Train steps 1–34, Test steps 35–49 | `data/processed/temporal_masks.pt` | Train/test index verification | **VERIFIED** | Zero temporal leakage; test graphs untouched during training. |
| **21** | `PROJECT_SYNOPSIS.md:242` | Test Explanation Cohort Scale | ~400 transactions (200 illicit, 200 licit) | `outputs/explanations/` | Cohort directory search | **UNSUPPORTED** | No 400-node cohort artifact was ever created in Phase 0 or 1. |
| **22** | `PROJECT_SYNOPSIS.md:252` | Experimental Design (15 Trained GNN Models) | 3 conditions × 5 random seeds = 15 models | `models/checkpoints/` | Checkpoint directory search | **UNSUPPORTED** | Only seed 42 checkpoints exist for C0, C1, and C2. |
| **23** | `PROJECT_SYNOPSIS.md:253` | Explainer Combinations (30 Combinations) | 15 models × 2 explainers = 30 combinations | `results/` | Artifact directory search | **UNSUPPORTED** | Only single-node reference explanations exist. |
| **24** | `README.md:13` | Class Imbalance Ratio in Overview | 9.24:1 imbalance | `data/raw/elliptic_txs_classes.csv` | Label ratio check | **VERIFIED** | 42,019 / 4,545 = 9.245:1. |
| **25** | `README.md:28` | Streamlit Dashboard Page Count | 6-page Streamlit dashboard | `dashboard/pages/` | Directory file count | **CONTRADICTED** | Repository contains 7 pages (pages 1 to 7). |
| **26** | `README.md:78` | Temporal Separation Enforcement | Steps 1–34 train, 35–49 test | `src/preprocessing.py` | Code inspection | **VERIFIED** | Enforced by `temporal_train_test_split()`. |
| **27** | `paper/ieee_paper_final.md:42` | Paper Feature Split Description | 94 local + 71 aggregated attributes | `paper/ieee_paper_final.md` | Code inspection of `src/data_loader.py` | **CONTRADICTED** | Elliptic dataset has 93 local and 72 aggregate attributes. |
| **28** | `paper/ieee_paper_final.md:70` | C1 Loss Weight Formulation in Paper | $w = N_{\text{licit}}/N_{\text{illicit}} \approx 9.24$ | `models/checkpoints/graphsage_C1_seed42.pt` | Checkpoint metadata inspection | **CONTRADICTED** | Checkpoint was trained with dev set ratio $26,432 / 3,462 = 7.634893$. |
| **29** | `paper/ieee_paper_final.md:86` | Table I: C0 Test F1-Score | F1 = 0.6522 at threshold 0.66 | `outputs/metrics/checkpoint_reproduction_v2.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | CPU forward pass recomputes F1 = 0.6522 (Diff = 0.0000). |
| **30** | `paper/ieee_paper_final.md:86` | Table I: C0 Test Precision | Precision = 0.8548 | `outputs/metrics/graphsage_C0_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields precision = 0.8548 (Diff = 0.0000). |
| **31** | `paper/ieee_paper_final.md:86` | Table I: C0 Test Recall | Recall = 0.5272 | `outputs/metrics/graphsage_C0_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields recall = 0.5272 (Diff = 0.0000). |
| **32** | `paper/ieee_paper_final.md:86` | Table I: C0 Test PR-AUC | PR-AUC = 0.6580 | `outputs/metrics/graphsage_C0_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields PR-AUC = 0.6580 (Diff = 0.0000). |
| **33** | `paper/ieee_paper_final.md:86` | Table I: C0 Test ROC-AUC | ROC-AUC = 0.9083 | `outputs/metrics/graphsage_C0_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields ROC-AUC = 0.9083 (Diff = 0.0000). |
| **34** | `paper/ieee_paper_final.md:86` | Table I: C0 Test MCC | MCC = 0.6547 | `outputs/metrics/graphsage_C0_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields MCC = 0.6547 (Diff = 0.0000). |
| **35** | `paper/ieee_paper_final.md:87` | Table I: C1 Test F1-Score | F1 = 0.6173 at threshold 0.91 | `outputs/metrics/checkpoint_reproduction_v2.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass recomputes F1 = 0.6173 (Diff = 0.0000). |
| **36** | `paper/ieee_paper_final.md:87` | Table I: C1 Test Precision | Precision = 0.7520 | `outputs/metrics/graphsage_C1_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields precision = 0.7520 (Diff = 0.0000). |
| **37** | `paper/ieee_paper_final.md:87` | Table I: C1 Test Recall | Recall = 0.5235 | `outputs/metrics/graphsage_C1_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields recall = 0.5235 (Diff = 0.0000). |
| **38** | `paper/ieee_paper_final.md:87` | Table I: C1 Test PR-AUC | PR-AUC = 0.6116 | `outputs/metrics/graphsage_C1_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields PR-AUC = 0.6116 (Diff = 0.0000). |
| **39** | `paper/ieee_paper_final.md:87` | Table I: C1 Test ROC-AUC | ROC-AUC = 0.9065 | `outputs/metrics/graphsage_C1_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields ROC-AUC = 0.9065 (Diff = 0.0000). |
| **40** | `paper/ieee_paper_final.md:87` | Table I: C1 Test MCC | MCC = 0.6067 | `outputs/metrics/graphsage_C1_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields MCC = 0.6067 (Diff = 0.0000). |
| **41** | `paper/ieee_paper_final.md:88` | Table I: C2 Test F1-Score | F1 = 0.6229 at threshold 0.64 | `outputs/metrics/checkpoint_reproduction_v2.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass recomputes F1 = 0.6229 (Diff = 0.0000). |
| **42** | `paper/ieee_paper_final.md:88` | Table I: C2 Test Precision | Precision = 0.8272 | `outputs/metrics/graphsage_C2_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields precision = 0.8272 (Diff = 0.0000). |
| **43** | `paper/ieee_paper_final.md:88` | Table I: C2 Test Recall | Recall = 0.4995 | `outputs/metrics/graphsage_C2_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields recall = 0.4995 (Diff = 0.0000). |
| **44** | `paper/ieee_paper_final.md:88` | Table I: C2 Test PR-AUC | PR-AUC = 0.6352 | `outputs/metrics/graphsage_C2_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields PR-AUC = 0.6352 (Diff = 0.0000). |
| **45** | `paper/ieee_paper_final.md:88` | Table I: C2 Test ROC-AUC | ROC-AUC = 0.9082 | `outputs/metrics/graphsage_C2_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields ROC-AUC = 0.9082 (Diff = 0.0000). |
| **46** | `paper/ieee_paper_final.md:88` | Table I: C2 Test MCC | MCC = 0.6250 | `outputs/metrics/graphsage_C2_seed42_results.csv` | `scripts/verify_checkpoints_v2.py` | **VERIFIED** | Forward pass yields MCC = 0.6250 (Diff = 0.0000). |
| **47** | `paper/ieee_paper_final.md:98` | Table II: Wilcoxon C1 vs C0 | W = 0.0000, p = 0.0077 | `outputs/metrics/wilcoxon_test_results.csv` | `scripts/compute_wilcoxon.py` | **VERIFIED** | Paired test across 15 timesteps (note: 6 timesteps have F1=0). |
| **48** | `paper/ieee_paper_final.md:99` | Table II: Wilcoxon C2 vs C0 | W = 0.0000, p = 0.0117 | `outputs/metrics/wilcoxon_test_results.csv` | `scripts/compute_wilcoxon.py` | **VERIFIED** | Paired test across 15 timesteps (note: 6 timesteps have F1=0). |
| **49** | `paper/ieee_paper_final.md:100` | Table II: Wilcoxon C2 vs C1 | W = 13.0000, p = 0.2604 | `outputs/metrics/wilcoxon_test_results.csv` | `scripts/compute_wilcoxon.py` | **VERIFIED** | Paired test across 15 timesteps; non-significant divergence. |
| **50** | `paper/ieee_paper_final.md:110` | Table III: C0 vs C1 Consistency | Cosine 0.7273, Spearman 0.5882, Jaccard 0.0000 | `outputs/metrics/C0_vs_C1_vs_C2_explanation_consistency.csv` | `scratch/task2.py` | **CONTRADICTED** | Single-node legacy GNNExplainer run using unseeded node_mask_type='attributes'. |
| **51** | `paper/ieee_paper_final.md:111` | Table III: C0 vs C2 Consistency | Cosine 0.9602, Spearman 0.8638, Jaccard 0.5385 | `outputs/metrics/C0_vs_C1_vs_C2_explanation_consistency.csv` | `scratch/task2.py` | **CONTRADICTED** | Single-node legacy GNNExplainer run using unseeded node_mask_type='attributes'. |
| **52** | `paper/ieee_paper_final.md:112` | Table III: C1 vs C2 Consistency | Cosine 0.6838, Spearman 0.5360, Jaccard 0.0000 | `outputs/metrics/C0_vs_C1_vs_C2_explanation_consistency.csv` | `scratch/task2.py` | **CONTRADICTED** | Single-node legacy GNNExplainer run using unseeded node_mask_type='attributes'. |
| **53** | `paper/ieee_paper_final.md:119-121` | Section III-D: Seed Stability Determinism | Cosine = 1.0000, Jaccard@10 = 1.0000 | `results/_legacy_unverified/metrics/explanation_seed_stability.csv` | Inspection of `scratch/task3.py` | **CONTRADICTED** | Falsified: script reloaded identical checkpoint and evaluated deterministic gradient. |
| **54** | `paper/ieee_paper_final.md:129` | Table IV: C0 GNN vs PGExplainer Agreement | Cosine 0.9975, Spearman 0.9255, Jaccard 0.5385 | `results/_legacy_unverified/metrics/gnnexplainer_vs_pgexplainer_comparison.csv` | Inspection of CSV columns | **CONTRADICTED** | Falsified: compares GNNExplainer_new_api to GNNExplainer_validated. |
| **55** | `paper/ieee_paper_final.md:130` | Table IV: C1 GNN vs PGExplainer Agreement | Cosine 0.9972, Spearman 0.9774, Jaccard 0.5385 | `results/_legacy_unverified/metrics/gnnexplainer_vs_pgexplainer_comparison.csv` | Inspection of CSV columns | **CONTRADICTED** | Falsified: compares GNNExplainer to GNNExplainer. |
| **56** | `paper/ieee_paper_final.md:131` | Table IV: C2 GNN vs PGExplainer Agreement | Cosine 0.9988, Spearman 0.9530, Jaccard 0.6667 | `results/_legacy_unverified/metrics/gnnexplainer_vs_pgexplainer_comparison.csv` | Inspection of CSV columns | **CONTRADICTED** | Falsified: compares GNNExplainer to GNNExplainer. |
| **57** | `paper/ieee_paper_final.md:147` | Novelty Claim: Deterministic Convergence | "attributions reflect deterministic relationships" | Section IV-C | Code inspection | **CONTRADICTED** | Falsified by real GNNExplainer optimization stochasticity. |
| **58** | `paper/ieee_paper_final.md:12` | Novelty Claim: Preserves Structural Fidelity | "imbalance-corrected GNNs preserve explanatory fidelity" | Abstract / Conclusion | Experimental audit | **UNSUPPORTED** | Broad claim unsupported by single-node flawed legacy artifacts. |
| **59** | `paper/ieee_paper_final.md:157` | Novelty Claim: Superiority of Focal Loss | "Focal Loss achieves superior explanation preservation" | Section V Conclusion | Experimental audit | **UNSUPPORTED** | Claim unsupported pending genuine multi-seed cohort evaluation. |
| **60** | `paper/ieee_paper_final.md:160` | Operational Claim: Trustworthy Deployment | "enabling trustworthy deployment in AML intelligence" | Section V Conclusion | System capability audit | **UNSUPPORTED** | Generalization claim beyond empirical scope of single-seed prototype. |
| **61** | `paper/ieee_paper_final.md:166` | Reference [1]: Weber et al. (2019) | Weber et al., arXiv:1908.02591, 2019 | Literature verification | Web / venue search | **VERIFIED** | Genuine, published benchmark paper for Elliptic Bitcoin dataset. |
| **62** | `paper/ieee_paper_final.md:168` | Reference [2]: Hamilton et al. (2017) | Hamilton et al., NeurIPS 2017 | Literature verification | Web / venue search | **VERIFIED** | Genuine, highly cited foundational GraphSAGE publication. |
| **63** | `paper/ieee_paper_final.md:170` | Reference [3]: Lin et al. (2017) | Lin et al., ICCV 2017 | Literature verification | Web / venue search | **VERIFIED** | Genuine foundational publication introducing Focal Loss. |
| **64** | `paper/ieee_paper_final.md:172` | Reference [4]: Ying et al. (2019) | Ying et al., NeurIPS 2019 | Literature verification | Web / venue search | **VERIFIED** | Genuine foundational publication introducing GNNExplainer. |
| **65** | `paper/ieee_paper_final.md:174` | Reference [5]: Luo et al. (2020) | Luo et al., NeurIPS 2020 | Literature verification | Web / venue search | **VERIFIED** | Genuine foundational publication introducing PGExplainer. |
| **66** | `paper/ieee_paper_final.md:176` | Reference [6]: Amara et al. (2022) | Amara et al., Learning on Graphs 2022 | Literature verification | Web / venue search | **VERIFIED** | Genuine benchmark paper introducing GraphFramEx. |
| **67** | `scratch/execute_week9.py:580` | Legacy Reference: Lim et al. (2022) | "Lim et al., Reliability of Explanations for GNNs, IEEE TNNLS 2022" | Scratch script literature search | IEEE Xplore / Web search | **CONTRADICTED** | Synthetic / hallucinated citation; paper does not exist in IEEE TNNLS. Excluded from final paper. |

---

## Document Differences Note
- `paper/ieee_paper_draft.md` and `paper/ieee_paper_final.md` share identical quantitative metrics and table values. The only textual distinction is the presence of `(Draft)` in the title of `ieee_paper_draft.md`.

---

## Summary Counts by Document and Status

| Document | Total Claims | VERIFIED | UNVERIFIED | CONTRADICTED | UNSUPPORTED |
|---|---|---|---|---|---|
| `PROJECT_SYNOPSIS.md` | 23 | 20 | 0 | 0 | 3 |
| `README.md` | 3 | 2 | 0 | 1 | 0 |
| `paper/ieee_paper_final.md` & `draft.md` | 34 | 22 | 0 | 9 | 3 |
| References (Paper & Legacy) | 7 | 6 | 0 | 1 | 0 |
| **Total Master Ledger** | **67** | **50 (74.6%)** | **0 (0.0%)** | **11 (16.4%)** | **6 (9.0%)** |

### Distribution Overview
- **VERIFIED:** 50 claims (Data scale, temporal train/test split, C0/C1/C2 model metrics on test data, Wilcoxon p-values, real academic references).
- **CONTRADICTED:** 11 claims (PGExplainer feature attributions, self-comparison concordance > 0.997, 1.0000 seed stability determinism, 94/71 feature split, pos_weight 9.24 vs 7.63, 6 vs 7 dashboard pages, synthetic Lim reference).
- **UNSUPPORTED:** 6 claims (400-node cohort, 15-model multi-seed design, 30 explainer combos, generalized Focal Loss explanation preservation, broad operational AML trustworthiness).
