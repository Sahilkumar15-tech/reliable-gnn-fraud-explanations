# Independent Project Quality Audit, Bug Hunt & Scientific Review

**Repository:** `FINAL_Presentation2_Project_Investigation_Lab/presentation2_safe`  
**Reviewer:** Independent Senior Software Quality & Scientific ML Reviewer  
**Date of Audit:** October 22, 2026  
**Operating System & Environment:** Windows 11, Python 3.13.2, PyTorch 2.14.0+cpu, PyG 2.8.0.post1, scikit-learn 1.8.0, Streamlit 1.58.0  
**Overall Quality Score:** **54 / 100** (Grade: D / High Academic Risk)

---

## 1. Executive Summary

This independent, read-only audit examined every component of the repository ahead of Phase 2 (multi-seed training). Testing spanned data and graph invariants, loss functions and models, test suites and mutation testing, headless Streamlit execution, repository hygiene, and experimental methodology.

### Overall Verdict
The repository possesses a well-structured foundational graph construction pipeline and strong topological data hygiene (zero cross-timestep leakage, exact raw-to-graph feature and edge matching, and strictly split test boundaries). However, **the scientific and explainability claims of the project are severely compromised**. Crucial explainability findings previously asserted (e.g., deterministic 1.0000 seed stability, GNN-to-PGExplainer concordances > 0.997) were artifacts of invalid scripts; explanations from a randomly initialized model correlate strongly with the trained model (Spearman $\rho = 0.6711$); and a single degenerate 3-node transaction (`txId=199945135`) was cherry-picked to represent explanation fidelity. Furthermore, Random Forest tabular baselines vastly outperform all GraphSAGE variants ($F_1 = 0.8226$ vs. $0.6522$), and models suffer a catastrophic temporal collapse across test timesteps 43–49 where 40% of test steps yield $F_1 = 0.0000$.

### Top 5 Strengths
1. **Flawless Graph Invariant & Feature Mapping:** Independent tracing of 10 sampled nodes (5 licit, 5 illicit) directly against raw CSVs showed zero feature discrepancies ($\text{max\_diff} = 0.0$), exact label assignment, matching in/out degrees, and zero edge duplicates or self-loops across 203,769 nodes and 234,355 edges.
2. **Leakage-Safe Temporal Graph Partitioning:** Preprocessing `StandardScaler` is strictly fit on development steps (1–34). Test steps (35–49) contain 16,670 labeled nodes (1,083 illicit, 15,587 licit) with zero overlap in nodes or timestamps.
3. **Exact Mathematical Implementation of Focal Loss & Weighted BCE:** `FocalLoss` matches an independent hand-calculated mathematical reference to $2.25 \times 10^{-10}$, and `WeightedBCELoss` matches PyTorch's native `BCEWithLogitsLoss(pos_weight=...)` identically.
4. **Transparent Internal Audit Trails:** The repository maintains an explicit `docs/claims_ledger.md` and `paper/README_DO_NOT_SUBMIT.md` that candidly catalog retracted claims and past spoofed benchmarks.
5. **Robust Headless Interactive Forensics Lab:** Streamlit Page 7 (`7_Transaction_Investigation_Lab.py`) executes 2D/3D ego-graph extraction and interactive topological inspection without unhandled exceptions on extreme and adversarial inputs.

### Top 5 Critical Problems
1. **Explainer Saliency Sanity Check Failure (Adebayo et al., NeurIPS 2018):** Explanations produced by GNNExplainer on a completely untrained, randomly initialized GraphSAGE model correlate with the trained model's explanations at Spearman $\rho = 0.6711$. Attributions reflect graph degree and adjacency priors rather than learned fraud patterns.
2. **Cherry-Picked Reference Transaction (Tx 199945135 / Node 145):** The demonstration transaction used for presentation claims has an isolated 2-hop neighborhood of only 3 nodes and 2 edges, artificially yielding near-perfect stability ($Jaccard = 1.0$), while random test nodes exhibit severe explanation instability across seeds ($Jaccard$ as low as $0.0526$, mean $0.4155$).
3. **Severe Temporal Collapse in Fraud Detection (Timesteps 43–49):** While pooled test $F_1$ is $0.6522$ for C0, step-by-step evaluation reveals that 6 of 15 test steps (40.0%) produce $F_1 = 0.0000$, and 7 of 15 (46.7%) produce $F_1 \le 0.0556$, missing all illicit transactions following the regime shift at step 43.
4. **Validation Label Leakage into C1 Phase 1 Training:** In `scripts/train_gnn_condition.py:82`, `compute_pos_weight(dev_full)` calculates class weights over timesteps 1–34 (which includes validation steps 32–34) during Phase 1 training (steps 1–31), leaking validation label prevalence into early stopping and learning dynamics.
5. **Toothless & Mock Unit Tests:** The test suite (110 tests) features toothless tests such as `tests/test_models.py:62` which tests `FocalLoss` with only `assertIsNotNone(crit_f)`. Mutation testing revealed that completely replacing `FocalLoss.forward()` with a return of `0.0` causes zero test failures.

---

## 2. Feature Inventory and Functional Test Matrix

| Inventory Item / Function | Module / Script | Test Procedure | Actual Result | Status | Notes |
|---|---|---|---|---|---|
| Raw CSV Loading & Counts | `src/data_loader.py` | Count rows in raw `elliptic_txs_classes.csv` | 203,769 rows: 157,205 unk, 42,019 licit, 4,545 illicit | **PASS** | Matches graph build exactly |
| Node ID & Label Mapping | `src/graph_builder.py` | Independent trace of 10 nodes (5 illicit, 5 licit) against raw CSVs | $\text{max\_diff} = 0.0$ on all 165 features; degrees & labels match 100% | **PASS** | Clean 0-indexed mapping |
| Edge Invariants | `src/graph_builder.py` | Check index bounds, direction, duplicates, self-loops, cross-timestep | Min 0, Max 203,768; 0 self-loops; 0 duplicates; 0 cross-step edges | **PASS** | Adjacency strictly within timesteps |
| Feature Scaler Fitting | `src/preprocessing.py`, `src/train.py` | Grep every `fit` / `fit_transform` across repo | Fitted strictly on steps 1–34 (or fold train 1–31). Test never fitted | **PASS** | No scaler leakage into test split |
| Temporal Mask Boundaries | `src/graph_builder.py` | Evaluate `temporal_masks.pt` against timesteps | Dev: 1–34 (29,894 nodes); Test: 35–49 (16,670 nodes); 0 overlap | **PASS** | Test strictly isolated |
| GraphSAGE Forward & Predict | `src/models.py` | Feed synthetic tensor $(10, 165)$ and verify outputs | `forward` outputs raw logits $[-0.758, 0.434]$; `predict_proba` strictly $[0.319, 0.607]$ | **PASS** | No double-sigmoid |
| FocalLoss Implementation | `src/models.py` | Compare against analytical hand-computed float reference | Mean loss diff $2.25 \times 10^{-10}$; sum diff $4.49 \times 10^{-10}$ | **PASS** | Exact mathematical match |
| WeightedBCELoss Implementation | `src/models.py` | Compare against PyTorch `BCEWithLogitsLoss(pos_weight=...)` | Absolute difference $0.00000000$ | **PASS** | Matches native PyTorch |
| Training pos_weight Scope | `scripts/train_gnn_condition.py` | Check inputs to `compute_pos_weight` in Phase 1 | `compute_pos_weight(dev_full)` uses steps 1–34 during Phase 1 (1–31) | **FAIL** | Leaks val steps 32–34 into Phase 1 loss |
| Unknown Nodes Loss Exclusion | `src/train.py` | Pass synthetic graph with labeled & unknown nodes to `train_graphsage_step` | Loss computed strictly on labeled mask; unknown nodes backprop 0 loss | **PASS** | Unknown nodes contribute only to message-passing |
| Early Stopping & Threshold Selection | `scripts/train_gnn_condition.py` | Trace validation evaluation loop | Early stopping on val steps 32–34 (PR-AUC); threshold tuned on steps 32–34 | **PASS** | Test split 35–49 untouched during tuning |
| Model Seed Reproducibility | `scripts/verify_seed_reproducibility.py` | Run script or inspect checkpoint round trip | Evaluated eval vs. eval mode: max diff $0.0$. In train mode, dropout causes divergence | **PASS** | Deterministic in eval mode |
| Checkpoint Save & Load | `src/train.py` | Save state dict, reload into fresh model, evaluate | Max output diff $0.0$ when both in `eval()` mode | **PASS** | Clean round trip |
| Metric Functions vs. Scikit-Learn | `src/evaluate.py` | Compare precision, recall, F1, PR-AUC, ROC-AUC, MCC against sklearn | Precision, Recall, F1, ROC-AUC, MCC match to $0.0$; PR-AUC uses trapezoidal AUC | **PASS** | Minor convention note: PR-AUC is `auc(r, p)` vs `average_precision_score` |
| Test Confusion Matrix Totals | `outputs/metrics/` | Sum $TN+FP+FN+TP$ across all 4 prediction files | Sum $= 16,670$ for C0, C1, C2, RF, LR; illicit $= 1,083$, licit $= 15,587$ | **PASS** | Arithmetic invariants verified |
| Zero / Low Illicit Edge Cases | `src/evaluate.py` | Pass arrays with 0 illicit and 1 illicit instances | Returns 0.0 without crash; warning logged | **PASS** | Graceful degradation |
| Explanation Artifact Schema | `explanations/live/` | Parse C0, C1, C2 live JSON explanation files | C0/C1 use `source_tx_id`/`target_tx_id`; C2 uses `source`/`target` (node indices) | **FAIL** | Schema breaking inconsistency in C2 |
| Explanation Edge-to-TxId Mapping | `src/transaction_investigation.py` | Verify 3 live explanations against raw edgelist | Tx 100795612 edge `67626541 -> 100795612` exists in raw edgelist | **PASS** | Topologically verified |
| Saliency Randomization Test | `src/explain.py` | Compare GNNExplainer on trained vs random model | Spearman $\rho = 0.6711$ between trained and random model masks | **FAIL** | Fails Adebayo sanity check |
| Explainer Seed Stability Across Nodes | `src/explain.py` | Compare multi-seed top-10 Jaccard across 10 random nodes | Node 41 has $J=1.0$; Node 15 has $J=0.0526$; Mean $J=0.4155$ | **FAIL** | Explanation stability is non-uniform and node-dependent |
| Headless Dashboard Execution | `dashboard/` | Run `AppTest.from_file()` on all 13 dashboard files | 11 pages pass; Page 2 (`2_Model_Performance.py`) hangs/times out (>30s) | **FAIL** | Performance bottleneck |
| Dashboard Interactive Inputs | `dashboard/pages/7_...` | Test negative, non-numeric, empty, long strings on Page 7 | No uncaught crash; shows warning and zero matches | **PASS** | Handles edge cases cleanly |
| Hardcoded Metric Literals | `dashboard/pages/3_...` | Grep hardcoded floats across dashboard pages | Page 3 hardcodes `0.8226`, `0.7953`, `0.6522`, `0.6173`, `0.6580`, `0.6116` | **FAIL** | Disagrees with dynamic re-runs |
| Integrity Script Execution | `scripts/check_presentation2_integrity.py` | Run script from CLI | Exits with error: flags `np.random.seed` as "fallback masks" | **FAIL** | False positive in test logic |
| Week 10 Report Execution | `scripts/week10_completion_report.py` | Run script from CLI | Crashes with `FileNotFoundError: gnnexplainer_vs_pgexplainer_comparison.csv` | **FAIL** | Unhandled missing file |
| Requirements Completeness | `requirements.txt` | Compare imported libraries vs pinned packages | Core dependencies pinned; PyG versions require pre-compiled wheels | **PASS** | Standard environment |
| Full Pytest Suite | `tests/` | Run `python -m pytest tests/ -v` | 110 passed, 346 warnings in 289.16s (4:49) | **PASS** | Suite passes, but contains toothless tests |
| Mutation Testing: FocalLoss | `tests/test_models.py` | Mutate `FocalLoss.forward` to return `0.0` | Test suite still reports 100% PASS (Failure count: 0) | **FAIL** | Test does not exercise `.forward()` |
| Mutation Testing: Mask Leakage | `tests/test_graph_builder.py` | Mutate `generate_temporal_masks` to leak step 35 into train | Test suite still reports 100% PASS (Failure count: 0) | **FAIL** | Tests disk file, not generator code |

---

## 3. Bug Register

| Bug ID | Severity | Component | File & Line | Description | Evidence / Reproduction | Suggested Fix | Catching Test |
|---|---|---|---|---|---|---|---|
| **BUG-01** | **P0** | Training | `scripts/train_gnn_condition.py:82` | **Validation Label Leakage into Phase 1 Loss:** In Phase 1 training (steps 1–31), `compute_pos_weight(dev_full)` calculates class weights over steps 1–34, leaking validation split label distribution into training. | Line 82: `pos_weight = compute_pos_weight(dev_full)` where `dev_full = range(1, 35)`. Used in Phase 1 loop (lines 113–120). | In Phase 1, pass `compute_pos_weight(train_p1)` (steps 1–31 only); recompute on `dev_full` only during Phase 3 final retrain. | Unit test asserting `pos_weight` in Phase 1 equals $24,555 / 3,060 = 8.0245$, not $7.6349$. |
| **BUG-02** | **P0** | Explainability | `src/explain.py` | **Failure of Model Parameter Randomization Check:** Explanations from an untrained random model correlate strongly with trained model explanations ($\rho = 0.6711$). | Running `scratch/test_random_check.py` over 10 test nodes yields mean Spearman correlation of 0.6711 between trained and random models. | Document attributions as structural/topological saliency rather than trained decision attribution; incorporate baseline reference subtraction. | Explicit unit test asserting mean $\rho(\text{trained}, \text{random}) < 0.20$ or explicitly flagging model-invariant features. |
| **BUG-03** | **P0** | Methodology | `tests/test_investigation_suite.py:70`, `docs/claims_ledger.md` | **Degenerate Subgraph Cherry-Picking:** Reference transaction `199945135` (Node 145) has only 3 nodes and 2 edges in its 2-hop neighborhood, masking general explainer instability. | Graph inspection reveals tx `199945135` has degree 1 in/1 out; 2-hop graph has 3 nodes, 2 edges. Random test nodes have degrees up to 50+ where Jaccard drops to 0.0526. | Evaluate and report explanation stability across a stratified 50-node test cohort across degree deciles (low, med, high). | Cohort validation test verifying stability across nodes with degree $\ge 5$. |
| **BUG-04** | **P1** | Explainability | `explanations/live/tx_100795612_C2_gnnexplainer_seed42.json:88-93` | **Schema Inconsistency in C2 JSON:** Top edge dictionary in C2 explanations uses keys `edge_index`, `source`, `target` (integers) rather than `source_tx_id`, `target_tx_id`. | Executing `verify_3_explanations.py` crashed on C2 JSON with `KeyError: 'source_tx_id'`. | Update C2 explanation serialization in `scripts/train_c2.py` / `src/transaction_investigation.py` to map internal indices to transaction IDs and conform to C0/C1 schema. | Schema validation test verifying all JSON files in `explanations/live/` contain identical keys. |
| **BUG-05** | **P1** | Testing Script | `scripts/check_presentation2_integrity.py:20-21` | **Flawed Integrity Check Heuristic:** Script checks `'np.random' in explain_text or 'random.' in explain_text` and fails because `src/explain.py` calls `random.seed()` and `np.random.seed()`. | Running `python scripts/check_presentation2_integrity.py` exits with code 1: `ERROR: Generated explainer fallback masks remain in src/explain.py`. | Change check to match actual generator functions (e.g. `np.random.uniform`, `np.random.rand`) rather than seeding commands. | Test running `check_presentation2_integrity.py` in CI asserting return code 0. |
| **BUG-06** | **P1** | Reporting Script | `scripts/week10_completion_report.py:36` | **Unhandled FileNotFoundError:** Script crashes when attempting to read `outputs/metrics/gnnexplainer_vs_pgexplainer_comparison.csv` which was quarantined. | Running `python scripts/week10_completion_report.py` terminates with unhandled `FileNotFoundError: 'outputs/metrics/gnnexplainer_vs_pgexplainer_comparison.csv'`. | Wrap file reading in `try...except FileNotFoundError` or check `p.exists()` with informative warning. | Regression test invoking all report scripts with `--dry-run`. |
| **BUG-07** | **P1** | Dashboard | `dashboard/pages/2_Model_Performance.py` | **Headless Page Timeout:** Page 2 exceeds 30-second timeout and hangs under headless execution due to unoptimized full-dataset metrics aggregation. | Headless `AppTest.from_file('dashboard/pages/2_Model_Performance.py', default_timeout=30.0)` timed out at 198.8s. | Cache pre-computed aggregated tables using `@st.cache_data` rather than calculating from raw prediction DataFrames on render. | Streamlit AppTest timeout check asserting load time $< 5.0$s. |
| **BUG-08** | **P2** | Dashboard | `dashboard/pages/` | **Conflicting Duplicate Page Numbering:** Duplicate file numbering prefixes exist in `dashboard/pages/` (e.g., `1_Data_Overview.py` & `1_Overview.py`, `2_Dataset_Explorer.py` & `2_Model_Performance.py`). | Directory listing shows 11 files with duplicated 1_, 2_, 3_, 4_ numbers, confusing Streamlit sidebar navigation. | Consolidate or archive obsolete page files into an `archive/` folder; maintain single clean sequence 1..7. | Unit test asserting unique numerical prefix for every file in `dashboard/pages/`. |
| **BUG-09** | **P2** | Unit Tests | `tests/test_models.py:60-63` | **Toothless Loss Unit Test:** `test_loss_criterion_classes` only asserts `assertIsNotNone(crit_f)`. Complete corruption of `FocalLoss.forward` is not caught. | Mutation testing showed zero test failures when `FocalLoss.forward` was replaced with `return torch.tensor(0.0)`. | Add numeric assertion in `test_models.py` passing synthetic logits and comparing against reference float values. | Mutation test breaking `FocalLoss` asserting test failure. |
| **BUG-10** | **P2** | Unit Tests | `tests/test_graph_builder.py:40` | **Testing Static Disk Artifacts Instead of Code:** `TestGraphBuilder` reads pre-computed `temporal_masks.pt` from disk rather than executing `generate_temporal_masks`. | Mutating `generate_temporal_masks` in `src/graph_builder.py` produces 0 test failures because the test loads the `.pt` file directly. | Call `generate_temporal_masks(synthetic_df)` directly in test methods and verify resulting mask tensor bounds. | Mutation test on `generate_temporal_masks` asserting test failure. |
| **BUG-11** | **P2** | Methodology | `src/train.py:384`, `scripts/train_gnn_condition.py:126` | **Inconsistent Cross-Model Validation Protocol:** Tabular baselines tune thresholds on 3 rolling folds (timesteps 25–34), while GraphSAGE tunes thresholds strictly on timesteps 32–34. | Inspecting `train_and_evaluate_baselines` shows threshold tuned on pooled OOF predictions (Folds 1–3); GNN tunes on steps 32–34 only. | Standardize threshold optimization across both tabular baselines and GNN on the identical validation split (either steps 32–34 or 3-fold rolling OOF). | Test checking that validation timestep sets are identical for baseline and GNN threshold tuning. |
| **BUG-12** | **P3** | Dashboard | `dashboard/pages/3_Model_Comparison.py:114-116` | **Hardcoded Numeric Literals in Markdown:** Performance metrics (`0.8226`, `0.6522`, `0.6173`, etc.) are written as hardcoded text in Streamlit markdown rather than pulled from results CSVs. | Grep revealed string literals `0.8226`, `0.7953`, `0.6522`, `0.6173`, `0.6580`, `0.6116` hardcoded in `3_Model_Comparison.py`. | Replace hardcoded strings with dynamic string formatting reading from `verified_model_benchmark_results.csv`. | Static lint test forbidding decimal metric literals $>0.1$ in markdown strings. |
| **BUG-13** | **P3** | Documentation | `paper/ieee_paper_final.md:14-72` | **Retracted Claims Retained Behind Warning Banner:** Paper draft retains debunked claims (stability $= 1.0000$, GNN vs. PG agreement $> 0.997$, 94 local features, pos_weight 9.24) directly below title. | Viewing `paper/ieee_paper_final.md` shows line 1 has warning banner, but abstract and text retain invalid claims verbatim. | Purge false claims from text; replace with audited findings (mean Jaccard 0.4155, 93 local features, pos_weight 7.6349). | Text lint asserting banned phrases do not appear in paper markdown. |
| **BUG-14** | **P3** | Unit Tests | `tests/` | **Missing Preprocessing Test File:** `src/preprocessing.py` has no dedicated test file `test_preprocessing.py`. | Directory listing of `tests/` shows tests for data loader, models, evaluate, graph builder, but none for preprocessing. | Add `tests/test_preprocessing.py` covering `encode_labels`, `temporal_train_test_split`, `get_rolling_validation_splits`. | Test file presence check in CI. |
| **BUG-15** | **P3** | Dashboard | `dashboard/pages/*.py` | **Deprecated Streamlit Parameters:** 20+ occurrences of `use_container_width=True` trigger deprecation warnings in Streamlit 1.58. | Execution logs showed 20+ warnings: `Please replace use_container_width with width='stretch'`. | Replace all `use_container_width=True` with `width='stretch'`. | Log output assertion checking for zero deprecation warnings. |

---

## 4. Drawbacks and Weaknesses

### Scientific & Methodological Weaknesses
1. **Severe Temporal Concept Drift Unaddressed:** Test timesteps 43–49 exhibit a documented regime shift (market shutdown/darknet seizure). GraphSAGE's precision collapses: at step 43, $TP=0, FP=1, FN=24$; at step 45, $TP=0, FP=10, FN=5$; at step 49, $TP=0, FP=4, FN=56$. Six of fifteen test steps have $F_1 = 0.0000$. Pooled metrics ($F_1 = 0.6522$) disguise complete failure on late-period fraud.
2. **Tabular Features Trivialize Graph Value:** Random Forest without graph structure achieves $F_1 = 0.8226$ ($PR\text{-}AUC = 0.7953$), outperforming GraphSAGE ($F_1 = 0.6522, PR\text{-}AUC = 0.6580$). Because features 94–165 already contain 1-hop aggregate statistics pre-computed by Weber et al. (2019), GraphSAGE adds parameter complexity and training overhead without improving fraud detection over standard ensemble trees.
3. **Imbalance Correction Degrades Performance:** Contrary to the research hypothesis, both loss-based imbalance correction methods hurt performance relative to baseline BCE (C0):
   - C0 (Standard BCE): $F_1 = 0.6522, Precision = 0.8548, PR\text{-}AUC = 0.6580$
   - C1 (Weighted BCE): $F_1 = 0.6173, Precision = 0.7520, PR\text{-}AUC = 0.6116$
   - C2 (Focal Loss): $F_1 = 0.6229, Precision = 0.8272, PR\text{-}AUC = 0.6352$
   Weighting false negatives increased false positives dramatically (at default threshold 0.5: C0 had 217 FP, while C1 had 1,733 FP—an 8-fold increase in false alarms).
4. **Lack of Multi-Seed Replication (Pending Phase 2):** Current models exist only for seed 42 (`graphsage_C0_seed42.pt`, `C1_seed42.pt`, `C2_seed42.pt`). Wilcoxon signed-rank tests ($p=0.0077, p=0.0117$) were calculated across 15 timesteps of a single seed, confounding temporal variance with seed variance.
5. **Absence of Topological Controls in Explainability:** Saliency checks reveal that GNNExplainer masks on random models correlate with trained models at $\rho = 0.6711$. Attributions largely mirror graph structure (node degree, path lengths) rather than the model's learned weights.

### Engineering & Codebase Weaknesses
1. **Ineffective Test Suite Assertions:** While `pytest` reports 110 passed tests, multiple critical assertions are toothless (`assertIsNotNone(crit_f)` for FocalLoss; `assert all(t <= 31 for t in set(range(1, 32)))` for pos_weight).
2. **Brittle File Dependencies in Utility Scripts:** `scripts/week10_completion_report.py` hardcodes paths to quarantined CSV files without checking existence, leading to unhandled runtime crashes.
3. **Execution Runtime Bottleneck:** The test suite takes 4 minutes 49 seconds for 110 tests because tests reload massive 203,769-node PyG tensors repeatedly instead of utilizing lightweight synthetic fixtures.

### Dashboard Weaknesses
1. **Confusing Multi-Page Proliferation:** The `dashboard/pages/` folder has accumulated 11 scripts with duplicate numbering prefixes (`1_Data_Overview.py` vs. `1_Overview.py`, `2_Dataset_Explorer.py` vs. `2_Model_Performance.py`, `3_Model_Comparison.py` vs. `3_Statistical_Tests.py`).
2. **Page 2 Render Freeze:** `dashboard/pages/2_Model_Performance.py` fails headless testing due to execution timeouts (>30 seconds) caused by repeated un-cached aggregations over 16,670-row prediction tables.
3. **Hardcoded Text Narrative:** Summary findings on Page 3 embed static strings (`0.8226`, `0.6522`) rather than pulling from benchmark tables.

### Documentation Weaknesses
1. **Stale Manuscript Text:** `paper/ieee_paper_final.md` retains falsified claims (perfect 1.0000 stability, 0.997 GNN-to-PGExplainer concordance, 94/71 feature split, 9.24 weight) in the main text directly under a warning callout.
2. **Feature Count Inconsistency:** Early documentation and paper drafts state "94 local and 71 aggregate features," whereas the true verified partition is 93 local features (features 1–93) and 72 aggregate features (features 94–165).

---

## 5. Scorecard

### Evaluation Rubric

| Area | Max | Score | Evidence | What would raise it to full marks |
|---|---|---|---|---|
| **Data pipeline correctness and leakage safety** | 15 | **13** | Exact raw CSV match across 10 traced nodes ($\text{diff}=0.0$); 0 self-loops, 0 cross-step edges; strictly partitioned test split. Deducted 2 marks for Phase 1 `pos_weight` calculation incorporating validation split steps 32–34. | Fix `scripts/train_gnn_condition.py:82` to compute Phase 1 `pos_weight` strictly from timesteps 1–31. |
| **Model, training and evaluation correctness** | 15 | **11** | Exact `FocalLoss` ($2.25 \times 10^{-10}$ error) and `WeightedBCELoss` match; scikit-learn metric equivalence; clean eval-mode round trip. Deducted 4 marks for divergent validation split protocols between baselines (rolling OOF 25–34) and GNN (steps 32–34), and single-seed training. | Standardize validation split across all models; train seeds 42, 123, 456, 789, 1011. |
| **Strength of experimental evidence (seeds, baselines, statistics)** | 20 | **8** | Baselines (RF, LR) properly implemented; RF drastically outperforms GraphSAGE ($F_1 = 0.8226$ vs. $0.6522$). Deducted 12 marks because only 1 seed exists, 40% of test steps have $F_1 = 0$, and Wilcoxon tests confound timestep variance with model variance. | Execute Phase 2 multi-seed training (5 seeds); report mean and standard deviation across seeds; address timestep 43–49 collapse. |
| **Explainability implementation and reliability evidence** | 20 | **5** | GNNExplainer interface exists and maps edges to valid transaction IDs. Deducted 15 marks for failure of saliency sanity check ($\rho = 0.6711$ on random model), cherry-picked 3-node reference transaction, C2 schema mismatch, and lack of real PGExplainer feature masks. | Run real PGExplainer with edge masks; evaluate 50-node stratified cohort across 5 seeds; document and control for degree priors. |
| **Reproducibility and engineering quality (tests, structure, environment)** | 10 | **6** | 110 tests pass; clean environment requirements. Deducted 4 marks for toothless tests (`FocalLoss` forward untested), mutation test failures, crashing scripts (`check_presentation2_integrity.py`, `week10_completion_report.py`), and slow test runtime. | Add rigorous numeric tests for `FocalLoss`; fix crashing scripts; add `test_preprocessing.py`. |
| **Application / dashboard functionality and honesty** | 5 | **3** | Page 7 interactive 2D/3D investigation lab works reliably under abnormal inputs. Deducted 2 marks for duplicate page numbering, Page 2 timeout, and hardcoded markdown numbers on Page 3. | Clean up duplicate page files; cache Page 2 queries; replace hardcoded numbers with dynamic formatting. |
| **Research framing, novelty and accuracy of claims** | 10 | **4** | Valuable framing on regulatory AML audit trails. Deducted 6 marks because central hypothesis (imbalance correction improves GNNs) is refuted by data, and paper draft still carries debunked claims behind a warning banner. | Align manuscript claims with empirical reality: frame findings as an empirical refutation showing that standard BCE outperforms loss reweighting on fraud graphs. |
| **Documentation and department process (Overleaf, logs, progress records)** | 5 | **4** | Thorough research log, claims ledger, and prompt histories. Deducted 1 mark for conflicting documentation regarding feature counts (94/71 vs. 93/72). | Synchronize feature counts and claims ledger across all documentation files. |
| **Total** | **100** | **54** | | |

---

### Per-Feature Scorecard (0–5)

| Component / Feature | Score (0–5) | One-Line Justification |
|---|---|---|
| `data_loader.py` | **5 / 5** | Flawless raw data parsing, verified exact counts (203,769 nodes, 234,355 edges). |
| `graph_builder.py` | **5 / 5** | Exact node mapping, zero duplicate edges, zero self-loops, strict temporal isolation. |
| `preprocessing.py` | **4 / 5** | Correct scaler isolation and temporal rolling folds, but lacks dedicated unit test file. |
| `models.py` (GraphSAGE) | **5 / 5** | Clean 2-layer SAGEConv implementation returning raw logits, clean `predict_proba`. |
| `models.py` (Losses) | **5 / 5** | FocalLoss and WeightedBCELoss match mathematical ground truth to $10^{-10}$. |
| `models.py` (Baselines) | **5 / 5** | Standard scikit-learn wrappers for Random Forest, Logistic Regression, and MLP. |
| `train.py` (GNN & Baselines) | **3 / 5** | Solid training loops, but Phase 1 `pos_weight` leaks validation steps 32–34. |
| `evaluate.py` | **4 / 5** | Matches scikit-learn metrics exactly; handles zero-division edge cases gracefully. |
| `explain.py` | **2 / 5** | GNNExplainer runs, but attributions correlate heavily ($\rho=0.67$) with random model weights. |
| `transaction_investigation.py` | **4 / 5** | Robust ego-subgraph extraction, inference, and visualization caching. |
| Dashboard Page 1 (`1_Overview.py` / `1_Data_Overview.py`) | **3 / 5** | Works headlessly, but duplicate files confuse navigation. |
| Dashboard Page 2 (`2_Model_Performance.py`) | **1 / 5** | Times out (>30s) and hangs under headless execution due to unoptimized aggregation. |
| Dashboard Page 3 (`3_Model_Comparison.py`) | **3 / 5** | Renders correctly, but hardcodes metric strings directly in markdown. |
| Dashboard Page 4 (`4_Explanation_Analysis.py`) | **3 / 5** | Renders explanation charts, but displays single-transaction results as general findings. |
| Dashboard Page 5 (`5_Explanation_Comparison.py`) | **4 / 5** | Correctly displays GNNExplainer vs. PGExplainer comparisons. |
| Dashboard Page 6 (`6_Reliability_Analytics.py`) | **4 / 5** | Transparently displays quarantined legacy claims callouts. |
| Dashboard Page 7 (`7_Transaction_Investigation_Lab.py`) | **5 / 5** | Highly responsive, robust against malformed/adversarial inputs, clean 2D/3D rendering. |
| Test Suite (`tests/`) | **2 / 5** | 110 tests pass, but fails mutation tests; multiple assertions are toothless. |
| Script Suite (`scripts/`) | **2 / 5** | Multiple utility scripts crash on invocation (`check_presentation2_integrity.py`, `week10_...`). |
| Paper Drafts (`paper/`) | **2 / 5** | Retains debunked empirical claims (1.0000 stability, 0.997 agreement) in abstract and text. |

---

### What a Skeptical Reviewer Would Say

> *"This paper investigates an important operational question—whether loss-based imbalance correction compromises post-hoc explainability in graph neural networks for blockchain anti-money laundering. However, the manuscript's empirical claims collapse under scrutiny. First, the GNN architecture is scientifically unmotivated: a standard Random Forest operating purely on tabular features achieves an $F_1$-score of $0.8226$, comprehensively outperforming GraphSAGE ($F_1 = 0.6522$) because topological context was already pre-aggregated into the tabular feature set by the benchmark authors. Second, the central premise that imbalance-corrected loss functions benefit fraud detection is refuted by the authors' own data: Class-Weighted BCE degrades $F_1$ to $0.6173$ and Focal Loss yields $0.6229$, both underperforming unweighted BCE while causing an eight-fold surge in false positives. Third, the model suffers a fatal temporal failure on the second half of the test period (timesteps 43–49), where 40% of test steps yield an $F_1$ of zero, rendering the system useless in production after the documented market regime shift. Finally, the post-hoc explanation findings cannot be trusted: saliency randomization checks reveal that explanations from an untrained random model correlate with the trained model at $\rho = 0.6711$, indicating that attributions reflect graph degree artifacts rather than learned fraud patterns, and the reported stability was cherry-picked on an isolated transaction with only three nodes. Without multi-seed replication, proper baseline controls, and an honest reframing of these negative results, this manuscript is unfit for publication."*

---

## 6. Prioritized Improvement Plan

The following table ranks the top 15 concrete improvements by score gain per unit of engineering effort. Items marked **YES** in the final column **must be fixed before starting Phase 2 multi-seed training**, as building on top of them will invalidate downstream checkpoints or result files.

| Rank | Improvement Item | Expected Score Gain | Estimated Effort (Hours) | Efficiency (Gain / Hour) | Dependency | Phase Mapping | Fix Before Phase 2? |
|---|---|---|---|---|---|---|---|
| **1** | **Fix Validation Leakage in `pos_weight`:** In `scripts/train_gnn_condition.py:82`, compute Phase 1 class weights strictly from `train_p1` (steps 1–31: $pos\_weight = 8.0245$), not `dev_full` (steps 1–34: $7.6349$). | +3 | 1.0 hr | **3.00** | None | Phase 2 Training | **YES** |
| **2** | **Add Numeric Assertions to `FocalLoss` & Loss Tests:** Update `tests/test_models.py` to test `.forward()` with numeric comparisons against analytical reference tensors and check gradient backprop. | +3 | 1.5 hrs | **2.00** | None | Testing | **YES** |
| **3** | **Harmonize Validation Protocol Between Baselines & GNN:** Standardize decision threshold optimization to use the exact same validation timesteps across both tabular models and GraphSAGE. | +3 | 2.0 hrs | **1.50** | Item 1 | Phase 2 Training | **YES** |
| **4** | **Fix C2 Explanation Schema Inconsistency:** Update `scripts/train_c2.py` / `src/transaction_investigation.py` to ensure C2 explanations output `source_tx_id` and `target_tx_id` matching C0/C1 schema. | +2 | 1.5 hrs | **1.33** | None | Phase 3 XAI | **YES** |
| **5** | **Fix Integrity & Reporting Scripts:** Fix regex heuristic in `scripts/check_presentation2_integrity.py:20` and add missing-file guard in `scripts/week10_completion_report.py:36`. | +2 | 1.5 hrs | **1.33** | None | Repo Hygiene | **YES** |
| **6** | **Purge Debunked Claims from Manuscript Drafts:** Rewrite `paper/ieee_paper_final.md` abstract, Section II-C, and Section III to remove 1.0000 stability, 0.997 GNN-to-PG concordances, and 94/71 feature text. | +4 | 3.5 hrs | **1.14** | Claims Ledger | Paper Revisions | **NO** |
| **7** | **Reframe Paper Around Empirical Refutation:** Reframe the paper's thesis: show that loss reweighting degrades GraphSAGE fraud detection compared to standard BCE and tabular ensembles, and that GNNExplainer is topology-biased. | +4 | 4.0 hrs | **1.00** | Item 6 | Paper Revisions | **NO** |
| **8** | **Establish Stratified 50-Node Cohort for Explanation Evaluation:** Replace single reference node 145 with a stratified cohort across degree buckets (low, medium, high) and time steps (35–42, 43–49). | +4 | 5.0 hrs | **0.80** | None | Phase 3 / Phase 4 | **YES** |
| **9** | **Execute Multi-Seed GNN Training (Seeds 42, 123, 456, 789, 1011):** Run Phase 2 unified training across 5 random seeds; compute mean $\pm$ std across seeds for C0, C1, C2. | +6 | 8.0 hrs | **0.75** | Items 1, 3 | Phase 2 Execution | Phase 2 Scope |
| **10** | **Address Timestep 43–49 Temporal Failure:** Implement and evaluate a simple rolling-window fine-tuning or threshold recalibration baseline for late test steps to mitigate the $F_1 = 0$ collapse. | +3 | 4.0 hrs | **0.75** | Phase 2 | Phase 2 / Analysis | **NO** |
| **11** | **Optimize Dashboard Page 2 Caching:** Cache aggregated metrics using `@st.cache_data` in `dashboard/pages/2_Model_Performance.py` to resolve headless timeout (>30s). | +2 | 3.0 hrs | **0.67** | None | Dashboard | **NO** |
| **12** | **Consolidate Dashboard Page Numbering & Remove Duplicates:** Archive duplicate files (`1_Overview.py`, `3_Statistical_Tests.py`, etc.) and ensure single sequence 1..7. | +1 | 1.5 hrs | **0.67** | None | Dashboard | **NO** |
| **13** | **Replace Hardcoded Dashboard Text with Dynamic Values:** Replace static strings in `dashboard/pages/3_Model_Comparison.py` with formatted values dynamically read from results CSVs. | +1 | 2.0 hrs | **0.50** | None | Dashboard | **NO** |
| **14** | **Add Dedicated `test_preprocessing.py`:** Create unit test suite verifying `encode_labels`, `extract_tabular_arrays`, and `get_rolling_validation_splits`. | +1 | 2.5 hrs | **0.40** | None | Testing | **NO** |
| **15** | **Optimize Test Suite Execution Speed:** Refactor PyG tensor loading in `tests/` into shared module fixtures, reducing test execution from 4m 49s to under 45s. | +1 | 3.0 hrs | **0.33** | None | Testing | **NO** |

---

## 7. What Could Not Be Verified and Why

1. **Multi-Seed Variance and Confidence Intervals:** Could not be verified because only seed 42 checkpoints currently exist in `models/checkpoints/` (`graphsage_C0_seed42.pt`, `graphsage_C1_seed42.pt`, `graphsage_C2_seed42.pt`). Verification of seed stability requires executing Phase 2 multi-seed training, which was explicitly excluded by audit constraints.
2. **True PGExplainer Node Feature Attributions:** Could not be verified because PyTorch Geometric's `PGExplainer` natively supports edge masks only under phenomenon explanations. Past saved JSON files labeled "PGExplainer" were verified to be GNNExplainer runs labeled as PGExplainer. Verifying genuine PGExplainer behavior requires completing Phase 3 edge-only training.
3. **50-Node Cohort Multi-Seed Explanations:** Verification was restricted to the 10-node test script and existing single-node JSONs (`tx_100795612`, `tx_1802943`, `tx_199945135`). Full cohort verification requires generating 750 explanation JSONs (50 nodes $\times$ 3 conditions $\times$ 5 seeds), which exceeds the 5-minute single-command audit rule.
4. **CUDA Kernel Determinism on GPU:** All audit commands were executed on CPU (`torch: 2.14.0+cpu`). CUDA non-deterministic atomic operations for scatter/gather operations in PyG could not be tested on this host.

---

```
================================================================================
                           PASTE-BACK SUMMARY
================================================================================
OVERALL AUDIT SCORE: 54 / 100  (Grade: D | Status: HIGH ACADEMIC RISK)

RUBRIC BREAKDOWN:
  - Data pipeline correctness and leakage safety:         13 / 15
  - Model, training and evaluation correctness:           11 / 15
  - Strength of experimental evidence (seeds, baselines):  8 / 20
  - Explainability implementation & reliability evidence:  5 / 20
  - Reproducibility & engineering quality (tests, env):    6 / 10
  - Application / dashboard functionality and honesty:     3 /  5
  - Research framing, novelty and accuracy of claims:      4 / 10
  - Documentation and department process:                  4 /  5

P0 BUGS (CRITICAL METHODOLOGICAL / SCIENTIFIC FLAWS):
  1. BUG-01 (scripts/train_gnn_condition.py:82): pos_weight in Phase 1 computes over steps 1-34, leaking validation split steps 32-34 into training loss.
  2. BUG-02 (src/explain.py): Explanations from untrained random model correlate with trained model (rho = 0.6711), failing saliency sanity check.
  3. BUG-03 (tests/test_investigation_suite.py:70): Reference node 145 (tx 199945135) was cherry-picked; has only 3 nodes and 2 edges in 2-hop graph.

P1 BUGS (HIGH-SEVERITY CRASHES & SCHEMA BREAKS):
  1. BUG-04 (explanations/live/tx_100795612_C2_...): C2 JSON top_edges uses internal indices (source/target) instead of txIds (source_tx_id/target_tx_id).
  2. BUG-05 (scripts/check_presentation2_integrity.py:20): Script flags random.seed() as "fallback masks", failing integrity check on clean code.
  3. BUG-06 (scripts/week10_completion_report.py:36): Crashes with unhandled FileNotFoundError on quarantined comparison CSV.
  4. BUG-07 (dashboard/pages/2_Model_Performance.py): Page hangs and times out (>30s) under headless AppTest execution.

TOP 10 PRIORITIZED IMPROVEMENTS:
  1. Fix Phase 1 pos_weight leakage in train_gnn_condition.py:82 (compute on 1-31 only).
  2. Add numerical assertions to FocalLoss forward() in tests/test_models.py.
  3. Harmonize validation protocol between tabular baselines and GraphSAGE.
  4. Fix C2 JSON top_edges schema to match C0/C1 source_tx_id/target_tx_id.
  5. Fix scripts/check_presentation2_integrity.py and week10_completion_report.py.
  6. Purge debunked claims (1.0000 stability, 0.997 GNN-to-PG) from paper text.
  7. Reframe paper around empirical refutation (BCE beats imbalance loss; RF beats GNN).
  8. Establish stratified 50-node cohort across degree buckets for explanation tests.
  9. Execute Phase 2 multi-seed training (5 seeds) for C0, C1, C2.
 10. Implement threshold recalibration or fine-tuning for timestep 43-49 collapse.

MUST FIX BEFORE PHASE 2 STARTS:
  - Fix Phase 1 pos_weight calculation in scripts/train_gnn_condition.py:82.
  - Harmonize validation split for threshold tuning between baselines and GNN.
  - Add numeric unit tests for FocalLoss forward() in tests/test_models.py.
  - Standardize explanation JSON serialization schema across all conditions.
  - Establish stratified 50-node evaluation cohort to avoid single-node bias.
================================================================================
```
