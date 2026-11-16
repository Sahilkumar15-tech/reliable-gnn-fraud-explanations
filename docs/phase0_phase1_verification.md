# Independent Forensic Verification Report: Phase 0 & Phase 1

**Auditor:** Independent Reviewer (Antigravity Agent)  
**Date:** 2026-10-21  
**Target Repository:** `presentation2_safe`  
**Execution Mode:** Read-only empirical inspection, test execution, and verification. No project source code, checkpoints, or metric artifacts were modified, created, or deleted.

---

## 1. Executive Summary & Verification Matrix

| Check ID | Verification Scope | Command & Evidence Target | Key Empirical Findings & Metrics | Status |
|---|---|---|---|---|
| **A1** | Phase 0 deliverables exist & non-empty | File size & path verification via `Get-Item` on 7 core deliverables | All 7 files verified present: `docs/audit_report.md` (10,828 B), `docs/claims_ledger.md` (6,373 B), `docs/research_log.md` (6,892 B), `docs/environment_snapshot.txt` (474 B), `scripts/verify_checkpoints_v2.py` (5,363 B), `outputs/metrics/checkpoint_reproduction_v2.csv` (461 B), `results/_legacy_unverified/README.md` (3,427 B). | **PASS** |
| **A2** | Claims ledger coverage | `docs/claims_ledger.md` vs. `PROJECT_SYNOPSIS.md`, `README.md`, `paper/ieee_paper_draft.md`, `paper/ieee_paper_final.md` | Ledger covers only 18 claims. Cites `paper/ieee_paper_draft.md` in 0 rows and `README.md` in only 1 row. Omits Table I secondary metrics (Precision, Recall, PR-AUC, MCC across C0/C1/C2), omits Table III inter-condition consistency completely, and omits 10+ synopsis graph metrics. | **FAIL** |
| **A3** | Ledger statuses justified | Re-derivation of 5 verified claims + provenance tracing for Wilcoxon, tx 199945135, and seed stability | Re-derived: 203,769 nodes, 234,355 edges, 49 timesteps; class counts (4,545 / 42,019 / 157,205); C0 F1=0.6522; C1 F1=0.6173; pos_weight=7.634893. Pinpointed exact scripts: (a) `scripts/compute_wilcoxon.py`, (b) `scratch/execute_week9.py`, (c) `scratch/task3.py` (gradient saliency on reloaded identical checkpoint). | **PASS** |
| **A4** | Recompute legacy Wilcoxon p-values | `scipy.stats.wilcoxon` on `outputs/metrics/graphsage_C{0,1,2}_temporal_results.csv` | Recomputed p-values: C0 vs C1 ($p=0.0077$), C0 vs C2 ($p=0.0117$), C1 vs C2 ($p=0.2604$) match exactly across 15 timesteps. However, timesteps 43, 45, 46, 47, 48, 49 have F1=0.0000 across all models (timestep 45 has 5 illicit nodes; timestep 46 has 2 illicit nodes). Scipy drops zero-differences; only 8-9 timesteps drove the test. | **PASS** |
| **A5** | Independent raw data check & feature semantics | Pure pandas parsing of raw Elliptic CSVs in `data/raw/` cross-referenced with documentation | Total nodes: 203,769; edges: 234,355; labeled: 46,564 (4,545 illicit, 42,019 licit); unlabeled: 157,205. Timesteps 35-49 labeled: 16,670 (1,083 illicit, 15,587 licit). Timesteps: 49. Feature cols: 165 (93 local + 72 aggregate). Confirmed against Weber et al. (2019) domain schema. | **PASS** |
| **A6** | Genuine checkpoint reproduction | Read & execute `scripts/verify_checkpoints_v2.py` | Real forward pass of `GraphSAGEClassifier` over 15 test graphs. Validation thresholds (0.66, 0.91, 0.64) are fixed from dev set, not test-tuned. CPU forward pass yields: C0 F1=0.6522, Diff=0.0000; C1 F1=0.6173, Diff=0.0000; C2 F1=0.6229, Diff=0.0000. `OVERALL CHECKPOINT REPRODUCTION: PASS ✅`. | **PASS** |
| **A7** | Root-cause findings re-confirmed | Inspect `scratch/task3.py`, PyG docstring, legacy JSONs, inline test | Lines 40-50 of `scratch/task3.py` reload the exact same checkpoint inside the loop; gradient importance is identical (diff=0.0). Legacy PGExplainer JSONs literally contain `"method": "GNNExplainer_validated"` with 165 features. Installed PyG version is `2.8.0.post1`. PyG PGExplainer only supports edge masks under phenomenon mode. | **PASS** |
| **A8** | Quarantine and cleanup | Check file paths, global repo grep, inspect Dashboard Pages 5 & 6 | Original files were **COPIED, NOT MOVED**. `outputs/explanations/pgexplainer/C{0,1,2}_pgexplainer.json`, `explanation_seed_stability.csv`, and `gnnexplainer_vs_pgexplainer_comparison.csv` still exist in `outputs/`. Dashboard Page 5 still displays bogus PGExplainer feature attributions; Page 6 still displays "Score = 1.0000" seed stability. | **FAIL** |
| **A9** | Test suite baseline | `python -m pytest tests/ -q --tb=short` | 2 failed, 106 passed in 130.70s. Failures: `test_pending_pages_do_not_claim_results` (Page 5 lacks `'not yet complete'`) and `test_02_numeric_id_not_found` (message mismatch). Neither assertion was weakened nor application code modified. | **FAIL** |
| **A10** | Git integrity | `git log --oneline -n 15`, `git status -s`, `git show --stat 1af9356` | Authorized evidence-preserving quarantine commit `1af9356` added 13 files, modified 0, deleted 0. Working directory has only untracked files (pre-existing repo was never initially committed). No unauthorized deletion occurred. | **PASS** |
| **B1** | Explainer configuration in `src/explain.py` | Inspect `run_gnnexplainer`, wrapper, mask shapes, and indexing | Configured with `node_mask_type="attributes"` which optimizes an $[N, 165]$ tensor and extracts target node slice `exp.node_mask[node_idx]`, producing a valid 165-dim feature mask. `ModelProbWrapper` applies `torch.sigmoid` to ensure valid probabilities for PyG cross-entropy. | **PASS** |
| **B2** | Explainer seeding | Inspect seeding calls in `src/explain.py` | Calls `random.seed(explainer_seed)`, `np.random.seed(explainer_seed)`, and `torch.manual_seed(explainer_seed)` immediately before Explainer init and before optimization call. Fresh explainer instance created per call. | **PASS** |
| **B3** | Raw masks saved | Inspect `results/v2/explanations/C0/reference_node_5seeds.json` | JSON saves `feature_mask` (165 floats) and `probability`. However, it omits `condition` from the explanation dicts, omits `true_label`, omits `edge_ids`, and omits `edge_mask` entirely. | **FAIL** |
| **B4** | Five unit tests in `tests/test_explain.py` | Read and run `pytest tests/test_explain.py -v -s` | All 5 tests pass (123.68s). Test 3 compares against `torch.sigmoid(logits)`. In Test 4, model randomization produces empirical divergence ($\text{cos\_sim} = 0.7695$ vs trained model), but the code assertion is toothless (only asserts `len(m_rand) == 165 and len(m_train) == 165`, no divergence assertion). | **FAIL** |
| **B5** | Independent behavioural check | Inline script running `run_gnnexplainer` on node 145, timestep 36 | Same seed (42 vs 42): L2 distance = 0.00000000, top-10 Jaccard = 1.0000. Different seeds: 42 vs 123 (L2=0.2972, Jaccard=0.6667); 42 vs 456 (L2=0.3251, Jaccard=0.6667); 123 vs 456 (L2=0.2883, Jaccard=0.8182). Masks are non-degenerate (finite, non-negative, non-zero). | **PASS** |
| **B6** | PGExplainer verification | Inspect `run_pgexplainer`, `results/v2/`, and paper/dashboard | PGExplainer is NOT trained on timesteps 1-34 only (trains only on single node); NOT run for seed 42 across C0, C1, C2; NO PGExplainer artifacts exist in `results/v2/`; paper drafts and dashboard Page 5 still claim 165-dim PGExplainer feature attributions. | **FAIL** |
| **B7** | Full suite after Phase 1 | `python -m pytest tests/ -q --tb=short` | 2 failed, 106 passed. Suite does not pass cleanly due to the 2 persistent pre-existing failures from A9. | **FAIL** |
| **B8** | No regression | Execute `scripts/verify_checkpoints_v2.py` | All C0, C1, C2 test metrics reproduce exactly (F1 diff = 0.0000, ROC-AUC diff = 0.0000 on CPU forward passes). | **PASS** |

---

## 2. In-Depth Forensic Analysis

### A. Dataset Scale, Temporal Integrity & Feature Semantics (A5)
Direct loading of raw CSVs via pandas confirms:
- **Total Transactions (Nodes):** 203,769
- **Total Directed Payment Flows (Edges):** 234,355
- **Classes:** 4,545 illicit (Class 1), 42,019 licit (Class 2), 157,205 unknown (-1)
- **Temporal Test Set (Timesteps 35–49):** 16,670 labeled transactions (1,083 illicit, 15,587 licit)
- **Feature Structure:** 165 continuous numerical features:
  - Features 1–93 (93 features): Local transaction features (transaction fee, inputs/outputs count, BTC volume, fee percentage).
  - Features 94–165 (72 features): Aggregated neighborhood attributes (1-hop predecessor and successor statistics: min, max, mean, std).
- **Documentation Discrepancy:** `paper/ieee_paper_draft.md` Section II-A incorrectly reports "94 local transaction attributes ... and 71 aggregated neighborhood attributes". The code and raw data adhere strictly to the 93 local + 72 aggregate division established by Weber et al. (2019).

### B. Statistical Significance & Temporal F1 Zero-Inflation (A4)
Recomputing the Wilcoxon signed-rank tests across the 15 temporal test timesteps reproduces the exact published p-values:
- C0 vs C1: $W = 0.0000, p = 0.0077$
- C0 vs C2: $W = 0.0000, p = 0.0117$
- C1 vs C2: $W = 13.0000, p = 0.2604$

**Critical Forensic Caveat:** Out of 15 test timesteps, 6 timesteps (steps 43, 45, 46, 47, 48, 49) had $F_1 = 0.0000$ across all three models. In particular:
- Timestep 45 contains only 5 illicit nodes out of 1,221 total nodes (0.4%).
- Timestep 46 contains only 2 illicit nodes out of 712 total nodes (0.28%).
Because `scipy.stats.wilcoxon` excludes pairs where difference is zero ($d_i = 0$), only 8 or 9 non-zero difference pairs contributed to the calculation of $W$ and $p$. The reported statistical significance is driven entirely by timesteps 35–42 and 44.

### C. Explainer Design & Probability Calibration (B1, B4)
- **Model Prob Wrapper:** In `src/explain.py`, `ModelProbWrapper` wraps `GraphSAGEClassifier` with `torch.sigmoid(logits)`. This ensures that when PyG's `Explainer` evaluates binary cross-entropy loss via `return_type="probs"`, it operates on valid $(0, 1)$ probabilities without encountering $\log(\text{negative})$ NaN errors.
- **Node Mask Extraction:** Although `node_mask_type="attributes"` optimizes an $[N, 165]$ tensor across the temporal graph rather than a single $[1, 165]$ tensor, line 125 correctly slices `exp.node_mask[node_idx]`, returning a valid 165-dimensional feature attribution vector for the target transaction.
- **Probability Consistency:** Test 3 confirms that the explainer's internal probability strictly equals `torch.sigmoid(model(x, edge_index)[node_idx])` with an absolute difference of $0.00000000 < 0.001$.

### D. Explainer Seeding, Stability & Model Dependence (B4, B5)
- **Identical Seeds:** Running `run_gnnexplainer` twice with seed 42 on node 145 (timestep 36) gives identical masks:
  - $L_2 \text{ distance} = 0.00000000$
  - $\text{Jaccard@10} = 1.0000$
  - $\text{Cosine Similarity} = 1.000000$
- **Different Seeds:**
  - Seed 42 vs 123: $L_2 = 0.29722748$, $\text{Jaccard@10} = 0.6667$, $\text{Cosine} = 0.997641$
  - Seed 42 vs 456: $L_2 = 0.32511378$, $\text{Jaccard@10} = 0.6667$
  - Seed 123 vs 456: $L_2 = 0.28826917$, $\text{Jaccard@10} = 0.8182$
- **Model Randomization Check:** Running GNNExplainer on a random-weight model (seed 9999) vs. the trained C0 model (seed 42) produces a cosine similarity of $0.769513$. This demonstrates genuine model dependence (the explanation is not model-invariant), but `tests/test_explain.py` only asserts mask length (165) and fails to assert a numerical upper bound on similarity.

---

## 3. List of Failures and Exact Required Fixes (Do Not Apply)

1. **Check A2 (Claims Ledger Coverage):**
   - *Problem:* `docs/claims_ledger.md` omits Table I Precision/Recall/PR-AUC/MCC, Table III consistency metrics, synopsis graph topology metrics, and the 94/71 feature split contradiction.
   - *Fix:* Append explicit ledger rows classifying every quantitative value in `PROJECT_SYNOPSIS.md`, `README.md`, `paper/ieee_paper_draft.md`, and `paper/ieee_paper_final.md`. Mark the 94/71 feature split as `CONTRADICTED`.
2. **Check A8 (Quarantine Incompleteness):**
   - *Problem:* Invalid legacy files (`outputs/explanations/pgexplainer/C{0,1,2}_pgexplainer.json`, `explanation_seed_stability.csv`, `gnnexplainer_vs_pgexplainer_comparison.csv`) were copied instead of moved. Dashboard Pages 5 & 6 continue to read and render them.
   - *Fix:* Delete the legacy files from `outputs/`. Update Dashboard Page 5 to remove the side-by-side feature table and replace it with a pending notice containing `'not yet complete'`. Update Page 6 to remove the 1.0000 seed stability card.
3. **Check A9 & B7 (Test Suite Failures):**
   - *Problem:* 2 tests fail in `pytest tests/`: `test_pending_pages_do_not_claim_results` (Page 5 lacks `'not yet complete'`) and `test_02_numeric_id_not_found` (mismatch in string returned by `classify_transaction_input`).
   - *Fix:* Insert `'not yet complete'` into `dashboard/pages/5_Explanation_Comparison.py`. Harmonize the error message in `src/transaction_investigation.py` line 77 with `tests/test_investigation_suite.py` line 92.
4. **Check B3 (Incomplete Artifact Payload):**
   - *Problem:* `results/v2/explanations/C0/reference_node_5seeds.json` omits `condition`, `true_label`, `edge_ids`, and `edge_mask`.
   - *Fix:* Modify `scripts/generate_reference_explanation_5seeds.py` to serialize all metadata fields returned by `run_gnnexplainer` (including `edge_mask` and `edge_ids`), and regenerate the artifact.
5. **Check B4 (Toothless Test 4 Assertion):**
   - *Problem:* `test_04_model_randomization_sanity_check` computes cosine similarity between random and trained models (`0.769513`), but only asserts `len(m) == 165`.
   - *Fix:* Add an explicit assertion `assert cos_sim < 0.90` to ensure model-randomization sensitivity is enforced automatically.
6. **Check B6 (PGExplainer Pipeline Incomplete):**
   - *Problem:* PGExplainer is not trained inductively on background nodes from timesteps 1–34; no runs were executed for C0/C1/C2; 0 PGExplainer outputs exist under `results/v2/`.
   - *Fix:* Implement inductive background training over timesteps 1–34 in `src/explain.py`. Run PGExplainer on reference transactions across C0, C1, C2 for edge masks only, save outputs to `results/v2/`, and strip all references to 165-dim PGExplainer node features from paper drafts.

---

## 4. Final Verdicts

- **Phase 0 Verdict:** **NOT READY**  
  *Blockers:* Incomplete claims ledger coverage (A2); unquarantined legacy files remaining in `outputs/` and rendered on Dashboard Pages 5 & 6 (A8); 2 failing unit tests (A9).
- **Phase 1 Verdict:** **NOT READY**  
  *Blockers:* Explanation artifact missing edge masks and label metadata (B3); unit test 4 lacking behavioral divergence assertion (B4); PGExplainer pipeline unexecuted with 0 artifacts in `results/v2/` (B6); 2 failing unit tests in full test suite (B7).
- **Verdict for Starting Phase 2:** **NOT READY (NO-GO)**  
  *Rule:* GO is permitted only if Phase 0 is certified READY. While Phase 2 (multi-seed GraphSAGE training) has no technical dependency on explainer algorithms, proceeding before Phase 0 quarantine and ledger completion risks contaminating the multi-seed benchmark with unverified legacy artifacts.
