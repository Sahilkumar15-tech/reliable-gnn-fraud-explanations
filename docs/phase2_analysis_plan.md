# Pre-Registered Statistical Analysis Plan: Phase 2 (v2)

**Document:** `docs/phase2_analysis_plan.md`  
**Date of Pre-Registration:** 2026-10-22  
**Status:** COMMITTED PRIOR TO MULTI-SEED INFERENCE AND STATISTICAL TESTING  
**Target Repository:** `presentation2_safe`  
**Commit Rule:** This plan is pre-registered and must not be edited after experimental results are inspected. Any retrospective adjustments must be documented as dated addenda under a "Deviations" section.

---

## 1. Experimental Design & Seed Registry

- **Conditions (3):**
  - **C0:** Standard Binary Cross-Entropy (`nn.BCEWithLogitsLoss()`)
  - **C1:** Class-Weighted BCE with dynamic training split ratio `pos_weight = 7.634893` ($26,432 / 3,462$, computed from timesteps 1–34).
  - **C2:** Focal Loss (`alpha = 0.75`, `gamma = 2.0`).
- **Random Seeds (10):**
  `[42, 123, 456, 789, 1011, 2024, 3141, 4096, 5555, 7777]`
- **Model Checkpoints:** 30 models total (3 conditions $\times$ 10 seeds).
  - Seed 42 checkpoints (`graphsage_C{0,1,2}_seed42.pt`) are verified to reproduce test metrics exactly and will be re-evaluated through the standardized `v2` inference harness.
  - Seeds 123 through 7777 (27 new models) will be trained into `models/checkpoints/v2/graphsage_{C}_seed{S}.pt`.
- **Ablation Models (10):**
  - GraphSAGE C0 trained on local-only features (93 dimensions) across the same 10 seeds into `models/checkpoints/v2/graphsage_C0_local_seed{S}.pt`.
- **Tabular Baselines (10 seeds where stochastic):**
  - Random Forest unweighted (165 features, 10 seeds)
  - Random Forest balanced (165 features, 10 seeds)
  - Random Forest local-only (93 features, 10 seeds)
  - Logistic Regression balanced (165 features, StandardScaler fit on train 1–34 only, 1 deterministic run)

---

## 2. Metric Hierarchy

### Primary Metric (Confirmatory):
- **PR-AUC (Precision-Recall Area Under Curve):** Evaluated across all 16,670 labeled transactions in the pooled test split (timesteps 35–49).
  - *Rationale:* Evaluates rank-order fraud discrimination across all operational decision thresholds without being confounded by condition-specific validation threshold tuning.

### Secondary Metrics (Descriptive / Exploratory):
- **ROC-AUC (Receiver Operating Characteristic AUC):** Threshold-free discrimination against true negative rate.
- **Matthews Correlation Coefficient (MCC):** Balanced correlation metric computed at the validation-tuned threshold.
- **F1-Score, Precision, Recall:** Evaluated at the validation-tuned threshold ($F_1$ comparisons across conditions are explicitly treated as exploratory/confounded because optimal decision thresholds differ by loss condition).

---

## 3. Pre-Registered Hypotheses & Comparison Families

Error control will be maintained using the **Holm step-down procedure** within each distinct family:

### Family A: Imbalance Correction on GNN Fraud Detection (3 Hypotheses)
Pairwise comparisons on pooled test PR-AUC, paired by random seed ($n = 10$ pairs):
1. $H_{A1}$: C1 (Class-Weighted BCE) vs. C0 (Standard BCE)
2. $H_{A2}$: C2 (Focal Loss) vs. C0 (Standard BCE)
3. $H_{A3}$: C2 (Focal Loss) vs. C1 (Class-Weighted BCE)

### Family B: Best GNN Architecture vs. Non-Graph Baseline (1 Hypothesis)
1. $H_{B1}$: Best GNN Condition (highest mean test PR-AUC) vs. Random Forest Unweighted (165 features, paired by seed, $n = 10$).

### Family C: Graph Topological Ablation (1 Hypothesis)
1. $H_{C1}$: GraphSAGE Local-Only (93 features) vs. Random Forest Local-Only (93 features), paired by seed ($n = 10$).

---

## 4. Statistical Testing Methodology

1. **Omnibus Test (Family A):**
   - Friedman test across conditions C0, C1, C2 blocked by random seed ($k = 3, n = 10$).
2. **Pairwise Hypothesis Tests:**
   - Two-sided Wilcoxon signed-rank test (exact distribution for $n = 10$).
3. **Estimation & Confidence Intervals:**
   - Parametric Student's $t$ 95% Confidence Intervals: $\bar{d} \pm t_{0.975, n-1} \cdot \frac{s_d}{\sqrt{n}}$.
   - Non-parametric BCa (bias-corrected and accelerated) bootstrap 95% Confidence Interval over paired differences ($B = 10,000$ resamples).
4. **Standardized Effect Sizes:**
   - Cohen's $d_z$ for paired samples: $d_z = \frac{\bar{d}}{s_d}$.
   - Rank-biserial correlation $r_{\text{rb}}$ for Wilcoxon signed-rank tests.

---

## 5. Decision Rule: Definition of an Empirical Finding

A claim of a statistically significant difference requires satisfying BOTH criteria:
1. **Holm-adjusted p-value $< 0.05$** within the respective hypothesis family.
2. **Bootstrap 95% confidence interval for the paired difference strictly excludes zero** (either $[L, U] > 0$ or $[L, U] < 0$).

If either condition is violated, the outcome must be explicitly reported as **"no evidence of a difference"**.

---

## 6. Per-Timestep Analysis & The Zero-F1 Protocol

Evaluation across the 15 individual test timesteps (timesteps 35 through 49):
1. **Primary Per-Timestep Metric:** Per-timestep **PR-AUC**. (PR-AUC remains well-defined and continuous across test steps).
2. **Secondary Per-Timestep Metric:** Per-timestep **F1-Score**.
3. **Zero-F1 Censoring Rule:**
   - If a timestep contains $\ge 5$ illicit nodes and a model achieves $F_1 = 0.0000$, this is recorded as a **genuine model failure ($F_1 = 0.0000$)** and retained in summary statistics.
   - If a timestep contains $< 5$ illicit nodes (e.g. timestep 45 with 5 illicit, timestep 46 with 2 illicit), performance metrics become degenerate/unstable and must be marked as **`NaN`** (omitted from per-step statistical averaging).
4. **Effective Sample Size Reporting:**
   - Because identical zero scores result in zero differences ($d_i = 0$), `scipy.stats.wilcoxon` excludes ties with zero.
   - Every per-timestep paired test must explicitly report the **effective sample size ($n_{\text{eff}}$)** contributing non-zero differences.
5. **Temporal Shift Regimes:**
   - Statistics will be evaluated separately across:
     - Regime 1: Timesteps 35–42 (Standard test regime).
     - Regime 2: Timesteps 43–49 (Distribution shift regime).
