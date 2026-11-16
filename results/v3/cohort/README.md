# v3 Explanation Cohort Reliability Results

- Generated: 2026-11-03T08:39:26.122233+00:00
- Transactions: 2 (Licit: 1, Illicit: 1)
- Conditions: C0, C1, C2
- Model seeds: [42, 123]
- Explainer seeds: [42]
- Total explanation artifacts: 12
- Elapsed time: 0.59 seconds

## Methodological Scope & Limitations
1. Descriptive, stratified cohort only. Shared-feature zero ablation may be out of distribution.
2. Pairwise seed combinations overlap and are not independent replicates.
3. No broad population equivalence or statistical significance claims are inferred.
4. PGExplainer is an edge-only inductive explainer; feature attributions are computed via GNNExplainer.
5. Unlabeled transactions remain strictly excluded from supervised evaluation.
