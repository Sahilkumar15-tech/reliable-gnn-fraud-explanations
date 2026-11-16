# Actual v3 analysis

Primary endpoint: trapezoidal PR-AUC. Other endpoints are secondary.
Bootstrap resamples model seeds, not transactions. Paired differences resample paired seeds.
Holm controls the three condition comparisons separately within each metric, not all endpoints together.
Tiny seed counts make inference weak; descriptive intervals do not prove equivalence.
No additional test-selected best-model hypothesis is introduced. No independence of temporal steps is assumed.
If fewer than three paired seeds exist, no paired test is emitted.
