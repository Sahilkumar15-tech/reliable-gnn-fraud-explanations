# Revision handoff: evidence, fixes and unresolved gates

**Outcome:** corrected code, 36 actual model-fit records, baseline/feature ablations, restored-data checks and a corrected pilot presentation are delivered. The explanation validity gate and broad cohort remain unfinished. No project grade is assigned.

## Code and integrity corrections

- Correct single-class confusion counts; preserve undefined ROC-AUC/PR-AUC instead of substituting 0.5; reject malformed metric inputs.
- Exact deterministic validation-threshold search, with explicit historical-grid mode; validated paired tests and Holm correction.
- Separate fitting-period and final-refit C1 weights; correct checkpoint validation-metric labelling; full-precision versioned outputs and resumable source/data-hashed training manifests.
- Bound and validate ASCII transaction IDs; fail closed on incompatible cached explanations. Cache keys fingerprint actual model weights, graph tensors, threshold and runtime versions; superseded cache bytes are archived.
- Preserve empty/local edge masks for isolated nodes rather than assigning unrelated global edges. Correct last-isolated-node subgraph sizing; reject degenerate comparison vectors.
- Add live feature-ablation diagnostics and focal-loss formula/gradient/parameter tests. Distinguish native explanation targets from operational tuned decisions.
- Align the new PG pilot targets and keep feature masks explicitly absent for PGExplainer. No 165-feature PG attribution is fabricated.
- Remove unsupported claims from active README, synopsis and paper; preserve original texts under `results/_legacy_unverified/text_before_revision/`. Historical audit logs remain history, not current certification.
## Executed validation and provenance

- Raw CSVs and matching processed graphs were recovered **only from the earlier user-supplied `sahil.zip`**. No old source, predictions or checkpoint was substituted. Nine data files have SHA-256 provenance in `docs/restored_data_provenance.json`. Latest ZIP alone lacked these files.
- Independent pandas raw-data counts: 203,769 nodes; 234,355 edges; 49 time steps; 165 feature columns; labelled classes 42,019 licit / 4,545 illicit; unknown 157,205. Test steps 35–49: 16,670 labelled / 1,083 illicit. A column count alone does not establish feature semantics; 93 local / 72 aggregate follows the declared dataset schema and loader, not inference from anonymous columns.
- Historical prediction arithmetic reproduces recorded four-decimal metrics. Fresh checkpoint forward passes also ran. **Not bit-exact across environments:** maximum probability differences are approximately 6.35e-7. Strict CSV-rounding-only checks failed and remain recorded. All three are compatible within the separately declared 1e-6 cross-environment tolerance; decisions are unchanged, with tiny ranking/tie differences. See both `checkpoint_inference.csv` and `checkpoint_inference_cross_environment.csv`. Do not call this exact reproduction.
- Final full suite: 151 passed / 1 failed in 423.34 seconds. 42 new regression cases were added. No tests were xfailed or skipped to hide the failure. Application fixes and strengthened assertions are visible in `docs/revision_changes.patch`.
- Restored-data Streamlit AppTest smoke checks: 12 pages, zero unhandled exceptions and zero displayed errors. This is a smoke test, not proof that every browser interaction or deployment environment was tested.
- Python syntax checks cover `src/`, `scripts/`, `dashboard/` and `tests/`. Original models, `outputs/` and `results/v2/` are compared against the latest-upload baseline in `docs/historical_artifact_integrity.json`; existing files are unchanged. Live test-generated explanations are separately versioned with prior cache bytes retained in `_history/`.
- Review environment: Linux CPU, Python 3.13; full versions in `docs/review_environment_freeze.txt`. Windows/CUDA behaviour is not claimed identical.
- Original ZIP and extracted baseline are untouched. No Git history was present in the supplied latest archive, so no invented commit or commit verification is claimed. Source hashes are recorded in the v3 manifest.
## New executed v3 classification study

These are actual completed runs, not projected scores. Values below are **mean ± sample SD**, not confidence intervals. Full t-based and seed-bootstrap 95% intervals are in `results/v3/analysis/summary.csv`. Logistic regression has one deterministic fit; no variance or interval is invented.

| Model | Features | Seeds | pr_auc | roc_auc | f1 | mcc |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | all | 5 | 0.6559 ± 0.0165 | 0.9100 ± 0.0027 | 0.6497 ± 0.0172 | 0.6515 ± 0.0179 |
| C0 | local | 5 | 0.6928 ± 0.0105 | 0.8996 ± 0.0025 | 0.6920 ± 0.0126 | 0.6913 ± 0.0108 |
| C1 | all | 5 | 0.6281 ± 0.0139 | 0.9088 ± 0.0015 | 0.6257 ± 0.0106 | 0.6223 ± 0.0137 |
| C2 | all | 5 | 0.6256 ± 0.0173 | 0.9086 ± 0.0018 | 0.6236 ± 0.0141 | 0.6264 ± 0.0110 |
| lr_balanced | all | 1 | 0.2927 (one fit) | 0.8827 (one fit) | 0.4374 (one fit) | 0.3985 (one fit) |
| rf_balanced | all | 5 | 0.7958 ± 0.0011 | 0.9388 ± 0.0029 | 0.7602 ± 0.0250 | 0.7457 ± 0.0297 |
| rf_unweighted | all | 5 | 0.7937 ± 0.0024 | 0.9264 ± 0.0050 | 0.7873 ± 0.0141 | 0.7765 ± 0.0172 |
| rf_unweighted | local | 5 | 0.7842 ± 0.0008 | 0.9105 ± 0.0020 | 0.7661 ± 0.0105 | 0.7520 ± 0.0124 |

## Findings from the completed scope

- All-feature GraphSAGE mean PR-AUC: C0 0.6559, C1 0.6281, C2 0.6256. Both corrections are lower on this observed five-seed set. PR-AUC paired C0−C1 and C0−C2 differences are 0.027819 and 0.030384; each Holm-adjusted p is 0.1875. They are **not statistically significant** under this declared paired test.
- Balanced RF mean PR-AUC 0.7958 exceeds the tested all-feature GraphSAGE conditions descriptively. This is not a claim about every possible GNN or tuned model. RF comparisons are descriptive here; a separate multiplicity-defined RF hypothesis family was not executed.
- Local-only C0 mean PR-AUC 0.6928 exceeds all-feature C0 0.6559. Local-only RF reaches 0.7842. These ablations do not establish that graph message passing adds predictive value beyond strong tabular baselines.
- Mean all-feature C0 PR-AUC is 0.7686 on steps 35–42 and 0.0422 on 43–49. Other tested models also deteriorate. This supports a temporal generalisation limitation, not a proved causal explanation for dataset drift.
- The corrected PG pilot has **70 constant masks out of 78 instances** (24/26 C0, 23/26 C1, 23/26 C2); only 2, 3 and 3 finite rank comparisons respectively. Sparse defined-case means are not credible general method-agreement estimates. The same 26 transactions recur in all conditions.
- Recorded per-run training timers sum to **1241.66 seconds** across 36 fits; this sum is not end-to-end wall time for all QA and explanation work.
- Final independent sklearn recomputation agrees with exported v3 PR-AUC/ROC-AUC/F1/MCC to maximum absolute difference 1.11e-16, over the same 16,670 unique IDs per run. This checks saved predictions, not a fresh reload/forward pass of every v3 checkpoint. The final data-independent regression subset is **55 passed**; it does not replace the full suite's one failed research criterion.

## Protocol and interpretation

- Five declared seeds: 42, 123, 456, 789, 1011. All 20 GNN runs were newly fitted, including seed 42. No historical checkpoint was relabelled v3.
- All-feature C0/C1/C2: 15 GNN runs. Local-only C0: five GNN runs. All-feature RF unweighted and balanced: five fits each; balanced logistic regression: one fit. Local-only unweighted RF: five fits. Total: 36 completed run records.
- Selection uses train steps 1–31 / validation 32–34, then refits steps 1–34. Test steps 35–49 are evaluation only. Full rolling validation is **not** claimed. Transferring the selected threshold to the refit model remains a calibration limitation.
- C1 selection weights use fitting labels only; final refit weights use development labels. Thresholds use exact validation F1 search rather than the historical grid. The version change is deliberate and old and new tables must not be pooled.
- PR-AUC means trapezoidal precision–recall area, not average precision. It is the primary detection endpoint; F1, ROC-AUC and MCC are secondary.
- Paired tests use matching model seeds. Holm correction covers the three loss-condition comparisons separately within each metric. Five nonzero paired observations have minimum two-sided exact Wilcoxon p = 0.0625, so this design cannot produce a p < 0.05 on that test. Small seed-bootstrap intervals do not prove generalisation or equivalence.
- Seed intervals describe training variation on this fixed test graph; they do not quantify independent temporal/deployment populations. Shared graph structure and time dependence make naive independent-node bootstrap claims inappropriate.
- Window metrics for steps 35–42 and 43–49 are recomputed from pooled probabilities in `results/v3/analysis/temporal_windows.csv`, not averaged per-step F1. Low-positive support is flagged. Undefined metrics remain NaN; low count alone does not make a defined F1 mathematically undefined.
- RF uses 100 trees / max depth 15; logistic regression is balanced with train-fitted scaling. Hyperparameters are recorded in the runner. This comparison does not establish the best possible tuned model.
## Matched-target PG pilot inventory

| condition | records | unique_transactions | constant_edge_masks | one_edge_masks |
| --- | --- | --- | --- | --- |
| C0 | 26 | 26 | 24 | 6 |
| C1 | 26 | 26 | 23 | 6 |
| C2 | 26 | 26 | 23 | 6 |

| condition | records | rank_defined | mean_spearman | ge_3_edges |
| --- | --- | --- | --- | --- |
| C0 | 26 | 2 | -1.0000 | 8 |
| C1 | 26 | 3 | -0.3333 | 8 |
| C2 | 26 | 3 | -0.3333 | 8 |

Rank means use defined cases only and are descriptive; missing ranks and constant masks are part of the result. The same transactions repeat across conditions, not 78 independent cases.

## Unfinished / not established

1. **One declared explanation randomisation criterion is unmet.** Final full suite: **151 passed, 1 failed**. At production 200 explanation epochs, trained-vs-random feature-rank Spearman is 0.4039355649; same-model/different-explainer-seed Spearman is 0.5026615553. Their gap 0.0987259904 is below the declared 0.15 criterion. Top-10 Jaccard gap passes. The assertion is retained, not skipped, weakened or silently redefined. This is a project-specific gate, not a universal proof that GNNExplainer is invalid. The 20-epoch failed result is also retained.
2. The broad fixed-cohort, cross-model-seed explanation experiment **has not been executed**. Its resumable workflow is implemented and tested in small synthetic cases, not certified end-to-end on the real cohort. Large runs were withheld after the validity gate failed. Training replication is complete for the stated five-seed scope; explanation replication is not.
3. The corrected PGExplainer run is a **small matched-target pilot**, using historical seed-42 checkpoints, 20 training-period background nodes and 20 PG epochs. It is not a validated broadly representative explanation study, and it is not XAI on the new v3 checkpoints. GNNExplainer uses 200 epochs. Native probability-0.5 targets match; operational tuned decisions can differ.
4. Edge sparsity/constant masks make some comparisons undefined. The pilot CSV retains undefined Spearman as NaN. Raw top-1-match columns can be ambiguous when maxima tie and are **not accepted as reliability evidence**. Do not describe their mean as method agreement. Historical GNN-vs-PG feature-vector claims and perfect stochastic stability are retracted.
5. Feature zero-ablation is a diagnostic, can be out of distribution, and is not causal or regulatory validation. Live feature diagnostics were exercised by integration tests; no population-level feature-fidelity conclusion is claimed.
6. The corrected presentation is an evidence-review/pilot deck, not a fully certified submission. Ten edited slides were visually checked. Template audit passes. The general package audit still flags inherited text-box bounds on slides 8 and 28 plus source metadata warnings; these are disclosed, not reported as a clean package pass. Bibliography/novelty claims on untouched source slides need primary-source checking.
7. No examiner rubric or marking outcome was supplied. **No 100/100, 92/100, acceptance probability or invented completion percentage is assigned.** A negative empirical result is not something that can honestly be repaired into a guaranteed grade.
## Open and run locally

Extract the corrected bundle into a **new folder**; do not overwrite your original. The **full bundle includes the matching raw and processed data** restored from your earlier upload. The smaller **no-data bundle** omits these bulky files. If you chose the no-data bundle, restore them from your existing original `sahil.zip`, not `latest 1.zip`:

```powershell
cd "C:\path\to\project-corrected"
python scripts/restore_supplied_data.py "C:\path\to\sahil.zip"
python scripts/preflight_release.py
python -m streamlit run dashboard/app.py
```

`dashboard/app.py` is a plain path, **not** `[app.py](http://app.py/)`. Use a matching environment; review `requirements.txt` and the recorded versions. Install nothing automatically. Load `.pt` and joblib files only from trusted sources.

Evidence checks (the test suite is expected to disclose the remaining rank-gate failure):

```powershell
python scripts/verify_raw_data.py
python scripts/verify_saved_evidence.py
python -m pytest tests/ -q --tb=short
```

The completed study command was:

```powershell
python scripts/run_study_v3.py --execute --seeds 42 123 456 789 1011 --baselines --ablation
python scripts/analyse_study_v3.py
python scripts/report_temporal_drift_v3.py
python scripts/run_real_pgexplainer.py
```

Completed-run resume uses the same immutable manifest. Analysis and PG workflows refuse overwriting existing outputs. These commands describe what was run; do not rerun them into existing evidence folders expecting replacement. To perform an independent new study use a new `--output-root` for the study and `--root` for analysis/window scripts. The PG pilot currently has a fixed output folder; preserve the old folder separately before any deliberate independent rerun. The broad cohort command is intentionally not listed as a completed experiment.
