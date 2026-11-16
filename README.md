# Corrected GraphSAGE fraud-detection project

**Working release with real executed evidence—not a declaration of 100% research completion.** Start with `docs/REVISION_STATUS.md`.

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
