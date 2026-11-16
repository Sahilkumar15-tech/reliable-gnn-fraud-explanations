# Beginner Study Guide: Elliptic GraphSAGE Fraud Detection

This guide is an orientation to the project as it exists in this folder. It
explains the experiment, the important code paths, what each project area is
for, and how to run safe checks. It is not a copy of every source line or every
CSV row: the repository contains 121 Python files, six notebooks, large data
tables, and hundreds of generated evidence files. Source code is explained by
module and code section; data, checkpoints, and generated results are explained
by their schema, purpose, and provenance.

For a path-by-path list of the current files, byte sizes, and line counts for
small text/source files, see [`PROJECT_FILE_INVENTORY.csv`](./PROJECT_FILE_INVENTORY.csv).
It contains 767 file records and excludes disposable `__pycache__` and
`.pytest_cache` files. Large datasets and binary files intentionally have no
line count because a model checkpoint or CSV data row is not a line of Python.

## 1. The project in one minute

The project studies transaction fraud detection on the Elliptic Bitcoin graph.
Each transaction is a node, each transfer relationship is a directed edge, and
each node has 165 numeric features. Time is split so the model learns from
earlier transaction periods and is evaluated on later periods.

The three GraphSAGE conditions differ in their training loss:

| Condition | Meaning |
|---|---|
| C0 | Ordinary binary cross-entropy (BCE). |
| C1 | BCE with a positive-class weight computed from training labels. |
| C2 | Focal loss, which changes the contribution of easy versus hard examples. |

The project also includes non-graph baselines, saved v3 predictions, a
Streamlit dashboard, per-transaction explanations, and research reports.
“Unknown” ground-truth labels are encoded as `-1`; they can remain in the graph
for message passing but are not supervised targets and are not called correct
or incorrect predictions.

## 2. First run: use these commands

Run commands from the project root (the folder containing `dashboard`,
`scripts`, and `src`). In Windows PowerShell:

```powershell
python scripts\preflight_release.py
python -m streamlit run dashboard\app.py
```

Open the localhost URL printed by Streamlit. Stop the app with **Ctrl+C** in
the terminal that started it.

Useful focused checks:

```powershell
python scripts\verify_raw_data.py
python scripts\verify_saved_evidence.py
python -m pytest tests\test_data_loader.py -q
python -m pytest tests\test_page_7_streamlit_apptest.py -q
```

The full suite is:

```powershell
python -m pytest tests\ -q
```

The repository's own current-state docs record one known explanation
randomisation criterion that is not met. A failing assertion there is evidence
to understand and report, not a reason to weaken the test.

### Do not run these as first steps

- `scripts\run_study_v3.py --execute` trains models and writes study outputs.
- `scripts\train_gnn_condition.py` and `scripts\train_c2.py` train models and
  write checkpoints or predictions.
- Explanation/cohort scripts can run expensive optimizations and write JSON or
  summaries under `explanations\` or `results\`.

Inspect the script and its arguments before running it. Do not overwrite
existing study evidence to “see what happens.” Prefer tests, preflight, and
verification scripts while learning.

## 3. Five-W view of the research

- **What?** Predict whether a transaction is illicit using tabular features and
  temporal graph structure; compare loss conditions and study explanations.
- **Why?** The dataset is highly imbalanced and temporal. The experiment asks
  whether imbalance-aware training changes prediction and explanation
  behavior.
- **Who?** Python data/ML libraries build and evaluate models; Streamlit is the
  human-facing interface; the researcher runs and interprets the experiment.
- **Where?** Raw data lives under `data\raw`; reusable graph data under
  `data\processed`; source under `src`/`scripts`; evidence under
  `results`, `outputs`, and `explanations`.
- **When?** Development uses earlier time steps; the final saved test scope is
  steps 35–49. Never tune a threshold on the test period.

## 4. Data-to-dashboard architecture

```text
data/raw/*.csv
    │
    ├── src/data_loader.py ──> validated DataFrames
    ├── src/preprocessing.py ──> labels, temporal splits, arrays
    └── src/graph_builder.py ──> data/processed/*.pt + graph metadata
                                      │
scripts/train_gnn_condition.py + src/models.py + src/train.py
                                      │
                                      ├── checkpoints and per-run predictions
                                      └── results/v3/...
                                                  │
                         src/evaluate.py + scripts/analyse_study_v3.py
                                                  │
                 dashboard/app.py + dashboard/pages + dashboard/utils.py

For live transaction investigation:
processed temporal graphs + matching checkpoints
    └── src/transaction_investigation.py
          ├── per-condition inference
          ├── subgraph selection/visualization
          └── src/explain.py -> explanations/live/*.json
```

Important dimensions and protocol facts documented by this project:

- 203,769 transaction nodes, 234,355 directed edges, 49 time steps.
- 165 model features: 93 local and 72 aggregated features.
- Labels: `1` illicit, `0` licit, `-1` unknown/unlabelled.
- Development steps 1–34; test steps 35–49.
- The new v3 classification runs use seeds 42, 123, 456, 789, and 1011.
- A seed refers to a model training run unless specifically named
  `explainer_seed`. In the single-transaction explanation benchmark, explainer
  seeds 42–46 vary the explainer optimization, not the trained checkpoint.

## 5. Folder map: what belongs where

| Folder | What you will find | How to treat it |
|---|---|---|
| `configs\` | Historical YAML configuration. | Read its header: it says it is planning reference, not the executed v3 source of settings. |
| `data\raw\` | Three original CSVs: classes, transaction edges, and features. | Inputs. Do not edit; the edgelist is a large data table, not a Python program. |
| `data\processed\` | Parquet/CSV mappings, masks, graph `.pt` files, graph metadata. | Derived data used by training and live inference. Rebuild only deliberately. |
| `src\` | Reusable Python library: loading, preprocessing, graphs, models, training, metrics, explanation, investigation. | Main code to learn first. These modules are imported; most are not standalone commands. |
| `scripts\` | Command-line experiment, training, analysis, and verification entry points. | Read the `main`/argument parser and output paths before running. |
| `dashboard\` | Streamlit entry point, shared utilities, and multipage UI. | Run through `streamlit run dashboard\app.py`; pages are selected in the browser. |
| `tests\` | Pytest unit, integration, and AppTest checks. | Run through `python -m pytest`; test files are not app pages. |
| `notebooks\` | Six instructional/analysis notebooks. | Read and run cells carefully; notebooks can repeat training or overwrite outputs. |
| `models\` | Saved baseline estimators and checkpoint files. | Binary artifacts, not source. Load only from trusted project sources. |
| `results\` | Versioned predictions, metrics, manifests, per-run configs, and historical/legacy results. | Evidence. Keep protocols/versions separate; inspect manifests before comparing. |
| `outputs\` | Dashboard-era plots, metrics, and logs. | Generated evidence, some historical. Do not assume it is the current v3 run. |
| `explanations\` | Saved explanation JSONs, reliability summaries, and history. | Check metadata, checkpoint hash, transaction, method, and seeds before use. |
| `paper\` | Paper drafts and method pseudocode. | `README_DO_NOT_SUBMIT.md` explains status; do not assume a “final” filename is submission-ready. |
| `presentation\` | Presentation files and README. | Existing communication artifacts; check the stated evidence limitations. |
| `docs\` | Research logs, audit notes, claims, revision status, and this guide. | Read current-state/status docs before relying on old reports. |
| `scratch\` | Historical experiments, diagnostics, and one-off scripts. | Not the supported application pipeline. Several `.py` files contain pasted prose/timestamps and are not valid Python. |
| `.pytest_cache\`, `__pycache__\` | Tool-generated cache files. | Not project source; normally ignore. |

The raw input files are `data\raw\elliptic_txs_classes.csv`,
`data\raw\elliptic_txs_edgelist.csv`, and
`data\raw\elliptic_txs_features.csv`. The six processed files currently listed
in the inventory are `elliptic_full_graph.pt`,
`elliptic_labeled_features.parquet`, `elliptic_temporal_graphs.pt`,
`graph_metadata.json`, `node_id_mapping.csv`, and `temporal_masks.pt`, all
under `data\processed\`.

The scratch directory has historical audit files (`audit_item*.py`,
`audit_item_caches.py`, `audit_item_probabilities.py`,
`audit_item_thresholds.py`, `audit_read_only_corrections.py`), one-off
measurement and report scripts (`measure_before.py`, `measure_after.py`,
`execute_week9.py`, `execute_week10_task1.py`, `run_week10_task1.py`,
`run_week10_task2.py`, `run_deep_checkup.py`, and related files), and
explainer API experiments (`test_pg*.py`, `test_*explainer*.py`,
`test_mask_types.py`, `test_hard_masks.py`). `task2.py` through `task6.py`
currently fail Python parsing because pasted timestamp/prose appears where
code is expected. Treat all of `scratch\` as archived material; do not use it
to launch the application.

### Root files

- `README.md`, `START_HERE.md`: setup and current release guidance.
- `PROJECT_SYNOPSIS.md`, `PRESENTATION2_DEMO.md`,
  `TRANSACTION_INVESTIGATION_DEMO.md`: project narrative/demo notes; compare
  claims with `docs\REVISION_STATUS.md`.
- `requirements.txt`: Python package requirements, not a lockfile.
- `conftest.py`: shared pytest setup.
- `.gitignore`: paths Git should ignore.
- `FEATURE_AUDIT.md`: audit notes, not runtime code.

## 6. Core files: purpose and five-W study card

“Who” below means which program or person calls/uses the file. “Where” names
its main inputs or outputs. “When” says when a beginner should read or run it.

### `src\`

| File | What / Why | Who | Where: input → output | When |
|---|---|---|---|---|
| `src\config.py` | Central paths, labels, splits, seeds, and experiment constants. | Most source modules. | Project folders → shared constants. | Read first; do not assume every legacy constant controls v3. |
| `src\data_loader.py` | Reads classes, edges, and feature tables; validates dataset facts. | preprocessing, notebooks, tests. | `data\raw\` → pandas DataFrames/statistics. | When locating columns or checking raw input. |
| `src\preprocessing.py` | Maps labels, joins features, separates time periods, prepares arrays. | training and baseline scripts. | DataFrames → train/validation/test data. | Before studying model training. |
| `src\graph_builder.py` | Maps transaction IDs to node indices, builds temporal PyG graphs/masks, checks invariants. | graph-preparation workflow. | Raw CSVs → `data\processed\*.pt` and metadata. | Read before touching graph data. |
| `src\models.py` | Defines GraphSAGE, C1 weighted BCE, C2 focal loss, and tabular baseline factories. | `src\train.py`, training scripts. | Tensors/settings → model and loss objects. | Before training. |
| `src\train.py` | Training/evaluation steps, reproducibility settings, checkpoint serialization. | Training scripts/tests. | Models + temporal graphs → fitted weights/metadata. | When tracing an epoch or saved checkpoint. |
| `src\evaluate.py` | Threshold tuning, classification metrics, paired tests, Holm adjustment. | Training and analysis scripts. | Labels/probabilities → metrics/statistical summaries. | Before interpreting dashboard metrics. |
| `src\explain.py` | Runs GNNExplainer/PGExplainer wrappers and explanation metrics. | investigation code and pilot scripts. | Model + graph + seeds → masks/explanation values. | After prediction flow is clear. |
| `src\transaction_investigation.py` | Loads verified checkpoints/graphs, predicts selected transactions, builds local subgraphs, manages explanation metadata/reliability. | Investigation Lab and verification scripts. | User transaction ID + graph/checkpoints → prediction/explanation artifacts. | Last: this is a large integration module. |
| `src\__init__.py` | Re-exports selected package APIs. | Python import machinery/users of `src`. | `src.*` modules → package-level names. | When understanding imports, not model logic. |

### `dashboard\`

| File | What / Why | Who | Where: input → output | When |
|---|---|---|---|---|
| `dashboard\app.py` | Main Streamlit entry point and top-level verified dashboard. | Streamlit. | Saved evidence → app shell/navigation. | Run this to open the app. |
| `dashboard\Home.py` | Home/navigation landing page. | Streamlit multipage system. | Saved evidence → landing UI. | When learning page routing. |
| `dashboard\utils.py` | Shared loaders, validation, formatting, filters, and chart helpers. | Multiple pages. | CSV/JSON artifacts → validated tables/plots. | Read before page-specific logic. |
| `dashboard\pages\1_Overview.py` | Current project overview/status. | Streamlit. | Saved summaries/docs → overview UI. | First page to understand claims. |
| `dashboard\pages\1_Data_Overview.py` | Alternate/alias data overview. | Streamlit page discovery. | Shared data/evidence → overview. | Know it exists; inspect before treating it as canonical. |
| `dashboard\pages\2_Dataset_Explorer.py` | Interactive temporal/class/feature data exploration. | Streamlit. | Dataset summaries → charts/tables. | After data-loader basics. |
| `dashboard\pages\2_Model_Performance.py` | Alternate/alias performance page. | Streamlit page discovery. | Saved model evidence → UI. | Check page wording before interpreting. |
| `dashboard\pages\3_Model_Comparison.py` | Model comparison. | Streamlit. | Verified summaries → comparative charts/tables. | After metrics concepts. |
| `dashboard\pages\3_Statistical_Tests.py` | Statistical test results. | Streamlit. | Paired scores → test results. | After `src\evaluate.py`. |
| `dashboard\pages\4_Explanation_Analysis.py` | Explanation analysis/evidence context. | Streamlit. | Saved explanation artifacts → analysis UI. | After explanation metadata basics. |
| `dashboard\pages\4_Transaction_Explorer.py` | Explore aligned saved test predictions for C0/C1/C2. | Streamlit. | v3 prediction CSVs → transaction-level comparison. | Distinguish saved test scope from live inference. |
| `dashboard\pages\5_Explanation_Comparison.py` | Compare explanation-method evidence/pilots. | Streamlit. | Explanation files → comparison/inventory. | Read limitations before interpreting. |
| `dashboard\pages\6_Reliability_Analytics.py` | Reliability evidence and pending cohort status. | Streamlit. | Summary artifacts → reliability tables. | Do not confuse transaction-level with cohort results. |
| `dashboard\pages\7_Transaction_Investigation_Lab.py` | Search, live inference, blind validation, selected-transaction explanation, and stability UI. | Streamlit; helpers in `src`. | Transaction ID + runtime graph/checkpoints → predictions/subgraphs/explanations. | Read after the core modules; very large page. |

### Important scripts

| File | What / Why | Who | Where: input → output | When |
|---|---|---|---|---|
| `scripts\preflight_release.py` | Checks prerequisites only; no training. | New user/release checks. | Environment/files → status JSON/text. | Safe first check. |
| `scripts\verify_raw_data.py` | Checks expected raw dataset structure. | User/QA. | `data\raw\` → pass/fail report. | Before graph/training work. |
| `scripts\verify_saved_evidence.py` | Checks saved evidence presence/consistency. | User/QA. | `results\`/`outputs\` → validation report. | Before trusting dashboard values. |
| `scripts\verify_v3_artifacts.py` | Checks v3 study artifacts/provenance. | User/QA. | `results\v3\` → verification report. | Before v3 analysis. |
| `scripts\verify_checkpoint_inference.py` | Exercises/checks checkpoint inference. | QA. | Checkpoints + processed graphs → comparison report. | Only with matching model packages/data. |
| `scripts\run_study_v3.py` | Orchestrates new v3 training; default is preflight, `--execute` starts runs. | Researcher. | Processed graph/config → `results\v3\` runs/checkpoints. | Expensive; do not execute while learning. |
| `scripts\train_gnn_condition.py` | Fits a GraphSAGE condition for a seed/feature mode. | Study runner. | Temporal graphs + C0/C1/C2 settings → checkpoints/predictions. | Do not run casually. |
| `scripts\analyse_study_v3.py` | Summarizes completed v3 runs. | Researcher. | `results\v3\training\` → analysis CSVs. | After matching runs are complete. |
| `scripts\report_temporal_drift_v3.py` | Reports performance by temporal windows. | Researcher. | Saved predictions → temporal analysis. | After verifying study protocol. |
| `scripts\run_cohort_v3.py` | Cohort explanation workflow. | Researcher. | Models/graphs/cohort → explanation outputs. | Expensive; broad cohort is not claimed complete. |
| `scripts\run_real_pgexplainer.py` | PGExplainer pilot. | Researcher. | Checkpoint + graph/background nodes → pilot artifacts. | Pilot only; inspect parameters/output root first. |
| `scripts\run_transaction_investigation_reliability.py` | Runs transaction-level reliability workflow. | Researcher/QA. | Runtime bundle + transaction → reliability artifacts. | Not a substitute for cohort evidence. |
| `scripts\restore_supplied_data.py` | Restores expected raw inputs from a supplied archive. | User. | Explicit archive → `data\raw` files. | Only when data are missing and archive is trusted. |
| `scripts\prepare_data_safe.py` | Prepares data artifacts safely. | Data-preparation workflow. | Raw data → processed data. | Inspect destination and overwrite behavior first. |
| `scripts\train_c2.py` | Historical C2 training entry point. | Legacy workflow. | Dataset/config → historical C2 artifacts. | Do not confuse with v3 runner; avoid overwriting. |
| `scripts\verify_c2.py` | Checks C2 artifacts. | QA. | C2 checkpoint/results → verification. | When auditing C2 provenance. |
| `scripts\verify_checkpoints_v2.py` | Historical v2 checkpoint verification. | QA. | v2 files → report. | Historical protocol only. |
| `scripts\verify_week7.py` | Historical milestone verification. | QA. | Existing files → report. | Historical audit, not the current v3 runner. |
| `scripts\run_week8_audit.py` | Historical milestone audit. | QA. | Existing files → audit output. | Read-only intent; inspect before running. |
| `scripts\week8_completion_report.py` | Historical report generation. | Researcher. | Existing evidence → report. | Historical context. |
| `scripts\week10_completion_report.py` | Historical report generation. | Researcher. | Existing evidence → report. | Historical context. |
| `scripts\check_presentation2_integrity.py` | Checks presentation/evidence integrity. | QA. | Presentation/evidence → diagnostics. | Before sharing slides. |
| `scripts\compare_three_way.py` | Compares conditions/models. | Researcher. | Paired scores → comparison. | Verify versions/seeds first. |
| `scripts\compute_wilcoxon.py` | Calculates paired non-parametric tests. | Researcher. | Paired arrays → statistical output. | After checking matched observations. |
| `scripts\verify_seed_reproducibility.py` | Checks reproducibility assumptions. | QA. | Seed/config/checkpoint inputs → report. | Before claiming reproducibility. |
| `scripts\verify_transaction_investigation.py` | Checks live transaction inference workflow. | QA. | Graph/checkpoints + selected ID → verification. | Requires valid runtime artifacts. |
| `scripts\generate_reference_explanation_5seeds.py` | Generates a reference explanation set. | Researcher. | Model/graph + explainer seeds → JSON outputs. | Can be expensive and writes artifacts. |
| `scripts\update_benchmark.py` | Updates benchmark evidence tables. | Researcher/QA. | Existing metrics → benchmark output. | Inspect overwrite rules; do not mix protocols. |

This table covers the 28 Python scripts directly under `scripts\`. Do not infer
safety from a filename: inspect writes and command-line arguments before
execution. `scripts\verify_v3_artifacts.py` and `scripts\verify_c2.py` are
checks; verification can still read large artifacts and requires compatible
files.

### Tests and notebooks

| File | What it checks/teaches | Why / who / where / when |
|---|---|---|
| `tests\test_data_loader.py` | Raw loader shapes, counts, labels, split integrity. | Why: catch data regressions; Who: pytest; Where: raw CSVs/loaders; When: first. |
| `tests\test_graph_builder.py` | Graph shape, endpoints, masks, time separation, unknown labels. | Why: protect graph invariants; Who: pytest; Where: builder/processed graphs; When: before training. |
| `tests\test_models.py` | Model and loss factory behavior. | Why: confirm model API; Who: pytest; Where: `src\models.py`; When: before training. |
| `tests\test_graphsage_training.py` | Training masks, checkpoints, predictions, probabilities. | Why: protect fit/evaluation flow; Who: pytest; Where: `src\train.py`; When: after model tests. |
| `tests\test_weighted_bce_training.py` | C1 dynamic positive weighting. | Why: avoid leakage/wrong weighting; Who: pytest; Where: C1 training; When: studying C1. |
| `tests\test_evaluate.py` | Metrics, threshold search, statistical helpers. | Why: validate reported numbers; Who: pytest; Where: `src\evaluate.py`; When: before reading results. |
| `tests\test_explain.py` | Explainer behavior, masks, schema, provenance. | Why: validate explanation implementation; Who: pytest; Where: `src\explain.py`; When: after prediction flow. |
| `tests\test_explanation_c2_reliability.py` | Three-condition stability and matched-seed comparisons. | Why: prevent false/mismatched reliability; Who: pytest; Where: investigation helpers; When: studying reliability. |
| `tests\test_transaction_investigation_reliability.py` | Live investigator and reliability helpers. | Why: cover runtime data/provenance; Who: pytest; Where: investigation module; When: later. |
| `tests\test_investigation_suite.py` | Transaction selection, inference, subgraphs, and behavior. | Why: integration coverage; Who: pytest; Where: investigator; When: after core source. |
| `tests\test_transaction_picker.py` | Search/pick transaction behavior. | Why: protect lookup UX; Who: pytest; Where: page helpers; When: learning UI. |
| `tests\test_transaction_explorer_c2.py` | C0/C1/C2 saved/live comparison behavior. | Why: prevent fake or mismatched C2; Who: pytest; Where: dashboard utilities; When: Explorer module. |
| `tests\test_transaction_lab_formula.py` | Formula edge cases and page evidence labeling. | Why: prevent undefined/misleading values; Who: pytest; Where: Investigation Lab; When: reliability UI. |
| `tests\test_page_7_streamlit_apptest.py` | Streamlit page renders and user interactions. | Why: catch UI regressions; Who: AppTest/pytest; Where: page 7; When: after unit tests. |
| `tests\test_dashboard_v3_comparison.py` | v3 comparison evidence/provenance. | Why: preserve version/seed scope; Who: pytest; Where: dashboard; When: before accepting charts. |
| `tests\test_dashboard_integrity.py` | No fabricated evidence or misleading pending claims. | Why: protect trust; Who: pytest; Where: dashboard pages; When: release checks. |
| `tests\test_integrity_fixes.py` | Regression coverage for numerical, cache, and input fixes. | Why: pin prior bug fixes; Who: pytest; Where: multiple source areas; When: regression suite. |

Six notebooks form an older guided workflow: `01_dataset_eda.ipynb`,
`02_baseline_models.ipynb`, `03_graph_construction.ipynb`,
`04_graphsage_baseline.ipynb`, `05_graphsage_weighted_bce.ipynb`, and
`06_presentation2_demo.ipynb`. The demo notebook says it loads saved evidence;
the first notebooks can build/train data. Read cell-by-cell before executing.

## 7. Learn the code line by line: recommended order

Use the source in the editor and read each function from top to bottom. Start
with a function's docstring, inputs, output, and callers; then trace one real
value through it. Do not begin with the largest files.

1. **Paths and constants — `src\config.py`**
   - Lines 1–23: imports, project root, paths, and directory creation.
   - Lines 32–52: raw and processed data paths and dataset dimensions.
   - Lines 106 onward: label mapping and temporal protocol.
   - Ask: Which paths are constants? Which code creates directories? Which
     labels are excluded from loss?
2. **Raw data — `src\data_loader.py`**
   - `load_classes`, `load_edgelist`, `load_features`: default path, existence
     check, pandas read, return value.
   - `validate_dataset_integrity`: checks data assumptions; read its report
     keys before reading each check.
3. **Labels and time — `src\preprocessing.py`**
   - `encode_labels`: copy input, map string classes to integer labels.
   - `merge_features_and_labels`: key-based join, optional unknown filtering.
   - `temporal_train_test_split`: `.isin` produces non-overlapping time sets.
   - `prepare_temporal_arrays`: fit scaling on training data, transform held-out
     data using the already-fitted scaler.
4. **Graph representation — `src\graph_builder.py`**
   - `load_raw_features_single_pass`: types and shape checks.
   - `build_deterministic_node_mapping`: dataset transaction ID → contiguous
     node index. These are different kinds of ID.
   - `generate_temporal_masks` and `validate_graph_invariants`: supervision
     masks and assertions.
   - `build_temporal_graphs`: local time-slice inputs/outputs; inspect callers
     and serialization before running the module.
5. **Model and loss — `src\models.py`**
   - `WeightedBCELoss` / `FocalLoss`: C1/C2 loss behavior.
   - `get_loss_criterion`: selects loss by condition key.
   - `GraphSAGEClassifier.forward`: first neighborhood aggregation, ReLU,
     dropout, second aggregation, raw logits.
   - `predict_proba`: sigmoid converts logits to probabilities for inference.
6. **Training — `src\train.py`, then `scripts\train_gnn_condition.py`**
   - Follow one call from `train_single_run` to an epoch/step, then back to the
     checkpoint save.
   - The labeled mask selects which nodes contribute to loss; unknown nodes may
     remain in the graph as neighbors.
   - Distinguish model selection/validation from final development refit and
     final test measurement.
7. **Metrics — `src\evaluate.py`**
   - `optimize_threshold`: selection data only; test labels must not tune it.
   - `compute_metrics`: probabilities + fixed threshold → predictions and
     metrics.
   - `run_statistical_tests`: paired samples must be aligned by seed.
8. **Dashboard reads — `dashboard\utils.py`**
   - Read constants first, then `load_v3_classification_summary`,
     `_read_v3_run_metadata`, `load_v3_prediction_comparison`, and
     `filter_v3_prediction_evidence`.
   - Follow data into a page before interpreting the chart.
9. **Live investigation — `src\transaction_investigation.py`**
   - Start with `check_runtime_artifacts`, `load_runtime_bundle`,
     `infer_transaction`, `verify_transaction_alignment`, and
     `extract_transaction_subgraph`.
   - Then inspect explanation load/save metadata and the
     `compute_multi_condition_consistency` path.
   - The module has thousands of lines; use editor outline/search and study one
     function at a time.

### Python symbols you will see

- `def name(...):` defines a function; the indented block is its body.
- `class Name:` groups data/behavior; `__init__` initializes an instance.
- `if __name__ == "__main__":` means “run this block only when this file is
  executed directly,” not when imported.
- `Path(__file__)` builds reliable file paths from the source file location.
- `try/except` handles a specified failure; read the exception clause to see
  what is intentionally recoverable.
- `dict` keys such as `"tx_id"` identify named output fields; a caller often
  depends on those exact names.
- `torch.no_grad()` disables gradient tracking during inference.
- `model.train()` enables training behavior; `model.eval()` disables dropout
  behavior for evaluation.
- `.fit(...)` learns parameters; `.predict_proba(...)` estimates class
  probabilities; a threshold turns probability into a binary decision.
- A test named `test_*` is an executable expectation, not the application.

## 8. Artifact map: what the generated files mean

| Artifact type/location | What it contains | What to check before trusting it |
|---|---|---|
| `data\raw\*.csv` | Original labels, edges, and feature rows. | Header/column schema, row count, transaction IDs, provenance. |
| `data\processed\*.pt` | PyTorch graph/tensor objects. | Graph metadata, node mapping, time step, compatible source data. |
| `models\checkpoints\*.pt` | Serialized model parameters/checkpoints. | Condition, model version, seed, config, hash, and trusted origin. |
| `results\v3\study_manifest.json` | Protocol/source/environment manifest. | Same protocol and source hashes for runs being compared. |
| `results\v3\training\runs.csv` | Per-run training summaries. | Condition, feature mode, seed, completion, threshold protocol. |
| `results\v3\predictions\` | Per-transaction predictions/labels/IDs/time steps. | Same IDs and labels across conditions; probabilities in [0,1]. |
| `outputs\metrics\` | Older dashboard tables and metric outputs. | Do not mix with `results\v3` unless matching version/protocol is proven. |
| `explanations\live\*.json` | Individual explanation artifacts and summaries. | Condition/checkpoint hash/model seed/explainer seed/transaction/method. |
| `explanations\reliability\` | Saved reliability summaries. | Whether the scope is one transaction or an actual cohort. |
| `models\baselines\*.joblib` | Serialized sklearn models/scalers. | Trusted origin and matching feature/scaler protocol. |
| `paper\`, `presentation\` | Human-authored reports and slides. | Claims should agree with current evidence/status, not just filenames. |

CSV/JSON files can be inspected as text, but each row is data, not a code line.
`.pt`, `.joblib`, `.npz`, images, and office documents are binary artifacts;
inspect them with the relevant safe library/viewer, not a text editor. Never
load an untrusted pickle/joblib/checkpoint.

## 9. Five-W questions to ask for every file

Use these questions while studying any file, including artifacts:

1. **What** kind of file is it, and what exact data/API does it define?
2. **Why** does the project need it? Which requirement or research step uses it?
3. **Who** creates it or imports/consumes it (page, script, test, or researcher)?
4. **Where** are its inputs and outputs, and which root-relative paths does it
   use?
5. **When** is it created/read, and is it safe to run or only to inspect?

For each Python file, also answer: What are its top-level imports/constants?
What functions/classes are public? What is the entry point? What writes to disk?
Which test protects its behavior?

## 10. Common beginner mistakes

- Treating a transaction ID as a graph node index. Mapping code converts between
  them; do not substitute one for the other.
- Training on unknown labels or reporting unknown-label predictions as
  correct/incorrect.
- Tuning a threshold on test data.
- Comparing C0/C1/C2 files from different versions, seeds, time periods, or
  threshold protocols.
- Calling explainer seeds “model seeds.”
- Calling a saved explanation for one transaction a cohort reliability study.
- Assuming a file called `final`, `summary`, or `verified` is automatically
  current; read metadata and status documentation.
- Running a scratch script because it ends in `.py`. `scratch\` is an archive,
  and several scripts are not valid Python source.
- Running training or explanation benchmarks while trying to start the
  dashboard.

## 11. Recommended learning schedule

1. Read `START_HERE.md`, `README.md`, and `docs\REVISION_STATUS.md`.
2. Run preflight, then launch the dashboard and explore pages without starting
   model training.
3. Read `src\config.py`, `src\data_loader.py`, and
   `tests\test_data_loader.py`.
4. Read preprocessing and graph construction; run their focused tests.
5. Read model/loss code, then training and evaluation. Use saved results for
   practice; do not retrain.
6. Trace one prediction from a saved CSV into the Transaction Explorer.
7. Trace one selected transaction into live inference, then an explanation.
8. Read explanation provenance and reliability tests before interpreting
   explanation plots.
9. Only after understanding output roots/manifests, consider experiment scripts
   with an explicit new output directory.

## 12. Current project status

Read `docs\REVISION_STATUS.md` for the maintained evidence status. Its key
lesson is methodological: classification training can be complete for the
declared seed scope while explanation reliability remains incomplete. The
project explicitly records a failed explanation-randomisation criterion and
does not claim that a broad cohort explanation study was completed. Keep
prediction performance, one-transaction explanations, and cohort reliability
as separate evidence types.
