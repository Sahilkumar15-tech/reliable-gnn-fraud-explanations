# Matching data restored from the earlier user upload

These files come only from the earlier supplied `sahil.zip`, not a new dataset or substitute code. Nine raw/processed artifacts are recorded with source ZIP member names, byte sizes and SHA-256 in `docs/restored_data_provenance.json`.

The full release includes them; the small code/results bundle does not. `scripts/restore_supplied_data.py` checks exact hashes and refuses conflicting files. Only load trusted torch/pickle/joblib artifacts. Raw data counts were independently rechecked; original historical model forward-pass compatibility was verified with an explicitly documented cross-environment tolerance, not called bit-exact.
