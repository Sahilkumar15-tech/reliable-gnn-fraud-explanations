import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from dashboard import utils
from dashboard.utils import (
    build_v3_prediction_comparison,
    filter_v3_prediction_evidence,
    load_v3_prediction_comparison,
)


CONDITIONS = ("C0", "C1", "C2")
IDS = np.array([1001, 1002, 1003], dtype=np.int64)
LABELS = np.array([0, 1, -1], dtype=np.int64)
STEPS = np.array([35, 36, 49], dtype=np.int64)
PROBABILITIES = {
    "C0": np.array([0.1, 0.8, 0.7], dtype=np.float32),
    "C1": np.array([0.2, 0.7, 0.8], dtype=np.float32),
    "C2": np.array([0.2, 0.6, 0.1], dtype=np.float32),
}
THRESHOLDS = {"C0": 0.4, "C1": 0.6, "C2": 0.5}


@pytest.fixture
def v3_artifacts(tmp_path, monkeypatch):
    results_dir = tmp_path / "v3"
    predictions_dir = results_dir / "predictions"
    checkpoints_dir = results_dir / "checkpoints"
    training_dir = results_dir / "training"
    predictions_dir.mkdir(parents=True)
    checkpoints_dir.mkdir()
    training_dir.mkdir()

    manifest = {"seeds": [42, 123, 456, 789, 1011]}
    (results_dir / "study_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    runs = []
    for condition in CONDITIONS:
        np.savez(
            predictions_dir / f"{condition}_all_seed42.npz",
            tx_id=IDS,
            timestep=STEPS,
            y_true=LABELS,
            prob=PROBABILITIES[condition],
        )
        condition_dir = training_dir / f"{condition}_all_seed42"
        condition_dir.mkdir()
        (condition_dir / "config.json").write_text(
            json.dumps(
                {
                    "condition": condition,
                    "seed": 42,
                    "feature_mode": "all",
                    "test_steps": [35, 49],
                }
            ),
            encoding="utf-8",
        )
        torch.save(
            {
                "condition": condition,
                "seed": 42,
                "selected_threshold": THRESHOLDS[condition],
                "test_timestep_range": list(range(35, 50)),
                "model_config": {"feature_mode": "all"},
            },
            checkpoints_dir / f"graphsage_{condition}_all_seed42.pt",
        )
        runs.append(
            {
                "condition": condition,
                "seed": 42,
                "feature_mode": "all",
                "tuned_threshold": THRESHOLDS[condition],
                "protocol": "v3_exact_threshold_train_only_weight",
                "threshold_source": "validation steps 32-34",
                "threshold_transfer_limitation": "not calibrated on test",
            }
        )
    pd.DataFrame(runs).to_csv(training_dir / "runs.csv", index=False)
    monkeypatch.setattr(utils, "V3_RESULTS_DIR", results_dir)
    monkeypatch.setattr(utils, "V3_PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(utils, "V3_CHECKPOINTS_DIR", checkpoints_dir)
    monkeypatch.setattr(utils, "V3_TRAINING_DIR", training_dir)
    return results_dir


def test_v3_loader_includes_c2_once_and_keeps_test_scope_metadata(v3_artifacts):
    predictions, metadata = load_v3_prediction_comparison(seed=42)

    assert set(predictions) == {"C0", "C1", "C2"}
    assert predictions["C2"]["txId"].tolist() == IDS.tolist()
    assert predictions["C2"]["txId"].is_unique
    assert metadata["C2"]["model_version"] == "v3 all-feature"
    assert metadata["C2"]["seed"] == 42
    assert metadata["C2"]["test_steps"] == tuple(range(35, 50))
    assert predictions["C0"][["txId", "timestep", "true_label"]].equals(
        predictions["C2"][["txId", "timestep", "true_label"]]
    )


def test_three_conditions_use_own_thresholds_and_unknown_labels_stay_unknown(v3_artifacts):
    predictions, metadata = load_v3_prediction_comparison(seed=42)
    evidence = build_v3_prediction_comparison(predictions, metadata)

    assert [int(evidence.loc[0, f"{condition} prediction"]) for condition in CONDITIONS] == [
        0,
        0,
        0,
    ]
    assert [int(evidence.loc[1, f"{condition} prediction"]) for condition in CONDITIONS] == [
        1,
        1,
        1,
    ]
    assert [evidence.loc[0, f"{condition} threshold"] for condition in CONDITIONS] == [
        THRESHOLDS[condition] for condition in CONDITIONS
    ]
    assert all(evidence.loc[2, f"{condition} correctness"] is None for condition in CONDITIONS)
    assert len(filter_v3_prediction_evidence(evidence, "All three models agree")) == 2
    assert len(filter_v3_prediction_evidence(evidence, "At least one model disagrees")) == 1
    assert len(filter_v3_prediction_evidence(evidence, "Illicit — all three correct")) == 1
    assert len(filter_v3_prediction_evidence(evidence, "Licit — all three correct")) == 1
    assert len(filter_v3_prediction_evidence(evidence, "At least one error (known ground truth)")) == 0
    assert filter_v3_prediction_evidence(evidence, "Ground truth unavailable")["txId"].tolist() == [1003]


def test_missing_c2_prediction_never_falls_back_to_c0_or_c1(v3_artifacts):
    (v3_artifacts / "predictions" / "C2_all_seed42.npz").unlink()

    with pytest.raises(FileNotFoundError, match="C2 result unavailable.*C2_all_seed42.npz"):
        load_v3_prediction_comparison(seed=42)


def test_duplicate_ids_and_mismatched_labels_are_rejected(v3_artifacts):
    c2_path = v3_artifacts / "predictions" / "C2_all_seed42.npz"
    np.savez(
        c2_path,
        tx_id=np.array([1001, 1001, 1003]),
        timestep=STEPS,
        y_true=LABELS,
        prob=PROBABILITIES["C2"],
    )
    with pytest.raises(ValueError, match="duplicate transaction IDs"):
        load_v3_prediction_comparison(seed=42)

    np.savez(
        c2_path,
        tx_id=IDS,
        timestep=STEPS,
        y_true=np.array([0, 0, -1]),
        prob=PROBABILITIES["C2"],
    )
    with pytest.raises(ValueError, match="IDs, labels, or time steps do not match"):
        load_v3_prediction_comparison(seed=42)


def test_invalid_probability_and_missing_threshold_are_rejected(v3_artifacts):
    c2_path = v3_artifacts / "predictions" / "C2_all_seed42.npz"
    np.savez(
        c2_path,
        tx_id=IDS,
        timestep=STEPS,
        y_true=LABELS,
        prob=np.array([0.2, np.nan, 0.1]),
    )
    with pytest.raises(ValueError, match="invalid probabilities"):
        load_v3_prediction_comparison(seed=42)

    checkpoint_path = v3_artifacts / "checkpoints" / "graphsage_C2_all_seed42.pt"
    torch.save(
        {
            "condition": "C2",
            "seed": 42,
            "selected_threshold": None,
            "test_timestep_range": list(range(35, 50)),
            "model_config": {"feature_mode": "all"},
        },
        checkpoint_path,
    )
    with pytest.raises(ValueError, match="Could not verify.*checkpoint"):
        load_v3_prediction_comparison(seed=42)


def test_page4_renders_three_saved_prediction_conditions():
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    app = AppTest.from_file(
        str(root / "dashboard" / "pages" / "4_Transaction_Explorer.py"),
        default_timeout=60,
    ).run()

    assert not app.exception, f"Transaction Explorer failed: {app.exception}"
    assert any("C0" in str(table.value["Condition"].tolist()) for table in app.dataframe)
    assert any("C1" in str(table.value["Condition"].tolist()) for table in app.dataframe)
    assert any("C2" in str(table.value["Condition"].tolist()) for table in app.dataframe)
    assert any("v3 all-feature saved test predictions" in item.value for item in app.info)


def test_live_runtime_loads_actual_v3_c2_checkpoint_and_threshold(tmp_path, monkeypatch):
    import src.transaction_investigation as investigation

    checkpoints_dir = tmp_path / "checkpoints"
    training_dir = tmp_path / "training"
    checkpoints_dir.mkdir()
    training_dir.mkdir()
    runs = []
    for condition in CONDITIONS:
        condition_dir = training_dir / f"{condition}_all_seed42"
        condition_dir.mkdir()
        (condition_dir / "config.json").write_text(
            json.dumps(
                {
                    "condition": condition,
                    "seed": 42,
                    "feature_mode": "all",
                    "test_steps": [35, 49],
                }
            ),
            encoding="utf-8",
        )
        torch.save(
            {
                "condition": condition,
                "seed": 42,
                "selected_threshold": THRESHOLDS[condition],
                "test_timestep_range": list(range(35, 50)),
                "model_config": {"feature_mode": "all"},
            },
            checkpoints_dir / f"graphsage_{condition}_all_seed42.pt",
        )
        runs.append(
            {
                "condition": condition,
                "seed": 42,
                "feature_mode": "all",
                "tuned_threshold": THRESHOLDS[condition],
                "protocol": "v3_exact_threshold_train_only_weight",
            }
        )
    pd.DataFrame(runs).to_csv(training_dir / "runs.csv", index=False)
    monkeypatch.setattr(investigation, "V3_CHECKPOINTS_DIR", checkpoints_dir)
    monkeypatch.setattr(investigation, "V3_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        investigation,
        "_runtime_imports",
        lambda: (torch, None, None, None),
    )
    monkeypatch.setattr(
        investigation,
        "_model_from_checkpoint",
        lambda checkpoint, device: checkpoint["condition"],
    )
    bundle = SimpleNamespace(
        models={},
        thresholds={},
        checkpoints={},
        device="cpu",
    )

    investigation._load_runtime_models(bundle)

    assert bundle.models == {condition: condition for condition in CONDITIONS}
    assert bundle.thresholds == THRESHOLDS
    assert bundle.checkpoints["C2"]["condition"] == "C2"
    assert bundle.checkpoints["C2"]["model_version"] == "v3 all-feature"
    assert bundle.checkpoints["C2"]["checkpoint_sha256"]


def test_saved_c2_explanation_requires_matching_checkpoint_and_transaction(tmp_path, monkeypatch):
    import src.transaction_investigation as investigation

    monkeypatch.setattr(investigation, "EXPLANATIONS_DIR", tmp_path)
    monkeypatch.setattr(
        investigation,
        "_load_runtime_models",
        lambda bundle, conditions=None: None,
    )
    bundle = SimpleNamespace(
        checkpoints={
            "C2": {
                "condition": "C2",
                "seed": 42,
                "model_version": "v3 all-feature",
                "checkpoint_sha256": "c2-checkpoint-sha",
                "model_config": {"feature_mode": "all"},
            }
        },
        models={"C2": object()},
        thresholds={"C2": THRESHOLDS["C2"]},
    )
    artifact_path = (
        tmp_path
        / "live"
        / "tx_1002_C2_gnnexplainer_seed43.json"
    )
    artifact_path.parent.mkdir()
    artifact_path.write_text(
        json.dumps(
            {
                "condition": "C2",
                "method": "GNNExplainer",
                "model_version": "v3 all-feature",
                "model_seed": 42,
                "checkpoint_sha256": "c2-checkpoint-sha",
                "explainer_seed": 43,
                "tx_id": 1002,
            }
        ),
        encoding="utf-8",
    )

    loaded = investigation.load_saved_explanation(
        1002, "C2", explainer_seed=43, bundle=bundle
    )
    assert loaded["condition"] == "C2"
    assert loaded["tx_id"] == 1002

    mismatched_path = (
        tmp_path
        / "live"
        / "tx_1001_C2_gnnexplainer_seed43.json"
    )
    mismatched_path.write_text(artifact_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata does not match"):
        investigation.load_saved_explanation(
            1001, "C2", explainer_seed=43, bundle=bundle
        )

    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact["checkpoint_sha256"] = "c1-checkpoint-sha"
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(ValueError, match="not generated from the selected C2 model checkpoint"):
        investigation.load_saved_explanation(
            1002, "C2", explainer_seed=43, bundle=bundle
        )
