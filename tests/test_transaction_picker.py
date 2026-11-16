import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

import src.transaction_investigation as investigation


@pytest.fixture
def bundle():
    graph = SimpleNamespace(
        tx_id=torch.tensor([1001, 1002, 1003, 1004]),
        y=torch.tensor([0, 1, -1, 0]),
        timestep=1,
    )
    return SimpleNamespace(
        temporal_graphs=[graph],
        tx_lookup={1001: (0, 0), 1002: (0, 1), 1003: (0, 2), 1004: (0, 3)},
    )


def test_dataset_picker_search_is_paginated(bundle):
    investigation._DATASET_INDEX_CACHE = {}

    first_page = investigation.search_dataset_transactions(bundle, page=1, page_size=2)
    second_page = investigation.search_dataset_transactions(bundle, page=2, page_size=2)

    assert len(first_page["items"]) == 2
    assert first_page["total_count"] == 4
    assert first_page["total_pages"] == 2
    assert [item["tx_id"] for item in first_page["items"]] == [1001, 1002]
    assert [item["tx_id"] for item in second_page["items"]] == [1003, 1004]


def test_raw_metadata_search_filters_and_paginates_without_runtime_bundle():
    import pandas as pd

    metadata = pd.DataFrame(
        [
            {"tx_id": 1001, "tx_id_str": "1001", "timestep": 1, "label": 0, "ground_truth": "Licit"},
            {"tx_id": 1002, "tx_id_str": "1002", "timestep": 1, "label": -1, "ground_truth": "Unknown (-1)"},
            {"tx_id": 2001, "tx_id_str": "2001", "timestep": 2, "label": 1, "ground_truth": "Illicit"},
            {"tx_id": 2002, "tx_id_str": "2002", "timestep": 2, "label": -1, "ground_truth": "Unknown (-1)"},
        ]
    )

    results = investigation.search_dataset_transactions(
        id_query="20",
        label_filter="Unknown",
        page=1,
        page_size=1,
        metadata=metadata,
    )

    assert results["total_count"] == 1
    assert [row["tx_id"] for row in results["items"]] == [2002]
    assert results["items"][0]["ground_truth"] == "Unknown (-1)"


def test_search_clamps_pagination_and_does_not_mutate_shared_metadata():
    import pandas as pd

    metadata = pd.DataFrame(
        [
            {
                "tx_id": tx_id,
                "tx_id_str": str(tx_id),
                "timestep": 1,
                "label": 0,
                "ground_truth": "Licit",
            }
            for tx_id in range(1001, 1006)
        ]
    )
    before = metadata.copy(deep=True)

    first_page = investigation.search_dataset_transactions(
        page=0, page_size=500, metadata=metadata
    )
    last_page = investigation.search_dataset_transactions(
        page=99, page_size=2, metadata=metadata
    )

    assert first_page["page"] == 1
    assert first_page["page_size"] == 100
    assert len(first_page["items"]) == 5
    assert last_page["page"] == 3
    assert [row["tx_id"] for row in last_page["items"]] == [1005]
    pd.testing.assert_frame_equal(metadata, before)


def test_raw_metadata_loader_joins_real_ids_labels_and_timesteps(tmp_path):
    classes_path = tmp_path / "classes.csv"
    features_path = tmp_path / "features.csv"
    classes_path.write_text("txId,class\n1001,2\n1002,unknown\n", encoding="utf-8")
    features_path.write_text("1001,1,0\n1002,2,0\n", encoding="utf-8")

    metadata = investigation.load_raw_dataset_metadata(classes_path, features_path)

    assert metadata[["tx_id", "timestep", "label"]].to_dict("records") == [
        {"tx_id": 1001, "timestep": 1, "label": 0},
        {"tx_id": 1002, "timestep": 2, "label": -1},
    ]


def test_raw_metadata_uses_compact_real_dataset_mapping():
    metadata = investigation.load_raw_dataset_metadata()
    indexed = metadata.set_index("tx_id")

    assert len(metadata) == 203769
    assert indexed.loc[230409257, ["timestep", "label", "ground_truth"]].to_dict() == {
        "timestep": 1,
        "label": -1,
        "ground_truth": "Unknown (-1)",
    }
    assert indexed.loc[199945135, ["timestep", "label", "ground_truth"]].to_dict() == {
        "timestep": 36,
        "label": 0,
        "ground_truth": "Licit",
    }


def test_graph_bundle_defers_checkpoint_loading(monkeypatch, tmp_path):
    graph_path = tmp_path / "temporal_graph.pt"
    graph_path.write_bytes(b"graph fixture")
    manifest_path = tmp_path / "study_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "seeds": [42, 123, 456, 789, 1011],
                "sources": {
                    "processed_graph_sha256": hashlib.sha256(
                        graph_path.read_bytes()
                    ).hexdigest()
                }
            }
        ),
        encoding="utf-8",
    )
    graph = SimpleNamespace(tx_id=torch.tensor([1001, 1002]))
    loaded_paths = []

    def fake_torch_load(path, **kwargs):
        loaded_paths.append(path)
        return [graph]

    monkeypatch.setattr(investigation, "TEMPORAL_GRAPHS_PATH", graph_path)
    monkeypatch.setattr(investigation, "V3_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(investigation, "_RUNTIME_BUNDLE_CACHE", {})
    monkeypatch.setattr(investigation, "_runtime_imports", lambda: (torch, None, None, None))
    monkeypatch.setattr(torch, "load", fake_torch_load)

    bundle = investigation.load_runtime_bundle("cpu", load_models=False)

    assert loaded_paths == [graph_path]
    assert bundle.tx_lookup == {1001: (0, 0), 1002: (0, 1)}
    assert bundle.models == {}
    assert bundle.checkpoints == {}
    assert bundle.thresholds == {}


def test_unknown_candidates_use_total_degree_and_stable_ordering(monkeypatch):
    earlier_graph = SimpleNamespace(
        tx_id=torch.tensor([300, 100, 200, 400]),
        y=torch.tensor([-1, -1, -1, 0]),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        timestep=35,
    )
    later_graph = SimpleNamespace(
        tx_id=torch.tensor([50, 60]),
        y=torch.tensor([-1, -1]),
        edge_index=torch.tensor([[0, 0], [1, 0]]),
        timestep=36,
    )
    monkeypatch.setattr(investigation, "_UNKNOWN_CANDIDATES_CACHE", {})
    graph_bundle = SimpleNamespace(temporal_graphs=[later_graph, earlier_graph])

    candidates = investigation.list_unknown_candidates(graph_bundle, limit=4)

    assert candidates == [
        {"tx_id": 100, "timestep": 35, "degree": 4},
        {"tx_id": 200, "timestep": 35, "degree": 2},
        {"tx_id": 300, "timestep": 35, "degree": 2},
        {"tx_id": 50, "timestep": 36, "degree": 3},
    ]


def test_picker_selection_returns_only_a_valid_dataset_id(bundle):
    assert investigation.select_dataset_transaction("1002", bundle, {1002}) == 1002
    with pytest.raises(ValueError, match="not found"):
        investigation.select_dataset_transaction("9999", bundle)
    with pytest.raises(ValueError, match="not found"):
        investigation.select_dataset_transaction("1002", bundle, {1001})


def test_unknown_label_is_never_revealed_as_ground_truth(bundle):
    status = investigation.ground_truth_disclosure(
        bundle, 1003, prediction_complete=True, reveal=True
    )
    assert status == {
        "available": False,
        "display": "Ground truth unavailable",
        "label": None,
    }


def test_known_label_requires_prediction_and_explicit_reveal(bundle):
    before_prediction = investigation.ground_truth_disclosure(
        bundle, 1001, prediction_complete=False, reveal=True
    )
    after_prediction = investigation.ground_truth_disclosure(
        bundle, 1001, prediction_complete=True, reveal=False
    )
    revealed = investigation.ground_truth_disclosure(
        bundle, 1001, prediction_complete=True, reveal=True
    )

    assert before_prediction["label"] is None
    assert after_prediction["label"] is None
    assert revealed["display"] == "Licit"
    assert revealed["label"] == 0


def test_numeric_id_not_in_dataset_is_rejected(bundle):
    result = investigation.classify_transaction_input("9999", bundle)
    assert result["case_name"] == "ELLIPTIC_ID_NOT_FOUND"
    assert result["can_run_inference"] is False


def test_dataset_id_is_validated_without_loading_runtime_bundle():
    known_ids = frozenset({1001, 1002})

    known = investigation.classify_transaction_input("1002", dataset_ids=known_ids)
    missing = investigation.classify_transaction_input("9999", dataset_ids=known_ids)

    assert known["case_name"] == "VALID_ELLIPTIC_ID"
    assert known["tx_id"] == 1002
    assert missing["case_name"] == "ELLIPTIC_ID_NOT_FOUND"
    assert missing["can_run_inference"] is False


def test_64_character_hash_is_unsupported(bundle):
    result = investigation.classify_transaction_input(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        bundle,
    )
    assert result["case_name"] == "UNSUPPORTED_HASH"
    assert result["can_run_inference"] is False
    assert "numeric Elliptic transaction ID" in result["message"]
