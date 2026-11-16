import pytest

from src.transaction_investigation import (
    compute_multi_condition_consistency,
    explanation_run_stability,
)


def _artifact(condition, seed, *, features=None, edges=None, tx_id=123):
    features = features if features is not None else {seed % 4, (seed + 1) % 4}
    edges = edges if edges is not None else {(10, 11), (11, 12 + seed % 2)}
    return {
        "tx_id": tx_id,
        "condition": condition,
        "model_seed": 42,
        "model_version": "v3 all-feature",
        "checkpoint_sha256": f"{condition}-checkpoint",
        "feature_mode": "all",
        "method": "GNNExplainer",
        "explainer_seed": seed,
        "timestep": 36,
        "dataset_label": 0,
        "top_features": [{"feature_index": index} for index in sorted(features)],
        "top_edges": [
            {"source_tx_id": source, "target_tx_id": target}
            for source, target in sorted(edges)
        ],
        "full_graph_illicit_probability": 0.25 + 0.01 * seed,
        "operational_prediction": 0,
        "preservation_gap": 0.1,
        "removal_drop": 0.2,
        "feature_sparsity": 0.5,
        "edge_sparsity": 0.5,
        "runtime_seconds": 1.0,
    }


def _summary(condition, artifacts):
    return {
        "condition": condition,
        "tx_id": 123,
        "model_seed": 42,
        "model_version": "v3 all-feature",
        "feature_mode": "all",
        "checkpoint_sha256": f"{condition}-checkpoint",
        "artifacts": artifacts,
    }


def test_five_explainer_seeds_produce_ten_unique_ordered_pairs_per_condition():
    artifacts = [_artifact("C2", seed) for seed in (42, 43, 44, 45, 46)]

    stability = explanation_run_stability(artifacts)

    pairs = [tuple(row["pair"]) for row in stability["pairwise_comparisons"]]
    assert stability["run_count"] == 5
    assert stability["pair_count"] == 10
    assert len(set(pairs)) == 10
    assert all(left < right for left, right in pairs)
    assert stability["feature_mask_status"] == "valid"
    assert stability["edge_mask_status"] == "valid"


def test_constant_selected_masks_are_not_reported_as_perfect_stability():
    artifacts = [
        _artifact("C2", seed, features={1, 2}, edges={(10, 11)})
        for seed in (42, 43, 44, 45, 46)
    ]

    stability = explanation_run_stability(artifacts)

    assert stability["feature_mask_status"] == "constant selected masks"
    assert stability["edge_mask_status"] == "constant selected masks"
    assert stability["mean_top_feature_jaccard"] is None
    assert stability["mean_top_edge_jaccard"] is None
    assert all(row["feature_jaccard"] is None for row in stability["pairwise_comparisons"])
    assert all(row["edge_jaccard"] is None for row in stability["pairwise_comparisons"])


def test_empty_masks_are_undefined_instead_of_perfect():
    artifacts = [
        _artifact("C2", seed, features={seed}, edges=set())
        for seed in (42, 43, 44)
    ]

    stability = explanation_run_stability(artifacts)

    assert stability["edge_mask_status"] == "missing"
    assert stability["mean_top_edge_jaccard"] is None
    assert stability["undefined_edge_pair_count"] == 3


def test_cross_condition_consistency_uses_only_matching_seeds_and_transaction():
    summaries = {
        condition: _summary(
            condition,
            [_artifact(condition, seed) for seed in seeds],
        )
        for condition, seeds in (
            ("C0", (42, 43, 44, 45, 46)),
            ("C1", (42, 43, 44, 45, 46)),
            ("C2", (42, 43, 44)),
        )
    }

    cross = compute_multi_condition_consistency(summaries, 123, save_artifact=False)

    assert [row["condition_pair"] for row in cross["comparisons"]] == [
        ["C0", "C1"],
        ["C0", "C2"],
        ["C1", "C2"],
    ]
    assert cross["comparisons"][0]["matched_seeds"] == [42, 43, 44, 45, 46]
    assert cross["comparisons"][1]["matched_seeds"] == [42, 43, 44]
    assert cross["comparisons"][2]["matched_seeds"] == [42, 43, 44]


def test_cross_condition_consistency_rejects_mismatched_transaction():
    left = _summary("C0", [_artifact("C0", 42)])
    right = _summary("C2", [_artifact("C2", 42, tx_id=999)])

    with pytest.raises(ValueError, match="same selected transaction"):
        compute_multi_condition_consistency(
            {"C0": left, "C2": right},
            123,
            save_artifact=False,
        )


def test_stability_rejects_duplicate_explainer_seeds():
    duplicate_seed_artifacts = [_artifact("C2", 42), _artifact("C2", 42)]

    with pytest.raises(ValueError, match="duplicate explainer seeds"):
        explanation_run_stability(duplicate_seed_artifacts)
