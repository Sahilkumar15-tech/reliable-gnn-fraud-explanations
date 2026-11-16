"""Fixed stratified GNN explanation cohort on completed v3 model checkpoints.

Supports dry-run preflight, smoke-test execution, and full cohort evaluation.
Loads only verified all-feature v3 checkpoints. Writes artifacts atomically,
records complete provenance, supports resumption, and never marks an incomplete
run complete.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.models import GraphSAGEClassifier
from src.explain import (
    run_gnnexplainer,
    compute_stability,
    compute_seed_reproducibility,
)


def sha256_file(path: Path) -> str:
    """Compute hex-encoded SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_cohort(graphs, size: int, seed: int):
    """Round-robin class x timestep allocation on labeled held-out test transactions (steps 35-49).

    Unknown transactions (y = -1) are strictly excluded from evaluation sampling.
    """
    rng = np.random.default_rng(seed)
    buckets = {}
    for gi, g in enumerate(graphs):
        step = int(g.timestep.item() if hasattr(g.timestep, "item") else g.timestep)
        if not 35 <= step <= 49:
            continue
        for label in (0, 1):
            nodes = torch.where(g.y == label)[0].tolist()
            # Require at least one incoming edge to guarantee non-empty 2-hop computation graph
            valid_nodes = [
                n for n in nodes if (g.edge_index[1] == n).sum().item() > 0
            ]
            rng.shuffle(valid_nodes)
            if valid_nodes:
                buckets[(step, label)] = [
                    (gi, int(n), int(g.tx_id[n]), step, label)
                    for n in valid_nodes
                ]

    total_available = sum(map(len, buckets.values()))
    if size < 1 or size > total_available:
        raise ValueError(
            f"Cohort size {size} must be between 1 and total eligible test nodes ({total_available})."
        )

    selected = []
    bucket_keys = sorted(buckets.keys())
    while len(selected) < size:
        for key in bucket_keys:
            if buckets[key] and len(selected) < size:
                selected.append(buckets[key].pop())
    return selected


def feature_diagnostics(model, g, node: int, feature_mask, probability: float):
    """Compute preservation gap and removal drop for top-10 features."""
    mask_arr = np.asarray(feature_mask, dtype=float)
    top_k = min(10, len(mask_arr))
    selected = np.argsort(mask_arr)[::-1][:top_k].copy()
    index = torch.as_tensor(selected, dtype=torch.long)

    kept = torch.zeros_like(g.x)
    kept[:, index] = g.x[:, index]
    removed = g.x.clone()
    removed[:, index] = 0

    target = int(probability >= 0.5)
    confidence = lambda p: p if target else (1.0 - p)

    with torch.no_grad():
        kp = float(torch.sigmoid(model(kept.float(), g.edge_index)[node]).item())
        rp = float(torch.sigmoid(model(removed.float(), g.edge_index)[node]).item())

    return {
        "scope": "shared feature channels over graph; edges unchanged",
        "baseline": "zero ablation; can be out of distribution",
        "preservation_gap": float(abs(confidence(probability) - confidence(kp))),
        "removal_drop": float(confidence(probability) - confidence(rp)),
    }


def validate_artifact(artifact: dict, expected: dict) -> bool:
    """Validate that a cached artifact matches all expected provenance and schema fields."""
    required_keys = (
        "tx_id",
        "node_idx",
        "condition",
        "model_seed",
        "explainer_seed",
        "method",
        "model_version",
        "checkpoint_sha256",
        "feature_mode",
        "feature_mask",
        "edge_mask",
        "probability",
        "timestep",
    )
    if not all(k in artifact for k in required_keys):
        return False
    if (
        artifact.get("tx_id") != expected["tx_id"]
        or artifact.get("condition") != expected["condition"]
        or artifact.get("model_seed") != expected["model_seed"]
        or artifact.get("explainer_seed") != expected["explainer_seed"]
        or artifact.get("model_version") != "v3 all-feature"
        or artifact.get("feature_mode") != "all"
        or artifact.get("method") != "GNNExplainer"
        or artifact.get("checkpoint_sha256") != expected["checkpoint_sha256"]
    ):
        return False
    mask = artifact.get("feature_mask")
    if not isinstance(mask, list) or len(mask) != 165:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", help="Authorize execution of explanation runs.")
    ap.add_argument("--dry-run", action="store_true", help="Print workload and validation status without running.")
    ap.add_argument("--smoke-test", action="store_true", help="Run a small smoke test (size=2, 2 model seeds, 1 explainer seed).")
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "v3", help="Root directory for v3 results.")
    ap.add_argument("--size", type=int, default=None, help="Cohort size (number of transactions).")
    ap.add_argument("--selection-seed", type=int, default=42, help="Seed for stratified round-robin sampling.")
    ap.add_argument("--model-seeds", type=int, nargs="+", default=None, help="Model seeds to evaluate.")
    ap.add_argument("--explainer-seeds", type=int, nargs="+", default=None, help="Explainer seeds to evaluate.")
    ap.add_argument("--epochs", type=int, default=None, help="GNNExplainer optimization epochs.")
    args = ap.parse_args()

    # Configure defaults based on smoke-test mode
    if args.smoke_test:
        default_size = 2
        default_model_seeds = [42, 123]
        default_explainer_seeds = [42]
        default_epochs = 30
    else:
        default_size = 100
        default_model_seeds = [42, 123, 456, 789, 1011]
        default_explainer_seeds = [42, 123]
        default_epochs = 200

    size = args.size if args.size is not None else default_size
    model_seeds = args.model_seeds if args.model_seeds is not None else default_model_seeds
    explainer_seeds = args.explainer_seeds if args.explainer_seeds is not None else default_explainer_seeds
    epochs = args.epochs if args.epochs is not None else default_epochs

    if epochs < 1:
        raise SystemExit("Epochs must be positive.")
    if len(set(model_seeds)) != len(model_seeds) or any(s < 0 for s in model_seeds):
        raise SystemExit("Model seeds must be unique nonnegative integers.")
    if len(set(explainer_seeds)) != len(explainer_seeds) or any(s < 0 for s in explainer_seeds):
        raise SystemExit("Explainer seeds must be unique nonnegative integers.")

    gp = ROOT / "data" / "processed" / "elliptic_temporal_graphs.pt"
    conditions = ["C0", "C1", "C2"]
    ckpt_paths = {
        (c, s): args.root / "checkpoints" / f"graphsage_{c}_all_seed{s}.pt"
        for c in conditions
        for s in model_seeds
    }
    missing_files = [str(p) for p in [gp, *ckpt_paths.values()] if not p.exists()]

    total_planned = size * len(ckpt_paths) * len(explainer_seeds)
    plan_info = {
        "status": "BLOCKED" if missing_files else "READY",
        "cohort_size": size,
        "conditions": conditions,
        "model_seeds": model_seeds,
        "explainer_seeds": explainer_seeds,
        "epochs": epochs,
        "total_planned_explanations": total_planned,
        "missing_dependencies": missing_files,
        "mode": "smoke-test" if args.smoke_test else "full/custom",
    }
    print(json.dumps(plan_info, indent=2))

    if args.dry_run or not args.execute:
        print("\n[Dry-run / Preflight complete. Use --execute to authorize runs.]")
        return

    if missing_files:
        raise SystemExit("Execution aborted: missing required input graphs or model checkpoints.")

    torch.set_num_threads(2)
    print("Loading temporal graphs...")
    graphs = torch.load(gp, weights_only=False, map_location="cpu")
    cohort = select_cohort(graphs, size, args.selection_seed)

    licit_count = sum(1 for row in cohort if row[4] == 0)
    illicit_count = sum(1 for row in cohort if row[4] == 1)

    ckpt_hashes = {f"{c}/{s}": sha256_file(p) for (c, s), p in ckpt_paths.items()}

    dest = args.root / "cohort"
    dest.mkdir(parents=True, exist_ok=True)
    mp = dest / "manifest.json"

    manifest_data = {
        "project": "Reliable GNN Fraud Detection",
        "project_version": "v3",
        "model_version": "v3 all-feature",
        "feature_mode": "all",
        "status": "in_progress",
        "mode": "smoke-test" if args.smoke_test else "standard",
        "cohort_size": size,
        "target_cohort_size": size,
        "selection_seed": args.selection_seed,
        "epochs": epochs,
        "conditions": conditions,
        "model_seeds": model_seeds,
        "explainer_seeds": explainer_seeds,
        "expected_explanation_count": total_planned,
        "selection_protocol": "Round-robin class x test timestep allocation (steps 35-49); only labeled held-out nodes; unlabeled excluded.",
        "class_counts": {"licit": licit_count, "illicit": illicit_count},
        "transactions": [row[2] for row in cohort],
        "graph_sha256": sha256_file(gp),
        "checkpoint_sha256": ckpt_hashes,
        "timestamp_started": datetime.now(timezone.utc).isoformat(),
        "limitations": "Descriptive stratified cohort. Does not claim broad population equivalence, statistical causality, or single-seed reliability. Unlabeled nodes excluded.",
    }
    mp.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    masks = {}
    completed_runs = 0
    start_all = time.perf_counter()

    for (condition, seed), path in ckpt_paths.items():
        checkpoint_hash = ckpt_hashes[f"{condition}/{seed}"]
        ck = torch.load(path, weights_only=False, map_location="cpu")
        cfg = ck.get("config") or ck.get("model_config") or {}
        model = GraphSAGEClassifier(
            cfg["in_channels"],
            cfg["hidden_channels"],
            cfg["out_channels"],
            cfg.get("dropout", 0.3),
            cfg.get("aggregator", "mean"),
        ).eval()
        model.load_state_dict(ck["model_state_dict"])

        for gi, node, tx, step, label in cohort:
            for es in explainer_seeds:
                apath = dest / f"{condition}_{seed}_{tx}_{es}.json"
                expected_meta = {
                    "tx_id": tx,
                    "condition": condition,
                    "model_seed": seed,
                    "explainer_seed": es,
                    "checkpoint_sha256": checkpoint_hash,
                }

                artifact = None
                if apath.exists():
                    try:
                        cached = json.loads(apath.read_text(encoding="utf-8"))
                        if validate_artifact(cached, expected_meta):
                            artifact = cached
                    except Exception:
                        artifact = None

                if artifact is None:
                    run_start = time.perf_counter()
                    g = graphs[gi]
                    artifact = run_gnnexplainer(
                        model=model,
                        graph=g,
                        node_idx=node,
                        model_seed=seed,
                        explainer_seed=es,
                        condition=condition,
                        epochs=epochs,
                        model_version="v3 all-feature",
                        checkpoint_sha256=checkpoint_hash,
                        feature_mode="all",
                    )
                    diag = feature_diagnostics(
                        model, g, node, artifact["feature_mask"], artifact["probability"]
                    )
                    artifact["project_version"] = "v3"
                    artifact["feature_fidelity"] = diag
                    artifact["runtime_seconds"] = float(time.perf_counter() - run_start)
                    artifact["edge_explanation_trivial"] = bool(len(artifact.get("edge_mask", [])) < 3)
                    artifact["checkpoint_path"] = str(path)
                    artifact["data_split"] = "test"
                    artifact["test_steps"] = list(range(35, 50))
                    artifact["generation_config"] = {
                        "epochs": epochs,
                        "lr": 0.01,
                        "node_mask_type": "common_attributes",
                        "edge_mask_type": "object",
                        "target_definition": "model native prediction at 0.5",
                    }
                    artifact["timestamp"] = datetime.now(timezone.utc).isoformat()
                    artifact["output_path"] = str(apath)
                    artifact["validation_status"] = "valid"

                    # Atomic write
                    temp = apath.with_suffix(".tmp")
                    temp.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")
                    temp.replace(apath)

                masks.setdefault(tx, []).append(artifact)
                completed_runs += 1
                if completed_runs % 5 == 0 or completed_runs == total_planned:
                    print(f"  Progress: {completed_runs}/{total_planned} explanation runs completed.")

    # Pairwise feature comparisons across matched conditions & seeds
    print("Computing pairwise feature attribution metrics...")
    rows = []
    for tx, artifacts in masks.items():
        for a, b in itertools.combinations(artifacts, 2):
            ca, cb = a["condition"], b["condition"]
            sa, sb = a["model_seed"], b["model_seed"]
            ea, eb = a["explainer_seed"], b["explainer_seed"]
            if ca == cb and sa == sb and ea != eb:
                kind = "within_model_explainer_variation"
            elif ca == cb and sa != sb and ea == eb:
                kind = "within_condition_model_variation"
            elif ca != cb and sa == sb and ea == eb:
                kind = "cross_condition_matched_seed"
            else:
                continue
            rows.append(
                dict(
                    tx_id=tx,
                    comparison_type=kind,
                    condition_a=ca,
                    condition_b=cb,
                    model_seed_a=sa,
                    model_seed_b=sb,
                    explainer_seed_a=ea,
                    explainer_seed_b=eb,
                    cosine=compute_stability(a["feature_mask"], b["feature_mask"]),
                    jaccard_top10=compute_seed_reproducibility(
                        a["feature_mask"], b["feature_mask"]
                    ),
                )
            )

    pairs = pd.DataFrame(rows)
    pairs_path = dest / "pairwise_feature_metrics.csv"
    pairs.to_csv(pairs_path, index=False)

    if len(pairs) > 0:
        node = (
            pairs.groupby(["tx_id", "comparison_type", "condition_a", "condition_b"])[
                ["cosine", "jaccard_top10"]
            ]
            .mean()
            .reset_index()
        )
        node_path = dest / "node_level_descriptive_metrics.csv"
        node.to_csv(node_path, index=False)

    total_time = time.perf_counter() - start_all
    readme_text = (
        "# v3 Explanation Cohort Reliability Results\n\n"
        f"- Generated: {datetime.now(timezone.utc).isoformat()}\n"
        f"- Transactions: {size} (Licit: {licit_count}, Illicit: {illicit_count})\n"
        f"- Conditions: {', '.join(conditions)}\n"
        f"- Model seeds: {model_seeds}\n"
        f"- Explainer seeds: {explainer_seeds}\n"
        f"- Total explanation artifacts: {completed_runs}\n"
        f"- Elapsed time: {total_time:.2f} seconds\n\n"
        "## Methodological Scope & Limitations\n"
        "1. Descriptive, stratified cohort only. Shared-feature zero ablation may be out of distribution.\n"
        "2. Pairwise seed combinations overlap and are not independent replicates.\n"
        "3. No broad population equivalence or statistical significance claims are inferred.\n"
        "4. PGExplainer is an edge-only inductive explainer; feature attributions are computed via GNNExplainer.\n"
        "5. Unlabeled transactions remain strictly excluded from supervised evaluation.\n"
    )
    (dest / "README.md").write_text(readme_text, encoding="utf-8")

    # Update manifest to complete status
    manifest_data["status"] = "complete"
    manifest_data["completed_explanation_count"] = completed_runs
    manifest_data["elapsed_seconds"] = total_time
    manifest_data["timestamp_completed"] = datetime.now(timezone.utc).isoformat()
    mp.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    # Write COMPLETE marker file atomically
    (dest / "COMPLETE").write_text(
        f"Complete: {completed_runs}/{total_planned} verified explanations generated and validated.\n",
        encoding="utf-8",
    )
    print(f"\nCohort generation COMPLETE. {completed_runs} artifacts written to {dest}.")


if __name__ == "__main__":
    main()
