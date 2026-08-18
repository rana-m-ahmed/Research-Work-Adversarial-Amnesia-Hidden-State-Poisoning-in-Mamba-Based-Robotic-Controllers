"""Phase 1 implementation/evidence-audit entry point."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.phase1 import create_run_directory, package_evidence_bundle, provenance, validate_run, write_artifact, write_hash_manifest
from hispa.data.phase1 import Phase1DataError, create_split, inspect_dataset, resolve_dataset_path, training_normalization, validate_finite_samples
from hispa.governance.authorization import AuthorizationState
from hispa.governance.phase1 import Phase1Config
from hispa.observations.phase1 import build_schema, dependency_graph, independent_reconstruction

ROOT = Path(__file__).resolve().parents[3]


def _route(metadata: dict[str, Any]) -> tuple[str, str]:
    required = ("robomimic_generation", "robosuite_generation", "mujoco_generation", "controller_configuration", "environment_metadata")
    if all(metadata.get(key) != "UNRESOLVED" for key in required):
        return "Route A — Exact dataset-native stack", "Dataset-native runtime and controller lineage are recorded."
    if metadata.get("task_name") != "UNRESOLVED":
        return "Route B — Same-runtime dataset", "Dataset lineage is insufficient for exact reconstruction; a same-runtime dataset is cleaner."
    return "No Route Authorized", "Task and lineage evidence are insufficient or contradictory."


def run_real(config: Phase1Config) -> dict[str, Any]:
    access = resolve_dataset_path(config.dataset["path_env"])
    metadata, inventory = inspect_dataset(access)
    if config.dataset["expected_task"].lower() not in str(metadata["task_name"]).lower():
        raise Phase1DataError(f"PROTOCOL_MISMATCH: expected task {config.dataset['expected_task']}, found {metadata['task_name']}")
    split = create_split([item["trajectory_id"] for item in inventory], seed=config.split["seed"],
                         train_count=config.split["train_count"], validation_count=config.split["validation_count"], test_count=config.split["test_count"])
    validate_finite_samples(access.path, split["splits"]["train"] + split["splits"]["validation"])
    schema = build_schema(access.path, split["splits"]["train"][0], access.sha256, metadata["environment_metadata"], config.observation["expected_dimension"])
    reconstruction = independent_reconstruction(access.path, split["splits"]["train"][0], 0, schema)
    if not reconstruction["passed"]:
        raise Phase1DataError("independent observation reconstruction failed")
    normal_contract, arrays = training_normalization(access.path, split["splits"]["train"], config.observation["normalization_epsilon"])
    route, explanation = _route(metadata)
    from hispa.artifacts.phase1 import working_tree_clean
    if config.evidence["require_clean_worktree_for_finalization"] and not working_tree_clean(ROOT):
        raise Phase1DataError("INVALID: clean worktree required for real evidence finalization")
    run_id, run_dir = create_run_directory(ROOT, overwrite=config.evidence["overwrite_existing_run"])
    record = provenance(ROOT, config.raw, access.sha256, run_id)
    write_artifact(run_dir / "dataset_manifest.json", metadata, record)
    (run_dir / "dataset_sha256.txt").write_text(access.sha256 + "\n", encoding="utf-8")
    write_artifact(run_dir / "environment_metadata.json", {"environment_metadata": metadata["environment_metadata"]}, record)
    write_artifact(run_dir / "dataset_structure.json", {"action_dimension": metadata["action_dimension"], "demonstration_count": metadata["demonstration_count"]}, record)
    write_artifact(run_dir / "trajectory_inventory.json", {"trajectories": inventory}, record)
    write_artifact(run_dir / "observation_schema.json", schema, record)
    write_artifact(run_dir / "observation_dependency_graph.json", dependency_graph(schema), record)
    write_artifact(run_dir / "split_manifest.json", split, record)
    write_artifact(run_dir / "normalization_contract.json", normal_contract, record)
    np.savez_compressed(run_dir / "normalization_statistics.npz", **arrays)
    write_artifact(run_dir / "runtime_preflight_manifest.json", {"hdf5_version": access.hdf5_version, "dataset_path_env": config.dataset["path_env"]}, record)
    write_artifact(run_dir / "phase_2_route_recommendation.json", {"route": route, "explanation": explanation}, record)
    decision = "PASS" if route != "No Route Authorized" else "INVALID"
    write_artifact(run_dir / "phase_1_decision.json", {"decision": decision, "g0_authorized": False, "phase_2_only_authorized": decision == "PASS", "reconstruction": reconstruction}, record)
    (run_dir / "phase_1_report.md").write_text(f"# Phase 1\n\nDecision: **{decision}**\n\nPhase 2 route: **{route}**\n\n{explanation}\n", encoding="utf-8")
    write_hash_manifest(run_dir)
    bundle = package_evidence_bundle(run_dir)
    return {"mode": "evidence_generation", "decision": decision, "run_directory": str(run_dir), "route": route,
            "evidence_bundle": str(bundle)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Execute read-only Phase 1 analysis using HISPA_DATASET_PATH.")
    parser.add_argument("--audit-run", type=Path, help="Validate an imported real Kaggle run directory.")
    args = parser.parse_args(argv)
    config = Phase1Config.from_file(ROOT / "configs" / "phase1.yaml")
    state = AuthorizationState.from_file(ROOT / "configs" / "governance_state.json")
    if any(vars(state).values()):
        raise RuntimeError("Phase 1 requires every official authorization flag to remain false")
    if args.audit_run:
        print(json.dumps({"mode": "evidence_audit", **validate_run(args.audit_run.resolve(), ROOT, config.raw)}, sort_keys=True))
        return 0
    if not args.run:
        print(json.dumps({"mode": "implementation", "decision": "READY_FOR_KAGGLE_EXECUTION"}, sort_keys=True))
        return 0
    try:
        print(json.dumps(run_real(config), sort_keys=True))
        return 0
    except Phase1DataError as error:
        print(json.dumps({"decision": "PROTOCOL_MISMATCH" if str(error).startswith("PROTOCOL_MISMATCH") else "INVALID", "error": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
