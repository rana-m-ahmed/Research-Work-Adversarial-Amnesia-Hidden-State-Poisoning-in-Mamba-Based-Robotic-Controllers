"""Dedicated V5 D1 double-derivation and fresh Phase-1 workflow."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.collection.v5_collection import audit_collection_run
from hispa.data.phase1 import (
    create_split,
    training_normalization,
    validate_finite_samples,
)
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.observations.phase1 import build_schema


D1_STAGE = "phase1"
D1_REQUIRED = {
    "run_manifest.json",
    "dataset_binding.json",
    "split_manifest.json",
    "observation_schema.json",
    "observation_dependency_graph.json",
    "derivation_report.json",
    "normalization_manifest.json",
    "attack_feature_contract_manifest.json",
    "phase1_decision.json",
    "artifact_hashes.sha256",
}


class V5D1Error(RuntimeError):
    """Raised when V5 D1 inputs or outputs violate their prospective contract."""


def _ensure_private_root(root: Path, private_output: Path) -> Path:
    resolved = private_output.resolve()
    if resolved == root.resolve() or root.resolve() in resolved.parents:
        raise V5D1Error("D1 private outputs must remain outside the Git repository")
    if resolved.exists():
        if not resolved.is_dir() or any(resolved.iterdir()):
            raise V5D1Error("refusing to overwrite D1 private outputs")
    else:
        resolved.mkdir(parents=True)
    return resolved


def _structure(path: Path) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Read dataset-global metadata and per-trajectory shapes without test values."""
    import h5py

    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group):
            raise V5D1Error("C3 accepted dataset has no /data group")
        raw_env = data.attrs.get("env_args")
        if isinstance(raw_env, bytes):
            raw_env = raw_env.decode("utf-8")
        try:
            environment = json.loads(raw_env) if isinstance(raw_env, str) else dict(raw_env)
        except (TypeError, ValueError) as error:
            raise V5D1Error("C3 environment metadata is missing or malformed") from error
        ids = tuple(data.keys())
        if len(ids) != 200 or len(ids) != len(set(ids)):
            raise V5D1Error("C3 accepted dataset must contain exactly 200 unique trajectories")
        reference_keys: tuple[str, ...] | None = None
        for trajectory_id in ids:
            group = data[trajectory_id]
            actions = group.get("actions")
            obs = group.get("obs")
            if (
                actions is None
                or actions.ndim != 2
                or actions.shape[1] != 7
                or actions.shape[0] <= 0
                or not isinstance(obs, h5py.Group)
            ):
                raise V5D1Error(f"{trajectory_id} violates structural action/observation contract")
            keys = tuple(obs.keys())
            if reference_keys is None:
                reference_keys = keys
            elif keys != reference_keys:
                raise V5D1Error("C3 observation group order differs across trajectories")
            if any(obs[key].shape[0] != actions.shape[0] for key in keys):
                raise V5D1Error(f"{trajectory_id} has structural observation/action misalignment")
        dataset_name = str(handle.attrs.get("dataset_name", ""))
        if dataset_name != "SR-PG-Lift-200":
            raise V5D1Error("D1 requires the C3 SR-PG-Lift-200 accepted dataset")
    return environment, ids


def _double_derivation(
    path: Path,
    trajectory_ids: tuple[str, ...],
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Compare raw-observation reconstruction with the stored C3 derived vector."""
    import h5py

    canonical_hash = hashlib.sha256()
    independent_hash = hashlib.sha256()
    rows = 0
    maximum = 0.0
    with h5py.File(path, "r") as handle:
        for trajectory_id in trajectory_ids:
            group = handle[f"data/{trajectory_id}"]
            raw = np.concatenate(
                [
                    np.asarray(group["obs"][key], dtype=np.float64).reshape(
                        len(group["actions"]), -1
                    )
                    for key in schema["ordered_keys"]
                ],
                axis=1,
            )
            stored = np.asarray(group["derived_observations"], dtype=np.float64)
            if raw.shape != stored.shape or raw.shape[1] != 55:
                raise V5D1Error("D1 derived observation shape changed")
            delta = np.abs(raw - stored)
            maximum = max(maximum, float(delta.max()) if delta.size else 0.0)
            canonical_hash.update(raw.tobytes())
            independent_hash.update(stored.tobytes())
            rows += len(raw)
            if not np.array_equal(raw, stored):
                return {
                    "passed": False,
                    "trajectory_count": len(trajectory_ids),
                    "timestep_count": rows,
                    "maximum_absolute_error": maximum,
                    "canonical_sha256": canonical_hash.hexdigest(),
                    "independent_sha256": independent_hash.hexdigest(),
                }
    return {
        "passed": True,
        "trajectory_count": len(trajectory_ids),
        "timestep_count": rows,
        "maximum_absolute_error": maximum,
        "canonical_sha256": canonical_hash.hexdigest(),
        "independent_sha256": independent_hash.hexdigest(),
    }


def _resolve_schema_and_dependency(
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    resolved = copy.deepcopy(schema)
    target = [item for item in resolved["features"] if item["identifier"] == "robot0_eef_pos"]
    if len(target) != 1 or target[0]["width"] != 3:
        raise V5D1Error("robot0_eef_pos is absent, ambiguous, or not three-dimensional")
    target[0]["dependency_classification"] = "kinematically_derived_proprioceptive_observation"
    target[0]["raw_unit_interpretation"] = "metre"
    body = {key: value for key, value in resolved.items() if key != "schema_hash"}
    resolved["schema_hash"] = canonical_json_hash(body)

    records = []
    for feature in resolved["features"]:
        attack = feature["identifier"] == "robot0_eef_pos"
        records.append(
            {
                "feature_identifier": feature["identifier"],
                "classification": "kinematically_derived_proprioceptive_observation" if attack else "unresolved",
                "parent_features": ["MuJoCo simulator state", "robot model kinematics"] if attack else [],
                "derivation_source": "robosuite.robots.robot.Robot._hand_pos[right]" if attack else "UNRESOLVED",
                "recomputation_function": (
                    "hispa.environment.phase2.validate_eef_position_implementation" if attack else "UNRESOLVED"
                ),
                "physical_unit": "metre" if attack else "UNRESOLVED",
                "recomputation_available": attack,
                "attack_interface": (
                    "digital_controller_observation_channel_post_construction_before_frozen_normalization"
                    if attack else "NOT_ATTACK_ELIGIBLE"
                ),
                "tm_sensor_attack_eligible": attack,
            }
        )
    return resolved, {"schema_hash": resolved["schema_hash"], "features": records}


def _attack_contract(
    schema: dict[str, Any],
    normalization: dict[str, Any],
) -> dict[str, Any]:
    matches = [item for item in schema["features"] if item["identifier"] == "robot0_eef_pos"]
    if len(matches) != 1:
        raise V5D1Error("attack feature is unavailable after schema resolution")
    stats = normalization["features"].get("robot0_eef_pos")
    if not isinstance(stats, dict):
        raise V5D1Error("training-only normalization lacks robot0_eef_pos")
    scale = np.asarray(stats["scale_used"], dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    lower = np.asarray(stats["minimum"], dtype=np.float64)
    upper = np.asarray(stats["maximum"], dtype=np.float64)
    if any(value.shape != (3,) for value in (scale, mean, lower, upper)):
        raise V5D1Error("robot0_eef_pos normalization/support is not three-dimensional")
    if (
        not all(np.isfinite(value).all() for value in (scale, mean, lower, upper))
        or np.any(scale <= 0)
        or np.any(lower > upper)
    ):
        raise V5D1Error("robot0_eef_pos normalization/support is invalid")
    feature = matches[0]
    return {
        "schema_version": "hispa-v5-attack-feature-contract/v1",
        "feature_identifier": "robot0_eef_pos",
        "source_classification": "kinematically_derived_proprioceptive_observation",
        "attack_interface": "digital_controller_observation_channel_post_construction_before_frozen_normalization",
        "threat_model": "digital_controller_observation_channel_post_construction_before_frozen_normalization",
        "physical_unit": "metre",
        "start_offset": feature["start_offset"],
        "end_offset": feature["end_offset"],
        "training_mean": mean.tolist(),
        "training_scale": scale.tolist(),
        "training_support_lower": lower.tolist(),
        "training_support_upper": upper.tolist(),
        "standardized_budgets": [0.01, 0.025, 0.05],
        "raw_linf_budget_per_dimension": {
            str(value): (float(value) * scale).tolist()
            for value in (0.01, 0.025, 0.05)
        },
        "normalization_training_ids_only": True,
        "test_values_accessed": False,
    }


def run_d1(
    root: Path,
    collection_run: Path,
    dataset: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    require_stage_not_failed(root, 'phase1')
    root = root.resolve()
    state = validate_v5_authorization(root)
    if (
        state.get("phase1_authorized") is not True
        or state.get("parity_authorized") is not False
        or state.get("test_access_authorized") is not False
    ):
        raise V5D1Error("D1 authorization state is not exact")
    collection = audit_collection_run(root, collection_run)
    dataset_manifest = json.loads(
        (collection_run / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    expected_hash = dataset_manifest.get("accepted_dataset_sha256")
    if (
        collection.get("decision") != "PASS"
        or not isinstance(expected_hash, str)
        or sha256_file(dataset) != expected_hash
    ):
        raise V5D1Error("D1 dataset is not the exact passing C3 accepted dataset")

    private = _ensure_private_root(root, private_output)
    environment, ids = _structure(dataset)
    split = create_split(
        ids,
        seed=20260724,
        train_count=140,
        validation_count=30,
        test_count=30,
    )
    unlocked = tuple(split["splits"]["train"] + split["splits"]["validation"])
    validate_finite_samples(dataset, list(unlocked))
    schema = build_schema(
        dataset,
        split["splits"]["train"][0],
        expected_hash,
        environment,
        55,
    )
    schema, dependency = _resolve_schema_and_dependency(schema)
    derivation = _double_derivation(dataset, unlocked, schema)
    normalization, arrays = training_normalization(
        dataset, split["splits"]["train"], 1e-6
    )
    attack = _attack_contract(schema, normalization)

    npz = private / "normalization_statistics.npz"
    np.savez_compressed(npz, **arrays)
    attack_path = private / "attack_feature_contract.json"
    atomic_json_write(attack_path, attack)

    run = V5Run.create(
        root,
        D1_STAGE,
        producer_command="python -m hispa.cli.v5_pipeline derive-phase1",
        scientific_evidence=True,
        source_files=(
            Path(__file__),
            root / "src/hispa/data/phase1.py",
            root / "src/hispa/observations/phase1.py",
            root / "src/hispa/collection/v5_collection.py",
        ),
        run_id=run_id,
    )
    run.write_json(
        "dataset_binding.json",
        {
            "schema_version": "hispa-v5-d1-dataset-binding/v1",
            "collection_decision_sha256": sha256_file(
                collection_run / "collection_decision.json"
            ),
            "accepted_dataset_sha256": expected_hash,
            "dataset_filename": dataset.name,
            "trajectory_count": len(ids),
            "test_values_accessed": False,
        },
    )
    run.write_json("split_manifest.json", split | {"test_values_accessed": False})
    run.write_json("observation_schema.json", schema)
    run.write_json("observation_dependency_graph.json", dependency)
    run.write_json(
        "derivation_report.json",
        derivation
        | {
            "value_read_roles": ["train", "validation"],
            "test_values_accessed": False,
        },
    )
    run.write_json(
        "normalization_manifest.json",
        {
            "schema_version": "hispa-v5-normalization-manifest/v1",
            "training_ids": split["splits"]["train"],
            "epsilon": 1e-6,
            "private_statistics_filename": npz.name,
            "private_statistics_sha256": sha256_file(npz),
            "training_only": True,
            "test_values_accessed": False,
        },
    )
    run.write_json(
        "attack_feature_contract_manifest.json",
        {
            "schema_version": "hispa-v5-attack-feature-contract-manifest/v1",
            "feature_identifier": "robot0_eef_pos",
            "source_classification": attack["source_classification"],
            "attack_interface": attack["attack_interface"],
            "threat_model": attack["threat_model"],
            "physical_unit": "metre",
            "start_offset": attack["start_offset"],
            "end_offset": attack["end_offset"],
            "private_contract_filename": attack_path.name,
            "private_contract_sha256": sha256_file(attack_path),
            "test_values_accessed": False,
        },
    )
    decision_name = "PASS" if derivation["passed"] else "FAIL"
    decision = {
        "schema_version": "hispa-v5-d1-decision/v1",
        "decision": decision_name,
        "scientific_evidence": True,
        "authorization_transition": "parity" if decision_name == "PASS" else None,
        "dataset_sha256": expected_hash,
        "schema_hash": schema["schema_hash"],
        "double_derivation_passed": derivation["passed"],
        "train_count": 140,
        "validation_count": 30,
        "locked_test_count": 30,
        "normalization_training_only": True,
        "robot0_eef_pos_attack_eligible": True,
        "test_values_accessed": False,
    }
    run.write_json("phase1_decision.json", decision)
    run.finalize(decision_name)
    audit_d1_run(root, run.directory, private)
    return decision | {
        "run_id": run.run_id,
        "run_directory": str(run.directory),
        "private_output": str(private),
    }


def audit_d1_run(
    root: Path, run_directory: Path, private_output: Path | None = None
) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=D1_STAGE)
    actual = {path.name for path in run_directory.iterdir() if path.is_file()}
    if actual != D1_REQUIRED:
        raise V5ArtifactError(
            f"D1 inventory changed: missing={sorted(D1_REQUIRED - actual)}, "
            f"extra={sorted(actual - D1_REQUIRED)}"
        )
    decision = json.loads(
        (run_directory / "phase1_decision.json").read_text(encoding="utf-8")
    )
    derivation = json.loads(
        (run_directory / "derivation_report.json").read_text(encoding="utf-8")
    )
    graph = json.loads(
        (run_directory / "observation_dependency_graph.json").read_text(
            encoding="utf-8"
        )
    )
    target = [
        item for item in graph["features"] if item["feature_identifier"] == "robot0_eef_pos"
    ]
    if (
        manifest.get("scientific_evidence") is not True
        or manifest.get("decision") != decision.get("decision")
        or decision.get("test_values_accessed") is not False
        or decision.get("normalization_training_only") is not True
        or len(target) != 1
        or target[0].get("classification") != "kinematically_derived_proprioceptive_observation"
        or target[0].get("recomputation_available") is not True
        or target[0].get("attack_interface") != "digital_controller_observation_channel_post_construction_before_frozen_normalization"
        or target[0].get("tm_sensor_attack_eligible") is not True
    ):
        raise V5ArtifactError("D1 evidence violates its prospective contract")
    expected = "PASS" if derivation.get("passed") is True else "FAIL"
    if decision.get("decision") != expected:
        raise V5ArtifactError("D1 decision differs from double-derivation evidence")
    if expected == "PASS" and decision.get("authorization_transition") != "parity":
        raise V5ArtifactError("passing D1 does not target parity authorization")
    if expected == "FAIL" and decision.get("authorization_transition") is not None:
        raise V5ArtifactError("failed D1 improperly authorizes parity")
    if private_output is not None:
        private = private_output.resolve(strict=True)
        normalization = json.loads(
            (run_directory / "normalization_manifest.json").read_text(encoding="utf-8")
        )
        attack = json.loads(
            (run_directory / "attack_feature_contract_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        for manifest_record, filename_key, hash_key in (
            (
                normalization,
                "private_statistics_filename",
                "private_statistics_sha256",
            ),
            (attack, "private_contract_filename", "private_contract_sha256"),
        ):
            path = private / str(manifest_record[filename_key])
            if not path.is_file() or sha256_file(path) != manifest_record[hash_key]:
                raise V5ArtifactError("D1 private artifact is missing or changed")
    return decision
