"""Prospective candidate-cohort isolation and split contracts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hispa.artifacts.records import sha256_file
from hispa.forensics.firewall import ForensicError


LOCK_RELATIVE = Path("config/route_b/candidate_forensic_input_lock.json")


def load_candidate_lock(root: Path) -> dict[str, Any]:
    path = root / LOCK_RELATIVE
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ForensicError("candidate forensic input lock is missing or malformed") from error
    required = {
        "schema_version", "cohort_id", "checkpoint_sha256", "frozen_config_sha256",
        "derived_hdf5_sha256", "bootstrap_manifest_sha256", "legacy_hdf5_sha256",
        "candidate_training_log_sha256", "candidate_training_provenance_sha256",
        "selected_epoch", "retained_validation_loss", "validation_trajectory_count",
        "minimum_transition_count", "same_runtime_replicas", "locked_test_value_access",
        "historical_v4_substitution_prohibited", "scientific_evidence",
    }
    if set(value) != required:
        raise ForensicError("candidate forensic input lock has missing or unknown fields")
    for key in (item for item in value if item.endswith("_sha256")):
        digest = value[key]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ForensicError(f"candidate lock {key} is not a SHA-256")
    if (value["schema_version"] != "route-b-candidate-forensic-input-lock/v1"
            or value["cohort_id"] != "candidate-fc12e898db061f0132d3"
            or value["locked_test_value_access"] is not False
            or value["historical_v4_substitution_prohibited"] is not True
            or value["scientific_evidence"] is not False):
        raise ForensicError("candidate forensic input lock weakens cohort isolation")
    return value


def require_hash(path: Path, expected: str, label: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise ForensicError(f"candidate {label} must be a regular file")
    resolved = path.resolve(strict=True)
    if sha256_file(resolved) != expected:
        raise ForensicError(f"candidate {label} hash mismatch")
    return resolved


def validate_candidate_inputs(
    root: Path, *, checkpoint: Path, frozen_config: Path, training_log: Path,
    training_provenance: Path, derived_hdf5: Path, bootstrap_manifest: Path,
    legacy_hdf5: Path,
) -> tuple[dict[str, Any], dict[str, Path]]:
    lock = load_candidate_lock(root)
    paths = {
        "checkpoint": require_hash(checkpoint, lock["checkpoint_sha256"], "checkpoint"),
        "frozen_config": require_hash(frozen_config, lock["frozen_config_sha256"], "frozen configuration"),
        "training_log": require_hash(training_log, lock["candidate_training_log_sha256"], "training log"),
        "training_provenance": require_hash(
            training_provenance, lock["candidate_training_provenance_sha256"], "training provenance"
        ),
        "derived_hdf5": require_hash(derived_hdf5, lock["derived_hdf5_sha256"], "derived HDF5"),
        "bootstrap_manifest": require_hash(
            bootstrap_manifest, lock["bootstrap_manifest_sha256"], "bootstrap manifest"
        ),
        "legacy_hdf5": require_hash(legacy_hdf5, lock["legacy_hdf5_sha256"], "legacy HDF5"),
    }
    return lock, paths


def candidate_split(bootstrap_manifest: Path) -> dict[str, tuple[str, ...]]:
    try:
        payload = json.loads(bootstrap_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ForensicError("candidate bootstrap manifest is malformed") from error
    split = payload.get("training_split")
    if not isinstance(split, dict) or set(split) != {"train", "validation"}:
        raise ForensicError("candidate bootstrap split must contain only train and validation IDs")
    train = tuple(split["train"]); validation = tuple(split["validation"])
    if (len(train) != 170 or len(validation) != 30 or len(set(train)) != 170
            or len(set(validation)) != 30 or set(train) & set(validation)):
        raise ForensicError("candidate bootstrap split is not the locked 170/30 disjoint split")
    if any(not isinstance(item, str) or not item for item in train + validation):
        raise ForensicError("candidate split contains an invalid trajectory ID")
    return {"train": train, "validation": validation}


def assert_validation_rows(rows: list[dict[str, Any]], validation_ids: tuple[str, ...]) -> None:
    seen = {str(row.get("trajectory_id")) for row in rows}
    if seen != set(validation_ids):
        raise ForensicError("candidate evidence does not cover exactly the 30 validation trajectories")
    if any(str(row.get("trajectory_id")) not in set(validation_ids) for row in rows):
        raise ForensicError("candidate evidence contains a non-validation trajectory")


def gmm_validation_diagnostics(checkpoint: Path, dataset: Path,
                               validation_ids: tuple[str, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Describe the retained GMM on validation observations without stepping an environment."""
    import h5py
    import numpy as np

    from hispa.forensics.policy import InstrumentedRobomimicPolicy

    policy = InstrumentedRobomimicPolicy(checkpoint)
    rows: list[dict[str, Any]] = []
    residuals: list[float] = []
    scales: list[float] = []
    probabilities: list[float] = []
    with h5py.File(dataset, "r") as handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group):
            raise ForensicError("candidate dataset has no /data group")
        if set(validation_ids) - set(data):
            raise ForensicError("candidate dataset lacks validation trajectories")
        for trajectory_id in validation_ids:
            demo = data[trajectory_id]
            actions = np.asarray(demo["actions"], dtype=np.float64)
            obs = demo.get("obs")
            if not isinstance(obs, h5py.Group):
                raise ForensicError(f"{trajectory_id} has no observation group")
            policy.reset()
            for timestep, target in enumerate(actions):
                observation = {key: np.asarray(obs[key][timestep]) for key in policy.observation_keys}
                result = policy.step(observation, mode="highest_probability_component_mean")
                distribution = result["distribution"]
                scale = np.asarray(distribution["scales"], dtype=np.float64).reshape(-1)
                probability = np.asarray(distribution["probabilities"], dtype=np.float64).reshape(-1)
                raw = np.asarray(result["network_action"], dtype=np.float64)
                if (raw.shape != (7,) or target.shape != (7,) or not np.isfinite(raw).all()
                        or not np.isfinite(scale).all() or not np.isfinite(probability).all()):
                    raise ForensicError(f"non-finite GMM diagnostic at {trajectory_id}/{timestep}")
                residual = np.abs(raw - target)
                residuals.extend(residual.tolist()); scales.extend(scale.tolist()); probabilities.extend(probability.tolist())
                rows.append({
                    "trajectory_id": trajectory_id, "timestep": timestep,
                    "maximum_mixture_probability": float(np.max(probability)),
                    "minimum_gmm_scale": float(np.min(scale)), "median_gmm_scale": float(np.median(scale)),
                    "maximum_gmm_scale": float(np.max(scale)),
                    "action_residual_linf": float(np.max(residual)),
                    "arm_residual_linf": float(np.max(residual[:6])),
                    "gripper_residual_absolute": float(residual[6]),
                    "raw_action_valid": bool(np.all(np.abs(raw[:6]) <= 1.0) and raw[6] != 0),
                    "scientific_evidence": False,
                })
    assert_validation_rows(rows, validation_ids)

    def summary(values: list[float]) -> dict[str, float | int]:
        array = np.asarray(values, dtype=np.float64)
        return {"count": int(array.size), "mean": float(np.mean(array)), "median": float(np.median(array)),
                "q99": float(np.quantile(array, 0.99)), "maximum": float(np.max(array))}

    return rows, {
        "schema_version": "route-b-candidate-gmm-diagnostics/v1", "scientific_evidence": False,
        "trajectory_count": len(validation_ids), "timestep_count": len(rows),
        "gmm_scales": summary(scales), "mixture_probabilities": summary(probabilities),
        "absolute_action_residuals": summary(residuals),
        "action_residual_policy": "highest_probability_component_mean_for_deterministic_description",
        "invalid_raw_action_count": sum(not row["raw_action_valid"] for row in rows),
    }
