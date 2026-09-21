"""Deterministic assembly of raw and accepted Route B datasets."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from hispa.artifacts.records import sha256_file
from hispa.collection.acceptance import accepted_attempts
from hispa.collection.attempt_ledger import AttemptRecord, validate_chain
from hispa.collection.trajectory_writer import inspect_trajectory


class DatasetFinalizationError(RuntimeError):
    """Raised when attempt artifacts cannot form the prospectively selected dataset."""


def finalize_raw_dataset(
    records: Sequence[AttemptRecord],
    trajectory_paths: Mapping[str, Path],
    *,
    destination: Path,
    lock: dict[str, Any],
    runtime_hash: str,
    controller_hash: str,
    environment_metadata: dict[str, Any],
) -> dict[str, Any]:
    ordered = validate_chain(records, maximum_attempts=int(lock["maximum_attempts"]))
    structural = tuple(record for record in ordered if record.trajectory_id and record.integrity_decision == "PASS")
    missing = [record.attempt_id for record in structural if record.attempt_id not in trajectory_paths]
    if missing:
        raise DatasetFinalizationError(f"missing attempt trajectory artifacts: {', '.join(missing)}")
    selected = tuple((record, trajectory_paths[record.attempt_id]) for record in structural)
    digest = _write_dataset(destination, selected, dataset_name=lock["dataset_name"], runtime_hash=runtime_hash,
                            controller_hash=controller_hash, selection="all_structurally_valid_attempt_trajectories",
                            environment_metadata=environment_metadata)
    return {"path": str(destination), "sha256": digest, "trajectory_count": len(selected)}


def _write_dataset(
    destination: Path,
    selected: Sequence[tuple[AttemptRecord, Path]],
    *,
    dataset_name: str,
    runtime_hash: str,
    controller_hash: str,
    selection: str,
    environment_metadata: dict[str, Any],
) -> str:
    if destination.exists():
        raise DatasetFinalizationError(f"refusing to overwrite dataset: {destination}")
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise DatasetFinalizationError("h5py is required to finalize Route B data") from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with h5py.File(temporary, "w", libver="earliest", track_order=True) as output:
            output.attrs["schema_version"] = "route-b-dataset/v1"
            output.attrs["dataset_name"] = dataset_name
            output.attrs["runtime_hash"] = runtime_hash
            output.attrs["controller_hash"] = controller_hash
            output.attrs["selection_rule"] = selection
            output.attrs["trajectory_count"] = len(selected)
            data = output.create_group("data", track_order=True)
            data.attrs["env_args"] = json.dumps(environment_metadata, sort_keys=True, separators=(",", ":"))
            for record, path in selected:
                summary = inspect_trajectory(path)
                expected_hashes = set(record.output_artifact_hashes.values())
                if summary["trajectory_id"] != record.trajectory_id or summary["sha256"] not in expected_hashes:
                    raise DatasetFinalizationError(f"trajectory identity or hash mismatch: {record.attempt_id}")
                with h5py.File(path, "r") as source:
                    group = data.create_group(record.trajectory_id, track_order=True)
                    for key, value in source.attrs.items():
                        group.attrs[key] = value
                    actions = source["actions"][...]
                    full_states = source["states"][...]
                    group.create_dataset("initial_state", data=source["initial_state"][...], track_times=False)
                    group.create_dataset("states", data=full_states[:-1], track_times=False)
                    group.create_dataset("actions", data=actions, track_times=False)
                    group.create_dataset("next_states", data=source["next_states"][...], track_times=False)
                    group.create_dataset("terminal_state", data=full_states[-1], track_times=False)
                    if "integration_states" in source:
                        integration = source["integration_states"][...]
                        group.attrs["integration_state_spec"] = source.attrs["integration_state_spec"]
                        group.create_dataset(
                            "initial_integration_state",
                            data=integration[0],
                            track_times=False,
                        )
                        group.create_dataset(
                            "integration_states",
                            data=integration[:-1],
                            track_times=False,
                        )
                        group.create_dataset(
                            "next_integration_states",
                            data=integration[1:],
                            track_times=False,
                        )
                        group.create_dataset(
                            "terminal_integration_state",
                            data=integration[-1],
                            track_times=False,
                        )
                    group.create_dataset("derived_observations", data=source["derived_observations"][:-1], track_times=False)
                    group.create_dataset("next_derived_observations", data=source["derived_observations"][1:], track_times=False)
                    dones = [False] * len(actions)
                    if dones:
                        dones[-1] = bool(source.attrs["success"])
                    group.create_dataset("dones", data=dones, track_times=False)
                    raw = group.create_group("obs", track_order=True)
                    next_raw = group.create_group("next_obs", track_order=True)
                    keys = json.loads(source.attrs["observation_keys"])
                    for key in keys:
                        values = source["raw_observations"][key][...]
                        raw.create_dataset(key, data=values[:-1], track_times=False)
                        next_raw.create_dataset(key, data=values[1:], track_times=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_file(destination)


def finalize_datasets(
    records: Sequence[AttemptRecord],
    trajectory_paths: Mapping[str, Path],
    *,
    raw_destination: Path,
    accepted_destination: Path,
    lock: dict[str, Any],
    runtime_hash: str,
    controller_hash: str,
    environment_metadata: dict[str, Any],
) -> dict[str, Any]:
    maximum = int(lock["maximum_attempts"])
    target = int(lock["target_accepted_trajectories"])
    ordered = validate_chain(records, maximum_attempts=maximum)
    accepted = accepted_attempts(ordered, maximum_attempts=maximum, target=target)
    if len(accepted) != target:
        raise DatasetFinalizationError(f"PROTOCOL_MISMATCH: expected {target} accepted trajectories, found {len(accepted)}")
    structural = tuple(record for record in ordered if record.trajectory_id and record.integrity_decision == "PASS")
    missing = [record.attempt_id for record in structural if record.attempt_id not in trajectory_paths]
    if missing:
        raise DatasetFinalizationError(f"missing attempt trajectory artifacts: {', '.join(missing)}")
    raw_selected = tuple((record, trajectory_paths[record.attempt_id]) for record in structural)
    accepted_selected = tuple((record, trajectory_paths[record.attempt_id]) for record in accepted)
    raw_hash = _write_dataset(raw_destination, raw_selected, dataset_name=lock["dataset_name"],
                              runtime_hash=runtime_hash, controller_hash=controller_hash,
                              selection="all_structurally_valid_attempt_trajectories",
                              environment_metadata=environment_metadata)
    accepted_hash = _write_dataset(accepted_destination, accepted_selected, dataset_name=lock["dataset_name"],
                                   runtime_hash=runtime_hash, controller_hash=controller_hash,
                                   selection=lock["acceptance_rule"], environment_metadata=environment_metadata)
    return {
        "decision": "PASS",
        "dataset_name": lock["dataset_name"],
        "attempt_count": len(ordered),
        "raw_trajectory_count": len(raw_selected),
        "accepted_trajectory_count": len(accepted_selected),
        "raw_dataset_path": str(raw_destination),
        "raw_dataset_sha256": raw_hash,
        "accepted_dataset_path": str(accepted_destination),
        "accepted_dataset_sha256": accepted_hash,
        "accepted_attempt_ids": [record.attempt_id for record in accepted],
        "accepted_trajectory_ids": [record.trajectory_id for record in accepted],
        "runtime_hash": runtime_hash,
        "controller_hash": controller_hash,
    }
