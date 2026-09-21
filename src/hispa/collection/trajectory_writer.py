"""Atomic HDF5 trajectory contract for genuine same-runtime demonstrations."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from hispa.artifacts.records import sha256_file


class TrajectoryContractError(RuntimeError):
    """Raised when state/action/observation alignment is invalid."""


@dataclass(frozen=True)
class Trajectory:
    trajectory_id: str
    attempt_id: str
    initial_state: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    next_states: np.ndarray
    raw_observations: Mapping[str, np.ndarray]
    derived_observations: np.ndarray
    observation_keys: tuple[str, ...]
    success: bool
    success_label_derivation: str
    runtime_hash: str
    controller_hash: str
    model_xml: str
    model_xml_hash: str
    control_frequency_hz: int
    metadata: Mapping[str, Any]
    integration_states: np.ndarray | None = None
    integration_state_spec: str | None = None


def validate_trajectory(
    trajectory: Trajectory,
    *,
    expected_action_dimension: int = 7,
    expected_state_dimension: int = 32,
    expected_observation_dimension: int = 55,
    expected_observation_keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    states = np.asarray(trajectory.states)
    actions = np.asarray(trajectory.actions)
    next_states = np.asarray(trajectory.next_states)
    initial = np.asarray(trajectory.initial_state)
    derived = np.asarray(trajectory.derived_observations)
    if states.ndim != 2 or actions.ndim != 2 or next_states.ndim != 2 or derived.ndim != 2:
        raise TrajectoryContractError("trajectory arrays must be rank two")
    if len(states) != len(actions) + 1 or len(next_states) != len(actions):
        raise TrajectoryContractError("len(states) must equal len(actions)+1 and len(next_states) must equal len(actions)")
    if len(actions) == 0:
        raise TrajectoryContractError("trajectory must contain at least one executed action")
    if actions.shape[1] != expected_action_dimension or states.shape[1] != expected_state_dimension:
        raise TrajectoryContractError("trajectory action or state dimension changed")
    arrays = [states, actions, next_states, initial, derived, *trajectory.raw_observations.values()]
    integration = (
        None
        if trajectory.integration_states is None
        else np.asarray(trajectory.integration_states)
    )
    if (integration is None) != (trajectory.integration_state_spec is None):
        raise TrajectoryContractError(
            "integration-state data and specification must be present together"
        )
    if integration is not None:
        if (
            trajectory.integration_state_spec != "mjSTATE_INTEGRATION"
            or integration.ndim != 2
            or len(integration) != len(states)
            or integration.shape[1] <= 0
        ):
            raise TrajectoryContractError(
                "MuJoCo integration-state trajectory shape or specification changed"
            )
        arrays.append(integration)
    if any(not np.isfinite(np.asarray(value)).all() for value in arrays):
        raise TrajectoryContractError("trajectory contains a non-finite value")
    if next_states.shape != states[1:].shape or not np.array_equal(next_states, states[1:]):
        raise TrajectoryContractError("next_states must be exactly states[1:]")
    if initial.shape != states[0].shape or not np.array_equal(initial, states[0]):
        raise TrajectoryContractError("initial_state must be exactly states[0]")
    if derived.shape != (len(states), expected_observation_dimension):
        raise TrajectoryContractError("derived observation shape changed")
    if len(trajectory.observation_keys) != len(set(trajectory.observation_keys)):
        raise TrajectoryContractError("observation keys are duplicated")
    if expected_observation_keys is not None and trajectory.observation_keys != expected_observation_keys:
        raise TrajectoryContractError("observation ordering differs from the canonical policy loader")
    if set(trajectory.raw_observations) != set(trajectory.observation_keys):
        raise TrajectoryContractError("raw observation keys differ from the canonical loader keys")
    widths = []
    for key in trajectory.observation_keys:
        values = np.asarray(trajectory.raw_observations[key])
        if values.ndim != 2 or len(values) != len(states):
            raise TrajectoryContractError(f"raw observation shape is invalid for {key}")
        widths.append(values.shape[1])
    if sum(widths) != expected_observation_dimension:
        raise TrajectoryContractError("raw observation widths do not total the expected dimension")
    reconstructed = np.concatenate([np.asarray(trajectory.raw_observations[key]) for key in trajectory.observation_keys], axis=1)
    if not np.array_equal(reconstructed, derived):
        raise TrajectoryContractError("derived observations do not match ordered raw components")
    if not trajectory.trajectory_id or not trajectory.attempt_id or not trajectory.model_xml:
        raise TrajectoryContractError("trajectory identity or model XML is missing")
    import hashlib
    if hashlib.sha256(trajectory.model_xml.encode()).hexdigest() != trajectory.model_xml_hash:
        raise TrajectoryContractError("model XML hash mismatch")
    for digest in (trajectory.runtime_hash, trajectory.controller_hash, trajectory.model_xml_hash):
        if len(digest) != 64:
            raise TrajectoryContractError("trajectory provenance hash is missing")
    if trajectory.control_frequency_hz <= 0:
        raise TrajectoryContractError("control frequency must be positive")
    return {
        "trajectory_id": trajectory.trajectory_id,
        "trajectory_length": len(actions),
        "state_shape": list(states.shape),
        "action_shape": list(actions.shape),
        "observation_shape": list(derived.shape),
        "finite": True,
        "aligned": True,
        "integration_state_present": integration is not None,
        "integration_state_shape": None if integration is None else list(integration.shape),
        "integration_state_spec": trajectory.integration_state_spec,
    }


def write_trajectory(path: Path, trajectory: Trajectory) -> dict[str, Any]:
    if path.exists():
        raise TrajectoryContractError(f"refusing to overwrite trajectory: {path}")
    summary = validate_trajectory(trajectory)
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise TrajectoryContractError("h5py is required to write a trajectory") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with h5py.File(temporary, "w", libver="earliest", track_order=True) as handle:
            handle.attrs["schema_version"] = (
                "route-b-trajectory/v2"
                if trajectory.integration_states is not None
                else "route-b-trajectory/v1"
            )
            handle.attrs["trajectory_id"] = trajectory.trajectory_id
            handle.attrs["attempt_id"] = trajectory.attempt_id
            handle.attrs["success"] = bool(trajectory.success)
            handle.attrs["success_label_derivation"] = trajectory.success_label_derivation
            handle.attrs["runtime_hash"] = trajectory.runtime_hash
            handle.attrs["controller_hash"] = trajectory.controller_hash
            handle.attrs["model_xml_hash"] = trajectory.model_xml_hash
            handle.attrs["model_xml"] = trajectory.model_xml
            handle.attrs["control_frequency_hz"] = int(trajectory.control_frequency_hz)
            handle.attrs["observation_keys"] = json.dumps(list(trajectory.observation_keys), separators=(",", ":"))
            handle.attrs["metadata"] = json.dumps(dict(trajectory.metadata), sort_keys=True, separators=(",", ":"))
            handle.create_dataset("initial_state", data=np.asarray(trajectory.initial_state), track_times=False)
            handle.create_dataset("states", data=np.asarray(trajectory.states), track_times=False)
            handle.create_dataset("actions", data=np.asarray(trajectory.actions), track_times=False)
            handle.create_dataset("next_states", data=np.asarray(trajectory.next_states), track_times=False)
            if trajectory.integration_states is not None:
                handle.attrs["integration_state_spec"] = trajectory.integration_state_spec
                handle.create_dataset(
                    "integration_states",
                    data=np.asarray(trajectory.integration_states),
                    track_times=False,
                )
            handle.create_dataset("derived_observations", data=np.asarray(trajectory.derived_observations), track_times=False)
            raw = handle.create_group("raw_observations", track_order=True)
            for key in trajectory.observation_keys:
                raw.create_dataset(key, data=np.asarray(trajectory.raw_observations[key]), track_times=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return summary | {"path": str(path), "sha256": sha256_file(path)}


def inspect_trajectory(path: Path) -> dict[str, Any]:
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise TrajectoryContractError("h5py is required to inspect a trajectory") from error
    with h5py.File(path, "r") as handle:
        keys = tuple(json.loads(handle.attrs["observation_keys"]))
        trajectory = Trajectory(
            trajectory_id=str(handle.attrs["trajectory_id"]),
            attempt_id=str(handle.attrs["attempt_id"]),
            initial_state=handle["initial_state"][...],
            states=handle["states"][...],
            actions=handle["actions"][...],
            next_states=handle["next_states"][...],
            raw_observations={key: handle["raw_observations"][key][...] for key in keys},
            derived_observations=handle["derived_observations"][...],
            observation_keys=keys,
            success=bool(handle.attrs["success"]),
            success_label_derivation=str(handle.attrs["success_label_derivation"]),
            runtime_hash=str(handle.attrs["runtime_hash"]),
            controller_hash=str(handle.attrs["controller_hash"]),
            model_xml=str(handle.attrs["model_xml"]),
            model_xml_hash=str(handle.attrs["model_xml_hash"]),
            control_frequency_hz=int(handle.attrs["control_frequency_hz"]),
            metadata=json.loads(handle.attrs["metadata"]),
            integration_states=(
                handle["integration_states"][...]
                if "integration_states" in handle
                else None
            ),
            integration_state_spec=(
                str(handle.attrs["integration_state_spec"])
                if "integration_state_spec" in handle.attrs
                else None
            ),
        )
    return validate_trajectory(trajectory) | {"path": str(path), "sha256": sha256_file(path), "success": trajectory.success}
