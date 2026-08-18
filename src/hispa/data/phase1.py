"""Read-only Phase 1 dataset lineage, inventory, split, and normalization tools."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


UNRESOLVED = "UNRESOLVED"


class Phase1DataError(RuntimeError):
    """Raised when a Phase 1 data invariant is not satisfied."""


@dataclass(frozen=True)
class DatasetAccess:
    path: Path
    filename: str
    file_size: int
    sha256: str
    hdf5_version: str


def streaming_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_dataset_path(path_env: str = "HISPA_DATASET_PATH") -> DatasetAccess:
    raw = os.environ.get(path_env)
    if not raw:
        raise Phase1DataError(f"{path_env} is required")
    path = Path(raw).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.R_OK):
        raise Phase1DataError(f"dataset is not a readable regular file: {path}")
    try:
        import h5py  # type: ignore
        with h5py.File(path, "r"):
            pass
    except OSError as error:
        raise Phase1DataError(f"dataset is not readable HDF5: {path}") from error
    first, second = streaming_sha256(path), streaming_sha256(path)
    if first != second:
        raise Phase1DataError("dataset hash changed during double-read")
    return DatasetAccess(path, path.name, path.stat().st_size, first, str(h5py.version.version))


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value) if not isinstance(value, (str, int, float, bool, type(None), list, dict)) else value


def _attrs(group: Any) -> dict[str, Any]:
    return {str(key): _decode(value) for key, value in group.attrs.items()}


def _json_metadata(attrs: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = attrs.get(name)
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                continue
        if value is not None:
            return value
    return UNRESOLVED


def inspect_dataset(access: DatasetAccess) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract only available HDF5 evidence; unknown provenance stays UNRESOLVED."""
    import h5py  # type: ignore
    with h5py.File(access.path, "r") as handle:
        root_attrs = _attrs(handle)
        demos = handle.get("data")
        if demos is None or not isinstance(demos, h5py.Group):
            raise Phase1DataError("HDF5 dataset has no /data demonstration group")
        data_attrs = _attrs(demos)
        env_args = _json_metadata(data_attrs, "env_args", "environment_metadata")
        if env_args == UNRESOLVED:
            env_args = _json_metadata(root_attrs, "env_args", "environment_metadata")
        demo_ids = list(demos.keys())
        if len(set(demo_ids)) != len(demo_ids):
            raise Phase1DataError("duplicate trajectory IDs")
        inventory: list[dict[str, Any]] = []
        action_dims: set[int] = set()
        reference_obs: dict[str, tuple[list[int], str]] | None = None
        for demo_id in demo_ids:
            group = demos[demo_id]
            action = group.get("actions")
            obs = group.get("obs")
            if action is None or obs is None:
                raise Phase1DataError(f"{demo_id} lacks actions or obs")
            if not isinstance(obs, h5py.Group) or len(obs) == 0:
                raise Phase1DataError(f"{demo_id} has no observation datasets")
            if action.shape[0] == 0 or action.ndim < 2:
                raise Phase1DataError(f"{demo_id} has empty or malformed actions")
            action_dims.add(int(action.shape[-1]))
            obs_spec = {key: {"shape": list(obs[key].shape), "dtype": str(obs[key].dtype)} for key in obs.keys()}
            signature = {key: (value["shape"][1:], value["dtype"]) for key, value in obs_spec.items()}
            if reference_obs is None:
                reference_obs = signature
            elif signature != reference_obs:
                raise Phase1DataError(f"inconsistent observation structure in {demo_id}")
            if any(value["shape"][0] != action.shape[0] for value in obs_spec.values()):
                raise Phase1DataError(f"observation/action length mismatch in {demo_id}")
            state = group.get("states")
            inventory.append({"trajectory_id": demo_id, "trajectory_length": int(action.shape[0]),
                "action_shape": list(action.shape), "action_dtype": str(action.dtype),
                "state_shape": list(state.shape) if state is not None else None,
                "observation_keys": list(obs.keys()), "observation_shapes": obs_spec,
                "success_metadata": _attrs(group).get("success", UNRESOLVED)})
        if len(action_dims) != 1:
            raise Phase1DataError("inconsistent action dimension")
        metadata = {"filename": access.filename, "resolved_path": str(access.path), "file_size": access.file_size,
            "sha256": access.sha256, "hdf5_version": access.hdf5_version, "root_attributes": root_attrs,
            "data_group_attributes": data_attrs, "environment_metadata_source": "/data.attrs" if _json_metadata(data_attrs, "env_args", "environment_metadata") != UNRESOLVED else "/.attrs",
            "environment_metadata": env_args, "task_name": _metadata_value(env_args, "env_name", "task", "task_name"),
            "dataset_type": _metadata_value(env_args, "type", "dataset_type"),
            "robot_name": _metadata_value(env_args, "robots", "robot", "robot_name"),
            "controller_name": _metadata_value(env_args, "controller", "controller_name"),
            "controller_configuration": _metadata_value(env_args, "controller_configs", "controller_config"),
            "robomimic_generation": _metadata_value(env_args, "robomimic_version", "robomimic"),
            "robosuite_generation": _metadata_value(env_args, "robosuite_version", "robosuite", "robosuite_commit"),
            "mujoco_generation": _metadata_value(env_args, "mujoco_version", "mujoco"),
            "control_frequency": _metadata_value(env_args, "control_freq", "control_frequency"),
            "control_delta_semantics": _metadata_value(env_args, "control_delta", "input_type"),
            "xml_or_model_references": _metadata_value(env_args, "xml", "model", "model_file"),
            "action_dimension": next(iter(action_dims)), "demonstration_count": len(inventory)}
    return metadata, inventory


def _metadata_value(metadata: Any, *keys: str) -> Any:
    if not isinstance(metadata, dict):
        return UNRESOLVED
    for key in keys:
        if key in metadata:
            return metadata[key]
    for value in metadata.values():
        if isinstance(value, dict):
            nested = _metadata_value(value, *keys)
            if nested != UNRESOLVED:
                return nested
    return UNRESOLVED


def create_split(ids: Iterable[str], *, seed: int, train_count: int, validation_count: int, test_count: int) -> dict[str, Any]:
    stable_ids = sorted(ids)
    if len(stable_ids) != len(set(stable_ids)):
        raise Phase1DataError("duplicate trajectory IDs cannot be split")
    if len(stable_ids) != train_count + validation_count + test_count:
        raise Phase1DataError(f"PROTOCOL_MISMATCH: expected {train_count + validation_count + test_count} demonstrations, got {len(stable_ids)}")
    shuffled = np.random.default_rng(seed).permutation(stable_ids).tolist()
    split = {"train": shuffled[:train_count], "validation": shuffled[train_count:train_count + validation_count],
             "test_locked": shuffled[train_count + validation_count:]}
    if len(set().union(*map(set, split.values()))) != len(stable_ids):
        raise Phase1DataError("split union/overlap invariant failed")
    return {"split_seed": seed, "split_unit": "trajectory_id", "splits": split,
            "ordered_id_hashes": {name: hashlib.sha256("\n".join(values).encode()).hexdigest() for name, values in split.items()}}


def validate_finite_samples(path: Path, trajectory_ids: list[str]) -> None:
    """Validate data values only for the unlocked training/validation IDs."""
    import h5py  # type: ignore
    with h5py.File(path, "r") as handle:
        for demo_id in trajectory_ids:
            group = handle[f"data/{demo_id}"]
            arrays = [group["actions"]] + [group["obs"][key] for key in group["obs"].keys()]
            for dataset in arrays:
                value = np.asarray(dataset)
                if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                    raise Phase1DataError(f"non-finite values in unlocked trajectory {demo_id}")


def training_normalization(path: Path, train_ids: list[str], epsilon: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    import h5py  # type: ignore
    if not train_ids:
        raise Phase1DataError("normalization requires training trajectory IDs")
    with h5py.File(path, "r") as handle:
        chunks: dict[str, list[np.ndarray]] = {}
        for demo_id in train_ids:
            obs = handle[f"data/{demo_id}/obs"]
            for key in obs.keys():
                chunks.setdefault(key, []).append(np.asarray(obs[key], dtype=np.float64))
    stats: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for key, values in chunks.items():
        matrix = np.concatenate(values, axis=0).reshape(-1, values[0].shape[-1])
        mean, std = matrix.mean(axis=0), matrix.std(axis=0)
        scale = np.maximum(std, epsilon)
        stats[key] = {"count": int(matrix.shape[0]), "mean": mean.tolist(), "standard_deviation": std.tolist(),
                      "minimum": matrix.min(axis=0).tolist(), "maximum": matrix.max(axis=0).tolist(),
                      "scale_used": scale.tolist(), "near_constant": (std < epsilon).tolist(), "epsilon": epsilon}
        arrays[f"{key}__mean"], arrays[f"{key}__scale"] = mean, scale
    return {"training_ids": list(train_ids), "epsilon": epsilon, "features": stats}, arrays
