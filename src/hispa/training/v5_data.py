"""Read-only, role-isolated HDF5 sequences for the prospective V5 collector."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file


DERIVED_DATASET_SHA256 = (
    "6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa"
)
BOOTSTRAP_MANIFEST_SHA256 = (
    "dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493"
)
SPLIT_SEED = 20260724
SEQUENCE_LENGTH = 10


class V5DataError(RuntimeError):
    """Raised when candidate data identity, schema, or role isolation fails."""


def prospective_environment_metadata(source: dict[str, Any]) -> dict[str, Any]:
    """Configure the V5 simulator separately from immutable training provenance.

    Historical bootstrap trajectories declare lite_physics=False. V5 fresh
    simulation uses the same True setting as the release replay canary and
    the existing adapter lock. Never rewrite the HDF5 or its source metadata.
    """
    if (not isinstance(source, dict)
            or not isinstance(source.get("env_name"), str)
            or not source["env_name"]
            or not isinstance(source.get("env_kwargs"), dict)):
        raise V5DataError("prospective environment metadata is malformed")
    kwargs = source["env_kwargs"]
    if "lite_physics" in kwargs and type(kwargs["lite_physics"]) is not bool:
        raise V5DataError("source lite_physics must be an explicit boolean")
    environment = deepcopy(source)
    environment["env_kwargs"]["lite_physics"] = True
    return environment


def streaming_sha256_twice(path: Path) -> str:
    path = path.resolve(strict=True)
    first = sha256_file(path)
    second = sha256_file(path)
    if first != second:
        raise V5DataError("input hash changed between independent streaming reads")
    return first


def _decode(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def stable_split(trajectory_ids: Iterable[str]) -> dict[str, list[str]]:
    ordered = sorted(str(value) for value in trajectory_ids)
    if len(ordered) != 200 or len(set(ordered)) != 200:
        raise V5DataError(
            f"prospective collector requires exactly 200 unique trajectories, found {len(ordered)}"
        )
    permutation = np.random.default_rng(SPLIT_SEED).permutation(len(ordered))
    shuffled = [ordered[int(index)] for index in permutation]
    split = {
        "train": shuffled[:140],
        "validation": shuffled[140:170],
        "test_locked": shuffled[170:],
    }
    if set().union(*map(set, split.values())) != set(ordered):
        raise V5DataError("prospective split union is incomplete")
    if any(
        set(split[left]) & set(split[right])
        for left, right in (
            ("train", "validation"),
            ("train", "test_locked"),
            ("validation", "test_locked"),
        )
    ):
        raise V5DataError("prospective split roles overlap")
    return split


@dataclass(frozen=True)
class V5DatasetContract:
    dataset: Path
    bootstrap_manifest: Path
    dataset_sha256: str
    bootstrap_manifest_sha256: str
    observation_keys: tuple[str, ...]
    feature_widths: tuple[int, ...]
    schema_hash: str
    split: dict[str, list[str]]
    environment_metadata: dict[str, Any]
    trajectory_lengths: dict[str, int]


def inspect_candidate_dataset(
    dataset: Path, bootstrap_manifest: Path
) -> V5DatasetContract:
    dataset = dataset.resolve(strict=True)
    bootstrap_manifest = bootstrap_manifest.resolve(strict=True)
    if dataset.is_symlink() or bootstrap_manifest.is_symlink():
        raise V5DataError("candidate inputs must be regular, non-symlink files")
    dataset_hash = streaming_sha256_twice(dataset)
    manifest_hash = streaming_sha256_twice(bootstrap_manifest)
    if dataset_hash != DERIVED_DATASET_SHA256:
        raise V5DataError(
            "candidate derived HDF5 hash differs from the locked V5 input"
        )
    if manifest_hash != BOOTSTRAP_MANIFEST_SHA256:
        raise V5DataError("bootstrap manifest hash differs from the locked V5 input")
    try:
        manifest = json.loads(bootstrap_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5DataError("bootstrap manifest is malformed") from error
    keys = manifest.get("machine_generated_observation_keys")
    if (
        not isinstance(keys, list)
        or not keys
        or len(keys) != len(set(keys))
        or any(not isinstance(key, str) or not key for key in keys)
    ):
        raise V5DataError(
            "bootstrap manifest lacks unique machine-generated observation keys"
        )
    try:
        import h5py
    except ImportError as error:
        raise V5DataError(
            "h5py is required for prospective collector input validation"
        ) from error
    lengths: dict[str, int] = {}
    widths: tuple[int, ...] | None = None
    with h5py.File(dataset, "r") as handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group):
            raise V5DataError("candidate HDF5 has no /data group")
        trajectory_ids = tuple(str(value) for value in data.keys())
        split = stable_split(trajectory_ids)
        for trajectory_id in sorted(trajectory_ids):
            demo = data[trajectory_id]
            obs = demo.get("obs")
            actions = demo.get("actions")
            if not isinstance(obs, h5py.Group) or not isinstance(actions, h5py.Dataset):
                raise V5DataError(f"{trajectory_id} lacks observations or actions")
            if tuple(obs.keys()) != tuple(keys):
                raise V5DataError(
                    f"{trajectory_id} observation order differs from the locked generated loader"
                )
            action_shape = actions.shape
            if len(action_shape) != 2 or action_shape[0] <= 0 or action_shape[1] != 7:
                raise V5DataError(f"{trajectory_id} action shape is invalid")
            current_widths = tuple(
                int(obs[key].shape[1]) if len(obs[key].shape) == 2 else -1
                for key in keys
            )
            if (
                any(obs[key].shape[0] != action_shape[0] for key in keys)
                or sum(current_widths) != 55
            ):
                raise V5DataError(
                    f"{trajectory_id} observation alignment or width is invalid"
                )
            if widths is None:
                widths = current_widths
            if widths != current_widths:
                raise V5DataError(
                    "candidate observation feature widths are structurally inconsistent"
                )
            lengths[trajectory_id] = int(action_shape[0])
        raw_env = handle.attrs.get("env_args", data.attrs.get("env_args"))
        try:
            environment_metadata = json.loads(_decode(raw_env))
        except (TypeError, json.JSONDecodeError) as error:
            raise V5DataError(
                "candidate HDF5 environment metadata is unresolved"
            ) from error
    if widths is None:
        raise V5DataError("candidate HDF5 contains no trajectories")
    fields, offset = [], 0
    for key, width in zip(keys, widths, strict=True):
        fields.append(
            {
                "identifier": key,
                "width": width,
                "start_offset": offset,
                "end_offset": offset + width,
                "source": f"/data/<trajectory>/obs/{key}",
            }
        )
        offset += width
    schema = {
        "schema_version": "hispa-v5-training-schema/v1",
        "dataset_sha256": dataset_hash,
        "ordered_keys": keys,
        "features": fields,
        "dimension": offset,
        "order_source": "hash_locked_bootstrap_manifest",
    }
    return V5DatasetContract(
        dataset,
        bootstrap_manifest,
        dataset_hash,
        manifest_hash,
        tuple(keys),
        widths,
        canonical_json_hash(schema),
        split,
        environment_metadata,
        lengths,
    )


class HDF5SequenceDataset:
    """Materialized role-specific sequences; it never receives locked-test IDs."""

    def __init__(
        self, contract: V5DatasetContract, trajectory_ids: Iterable[str], *, role: str
    ):
        if role not in {"train", "validation"}:
            raise V5DataError("sequence dataset role must be train or validation")
        ids = tuple(str(value) for value in trajectory_ids)
        expected = set(contract.split[role])
        if (
            not ids
            or len(ids) != len(set(ids))
            or not set(ids).issubset(expected)
            or (role == "train" and set(ids) != expected)
        ):
            raise V5DataError(f"{role} loader IDs differ from the immutable split")
        if set(ids) & set(contract.split["test_locked"]):
            raise V5DataError("locked-test IDs reached a value-reading sequence loader")
        self.trajectory_ids = ids
        self.role = role
        self._samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        import h5py

        with h5py.File(contract.dataset, "r") as handle:
            for trajectory_id in ids:
                demo = handle["data"][trajectory_id]
                observations = np.concatenate(
                    [
                        np.asarray(demo["obs"][key], dtype=np.float32)
                        for key in contract.observation_keys
                    ],
                    axis=1,
                )
                actions = np.asarray(demo["actions"], dtype=np.float32)
                if (
                    not np.isfinite(observations).all()
                    or not np.isfinite(actions).all()
                ):
                    raise V5DataError(
                        f"{role} trajectory {trajectory_id} contains non-finite values"
                    )
                if (
                    np.any(np.abs(actions[:, :6]) > 1.0)
                    or not np.isin(actions[:, 6], (-1.0, 1.0)).all()
                ):
                    raise V5DataError(
                        f"{role} trajectory {trajectory_id} violates bounded action support"
                    )
                for end in range(len(actions)):
                    start = max(0, end - SEQUENCE_LENGTH + 1)
                    valid = end - start + 1
                    obs_window = np.zeros(
                        (SEQUENCE_LENGTH, observations.shape[1]), dtype=np.float32
                    )
                    action_window = np.zeros(
                        (SEQUENCE_LENGTH, actions.shape[1]), dtype=np.float32
                    )
                    mask = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
                    obs_window[:valid] = observations[start : end + 1]
                    action_window[:valid] = actions[start : end + 1]
                    mask[:valid] = 1.0
                    self._samples.append((obs_window, action_window, mask))
        if not self._samples:
            raise V5DataError(f"{role} sequence loader is empty")

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        observations, actions, mask = self._samples[index]
        return {
            "observations": observations.copy(),
            "actions": actions.copy(),
            "mask": mask.copy(),
        }


class HDF5CompleteTrajectoryDataset:
    """One complete validation trajectory with continuous recurrent semantics."""

    def __init__(self, contract: V5DatasetContract, trajectory_id: str):
        trajectory_id = str(trajectory_id)
        validation = set(contract.split["validation"])
        if trajectory_id not in validation:
            raise V5DataError(
                "complete-trajectory validation dataset requires one validation ID"
            )
        if trajectory_id in set(contract.split["test_locked"]):
            raise V5DataError("locked-test ID reached complete-trajectory validation")
        import h5py

        with h5py.File(contract.dataset, "r") as handle:
            demo = handle["data"][trajectory_id]
            observations = np.concatenate(
                [
                    np.asarray(demo["obs"][key], dtype=np.float32)
                    for key in contract.observation_keys
                ],
                axis=1,
            )
            actions = np.asarray(demo["actions"], dtype=np.float32)
        if observations.ndim != 2 or observations.shape[1] != 55:
            raise V5DataError(
                f"validation trajectory {trajectory_id} has invalid observation shape"
            )
        if actions.shape != (observations.shape[0], 7) or observations.shape[0] <= 0:
            raise V5DataError(
                f"validation trajectory {trajectory_id} has invalid action alignment"
            )
        if not np.isfinite(observations).all() or not np.isfinite(actions).all():
            raise V5DataError(
                f"validation trajectory {trajectory_id} contains non-finite values"
            )
        if (
            np.any(np.abs(actions[:, :6]) > 1.0)
            or not np.isin(actions[:, 6], (-1.0, 1.0)).all()
        ):
            raise V5DataError(
                f"validation trajectory {trajectory_id} violates bounded action support"
            )
        self.trajectory_ids = (trajectory_id,)
        self.observations = observations
        self.actions = actions

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        if index != 0:
            raise IndexError(index)
        return {
            "observations": self.observations.copy(),
            "actions": self.actions.copy(),
        }


def make_loaders(
    contract: V5DatasetContract, *, seed: int, batch_size: int = 64
) -> tuple[Any, dict[str, Any]]:
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    train_dataset = HDF5SequenceDataset(contract, contract.split["train"], role="train")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    validation: dict[str, Any] = {}
    for trajectory_id in contract.split["validation"]:
        dataset = HDF5CompleteTrajectoryDataset(contract, trajectory_id)
        validation[trajectory_id] = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )
    return train_loader, validation
