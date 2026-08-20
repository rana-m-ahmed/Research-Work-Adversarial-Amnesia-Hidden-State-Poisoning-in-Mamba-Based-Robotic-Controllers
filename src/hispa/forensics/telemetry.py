"""Canonical content-addressed timestep telemetry."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from hispa.forensics.validator import ActionAssessment, assess_action


def array_hash(value: Any) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    descriptor = json.dumps({"dtype": array.dtype.str, "shape": array.shape}, separators=(",", ":")).encode()
    return hashlib.sha256(descriptor + b"\0" + array.tobytes()).hexdigest()


def mapping_hash(value: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(value):
        digest.update(key.encode("utf-8") + b"\0" + array_hash(value[key]).encode("ascii") + b"\0")
    return digest.hexdigest()


def trace_hash(actions: list[Any] | tuple[Any, ...]) -> str:
    digest = hashlib.sha256()
    for timestep, action in enumerate(actions):
        digest.update(timestep.to_bytes(8, "big"))
        digest.update(array_hash(action).encode("ascii"))
    return digest.hexdigest()


class ContentAddressedArrays:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def put(self, value: Any) -> dict[str, Any]:
        array = np.ascontiguousarray(np.asarray(value))
        digest = array_hash(array)
        destination = self.root / f"{digest}.npy"
        if not destination.exists():
            with tempfile.NamedTemporaryFile("wb", delete=False, dir=self.root) as handle:
                np.save(handle, array, allow_pickle=False)
                temporary = Path(handle.name)
            os.replace(temporary, destination)
        else:
            with destination.open("rb") as handle:
                existing = np.load(handle, allow_pickle=False)
            if array_hash(existing) != digest:
                raise RuntimeError("content-addressed array collision or corruption")
        return {"sha256": digest, "path": destination.relative_to(self.root.parent).as_posix(),
                "dtype": array.dtype.str, "shape": list(array.shape)}


@dataclass
class TimestepRecord:
    forensic_run_id: str
    condition_id: str
    state_id: str
    state_hash: str
    xml_hash: str
    repetition: int
    timestep: int
    checkpoint_hash: str
    configuration_hash: str
    runtime_hash: str
    controller_hash: str
    repository_commit: str
    notebook_identity: str
    ordered_observation_keys: list[str]
    raw_observation_hash: str
    transformed_observation_hash: str
    observation_dtype: str
    observation_device: str
    observation_finite: bool
    observation: dict[str, Any]
    action_pipeline: dict[str, Any]
    validation: dict[str, Any]
    recurrent: dict[str, Any]
    rng: dict[str, Any]
    simulator: dict[str, Any]
    distribution: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TimestepRecorder:
    """Append-only JSONL recorder; arrays are stored by content hash."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.arrays = ContentAddressedArrays(directory / "arrays")
        self.path = directory / "timesteps.jsonl"
        if self.path.exists():
            raise RuntimeError("refusing to append to an existing forensic telemetry stream")
        self._first_invalid: dict[tuple[str, int], int] = {}

    def assessment(self, action: Any, state_id: str, repetition: int, timestep: int) -> dict[str, Any]:
        result = assess_action(action)
        key = (state_id, repetition)
        is_first = not result.valid and key not in self._first_invalid
        if is_first:
            self._first_invalid[key] = timestep
        payload = result.as_dict()
        payload["first_invalid_indicator"] = is_first
        return payload

    def append(self, record: TimestepRecord) -> None:
        raw = json.dumps(record.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(raw + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def write_flat_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("CSV evidence cannot be empty")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite forensic CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict, tuple)) else value
                             for key, value in row.items()})
        temporary = Path(handle.name)
    os.replace(temporary, path)
