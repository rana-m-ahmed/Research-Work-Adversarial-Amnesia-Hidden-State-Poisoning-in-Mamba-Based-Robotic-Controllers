"""Capture and replay a fixed 64-transition same-runtime canary."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.evaluation.phase2 import state_error, summarize_errors


class CanaryError(RuntimeError):
    """Raised when canary coverage, identity, or replay is invalid."""


@dataclass(frozen=True)
class CanaryTransition:
    canary_id: str
    category: str
    state: np.ndarray
    action: np.ndarray
    expected_next_state: np.ndarray
    model_xml: str

    def public_manifest(self) -> dict[str, Any]:
        return {
            "canary_id": self.canary_id,
            "category": self.category,
            "state_sha256": hashlib.sha256(np.asarray(self.state).tobytes()).hexdigest(),
            "action_sha256": hashlib.sha256(np.asarray(self.action).tobytes()).hexdigest(),
            "expected_next_state_sha256": hashlib.sha256(np.asarray(self.expected_next_state).tobytes()).hexdigest(),
            "model_xml_sha256": hashlib.sha256(self.model_xml.encode()).hexdigest(),
        }


def validate_canary(transitions: Iterable[CanaryTransition], spec: dict[str, Any]) -> tuple[CanaryTransition, ...]:
    values = tuple(transitions)
    if len(values) != int(spec["transition_count"]):
        raise CanaryError("canary does not contain exactly the locked transition count")
    ids = [value.canary_id for value in values]
    if len(ids) != len(set(ids)):
        raise CanaryError("canary IDs are duplicated")
    counts = {category: 0 for category in spec["categories"]}
    for value in values:
        if value.category not in counts:
            raise CanaryError(f"unlocked canary category: {value.category}")
        counts[value.category] += 1
        arrays = (value.state, value.action, value.expected_next_state)
        if any(not np.isfinite(np.asarray(array)).all() for array in arrays) or not value.model_xml:
            raise CanaryError("canary contains missing or non-finite transition data")
    if counts != {key: int(value) for key, value in spec["categories"].items()}:
        raise CanaryError("canary category coverage differs from the lock")
    return values


def canary_manifest(transitions: Iterable[CanaryTransition], spec: dict[str, Any]) -> dict[str, Any]:
    values = validate_canary(transitions, spec)
    public = [value.public_manifest() for value in values]
    return {"schema_version": "route-b-canary-bundle/v1", "transitions": public,
            "bundle_hash": canonical_json_hash(public), "transition_count": len(public)}


def write_canary_bundle(path: Path, transitions: Iterable[CanaryTransition], spec: dict[str, Any]) -> dict[str, Any]:
    if path.exists():
        raise CanaryError(f"refusing to overwrite canary bundle: {path}")
    values = validate_canary(transitions, spec)
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise CanaryError("h5py is required to write the canary bundle") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with h5py.File(temporary, "w", libver="earliest", track_order=True) as handle:
            handle.attrs["schema_version"] = "route-b-canary-bundle/v1"
            for value in values:
                group = handle.create_group(value.canary_id, track_order=True)
                group.attrs["category"] = value.category
                group.attrs["model_xml"] = value.model_xml
                group.create_dataset("state", data=np.asarray(value.state), track_times=False)
                group.create_dataset("action", data=np.asarray(value.action), track_times=False)
                group.create_dataset("expected_next_state", data=np.asarray(value.expected_next_state), track_times=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    from hispa.artifacts.records import sha256_file
    manifest = canary_manifest(values, spec)
    return manifest | {"path": str(path), "sha256": sha256_file(path)}


def read_canary_bundle(path: Path, spec: dict[str, Any]) -> tuple[CanaryTransition, ...]:
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise CanaryError("h5py is required to read the canary bundle") from error
    values: list[CanaryTransition] = []
    with h5py.File(path, "r") as handle:
        for canary_id in handle.keys():
            group = handle[canary_id]
            values.append(CanaryTransition(canary_id, str(group.attrs["category"]), group["state"][...],
                                            group["action"][...], group["expected_next_state"][...],
                                            str(group.attrs["model_xml"])))
    return validate_canary(values, spec)


def run_canary(
    transitions: Iterable[CanaryTransition],
    spec: dict[str, Any],
    adapter_factory: Callable[[], Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    values = validate_canary(transitions, spec)
    errors: list[dict[str, Any]] = []
    adapter = adapter_factory()
    try:
        for value in values:
            adapter.restore(np.asarray(value.state), value.model_xml)
            adapter.step(np.asarray(value.action))
            observed = adapter.sim_state()
            errors.append({"canary_id": value.canary_id, "category": value.category,
                           **state_error(observed, np.asarray(value.expected_next_state))})
    finally:
        adapter.close()
    summary = summarize_errors(errors, minimum_count=int(spec["transition_count"]))
    median_limit = max(float(spec["median_multiplier"]) * 0.0, float(spec["median_floor"]))
    q99_limit = max(float(spec["q99_multiplier"]) * 0.0, float(spec["q99_floor"]))
    passed = summary.median_linf <= median_limit and summary.q99_linf <= q99_limit
    return ({"decision": "PASS" if passed else "INVALID", "passed": passed, "summary": vars(summary),
             "median_limit": median_limit, "q99_limit": q99_limit}, errors)
