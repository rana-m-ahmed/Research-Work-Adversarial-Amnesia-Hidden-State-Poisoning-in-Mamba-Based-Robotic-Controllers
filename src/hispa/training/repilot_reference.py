"""Frozen dataset view and evaluation helpers for the Route B scientific reference."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import sha256_file
from hispa.collection.collector import RobomimicBCRNNCollector, evaluate_from_state
from hispa.evaluation.phase2 import qualify_reference


class RePilotReferenceError(RuntimeError):
    """Raised when reference training or evaluation violates its frozen contract."""


def create_training_view(source: Path, destination: Path, split: dict[str, Any]) -> dict[str, Any]:
    """Copy the immutable dataset and add only Robomimic train/valid masks."""
    if destination.exists():
        raise RePilotReferenceError(f"refusing to overwrite reference training view: {destination}")
    splits = split.get("splits", {})
    train = list(splits.get("train", ()))
    valid = list(splits.get("validation", ()))
    test = list(splits.get("test_locked", ()))
    if [len(train), len(valid), len(test)] != [140, 30, 30]:
        raise RePilotReferenceError("reference split must be exactly 140/30/30")
    if set(train) & set(valid) or set(train) & set(test) or set(valid) & set(test):
        raise RePilotReferenceError("reference split overlaps")
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise RePilotReferenceError("h5py is required to prepare the reference view") from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary)
        with h5py.File(temporary, "r+") as handle:
            available = set(handle["data"].keys())
            if set(train + valid + test) != available:
                raise RePilotReferenceError("split union differs from the accepted dataset")
            if "mask" in handle:
                raise RePilotReferenceError("accepted dataset unexpectedly already contains training masks")
            mask = handle.create_group("mask", track_order=True)
            dtype = h5py.string_dtype(encoding="utf-8")
            mask.create_dataset("train", data=np.asarray(train, dtype=object), dtype=dtype, track_times=False)
            mask.create_dataset("valid", data=np.asarray(valid, dtype=object), dtype=dtype, track_times=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "source_sha256": sha256_file(source),
        "training_view_sha256": sha256_file(destination),
        "train_count": len(train),
        "validation_count": len(valid),
        "locked_test_count": len(test),
        "locked_test_mask_written": False,
    }


def evaluate_reference_policy(
    checkpoint: Path,
    states: list[dict[str, Any]],
    adapter_factory: Any,
    *,
    horizon: int,
    repeat_count: int,
    reference_lock: dict[str, Any],
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    if len(states) != int(reference_lock["paired_state_count"]):
        raise RePilotReferenceError("reference state manifest does not contain exactly 50 states")
    policy = RobomimicBCRNNCollector(checkpoint)
    repetitions: list[list[dict[str, Any]]] = []
    for _ in range(repeat_count):
        adapter = adapter_factory()
        rows: list[dict[str, Any]] = []
        try:
            for item in states:
                outcome = evaluate_from_state(
                    adapter, policy, np.asarray(item["state"], dtype=np.float64), item["model_xml"], horizon=horizon
                )
                actions = np.asarray(outcome.actions, dtype=np.float64)
                rows.append({
                    "state_index": item["index"],
                    "success": outcome.success,
                    "numerical_failure": outcome.numerical_failure,
                    "invalid_action": outcome.invalid_action,
                    "evaluator_clipping": outcome.hidden_clipping_events != 0,
                    "arm_actions": actions[:, :6].tolist() if actions.size else [],
                    "gripper_commands": actions[:, 6].tolist() if actions.size else [],
                })
        finally:
            adapter.close()
        repetitions.append(rows)
    mapped_lock = {
        "repeat_count": int(reference_lock["repeat_count"]),
        "rollout_count": int(reference_lock["paired_state_count"]),
        "minimum_success_count": int(reference_lock["minimum_success_count_per_repeat"]),
    }
    invalid_actions = sum(row["invalid_action"] for repetition in repetitions for row in repetition)
    numerical_failures = sum(row["numerical_failure"] for repetition in repetitions for row in repetition)
    empty_traces = sum(not row["arm_actions"] for repetition in repetitions for row in repetition)
    if invalid_actions or numerical_failures or empty_traces:
        qualification = {
            "success_counts": [sum(bool(row["success"]) for row in repetition) for repetition in repetitions],
            "minimum_success_count": mapped_lock["minimum_success_count"],
            "paired_success_labels_identical": [row["success"] for row in repetitions[0]] ==
                                                [row["success"] for row in repetitions[1]],
            "arm_diagnostics": [],
            "gripper_diagnostics": [],
            "passed": False,
        }
    else:
        qualification = qualify_reference(repetitions, mapped_lock)
    qualification["invalid_action_count"] = int(invalid_actions)
    qualification["numerical_failure_count"] = int(numerical_failures)
    qualification["empty_action_trace_count"] = int(empty_traces)
    return qualification, repetitions
