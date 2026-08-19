"""Same-runtime transition and full-replay evaluation for the Route B re-pilot."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from hispa.evaluation.phase2 import (
    assert_validation_only,
    qualify_full_replay,
    qualify_transition_distribution,
    state_error,
    summarize_errors,
)


class RePilotParityError(RuntimeError):
    """Raised when re-pilot parity coverage or inputs violate the lock."""


def _model_xml(group: Any) -> str:
    value = group.attrs.get("model_xml")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value:
        raise RePilotParityError("validation trajectory has no preserved model XML")
    return value


def evaluate_same_runtime_parity(
    dataset_path: Path,
    split_manifest: dict[str, Any],
    adapter_factory: Callable[[], Any],
    parity_lock: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate every validation transition without reading locked-test values."""
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise RePilotParityError("h5py is required for parity evaluation") from error
    validation_ids = assert_validation_only(split_manifest["splits"]["validation"], split_manifest)
    candidate_records: list[dict[str, Any]] = []
    self_records: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []
    adapters = [adapter_factory() for _ in range(int(parity_lock["self_replay_instance_count"]))]
    if len(adapters) != 3:
        raise RePilotParityError("the parity lock requires exactly three independent real environments")
    try:
        with h5py.File(dataset_path, "r") as handle:
            for trajectory_id in validation_ids:
                group = handle[f"data/{trajectory_id}"]
                states = np.asarray(group["states"], dtype=np.float64)
                next_states = np.asarray(group["next_states"], dtype=np.float64)
                actions = np.asarray(group["actions"], dtype=np.float64)
                if len(states) != len(actions) or next_states.shape != states.shape:
                    raise RePilotParityError(f"{trajectory_id} has invalid transition alignment")
                if not all(np.isfinite(value).all() for value in (states, next_states, actions)):
                    raise RePilotParityError(f"{trajectory_id} contains a non-finite transition")
                xml = _model_xml(group)
                for timestep, action in enumerate(actions):
                    predicted: list[np.ndarray] = []
                    for adapter in adapters:
                        adapter.restore(states[timestep], xml)
                        adapter.step(action)
                        predicted.append(np.asarray(adapter.sim_state(), dtype=np.float64))
                    candidate_records.append({
                        "trajectory_id": trajectory_id,
                        "timestep": timestep,
                        **state_error(predicted[0], next_states[timestep]),
                    })
                    for instance in range(1, len(predicted)):
                        self_records.append({
                            "trajectory_id": trajectory_id,
                            "timestep": timestep,
                            "instance": instance,
                            **state_error(predicted[instance], predicted[0]),
                        })
                expected_success = bool(group.attrs.get("success", False))
                if not expected_success:
                    raise RePilotParityError("accepted Route B data contains a non-success trajectory")
                repetitions: list[bool] = []
                q99_values: list[float] = []
                for adapter in adapters[:2]:
                    adapter.restore(states[0], xml)
                    deviations: list[float] = []
                    for timestep, action in enumerate(actions):
                        adapter.step(action)
                        deviations.append(state_error(adapter.sim_state(), next_states[timestep])["linf"])
                    repetitions.append(bool(adapter.success()))
                    q99_values.append(float(np.quantile(deviations, 0.99)))
                replay_records.append({
                    "trajectory_id": trajectory_id,
                    "expected_success": expected_success,
                    "success_label_source": "source_dones_terminal",
                    "replayed_success": repetitions[0],
                    "success_repetition_1": repetitions[0],
                    "success_repetition_2": repetitions[1],
                    "q99_state_deviation": max(q99_values),
                })
    finally:
        for adapter in adapters:
            adapter.close()
    minimum = int(parity_lock["minimum_transition_count"])
    candidate = summarize_errors(candidate_records, minimum)
    self_summary = summarize_errors(self_records, minimum)
    phase2_lock = {
        "median_multiplier": parity_lock["median_multiplier"],
        "median_floor": parity_lock["median_floor"],
        "q99_multiplier": parity_lock["q99_multiplier"],
        "q99_floor": parity_lock["q99_floor"],
        "full_replay_q99_multiplier": parity_lock["full_replay_q99_multiplier"],
        "success_agreement_count": parity_lock["required_success_agreement"],
    }
    transition = qualify_transition_distribution(candidate, self_summary, phase2_lock)
    replay = qualify_full_replay(replay_records, self_summary.q99_linf, phase2_lock)
    transition["complete_transition_coverage"] = len(candidate_records)
    return {
        "transition": transition,
        "self_replay": {"summary": vars(self_summary), "instance_count": len(adapters)},
        "full_replay": replay | {"trajectories": replay_records},
        "success_determinism": {
            "all_labels_identical": replay["deterministic_success"],
            "passed": replay["deterministic_success"],
        },
        "validation_trajectory_ids": list(validation_ids),
        "locked_test_values_accessed": False,
        "passed": bool(transition["passed"] and replay["passed"]),
    }
