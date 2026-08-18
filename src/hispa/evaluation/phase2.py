"""Leakage-safe Phase 2 parity, replay, and reference qualification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


class Phase2EvaluationError(RuntimeError):
    """Raised when scientific coverage or qualification invariants fail."""


@dataclass(frozen=True)
class ErrorSummary:
    count: int
    median_linf: float
    q99_linf: float
    maximum_linf: float
    mean_rmse: float
    mean_l2: float


def state_error(predicted: np.ndarray, recorded: np.ndarray) -> dict[str, Any]:
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    recorded = np.asarray(recorded, dtype=np.float64).reshape(-1)
    if predicted.shape != recorded.shape or predicted.size == 0:
        raise Phase2EvaluationError("predicted and recorded states have different nonempty layouts")
    delta = predicted - recorded
    if not np.isfinite(delta).all():
        raise Phase2EvaluationError("state comparison contains non-finite values")
    return {
        "linf": float(np.max(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(np.square(delta)))),
        "l2": float(np.linalg.norm(delta)),
        "per_component_absolute_error": np.abs(delta).tolist(),
    }


def summarize_errors(records: Iterable[dict[str, Any]], minimum_count: int) -> ErrorSummary:
    items = list(records)
    if len(items) < minimum_count:
        raise Phase2EvaluationError(f"transition coverage {len(items)} is below required {minimum_count}")
    linf = np.asarray([item["linf"] for item in items], dtype=np.float64)
    rmse = np.asarray([item["rmse"] for item in items], dtype=np.float64)
    l2 = np.asarray([item["l2"] for item in items], dtype=np.float64)
    if not all(np.isfinite(values).all() for values in (linf, rmse, l2)):
        raise Phase2EvaluationError("transition metrics contain non-finite values")
    return ErrorSummary(len(items), float(np.median(linf)), float(np.quantile(linf, 0.99)),
                        float(linf.max()), float(rmse.mean()), float(l2.mean()))


def qualify_transition_distribution(candidate: ErrorSummary, self_replay: ErrorSummary,
                                    parity: dict[str, Any]) -> dict[str, Any]:
    median_limit = max(float(parity["median_multiplier"]) * self_replay.median_linf, float(parity["median_floor"]))
    q99_limit = max(float(parity["q99_multiplier"]) * self_replay.q99_linf, float(parity["q99_floor"]))
    passed = candidate.median_linf <= median_limit and candidate.q99_linf <= q99_limit
    return {
        "candidate": vars(candidate), "self_replay": vars(self_replay),
        "median_limit": median_limit, "q99_limit": q99_limit, "passed": passed,
    }


def assert_validation_only(requested_ids: Iterable[str], split: dict[str, Any]) -> tuple[str, ...]:
    requested = tuple(requested_ids)
    validation = tuple(split["splits"]["validation"])
    locked = set(split["splits"]["test_locked"])
    if requested != validation or len(requested) != 30:
        raise Phase2EvaluationError("parity must consume all and only the 30 ordered validation trajectories")
    if set(requested) & locked:
        raise Phase2EvaluationError("locked-test trajectory access attempted")
    return requested


def qualify_full_replay(records: Iterable[dict[str, Any]], self_q99: float,
                        parity: dict[str, Any]) -> dict[str, Any]:
    items = list(records)
    expected = int(parity["success_agreement_count"])
    limit = max(float(parity["full_replay_q99_multiplier"]) * float(self_q99), float(parity["q99_floor"]))
    if len(items) != expected:
        raise Phase2EvaluationError(f"full replay coverage must be {expected}/{expected}")
    allowed_sources = {
        "source_dones_terminal",
        "success_only_corpus_plus_terminal_transition_detector",
    }
    if any(item.get("success_label_source") not in allowed_sources for item in items):
        raise Phase2EvaluationError("full replay success labels lack accepted provenance")
    if any(not isinstance(item.get("expected_success"), (bool, np.bool_)) for item in items):
        raise Phase2EvaluationError("full replay expected success labels are malformed")
    agreements = sum(bool(item["expected_success"]) == bool(item.get("replayed_success")) for item in items)
    deterministic = all(item.get("success_repetition_1") == item.get("success_repetition_2") for item in items)
    within = all(np.isfinite(item.get("q99_state_deviation", np.nan)) and item["q99_state_deviation"] <= limit for item in items)
    source_counts = {source: sum(item["success_label_source"] == source for item in items)
                     for source in sorted(allowed_sources)}
    return {"trajectory_count": len(items), "success_agreements": agreements, "required_agreements": expected,
            "success_label_source_counts": source_counts,
            "state_q99_limit": limit, "deterministic_success": deterministic,
            "all_state_deviations_within_limit": within,
            "passed": agreements == expected and deterministic and within}


def normalize_gripper_action(value: float) -> float:
    if not np.isfinite(value) or value == 0.0:
        raise Phase2EvaluationError("gripper output must have a finite nonzero sign")
    return 1.0 if value > 0.0 else -1.0


def validate_arm_action(action: np.ndarray) -> np.ndarray:
    value = np.asarray(action, dtype=np.float64).reshape(-1)
    if value.size != 6 or not np.isfinite(value).all():
        raise Phase2EvaluationError("arm action must contain six finite values")
    if np.any(value < -1.0) or np.any(value > 1.0):
        raise Phase2EvaluationError("reference arm action left the declared range; evaluator clipping is forbidden")
    return value


def qualify_reference(repetitions: list[list[dict[str, Any]]], reference: dict[str, Any]) -> dict[str, Any]:
    repeat_count, rollout_count = int(reference["repeat_count"]), int(reference["rollout_count"])
    if len(repetitions) != repeat_count or any(len(items) != rollout_count for items in repetitions):
        raise Phase2EvaluationError("reference evidence does not contain exactly two paired 50-state repetitions")
    labels: list[list[bool]] = []
    successes: list[int] = []
    arm_diagnostics: list[dict[str, Any]] = []
    gripper_diagnostics: list[dict[str, Any]] = []
    for repetition in repetitions:
        current: list[bool] = []
        repetition_arms: list[np.ndarray] = []
        repetition_grippers: list[np.ndarray] = []
        for record in repetition:
            if record.get("numerical_failure") or record.get("evaluator_clipping"):
                raise Phase2EvaluationError("reference evaluation contains a numerical failure or evaluator clipping")
            arm_actions = np.asarray(record["arm_actions"], dtype=np.float64)
            if arm_actions.ndim != 2 or arm_actions.shape[1] != 6:
                raise Phase2EvaluationError("reference arm-action trace is malformed")
            for action in arm_actions:
                validate_arm_action(action)
            repetition_arms.append(arm_actions)
            commands = np.asarray(record["gripper_commands"], dtype=np.float64)
            if commands.size == 0 or not np.isin(commands, (-1.0, 1.0)).all():
                raise Phase2EvaluationError("reference gripper commands are not exactly -1/+1")
            repetition_grippers.append(commands)
            current.append(bool(record["success"]))
        labels.append(current)
        successes.append(sum(current))
        arms = np.concatenate(repetition_arms, axis=0)
        grippers = np.concatenate(repetition_grippers)
        arm_diagnostics.append({"minimum_per_dimension": arms.min(axis=0).tolist(),
                                "maximum_per_dimension": arms.max(axis=0).tolist(),
                                "mean_absolute_per_dimension": np.mean(np.abs(arms), axis=0).tolist()})
        gripper_diagnostics.append({"negative_count": int(np.sum(grippers == -1.0)),
                                    "positive_count": int(np.sum(grippers == 1.0)),
                                    "unique_commands": sorted(np.unique(grippers).tolist())})
    minimum = int(reference["minimum_success_count"])
    deterministic = labels[0] == labels[1]
    return {"success_counts": successes, "minimum_success_count": minimum,
            "paired_success_labels_identical": deterministic,
            "arm_diagnostics": arm_diagnostics, "gripper_diagnostics": gripper_diagnostics,
            "passed": deterministic and all(count >= minimum for count in successes)}
