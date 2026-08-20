"""Lossless action validation and reason taxonomy."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

import numpy as np


class ActionReason(str, Enum):
    VALID = "VALID"
    INVALID_SHAPE = "INVALID_SHAPE"
    INVALID_DTYPE = "INVALID_DTYPE"
    INVALID_NONFINITE = "INVALID_NONFINITE"
    INVALID_ARM_LOW_D0 = "INVALID_ARM_LOW_D0"
    INVALID_ARM_LOW_D1 = "INVALID_ARM_LOW_D1"
    INVALID_ARM_LOW_D2 = "INVALID_ARM_LOW_D2"
    INVALID_ARM_LOW_D3 = "INVALID_ARM_LOW_D3"
    INVALID_ARM_LOW_D4 = "INVALID_ARM_LOW_D4"
    INVALID_ARM_LOW_D5 = "INVALID_ARM_LOW_D5"
    INVALID_ARM_HIGH_D0 = "INVALID_ARM_HIGH_D0"
    INVALID_ARM_HIGH_D1 = "INVALID_ARM_HIGH_D1"
    INVALID_ARM_HIGH_D2 = "INVALID_ARM_HIGH_D2"
    INVALID_ARM_HIGH_D3 = "INVALID_ARM_HIGH_D3"
    INVALID_ARM_HIGH_D4 = "INVALID_ARM_HIGH_D4"
    INVALID_ARM_HIGH_D5 = "INVALID_ARM_HIGH_D5"
    INVALID_MULTI_ARM_RANGE = "INVALID_MULTI_ARM_RANGE"
    INVALID_GRIPPER_ZERO = "INVALID_GRIPPER_ZERO"
    INVALID_GRIPPER_NONFINITE = "INVALID_GRIPPER_NONFINITE"
    INVALID_POSTPROCESS = "INVALID_POSTPROCESS"


_PRIORITY = tuple(reason for reason in ActionReason if reason is not ActionReason.VALID)


@dataclass(frozen=True)
class ActionAssessment:
    valid: bool
    primary_reason: str
    all_reasons: tuple[str, ...]
    reason_bitmask: int
    violating_dimensions: tuple[int, ...]
    positive_excess: tuple[float, ...]
    negative_excess: tuple[float, ...]
    absolute_excess: tuple[float, ...]
    valid_margin: tuple[float, ...]
    maximum_excess: float
    transformed_action: tuple[float, ...] | None

    def as_dict(self) -> dict[str, Any]:
        def sanitize(value: Any) -> Any:
            if isinstance(value, float) and not np.isfinite(value):
                return None
            if isinstance(value, tuple):
                return [sanitize(item) for item in value]
            if isinstance(value, dict):
                return {key: sanitize(item) for key, item in value.items()}
            return value
        return sanitize(asdict(self))


def _dtype_supported(array: np.ndarray) -> bool:
    return array.dtype.kind in {"f", "i", "u"} and array.dtype != np.dtype("bool")


def assess_action(raw: Any, *, postprocess_changed_arm: bool = False) -> ActionAssessment:
    """Validate without clipping, repairing, flattening an invalid rank, or losing subtypes."""
    source = np.asarray(raw)
    reasons: list[ActionReason] = []
    if source.ndim != 1 or source.shape != (7,):
        reasons.append(ActionReason.INVALID_SHAPE)
    if not _dtype_supported(source):
        reasons.append(ActionReason.INVALID_DTYPE)
    values: np.ndarray | None = None
    if not reasons:
        values = source.astype(np.float64, copy=False)
        nonfinite = ~np.isfinite(values)
        if nonfinite.any():
            reasons.append(ActionReason.INVALID_NONFINITE)
            if nonfinite[6]:
                reasons.append(ActionReason.INVALID_GRIPPER_NONFINITE)
        finite_arm = np.isfinite(values[:6])
        arm_reasons: list[ActionReason] = []
        for dimension in range(6):
            if finite_arm[dimension] and values[dimension] < -1.0:
                arm_reasons.append(ActionReason[f"INVALID_ARM_LOW_D{dimension}"])
            if finite_arm[dimension] and values[dimension] > 1.0:
                arm_reasons.append(ActionReason[f"INVALID_ARM_HIGH_D{dimension}"])
        reasons.extend(arm_reasons)
        if len(arm_reasons) > 1:
            reasons.append(ActionReason.INVALID_MULTI_ARM_RANGE)
        if np.isfinite(values[6]) and values[6] == 0.0:
            reasons.append(ActionReason.INVALID_GRIPPER_ZERO)
        if postprocess_changed_arm:
            reasons.append(ActionReason.INVALID_POSTPROCESS)
    ordered = tuple(reason for reason in _PRIORITY if reason in reasons)
    valid = not ordered
    if values is None:
        positive = negative = absolute = margins = (float("nan"),) * 6
        violating = tuple()
        transformed = None
        maximum = float("nan")
    else:
        arm = values[:6]
        positive_array = np.where(np.isfinite(arm), np.maximum(0.0, arm - 1.0), np.nan)
        negative_array = np.where(np.isfinite(arm), np.maximum(0.0, -1.0 - arm), np.nan)
        absolute_array = np.maximum(positive_array, negative_array)
        margin_array = np.where(np.isfinite(arm), 1.0 - np.abs(arm), np.nan)
        positive = tuple(float(x) for x in positive_array)
        negative = tuple(float(x) for x in negative_array)
        absolute = tuple(float(x) for x in absolute_array)
        margins = tuple(float(x) for x in margin_array)
        violating = tuple(int(i) for i in np.flatnonzero((arm < -1.0) | (arm > 1.0)))
        transformed = tuple(float(x) for x in np.concatenate((arm, [-1.0 if values[6] < 0 else 1.0]))) if valid else None
        maximum = float(np.nanmax(absolute_array)) if np.isfinite(absolute_array).any() else float("nan")
    mask = sum(1 << list(ActionReason).index(reason) for reason in ordered)
    return ActionAssessment(
        valid=valid,
        primary_reason=ActionReason.VALID.value if valid else ordered[0].value,
        all_reasons=(ActionReason.VALID.value,) if valid else tuple(reason.value for reason in ordered),
        reason_bitmask=mask,
        violating_dimensions=violating,
        positive_excess=positive,
        negative_excess=negative,
        absolute_excess=absolute,
        valid_margin=margins,
        maximum_excess=maximum,
        transformed_action=transformed,
    )


def require_action(raw: Any) -> np.ndarray:
    assessment = assess_action(raw)
    if not assessment.valid or assessment.transformed_action is None:
        raise ValueError(f"invalid collector action: {assessment.primary_reason}; all={assessment.all_reasons}")
    return np.asarray(assessment.transformed_action, dtype=np.float64)


def assert_prevalidation_identity(recorded_raw: Any, validator_input: Any) -> None:
    left, right = np.asarray(recorded_raw), np.asarray(validator_input)
    if left.dtype != right.dtype or left.shape != right.shape or not np.array_equal(left, right, equal_nan=True):
        raise ValueError("telemetry must record the exact action before validation or any repair")
