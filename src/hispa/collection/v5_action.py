"""Strict V5 action validation with no clipping or canonicalization."""

from __future__ import annotations

from typing import Any

import numpy as np


class V5ActionError(ValueError):
    """Raised when a prospective V5 policy output violates the exact action contract."""


def require_v5_action(raw: Any) -> np.ndarray:
    """Validate and return an identical-valued V5 environment command."""
    action = np.asarray(raw, dtype=np.float64)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise V5ActionError("V5 action must be one finite seven-vector")
    if np.any(np.abs(action[:6]) > 1.0):
        raise V5ActionError("V5 arm action exceeds the declared [-1,1] support")
    if action[6] not in (-1.0, 1.0):
        raise V5ActionError("V5 gripper action must already equal exact -1 or +1")
    return action.copy()
