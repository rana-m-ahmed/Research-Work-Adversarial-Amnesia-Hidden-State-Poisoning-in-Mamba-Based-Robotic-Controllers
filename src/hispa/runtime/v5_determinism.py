"""Deterministic child-process environment for V5 CUDA workloads."""

from __future__ import annotations

import os
from collections.abc import Mapping

CUBLAS_WORKSPACE_CONFIG = ":4096:2"
PYTHONHASHSEED = "0"


def scientific_child_environment(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment with determinism controls set before Python starts."""
    env = dict(os.environ if base is None else base)
    current = env.get("CUBLAS_WORKSPACE_CONFIG")
    if current not in {None, CUBLAS_WORKSPACE_CONFIG}:
        raise RuntimeError("ambient CUBLAS_WORKSPACE_CONFIG conflicts with the locked V5 value")
    hash_seed = env.get("PYTHONHASHSEED")
    if hash_seed not in {None, PYTHONHASHSEED}:
        raise RuntimeError("ambient PYTHONHASHSEED conflicts with the locked V5 value")
    env["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    env["PYTHONHASHSEED"] = PYTHONHASHSEED
    return env


def require_scientific_process_environment(device: str) -> None:
    """Fail closed when a CUDA scientific process was not launched deterministically."""
    if not str(device).startswith("cuda"):
        return
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError("CUDA scientific process lacks the locked CUBLAS workspace configuration")
    if os.environ.get("PYTHONHASHSEED") != PYTHONHASHSEED:
        raise RuntimeError("CUDA scientific process lacks the locked PYTHONHASHSEED")
