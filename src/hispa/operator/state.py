"""Monotonic transaction state for one V5 operator execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from hispa.artifacts.records import atomic_json_write


class OperatorStateError(RuntimeError):
    """Raised when an operator transaction attempts a non-monotonic transition."""


PHASES = (
    "BOOTSTRAP",
    "PREFLIGHT",
    "INPUTS_RESOLVED",
    "AUTHORIZED",
    "EXECUTION_STARTED",
    "SCIENCE_SEALED",
    "PRIVATE_PAYLOAD_SEALED",
    "PUBLIC_EVIDENCE_DELIVERED",
    "PRIVATE_DATASET_PUBLISHED",
    "CUSTODY_RECEIPT_RECORDED",
    "REMOTE_AUDIT_PASSED",
    "STAGE_COMPLETE",
)


def initialize_state(path: Path, *, stage: str, run_id: str, context_hash: str) -> dict[str, Any]:
    if path.exists():
        raise OperatorStateError("refusing to overwrite an operator transaction state")
    if not stage or not run_id or len(context_hash) != 64:
        raise OperatorStateError("operator transaction identity is malformed")
    value = {
        "schema_version": "hispa-v5-operator-state/v1",
        "stage": stage,
        "run_id": run_id,
        "context_hash": context_hash,
        "phase": PHASES[0],
        "science_sealed": False,
        "scientific_decision": None,
    }
    atomic_json_write(path, value)
    return value


def load_state(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise OperatorStateError("operator transaction state is missing or malformed") from error
    required = {
        "schema_version", "stage", "run_id", "context_hash", "phase",
        "science_sealed", "scientific_decision",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value.get("schema_version") != "hispa-v5-operator-state/v1"
        or value.get("phase") not in PHASES
        or type(value.get("science_sealed")) is not bool
    ):
        raise OperatorStateError("operator transaction state violates its schema")
    if value["science_sealed"] and value["scientific_decision"] not in {"PASS", "FAIL"}:
        raise OperatorStateError("sealed science has no valid scientific decision")
    return value


def advance_state(
    path: Path,
    *,
    expected_context_hash: str,
    phase: str,
    scientific_decision: str | None = None,
) -> dict[str, Any]:
    value = load_state(path)
    if value["context_hash"] != expected_context_hash:
        raise OperatorStateError("operator recovery context differs from the sealed transaction")
    if phase not in PHASES:
        raise OperatorStateError("unknown operator transaction phase")
    current = PHASES.index(value["phase"])
    target = PHASES.index(phase)
    if target != current + 1:
        raise OperatorStateError("operator transaction transitions must be strictly monotonic")
    if scientific_decision is not None:
        if phase != "SCIENCE_SEALED" or scientific_decision not in {"PASS", "FAIL"}:
            raise OperatorStateError("scientific decision may be sealed only at SCIENCE_SEALED")
        value["science_sealed"] = True
        value["scientific_decision"] = scientific_decision
    value["phase"] = phase
    atomic_json_write(path, value)
    return value
