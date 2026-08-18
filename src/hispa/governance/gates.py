"""Fail-closed gate result schema."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

REQUIRED_HASHES = ("repository_commit", "configuration_hash", "dataset_hash", "runtime_hash", "schema_hash")
DECISIONS = {"PASS", "FAIL", "INVALID"}


@dataclass(frozen=True)
class GateResult:
    gate: str
    decision: str
    repository_commit: str
    configuration_hash: str
    dataset_hash: str
    runtime_hash: str
    schema_hash: str
    checkpoint_hashes: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    evidence_paths: list[str] = field(default_factory=list)
    excluded_items: list[str] = field(default_factory=list)
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_gate_result(result: GateResult) -> str:
    if result.decision not in DECISIONS or not result.gate.startswith("G"):
        return "INVALID"
    if any(not getattr(result, field) for field in REQUIRED_HASHES):
        return "INVALID"
    if not result.metrics or not result.thresholds or not result.evidence_paths:
        return "INVALID"
    return result.decision
