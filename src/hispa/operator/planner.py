"""Fail-closed next-stage planning from reviewed V5 repository state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.operator.registry import StageSpec, load_stage_registry


class OperatorPlanError(RuntimeError):
    """Raised when the repository exposes an ambiguous or unsafe next action."""


def _existing_public_runs(root: Path, spec: StageSpec) -> tuple[str, ...]:
    """Return already-produced public run IDs for a stage awaiting governance review."""
    if spec.custody_stage is None:
        return ()
    runs = root / "evidence" / "v5" / spec.custody_stage / "runs"
    if not runs.is_dir():
        return ()
    found: list[str] = []
    for directory in sorted(runs.iterdir()):
        if (
            directory.is_dir()
            and not directory.is_symlink()
            and any(
                path.is_file() and path.name.endswith("_decision.json")
                for path in directory.iterdir()
            )
        ):
            found.append(directory.name)
    return tuple(found)


def plan_next_stage(root: Path) -> dict[str, Any]:
    root = root.resolve()
    registry = load_stage_registry(root)
    state = validate_v5_authorization(root)
    attestation = root / "governance/v5/execution_runtime_attestation.json"

    if not attestation.is_file():
        return {
            "decision": "C0_REQUIRED",
            "scientific_evidence": False,
            "stage": "c0",
            "reason": "approved execution-runtime attestation is absent",
            "operator_substate": "C0_A_OR_B_REQUIRES_EXTERNAL_CANDIDATE_STATE",
        }

    authorized = [
        stage
        for stage, spec in registry.items()
        if spec.authorization_key is not None
        and state.get(spec.authorization_key) is True
    ]
    if state.get("test_access_authorized") is True:
        raise OperatorPlanError(
            "mechanism pilot cannot operate with locked-test access enabled"
        )

    # Authorization flags are cumulative. The legally runnable stage is the
    # latest authorized stage whose successor is not yet authorized.
    runnable: list[str] = []
    for stage in authorized:
        spec = registry[stage]
        successor = spec.successor
        if successor is None:
            runnable.append(stage)
            continue
        successor_spec = registry[successor]
        successor_key = successor_spec.authorization_key
        if successor_key is None or state.get(successor_key) is not True:
            runnable.append(stage)
    if len(runnable) != 1:
        raise OperatorPlanError(
            "authorization state does not identify exactly one runnable V5 stage"
        )
    stage = runnable[0]
    spec = registry[stage]
    existing = _existing_public_runs(root, spec)
    if existing:
        return {
            "decision": "AWAITING_REVIEW",
            "scientific_evidence": False,
            "stage": stage,
            "run_ids": list(existing),
            "reason": "authorized stage already has public run evidence; do not rerun before custody audit and governance review",
        }
    if not spec.implemented or not (root / spec.notebook).is_file():
        return {
            "decision": "INVALID_NOT_IMPLEMENTED",
            "scientific_evidence": False,
            "stage": stage,
            "reason": "authorized stage has no release-ready dedicated V5 workflow",
        }
    return {
        "decision": "READY",
        "scientific_evidence": False,
        "stage": stage,
        "display_name": spec.display_name,
        "cli": spec.cli,
        "notebook": spec.notebook,
        "authorization_key": spec.authorization_key,
    }
