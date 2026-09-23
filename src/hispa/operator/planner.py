"""Fail-closed next-stage planning from reviewed V5 repository state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hispa.governance.v5_protocol import (
    validate_execution_attestation,
    validate_v5_authorization,
)
from hispa.governance.v5_release import (
    RELEASE_CERTIFICATION_ATTESTATION_RELATIVE,
    validate_release_certification_attestation,
)
from hispa.operator.registry import (
    StageSpec,
    load_stage_registry,
    stage_authorization_problems,
)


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
    release_attestation = root / RELEASE_CERTIFICATION_ATTESTATION_RELATIVE
    attestation = root / "governance/v5/execution_runtime_attestation.json"

    # The reviewed V5 execution guide requires the live no-science storage gate
    # and exact two-file C1 input Dataset receipt before source freeze/release
    # certification. Do not let the operator planner skip that pre-release gate.
    try:
        from hispa.governance.v5_inputs import validate_c1_input_dataset_receipt

        validate_c1_input_dataset_receipt(root)
    except Exception as error:
        return {
            "decision": "PRE_RELEASE_STORAGE_REQUIRED",
            "scientific_evidence": False,
            "stage": "pre-release-storage",
            "reason": (
                "the reviewed immutable C1 input Dataset receipt is absent or invalid; "
                "run the no-science Kaggle storage canary/provisioning gate, confirm "
                "Dataset privacy, commit the exact receipt, then rerun the final "
                "portable audit before source freeze"
            ),
            "detail": f"{type(error).__name__}: {error}",
        }

    if not release_attestation.is_file():
        return {
            "decision": "RELEASE_CERTIFICATION_REQUIRED",
            "scientific_evidence": False,
            "stage": "release-certification",
            "reason": "approved no-science release certification is absent",
        }
    try:
        validate_release_certification_attestation(root, require_committed=True)
    except Exception as error:
        raise OperatorPlanError(
            f"release-certification attestation is malformed or stale: {type(error).__name__}: {error}"
        ) from error
    if not attestation.is_file():
        return {
            "decision": "C0_REQUIRED",
            "scientific_evidence": False,
            "stage": "c0",
            "reason": "approved execution-runtime attestation is absent",
            "operator_substate": "C0_A_OR_B_REQUIRES_EXTERNAL_CANDIDATE_STATE",
        }
    try:
        validate_execution_attestation(root)
    except Exception as error:
        raise OperatorPlanError(
            f"execution-runtime attestation is malformed or stale: {type(error).__name__}: {error}"
        ) from error

    if state.get("test_access_authorized") is True:
        raise OperatorPlanError(
            "mechanism pilot cannot operate with locked-test access enabled"
        )

    # Runnability is defined by the exact governance boundary, not by simply
    # looking at the registry successor. G0B -> G1 has an intermediate G0
    # authorization state, so successor-key inference is not scientifically safe.
    runnable: list[str] = []
    for stage, spec in registry.items():
        if stage == "c0" or spec.authorization_key is None:
            continue
        if not stage_authorization_problems(root, stage):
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
    missing_required = [
        path for path in spec.required_files if not (root / path).is_file()
    ]
    if missing_required:
        return {
            "decision": "INVALID_PREREQUISITE",
            "scientific_evidence": False,
            "stage": stage,
            "reason": "authorized stage is missing required reviewed artifacts",
            "missing_required_files": missing_required,
        }
    if stage == "c1":
        try:
            from hispa.governance.v5_inputs import validate_c1_input_dataset_receipt

            validate_c1_input_dataset_receipt(root)
        except Exception as error:
            return {
                "decision": "INVALID_PREREQUISITE",
                "scientific_evidence": False,
                "stage": stage,
                "reason": "C1 input Dataset receipt is malformed or does not bind the locked two-file substrate",
                "detail": f"{type(error).__name__}: {error}",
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
        "qa_command": f"python -m hispa.cli.qa_v5 --stage {stage}",
    }
