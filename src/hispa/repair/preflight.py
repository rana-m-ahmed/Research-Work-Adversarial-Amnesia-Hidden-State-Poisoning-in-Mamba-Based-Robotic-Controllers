"""Read-only source/authority/runtime preflight, before private payload access.

This is the common front of future executors. It grants no capability to train
or evaluate: predecessor custody and sealed consumption are still separate.
"""

from __future__ import annotations

from pathlib import Path

from hispa.artifacts.records import sha256_file
from hispa.repair.protocol import (
    RepairError,
    STAGES,
    audit_approval_file,
    load_protocol,
    validate_protocol,
)


def _attest_payload(root: Path, protocol: dict) -> str:
    from hispa.governance.v5_protocol import (
        PROTOCOL_LOCK_AUDIT_RELATIVE,
        RUNTIME_MANIFEST_RELATIVE,
        _current_execution_payload_fields,
        _execution_payload_hash,
        _valid_execution_payload_inventory,
        validate_runtime_manifest,
    )

    # audit_approval_file has already proved exact source + linear governance-only
    # descendants. Normalize ONLY their commit identity to the reviewed execution
    # source, just as an approved baseline must survive its approval commit.
    # All executable package bytes, versions, drivers and GPU fields remain exact.
    fields = _current_execution_payload_fields(root)
    fields["execution_repository_commit"] = protocol["runtime"]["source_commit"]
    if not _valid_execution_payload_inventory(fields):
        raise RepairError("repair runtime inventory violates the pinned profile")
    baseline = validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)
    candidate = {
        "schema_version": "hispa-v5-execution-runtime-candidate/v1",
        "decision": "RUNTIME_EXECUTION_CANDIDATE",
        "scientific_evidence": False,
        "immutable_runtime_manifest_sha256": sha256_file(
            root / RUNTIME_MANIFEST_RELATIVE
        ),
        "protocol_lock_audit_sha256": sha256_file(root / PROTOCOL_LOCK_AUDIT_RELATIVE),
        "locked_runtime_hash": baseline["runtime_hash"],
        **fields,
    }
    actual = _execution_payload_hash(candidate)
    if actual != protocol["runtime"]["payload_hash"]:
        raise RepairError(
            "live repair execution payload differs from the reviewed baseline"
        )
    return actual


def preflight_stage(root: Path, protocol_path: Path, stage: str) -> dict:
    if stage not in STAGES:
        raise RepairError("unknown repair stage")
    # This input is the protocol declaration, never a private state/data bank.
    protocol = load_protocol(protocol_path, frozen=True)
    approval = audit_approval_file(root, protocol, stage)
    payload = _attest_payload(root, protocol)
    return {
        "decision": "REPAIR_PREFLIGHT_PASS_PREDECESSOR_CUSTODY_STILL_REQUIRED",
        "study_id": protocol["study_id"],
        "stage": stage,
        "protocol_hash": validate_protocol(protocol, frozen=True),
        "source_commit": protocol["runtime"]["source_commit"],
        "runtime_hash": payload,
        "independent_review_hash": approval["independent_review_hash"],
        "private_data_accessed": False,
        "scientific_evidence": False,
        "execution_authorized": False,
        "successor_authorized": False,
    }
