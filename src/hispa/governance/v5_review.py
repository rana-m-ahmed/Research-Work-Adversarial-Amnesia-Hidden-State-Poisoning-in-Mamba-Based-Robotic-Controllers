"""Fail-closed governance review for the unauthorized Route B v5 draft."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from hispa.artifacts.records import sha256_file
from hispa.collection.collector import COLLECTOR_BUNDLE_FILENAMES
from hispa.forensics.prospective import LEGACY_LOW_DIM_SHA256, ProspectiveCohortError, validate_v5_draft


class V5ReviewError(RuntimeError):
    """Raised when a purported draft intake cannot enter independent review."""


REVIEW_RECORD = "protocol/v5.0-draft/INDEPENDENT_REVIEW_DECISION_RECORD.md"
REVIEW_FINDINGS = (
    "v4 FAIL remains immutable",
    "Candidate cohort is not v4 substitution",
    "Root cause directly evidenced",
    "Hybrid and loss reconstruction complete",
    "Training substrate fixed before training",
    "Fresh qualification namespace excludes v4",
    "No evaluator clipping or post-result tuning",
    "Contract values are complete and internally consistent",
    "All authorization fields remain false before lock",
)


def review_disposition(root: Path) -> dict[str, Any]:
    """Parse the human review record without treating a return as an approval.

    A completed ``RETURN_FOR_REVISION`` is useful governance evidence: it
    explicitly closes the ambiguity around the next allowed work.  It is still
    not a prospective protocol lock and cannot change any authorization.
    """
    try:
        text = (root / REVIEW_RECORD).read_text(encoding="utf-8")
    except OSError as error:
        raise V5ReviewError("independent review record is unreadable") from error

    def field(name: str) -> str:
        match = re.search(rf"^{re.escape(name)}:\s*`([^`]+)`", text, flags=re.MULTILINE)
        if not match:
            raise V5ReviewError(f"independent review record has no valid {name}")
        return match.group(1).strip()

    status = field("Status")
    reviewer = field("Independent reviewer")
    reviewed_utc = field("Review date (UTC)")
    decision = field("Decision")
    if status != decision or decision not in {"RETURN_FOR_REVISION", "REJECT", "APPROVE_FOR_PROSPECTIVE_LOCK"}:
        raise V5ReviewError("independent review status and decision are inconsistent")
    if reviewer in {"", "NOT ASSIGNED"}:
        raise V5ReviewError("independent review has no named reviewer")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", reviewed_utc):
        raise V5ReviewError("independent review UTC timestamp must be ISO-8601 with Z")
    findings: dict[str, str] = {}
    for criterion in REVIEW_FINDINGS:
        match = re.search(rf"^\|\s*{re.escape(criterion)}\s*\|\s*([^|]+?)\s*\|", text, flags=re.MULTILINE)
        if not match:
            raise V5ReviewError(f"independent review finding is missing: {criterion}")
        finding = match.group(1).strip()
        if finding not in {"VERIFIED", "BLOCKED"}:
            raise V5ReviewError(f"independent review finding is not resolved to VERIFIED or BLOCKED: {criterion}")
        findings[criterion] = finding
    if decision == "RETURN_FOR_REVISION" and not any(value == "BLOCKED" for value in findings.values()):
        raise V5ReviewError("return-for-revision record has no recorded blocker")
    if decision == "APPROVE_FOR_PROSPECTIVE_LOCK":
        if any(value != "VERIFIED" for value in findings.values()):
            raise V5ReviewError("approval contains a blocked review criterion")
    return {
        "decision": decision,
        "reviewer": reviewer,
        "reviewed_utc": reviewed_utc,
        "findings": findings,
        "review_record_sha256": sha256_file(root / REVIEW_RECORD),
    }


def _require_hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise V5ReviewError(f"candidate intake {field} is not a SHA-256")
    return value


def validate_candidate_intake(payload: Any) -> dict[str, Any]:
    """Validate a candidate record without mistaking it for protocol approval."""
    if not isinstance(payload, dict):
        raise V5ReviewError("candidate intake is not a JSON object")
    required = {
        "schema_version", "decision", "status", "scientific_evidence", "synthetic_fixture", "cohort_id",
        "repository_commit", "input_hashes", "v5_draft_hashes", "historical_v4_substitution_prohibited",
        "eligible_for_historical_forensics", "eligible_for_v5_training", "eligible_for_v5_qualification",
        "collection_authorized", "g0_authorized", "required_human_actions",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise V5ReviewError(f"candidate intake is missing required fields: {missing}")
    if (payload["schema_version"] != "route-b-prospective-cohort-intake/v1"
            or payload["decision"] != "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED"
            or payload["status"] != "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED"):
        raise V5ReviewError("candidate intake has the wrong draft decision or schema")
    false_flags = (
        "scientific_evidence", "synthetic_fixture", "eligible_for_historical_forensics",
        "eligible_for_v5_training", "eligible_for_v5_qualification", "collection_authorized", "g0_authorized",
    )
    if payload["historical_v4_substitution_prohibited"] is not True or any(payload[field] is not False for field in false_flags):
        raise V5ReviewError("candidate intake is not fail-closed")
    if not isinstance(payload["cohort_id"], str) or not payload["cohort_id"].startswith("candidate-"):
        raise V5ReviewError("candidate intake cohort ID is malformed")
    if not isinstance(payload["repository_commit"], str) or len(payload["repository_commit"]) != 40:
        raise V5ReviewError("candidate intake repository commit is malformed")
    hashes = payload["input_hashes"]
    if not isinstance(hashes, dict) or not isinstance(hashes.get("collector_bundle"), dict):
        raise V5ReviewError("candidate intake input hashes are incomplete")
    if set(hashes["collector_bundle"]) != set(COLLECTOR_BUNDLE_FILENAMES):
        raise V5ReviewError("candidate intake collector bundle hash record is incomplete or has unknown files")
    for name, value in hashes["collector_bundle"].items():
        _require_hash(value, f"collector bundle {name}")
    for field in ("bootstrap_training_manifest", "collector_training_derived_hdf5", "legacy_low_dim_hdf5"):
        _require_hash(hashes.get(field), field)
    if hashes["legacy_low_dim_hdf5"] != LEGACY_LOW_DIM_SHA256:
        raise V5ReviewError("candidate intake legacy low-dimensional dataset identity differs from the locked source")
    draft_hashes = payload["v5_draft_hashes"]
    if not isinstance(draft_hashes, dict) or not draft_hashes:
        raise V5ReviewError("candidate intake v5 draft hash record is missing")
    for name, value in draft_hashes.items():
        _require_hash(value, f"v5 draft {name}")
    return payload


def assess_lock_readiness(root: Path, intake_json: Path) -> dict[str, Any]:
    """Report review readiness without conflating review with authorization.

    A human-approved review permits only the pinned-runtime capture and the
    separate lock audit.  ``audit_lock`` still validates F05 and the captured
    runtime before any protocol-lock transition can be made.
    """
    try:
        payload = json.loads(intake_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5ReviewError("cannot read prospective cohort intake JSON") from error
    validate_candidate_intake(payload)
    try:
        active_draft_hashes = validate_v5_draft(root)
    except ProspectiveCohortError as error:
        raise V5ReviewError(str(error)) from error
    disposition = review_disposition(root)
    approved = disposition["decision"] == "APPROVE_FOR_PROSPECTIVE_LOCK"
    prerequisite_status = "COMPLETE_BY_APPROVED_REVIEW" if approved else "BLOCKED"
    return {
        "schema_version": "route-b-v5-review-readiness/v1",
        "decision": "REVIEW_APPROVED_PENDING_RUNTIME_CAPTURE" if approved else "NOT_READY_FOR_LOCK",
        "status": "REVIEW_APPROVED_UNAUTHORIZED" if approved else "DRAFT_UNAUTHORIZED",
        "scientific_evidence": False,
        "candidate_cohort_id": payload["cohort_id"],
        "candidate_intake_sha256": sha256_file(intake_json),
        "candidate_intake_repository_commit": payload["repository_commit"],
        "candidate_intake_draft_hashes": payload["v5_draft_hashes"],
        "active_review_package_hashes": active_draft_hashes,
        "review_gates": {
            "candidate_input_provenance": "COMPLETE",
            "historical_v4_substitution_prevented": "COMPLETE",
            "exact_checkpoint_F01": "COMPLETE",
            "simulator_first_divergence_F02": "COMPLETE",
            "root_cause_adjudication": prerequisite_status,
            "hybrid_and_loss_reconstruction": prerequisite_status,
            "collector_selection": prerequisite_status,
            "training_substrate_decision": prerequisite_status,
            "fresh_qualification_namespace": prerequisite_status,
            "independent_review_signoff": "COMPLETE_APPROVED" if approved else "COMPLETE_RETURN_FOR_REVISION",
            "prospective_protocol_lock": "PENDING_RUNTIME_CAPTURE_AND_AUDIT" if approved else "BLOCKED",
        },
        "authorization": {
            "collector_training_authorized": False,
            "collector_qualification_authorized": False,
            "collection_authorized": False,
            "g0_authorized": False,
            "training_authorized": False,
            "test_access_authorized": False,
        },
        "review_disposition": disposition,
        "next_permitted_action": (
            "capture_prospective_runtime_then_audit_protocol_lock"
            if approved else "execute_candidate_F03_then_causal_F04_and_revised_F05"
        ),
    }
