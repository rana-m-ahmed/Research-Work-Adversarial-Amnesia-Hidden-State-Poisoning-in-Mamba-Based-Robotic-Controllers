"""Fail-closed governance review for the unauthorized Route B v5 draft."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hispa.artifacts.records import sha256_file
from hispa.collection.collector import COLLECTOR_BUNDLE_FILENAMES
from hispa.forensics.prospective import LEGACY_LOW_DIM_SHA256, ProspectiveCohortError, validate_v5_draft


class V5ReviewError(RuntimeError):
    """Raised when a purported draft intake cannot enter independent review."""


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
    """Return the only valid current result: not ready to lock or authorize v5."""
    try:
        payload = json.loads(intake_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5ReviewError("cannot read prospective cohort intake JSON") from error
    validate_candidate_intake(payload)
    try:
        active_draft_hashes = validate_v5_draft(root)
    except ProspectiveCohortError as error:
        raise V5ReviewError(str(error)) from error
    return {
        "schema_version": "route-b-v5-review-readiness/v1",
        "decision": "NOT_READY_FOR_LOCK",
        "status": "DRAFT_UNAUTHORIZED",
        "scientific_evidence": False,
        "candidate_cohort_id": payload["cohort_id"],
        "candidate_intake_sha256": sha256_file(intake_json),
        "candidate_intake_repository_commit": payload["repository_commit"],
        "candidate_intake_draft_hashes": payload["v5_draft_hashes"],
        "active_review_package_hashes": active_draft_hashes,
        "review_gates": {
            "candidate_input_provenance": "COMPLETE",
            "historical_v4_substitution_prevented": "COMPLETE",
            "root_cause_adjudication": "BLOCKED",
            "hybrid_and_loss_reconstruction": "BLOCKED",
            "collector_selection": "BLOCKED",
            "training_substrate_decision": "BLOCKED",
            "fresh_qualification_namespace": "BLOCKED",
            "independent_review_signoff": "BLOCKED",
            "prospective_protocol_lock": "BLOCKED",
        },
        "authorization": {
            "collector_training_authorized": False,
            "collector_qualification_authorized": False,
            "collection_authorized": False,
            "g0_authorized": False,
            "training_authorized": False,
            "test_access_authorized": False,
        },
        "next_permitted_action": "independent_review_of_unauthorized_v5_draft",
    }
