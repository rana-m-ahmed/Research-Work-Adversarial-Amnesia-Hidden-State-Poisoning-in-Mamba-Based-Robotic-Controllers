"""Fail-closed intake for a new, still-unauthorized forensic cohort.

This module deliberately does not make a new collector interchangeable with the
immutable v4 collector.  It only preserves and validates the inputs that a
future independently reviewed protocol may choose to lock.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.collection.collector import COLLECTOR_BUNDLE_FILENAMES, validate_collector_training_provenance
from hispa.forensics.firewall import ForensicError, assert_authorization_fail_closed
from hispa.forensics.inventory import EXPECTED_BUNDLE_HASHES
from hispa.governance.repilot import load_locked_json


class ProspectiveCohortError(ForensicError):
    """Raised when a draft cohort would weaken provenance or isolation."""


V5_DRAFT_DIRECTORY = Path("protocol/v5.0-draft")
V5_DRAFT_FILES = (
    "HiSPA_Route_B_RePilot_Protocol_v5.0_DRAFT.md",
    "authorization_state_draft.json",
    "collector_architecture_draft.json",
    "training_contract_draft.json",
    "inference_contract_draft.json",
    "telemetry_contract_draft.json",
    "qualification_contract_draft.json",
    "seed_namespace_draft.json",
    "prospective_cohort_intake_contract_draft.json",
    "review_readiness_contract_draft.json",
    "CANDIDATE_COHORT_REVIEW_RECORD.md",
    "INDEPENDENT_REVIEW_DECISION_RECORD.md",
    "independent_review_checklist.md",
)
LEGACY_LOW_DIM_SHA256 = "18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74"


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _exact_regular_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.is_symlink():
        raise ProspectiveCohortError(f"{label} must be a regular file")
    return path.resolve(strict=True)


def collector_bundle_hashes(bundle: Path) -> dict[str, str]:
    """Return a new bundle's hash identity without treating it as v4 evidence."""
    if not bundle.is_dir() or bundle.is_symlink():
        raise ProspectiveCohortError("prospective collector bundle must be an extracted directory")
    entries = tuple(bundle.iterdir())
    names = {item.name for item in entries}
    expected = set(COLLECTOR_BUNDLE_FILENAMES)
    if names != expected or any(not item.is_file() or item.is_symlink() for item in entries):
        raise ProspectiveCohortError(
            f"prospective collector bundle must contain exactly four regular files; "
            f"missing={sorted(expected - names)}, extra={sorted(names - expected)}"
        )
    return {name: sha256_file(bundle / name) for name in sorted(expected)}


def assert_not_historical_bundle(hashes: dict[str, str]) -> None:
    """Ensure a historical v4 bundle is sent to F00, never to this intake."""
    if hashes == EXPECTED_BUNDLE_HASHES:
        raise ProspectiveCohortError(
            "the immutable v4 collector bundle belongs to the historical F00-F05 forensic path, not v5 draft intake"
        )


def validate_v5_draft(root: Path) -> dict[str, str]:
    """Require every tracked v5 component to remain a draft with no authority."""
    directory = root / V5_DRAFT_DIRECTORY
    hashes: dict[str, str] = {}
    for name in V5_DRAFT_FILES:
        path = directory / name
        if not path.is_file():
            raise ProspectiveCohortError(f"missing v5 draft component: {path.relative_to(root)}")
        hashes[name] = sha256_file(path)
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProspectiveCohortError(f"invalid v5 draft JSON: {path.name}") from error
        if not isinstance(payload, dict) or payload.get("status") != "DRAFT_UNAUTHORIZED":
            raise ProspectiveCohortError(f"v5 draft JSON is not explicitly unauthorized: {path.name}")
        if payload.get("approved") is True or payload.get("protocol_locked") is True:
            raise ProspectiveCohortError(f"v5 draft component is prematurely approved or locked: {path.name}")
        if any(value is True for key, value in payload.items() if key.endswith("_authorized")):
            raise ProspectiveCohortError(f"v5 draft component enables an authorization: {path.name}")
    readiness = json.loads((directory / "review_readiness_contract_draft.json").read_text(encoding="utf-8"))
    required_readiness = (
        "candidate_input_provenance_required", "historical_v4_substitution_prohibited",
        "root_cause_adjudication_required", "hybrid_and_loss_reconstruction_required",
        "collector_selection_required", "training_substrate_decision_required",
        "fresh_qualification_namespace_required", "independent_review_signoff_required",
        "prospective_protocol_lock_required",
    )
    if (readiness.get("lock_readiness_decision") != "NOT_READY_FOR_LOCK"
            or any(readiness.get(field) is not True for field in required_readiness)):
        raise ProspectiveCohortError("v5 review-readiness draft weakens a required lock prerequisite")
    return hashes


def _load_bootstrap_manifest(path: Path, derived_hash: str, collector_lock: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProspectiveCohortError("bootstrap training manifest is not valid JSON") from error
    required = {
        "purpose", "scientific_evidence", "raw_dataset_sha256", "derived_training_dataset_sha256",
        "training_split", "machine_generated_observation_keys", "recipe_manifest",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ProspectiveCohortError("bootstrap training manifest lacks required provenance fields")
    if (payload["purpose"] != "bootstrap_collector_training_only" or payload["scientific_evidence"] is not False
            or payload["raw_dataset_sha256"] != collector_lock["legacy_training_dataset_sha256"]
            or payload["derived_training_dataset_sha256"] != derived_hash):
        raise ProspectiveCohortError("bootstrap training manifest does not bind this derived HDF5 to the locked raw corpus")
    keys = payload["machine_generated_observation_keys"]
    if not isinstance(keys, list) or not keys or any(not isinstance(key, str) for key in keys) or len(keys) != len(set(keys)):
        raise ProspectiveCohortError("bootstrap manifest observation keys are absent, malformed, or duplicated")
    return payload


def _repository_commit(root: Path) -> str:
    command = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    if command.returncode or len(command.stdout.strip()) != 40:
        raise ProspectiveCohortError("cannot determine repository commit for prospective cohort intake")
    return command.stdout.strip()


def intake(
    root: Path,
    collector_bundle: Path,
    derived_hdf5: Path,
    bootstrap_manifest: Path,
    legacy_hdf5: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Validate and record a new cohort without approving any future activity."""
    root = root.resolve()
    assert_authorization_fail_closed(root)
    if _inside(output_directory, root):
        raise ProspectiveCohortError("prospective cohort intake output must stay outside the repository and Git")
    if output_directory.exists():
        raise ProspectiveCohortError(f"refusing to overwrite prospective cohort intake output: {output_directory}")
    derived_hdf5 = _exact_regular_file(derived_hdf5, "derived HDF5")
    bootstrap_manifest = _exact_regular_file(bootstrap_manifest, "bootstrap training manifest")
    legacy_hdf5 = _exact_regular_file(legacy_hdf5, "legacy HDF5")
    if sha256_file(legacy_hdf5) != LEGACY_LOW_DIM_SHA256:
        raise ProspectiveCohortError("legacy HDF5 does not match the locked low-dimensional source identity")
    hashes = collector_bundle_hashes(collector_bundle)
    assert_not_historical_bundle(hashes)
    collector_lock = load_locked_json(root, "collector_lock.json")
    seed_manifest = load_locked_json(root, "seed_namespace_manifest.json")
    provenance = validate_collector_training_provenance(
        collector_bundle / "collector_training_provenance.json",
        collector_bundle / "collector_policy.pth",
        collector_lock,
        seed_manifest,
        training_evidence_root=collector_bundle,
    )
    derived_hash = sha256_file(derived_hdf5)
    bootstrap = _load_bootstrap_manifest(bootstrap_manifest, derived_hash, collector_lock)
    v5_hashes = validate_v5_draft(root)
    input_hashes = {
        "collector_bundle": hashes,
        "collector_training_derived_hdf5": derived_hash,
        "bootstrap_training_manifest": sha256_file(bootstrap_manifest),
        "legacy_low_dim_hdf5": sha256_file(legacy_hdf5),
    }
    cohort_id = "candidate-" + canonical_json_hash(input_hashes)[:20]
    output_directory.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": "route-b-prospective-cohort-intake/v1",
        "decision": "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED",
        "status": "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED",
        "scientific_evidence": False,
        "synthetic_fixture": False,
        "cohort_id": cohort_id,
        "repository_commit": _repository_commit(root),
        "input_hashes": input_hashes,
        "v5_draft_hashes": v5_hashes,
        "collector_training_provenance": {
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "frozen_config_sha256": provenance["frozen_config_sha256"],
            "training_log_sha256": provenance["training_log_sha256"],
            "selected_epoch": provenance["selected_epoch"],
            "selected_trajectory_validation_loss": provenance["selected_trajectory_validation_loss"],
        },
        "bootstrap_dataset_binding": {
            "raw_dataset_sha256": bootstrap["raw_dataset_sha256"],
            "derived_training_dataset_sha256": bootstrap["derived_training_dataset_sha256"],
            "machine_generated_observation_keys": bootstrap["machine_generated_observation_keys"],
        },
        "historical_v4_substitution_prohibited": True,
        "eligible_for_historical_forensics": False,
        "eligible_for_v5_training": False,
        "eligible_for_v5_qualification": False,
        "collection_authorized": False,
        "g0_authorized": False,
        "required_human_actions": [
            "independent review of a completed root-cause adjudication",
            "complete and approve a separate v5 protocol lock before any training",
            "generate a fresh qualification namespace that excludes every v4 state and identifier",
        ],
    }
    atomic_json_write(output_directory / "prospective_cohort_intake.json", result)
    return {"decision": result["decision"], "status": result["status"], "scientific_evidence": False, "cohort_id": cohort_id,
            "output_directory": str(output_directory.resolve())}
