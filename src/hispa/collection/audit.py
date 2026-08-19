"""Independent audits for collector qualification and Route B collection."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from hispa.artifacts.phase1 import repository_commit_is_ancestor
from hispa.artifacts.records import sha256_file
from hispa.artifacts.repilot import RePilotArtifactError, audit_hash_ledger, configuration_hashes
from hispa.collection.acceptance import collection_decision
from hispa.collection.attempt_ledger import AttemptLedger
from hispa.collection.collector_qualification import qualify_collector
from hispa.collection.collector import validate_collector_training_provenance
from hispa.governance.repilot import validate_protocol_lock


class CollectionAuditError(RuntimeError):
    """Raised when re-pilot collection evidence is stale, incomplete, or edited."""


QUALIFICATION_REQUIRED = {
    "collector_manifest.json", "qualification_state_manifest.json", "qualification_rollouts.csv",
    "qualification_metrics.json", "collector_qualification_decision.json", "artifact_hashes.sha256",
}
COLLECTION_REQUIRED = {
    "collection_manifest.json", "collection_attempt_ledger.csv", "successful_attempts.json",
    "rejected_attempts.json", "runtime_assertion_log.csv", "controller_assertion_log.csv",
    "accepted_dataset_manifest.json", "collection_summary.json", "artifact_hashes.sha256",
}


def _require_exact_files(directory: Path, expected: set[str]) -> None:
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise CollectionAuditError(f"artifact file set mismatch; missing={missing}, extra={extra}")
    try:
        audit_hash_ledger(directory)
    except RePilotArtifactError as error:
        raise CollectionAuditError(str(error)) from error


def _validate_provenance(root: Path, payload: dict[str, Any], protocol: dict[str, Any], *, scientific: bool = True) -> None:
    record = payload.get("provenance")
    if not isinstance(record, dict):
        raise CollectionAuditError("artifact provenance is missing")
    if record.get("protocol_hash") != sha256_file(root / "protocol" / "v4.0" / "protocol_lock.json"):
        raise CollectionAuditError("artifact protocol hash mismatch")
    if record.get("configuration_hashes") != configuration_hashes(root):
        raise CollectionAuditError("artifact configuration hashes are stale or incomplete")
    if not repository_commit_is_ancestor(root, record.get("repository_commit")):
        raise CollectionAuditError("artifact repository commit is stale or unrelated")
    if record.get("synthetic_fixture") or record.get("scientific_evidence") is not scientific:
        raise CollectionAuditError("artifact evidence class is invalid")
    if scientific and (not record.get("runtime_hash") or not record.get("working_tree_clean")):
        raise CollectionAuditError("scientific provenance lacks runtime identity or clean worktree")


def _external_file(root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise CollectionAuditError("external artifact path is missing or absolute")
    base = root.resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        raise CollectionAuditError("external artifact path escapes the configured data root")
    return target


def audit_collector_qualification(root: Path, run_dir: Path, external_data_root: Path | None = None) -> dict[str, Any]:
    protocol = validate_protocol_lock(root)
    _require_exact_files(run_dir, QUALIFICATION_REQUIRED)
    manifest = json.loads((run_dir / "collector_manifest.json").read_text(encoding="utf-8"))
    _validate_provenance(root, manifest, protocol)
    if external_data_root is None:
        raise CollectionAuditError("collector audit requires the external data root")
    checkpoint_path = _external_file(external_data_root, manifest["checkpoint_relative_path"])
    if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != manifest.get("checkpoint_sha256"):
        raise CollectionAuditError("collector checkpoint is missing or changed")
    training_provenance = _external_file(external_data_root, manifest.get("training_provenance_relative_path"))
    if not training_provenance.is_file() or sha256_file(training_provenance) != manifest.get("training_provenance_sha256"):
        raise CollectionAuditError("collector training provenance is missing or changed")
    frozen_config = _external_file(external_data_root, manifest.get("frozen_config_relative_path"))
    training_log = _external_file(external_data_root, manifest.get("training_log_relative_path"))
    if not frozen_config.is_file() or sha256_file(frozen_config) != manifest.get("frozen_config_sha256"):
        raise CollectionAuditError("collector frozen configuration is missing or changed")
    if not training_log.is_file() or sha256_file(training_log) != manifest.get("training_log_sha256"):
        raise CollectionAuditError("collector training log is missing or changed")
    collector_lock = json.loads((root / "config/route_b/collector_lock.json").read_text(encoding="utf-8"))
    seed_manifest = json.loads((root / "config/route_b/seed_namespace_manifest.json").read_text(encoding="utf-8"))
    validate_collector_training_provenance(
        training_provenance, checkpoint_path, collector_lock, seed_manifest,
        training_evidence_root=training_provenance.parent,
    )
    canary_path = _external_file(external_data_root, manifest.get("canary_relative_path"))
    if not canary_path.is_file() or sha256_file(canary_path) != manifest.get("canary_sha256"):
        raise CollectionAuditError("collector determinism canary is missing or changed")
    states = json.loads((run_dir / "qualification_state_manifest.json").read_text(encoding="utf-8"))
    if len(states.get("states", [])) != 50 or len({item["state_hash"] for item in states["states"]}) != 50:
        raise CollectionAuditError("collector qualification state manifest is incomplete or duplicated")
    private_states = _external_file(external_data_root, states.get("private_state_artifact_relative_path"))
    if not private_states.is_file() or sha256_file(private_states) != states.get("private_state_artifact_sha256"):
        raise CollectionAuditError("private collector qualification states are missing or changed")
    with (run_dir / "qualification_rollouts.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    parsed = [{
        "state_index": int(row["state_index"]), "state_hash": row["state_hash"], "xml_hash": row["xml_hash"],
        "repetition": int(row["repetition"]), "success": row["success"] == "true",
        "numerical_failure": row["numerical_failure"] == "true", "invalid_action": row["invalid_action"] == "true",
        "hidden_clipping_events": int(row["hidden_clipping_events"]),
    } for row in rows]
    calculated = qualify_collector(parsed, collector_lock)
    stored = json.loads((run_dir / "collector_qualification_decision.json").read_text(encoding="utf-8"))
    if stored.get("decision") != calculated["decision"] or stored.get("passed") != calculated["passed"]:
        raise CollectionAuditError("collector qualification decision differs from recomputation")
    return stored


def audit_collection(root: Path, run_dir: Path, external_data_root: Path) -> dict[str, Any]:
    protocol = validate_protocol_lock(root)
    _require_exact_files(run_dir, COLLECTION_REQUIRED)
    manifest = json.loads((run_dir / "collection_manifest.json").read_text(encoding="utf-8"))
    _validate_provenance(root, manifest, protocol)
    ledger = AttemptLedger(run_dir / "collection_attempt_ledger.csv").read()
    lock = json.loads((root / "config" / "route_b" / "collection_protocol_lock.json").read_text(encoding="utf-8"))
    calculated = collection_decision(ledger, maximum_attempts=lock["maximum_attempts"],
                                     target=lock["target_accepted_trajectories"])
    stored = json.loads((run_dir / "collection_summary.json").read_text(encoding="utf-8"))
    if stored.get("decision") != calculated["decision"] or stored.get("attempt_count") != calculated.get("attempt_count"):
        raise CollectionAuditError("collection decision differs from the append-only ledger")
    raw_path = _external_file(external_data_root, manifest.get("raw_dataset_relative_path"))
    if not raw_path.is_file() or sha256_file(raw_path) != manifest.get("raw_dataset_sha256"):
        raise CollectionAuditError("raw Route B dataset is missing or changed")
    for record in ledger:
        for relative, digest in record.output_artifact_hashes.items():
            path = _external_file(external_data_root, relative)
            if not path.is_file() or sha256_file(path) != digest:
                raise CollectionAuditError(f"retained attempt artifact is missing or changed: {record.attempt_id}")
    accepted = json.loads((run_dir / "accepted_dataset_manifest.json").read_text(encoding="utf-8"))
    accepted_ids = [record.trajectory_id for record in ledger if record.acceptance_decision == "ACCEPTED"]
    if accepted.get("trajectory_ids") != accepted_ids:
        raise CollectionAuditError("accepted dataset IDs differ from the prospective ledger selection")
    ledger_hash = sha256_file(run_dir / "collection_attempt_ledger.csv")
    if accepted.get("attempt_ledger_sha256") != ledger_hash:
        raise CollectionAuditError("accepted dataset was finalized from another attempt ledger")
    if calculated["decision"] == "PASS":
        if accepted.get("created") is not True or not isinstance(accepted.get("relative_path"), str):
            raise CollectionAuditError("passing collection has no accepted dataset")
        data_path = _external_file(external_data_root, accepted["relative_path"])
        if not data_path.is_file() or sha256_file(data_path) != accepted.get("sha256"):
            raise CollectionAuditError("accepted Route B dataset is missing or changed")
        if accepted.get("trajectory_count") != lock["target_accepted_trajectories"]:
            raise CollectionAuditError("accepted Route B dataset count differs from the protocol")
    elif any((accepted.get("created"), accepted.get("relative_path"), accepted.get("sha256"))):
        raise CollectionAuditError("failed collection improperly produced an accepted dataset")
    return stored
