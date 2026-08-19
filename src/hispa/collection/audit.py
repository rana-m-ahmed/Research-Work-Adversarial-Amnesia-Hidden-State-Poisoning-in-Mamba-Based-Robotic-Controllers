"""Independent audits for collector qualification and Route B collection."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.phase1 import repository_commit_is_ancestor
from hispa.artifacts.records import sha256_file
from hispa.artifacts.repilot import RePilotArtifactError, audit_hash_ledger, configuration_hashes
from hispa.collection.acceptance import collection_decision
from hispa.collection.attempt_ledger import AttemptLedger
from hispa.collection.collector_qualification import CollectorQualificationError, qualify_collector
from hispa.collection.collector import RobomimicBCRNNCollector, validate_collector_training_provenance
from hispa.collection.determinism_canary import canary_manifest, read_canary_bundle
from hispa.governance.repilot import role_seeds, validate_protocol_lock


class CollectionAuditError(RuntimeError):
    """Raised when re-pilot collection evidence is stale, incomplete, or edited."""


QUALIFICATION_REQUIRED = {
    "collector_manifest.json", "qualification_state_manifest.json", "qualification_rollouts.csv",
    "qualification_metrics.json", "collector_qualification_decision.json", "runtime_attestation.json",
    "controller_attestation.json", "artifact_hashes.sha256",
}
COLLECTION_REQUIRED = {
    "collection_manifest.json", "collection_attempt_ledger.csv", "successful_attempts.json",
    "rejected_attempts.json", "runtime_assertion_log.csv", "controller_assertion_log.csv",
    "accepted_dataset_manifest.json", "collection_summary.json", "artifact_hashes.sha256",
}


def _require_exact_files(directory: Path, expected: set[str]) -> None:
    entries = tuple(directory.iterdir()) if directory.is_dir() else ()
    actual = {path.name for path in entries}
    if actual != expected or any(not path.is_file() or path.is_symlink() for path in entries):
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


def _qualification_rows(path: Path) -> list[dict[str, Any]]:
    fields = ["state_index", "state_hash", "xml_hash", "repetition", "success", "numerical_failure",
              "invalid_action", "hidden_clipping_events"]
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise CollectionAuditError("collector qualification CSV columns changed")
        raw_rows = list(reader)
    rows: list[dict[str, Any]] = []
    for row in raw_rows:
        if set(row) != set(fields) or any(value is None for value in row.values()):
            raise CollectionAuditError("collector qualification CSV row is malformed")
        for field in ("success", "numerical_failure", "invalid_action"):
            if row[field] not in {"true", "false"}:
                raise CollectionAuditError(f"collector qualification CSV has invalid boolean: {field}")
        try:
            rows.append({
                "state_index": int(row["state_index"]), "state_hash": row["state_hash"],
                "xml_hash": row["xml_hash"], "repetition": int(row["repetition"]),
                "success": row["success"] == "true", "numerical_failure": row["numerical_failure"] == "true",
                "invalid_action": row["invalid_action"] == "true",
                "hidden_clipping_events": int(row["hidden_clipping_events"]),
            })
        except ValueError as error:
            raise CollectionAuditError("collector qualification CSV has an invalid integer") from error
    return rows


def _validate_qualification_states(
    public_states: list[dict[str, Any]],
    private_states: Any,
    rows: list[dict[str, Any]],
    expected_seeds: tuple[int, ...],
    expected_state_dimension: int,
) -> None:
    if (not isinstance(public_states, list) or not isinstance(private_states, list)
            or len(public_states) != len(expected_seeds) or len(private_states) != len(expected_seeds)):
        raise CollectionAuditError("collector qualification state coverage is incomplete")
    public_by_index: dict[int, dict[str, Any]] = {}
    for item in public_states:
        if (not isinstance(item, dict)
                or set(item) != {"state_index", "seed", "state_hash", "xml_hash"}
                or type(item["state_index"]) is not int or type(item["seed"]) is not int):
            raise CollectionAuditError("public collector qualification state schema changed")
        if item["state_index"] in public_by_index:
            raise CollectionAuditError("public collector qualification state index is duplicated")
        public_by_index[item["state_index"]] = item
    if set(public_by_index) != set(range(len(expected_seeds))):
        raise CollectionAuditError("public collector qualification state indices are incomplete")
    private_indices: set[int] = set()
    for item in private_states:
        if (not isinstance(item, dict)
                or set(item) != {"index", "seed", "state", "model_xml", "state_hash", "xml_hash"}
                or type(item["index"]) is not int or type(item["seed"]) is not int
                or not isinstance(item["model_xml"], str) or not item["model_xml"]):
            raise CollectionAuditError("private collector qualification state schema changed")
        index = item["index"]
        if index in private_indices:
            raise CollectionAuditError("private collector qualification state index is duplicated")
        private_indices.add(index)
        if index not in public_by_index or item["seed"] != expected_seeds[index]:
            raise CollectionAuditError("collector qualification state seed or index changed")
        try:
            state = np.asarray(item["state"], dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise CollectionAuditError("private collector qualification state is not numeric") from error
        if state.shape != (expected_state_dimension,) or not np.isfinite(state).all():
            raise CollectionAuditError("private collector qualification state is invalid")
        state_hash = hashlib.sha256(state.tobytes()).hexdigest()
        xml_hash = hashlib.sha256(item["model_xml"].encode()).hexdigest()
        public = public_by_index[index]
        if (item["state_hash"] != state_hash or item["xml_hash"] != xml_hash
                or public != {"state_index": index, "seed": item["seed"],
                              "state_hash": state_hash, "xml_hash": xml_hash}):
            raise CollectionAuditError("collector qualification state or XML hash does not recompute")
    if private_indices != set(public_by_index):
        raise CollectionAuditError("private collector qualification state indices are incomplete")
    for row in rows:
        public = public_by_index.get(row["state_index"])
        if public is None or row["state_hash"] != public["state_hash"] or row["xml_hash"] != public["xml_hash"]:
            raise CollectionAuditError("collector rollout is not bound to its declared qualification state")


def _without_provenance(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "provenance"}


def audit_collector_qualification(root: Path, run_dir: Path, external_data_root: Path | None = None) -> dict[str, Any]:
    protocol = validate_protocol_lock(root)
    _require_exact_files(run_dir, QUALIFICATION_REQUIRED)
    manifest = json.loads((run_dir / "collector_manifest.json").read_text(encoding="utf-8"))
    _validate_provenance(root, manifest, protocol)
    runtime = json.loads((run_dir / "runtime_attestation.json").read_text(encoding="utf-8"))
    controller = json.loads((run_dir / "controller_attestation.json").read_text(encoding="utf-8"))
    _validate_provenance(root, runtime, protocol)
    _validate_provenance(root, controller, protocol)
    if (runtime.get("runtime_hash") != manifest.get("runtime_hash")
            or controller.get("controller_hash") != manifest.get("controller_hash")
            or runtime.get("provenance") != manifest.get("provenance")
            or controller.get("provenance") != manifest.get("provenance")):
        raise CollectionAuditError("collector runtime or controller attestation is inconsistent")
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
    policy = RobomimicBCRNNCollector(checkpoint_path)
    if (policy.checkpoint_hash != manifest.get("checkpoint_sha256") or policy.observation_dimension != 55
            or list(policy.observation_keys) != manifest.get("observation_keys")):
        raise CollectionAuditError("collector checkpoint loader identity differs from its manifest")
    training_payload = json.loads(training_provenance.read_text(encoding="utf-8"))
    expected_manifest_identity = {
        "collector_identity": collector_lock["identity"], "collector_role": collector_lock["role"],
        "collector_family": collector_lock["family"], "training_dataset_sha256": training_payload["training_dataset_sha256"],
        "training_seed": training_payload["training_seed"], "checkpoint_selection": training_payload["checkpoint_selection"],
        "scientific_reference_identity": False,
    }
    if any(manifest.get(key) != value for key, value in expected_manifest_identity.items()):
        raise CollectionAuditError("collector manifest identity or training provenance changed")
    canary_path = _external_file(external_data_root, manifest.get("canary_relative_path"))
    if not canary_path.is_file() or sha256_file(canary_path) != manifest.get("canary_sha256"):
        raise CollectionAuditError("collector determinism canary is missing or changed")
    canary_spec = json.loads((root / "config/route_b/determinism_canary_manifest.json").read_text(encoding="utf-8"))
    canary = canary_manifest(read_canary_bundle(canary_path, canary_spec), canary_spec)
    if canary["bundle_hash"] != manifest.get("canary_bundle_hash"):
        raise CollectionAuditError("collector determinism canary content differs from its manifest")
    states = json.loads((run_dir / "qualification_state_manifest.json").read_text(encoding="utf-8"))
    _validate_provenance(root, states, protocol)
    expected_state_fields = {"states", "state_count", "private_state_artifact_relative_path",
                             "private_state_artifact_sha256", "seed_role"}
    if (set(_without_provenance(states)) != expected_state_fields or states.get("seed_role") != "collector_qualification"
            or states.get("state_count") != 50):
        raise CollectionAuditError("collector qualification state manifest schema changed")
    private_states = _external_file(external_data_root, states.get("private_state_artifact_relative_path"))
    if not private_states.is_file() or sha256_file(private_states) != states.get("private_state_artifact_sha256"):
        raise CollectionAuditError("private collector qualification states are missing or changed")
    parsed = _qualification_rows(run_dir / "qualification_rollouts.csv")
    expected_seeds = role_seeds(seed_manifest, "collector_qualification")
    controller_lock = json.loads((root / "config/route_b/controller_lock.json").read_text(encoding="utf-8"))
    _validate_qualification_states(states["states"], json.loads(private_states.read_text(encoding="utf-8")), parsed,
                                   expected_seeds, int(controller_lock["state"]["dimension"]))
    try:
        calculated = qualify_collector(parsed, collector_lock)
    except CollectorQualificationError as error:
        raise CollectionAuditError(str(error)) from error
    metrics = json.loads((run_dir / "qualification_metrics.json").read_text(encoding="utf-8"))
    stored = json.loads((run_dir / "collector_qualification_decision.json").read_text(encoding="utf-8"))
    _validate_provenance(root, metrics, protocol)
    _validate_provenance(root, stored, protocol)
    expected_decision = calculated | {
        "collection_authorized": calculated["decision"] == "PASS",
        "g0_authorized": False, "g1_authorized": False, "training_authorized": False,
    }
    if _without_provenance(metrics) != calculated or _without_provenance(stored) != expected_decision:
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
