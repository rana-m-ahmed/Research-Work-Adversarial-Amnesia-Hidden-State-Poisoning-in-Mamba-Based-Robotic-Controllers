"""Prospective v5 lock audit and explicit authorization transitions."""
from __future__ import annotations

import json
import hashlib
import importlib.metadata
import platform
import subprocess
import sys
import datetime as dt
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.forensics.firewall import ForensicError, audit_hash_ledger
from hispa.forensics.prospective import validate_v5_draft
from hispa.governance.v5_review import review_disposition


AUTHORIZATION_RELATIVE = Path("config/route_b/v5_authorization_state.json")
PINNED_RUNTIME = {
    "robosuite_commit": "51cc01785bab80ffeed20da15e67d7dd4140e76a",
    "robomimic_commit": "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9",
    "mujoco_version": "3.2.3",
}


class V5ProtocolError(RuntimeError):
    pass


def _clean_commit(root: Path) -> str:
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root,
                            text=True, capture_output=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    if status.returncode or commit.returncode or status.stdout.strip() or len(commit.stdout.strip()) != 40:
        raise V5ProtocolError("v5 governance transition requires a clean committed repository")
    return commit.stdout.strip()


def _json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5ProtocolError(f"{label} is missing or malformed") from error
    if not isinstance(value, dict):
        raise V5ProtocolError(f"{label} is not an object")
    return value


def _adjudication(f05_run: Path) -> dict[str, Any]:
    try:
        audit_hash_ledger(f05_run)
    except ForensicError as error:
        raise V5ProtocolError(str(error)) from error
    manifest = _json(f05_run / "manifest.json", "F05 manifest")
    decision = _json(
        f05_run / "adjudication_revision/root_cause_adjudication_revision.json", "F05 revised adjudication"
    )
    if (manifest.get("status") != "COMPLETE" or decision.get("root_cause_resolved") is not True
            or decision.get("candidate_f03_valid") is not True
            or decision.get("authorizes_collection") is not False):
        raise V5ProtocolError("F05 is not a complete, valid, non-authorizing adjudication")
    if decision.get("prospective_collector_route") not in {
        "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID",
        "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT",
    }:
        raise V5ProtocolError("F05 selected no prospective collector route")
    return decision


def validate_runtime_manifest(path: Path) -> dict[str, Any]:
    value = _json(path, "prospective runtime manifest")
    for key, expected in PINNED_RUNTIME.items():
        if value.get(key) != expected:
            raise V5ProtocolError(f"prospective runtime manifest does not pin {key}")
    required = ("python_version", "pytorch_version", "cuda_runtime", "gpu_model", "os",
                "packages", "package_hashes", "runtime_hash")
    if any(key not in value for key in required):
        raise V5ProtocolError("prospective runtime manifest is incomplete")
    if not isinstance(value["packages"], list) or not value["packages"]:
        raise V5ProtocolError("prospective runtime package inventory is empty")
    if not isinstance(value["package_hashes"], dict) or not value["package_hashes"]:
        raise V5ProtocolError("prospective runtime package hashes are empty")
    claimed = value["runtime_hash"]
    actual = canonical_json_hash({key: item for key, item in value.items() if key != "runtime_hash"})
    if claimed != actual:
        raise V5ProtocolError("prospective runtime hash does not match canonical runtime contents")
    return value


def capture_runtime_manifest(destination: Path) -> dict[str, Any]:
    if destination.exists():
        raise V5ProtocolError("refusing to overwrite a prospective runtime manifest")
    packages: list[dict[str, str]] = []
    package_hashes: dict[str, str] = {}
    direct_revisions: dict[str, str | None] = {}
    for distribution in importlib.metadata.distributions():
        name = str(distribution.metadata.get("Name") or "").strip().lower().replace("_", "-")
        if not name:
            raise V5ProtocolError("installed distribution has no canonical package name")
        version = str(distribution.version)
        if name in package_hashes:
            raise V5ProtocolError(f"duplicate installed distribution identity: {name}")
        files = distribution.files
        if files is None:
            raise V5ProtocolError(f"installed distribution has no hashable file inventory: {name}")
        digest = hashlib.sha256()
        for relative in sorted(files, key=lambda item: str(item).replace("\\", "/")):
            located = Path(distribution.locate_file(relative))
            if not located.is_file():
                raise V5ProtocolError(f"installed distribution file is missing: {name}/{relative}")
            digest.update(str(relative).replace("\\", "/").encode("utf-8"))
            digest.update(b"\0")
            digest.update(sha256_file(located).encode("ascii"))
            digest.update(b"\n")
        packages.append({"name": name, "version": version})
        package_hashes[name] = digest.hexdigest()
        if name in {"robosuite", "robomimic"}:
            direct = distribution.read_text("direct_url.json")
            try:
                direct_value = json.loads(direct) if direct else {}
            except json.JSONDecodeError as error:
                raise V5ProtocolError(f"{name} direct source metadata is malformed") from error
            direct_revisions[name] = direct_value.get("vcs_info", {}).get("commit_id")
    package_versions = {item["name"]: item["version"] for item in packages}
    if package_versions.get("mujoco") != PINNED_RUNTIME["mujoco_version"]:
        raise V5ProtocolError("installed MuJoCo does not match the prospective lock")
    if direct_revisions.get("robosuite") != PINNED_RUNTIME["robosuite_commit"]:
        raise V5ProtocolError("installed Robosuite source revision is unresolved or incorrect")
    if direct_revisions.get("robomimic") != PINNED_RUNTIME["robomimic_commit"]:
        raise V5ProtocolError("installed Robomimic source revision is unresolved or incorrect")
    try:
        import torch
    except ImportError as error:
        raise V5ProtocolError("prospective runtime capture requires PyTorch") from error
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise V5ProtocolError("prospective runtime capture requires the locked CUDA GPU runtime")
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
        text=True, capture_output=True,
    )
    if driver.returncode or not driver.stdout.strip():
        raise V5ProtocolError("prospective GPU driver inventory is unavailable")
    value: dict[str, Any] = {
        "schema_version": "route-b-v5-runtime-manifest/v1",
        "decision": "RUNTIME_CAPTURED", "scientific_evidence": False,
        "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        **PINNED_RUNTIME,
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_model": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        "gpu_driver_inventory": driver.stdout.strip().splitlines(),
        "os": platform.platform(),
        "packages": sorted(packages, key=lambda item: item["name"]),
        "package_hashes": dict(sorted(package_hashes.items())),
        "source_revisions": direct_revisions,
    }
    value["runtime_hash"] = canonical_json_hash(value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(destination, value)
    validate_runtime_manifest(destination)
    return value


def audit_lock(root: Path, f05_run: Path, runtime_manifest: Path) -> dict[str, Any]:
    repository_commit = _clean_commit(root)
    authorization = load_authorization(root)
    if authorization.get("protocol_locked") is True:
        raise V5ProtocolError("v5 protocol is already locked")
    if any(value is True for key, value in authorization.items() if key.endswith("_authorized")):
        raise V5ProtocolError("v5 authorization changed before protocol lock")
    draft_hashes = validate_v5_draft(root)
    review = review_disposition(root)
    if review["decision"] != "APPROVE_FOR_PROSPECTIVE_LOCK":
        raise V5ProtocolError("independent review has not approved the prospective lock")
    adjudication = _adjudication(f05_run)
    runtime = validate_runtime_manifest(runtime_manifest)
    return {
        "decision": "READY_FOR_PROSPECTIVE_LOCK", "scientific_evidence": False,
        "repository_commit": repository_commit,
        "protocol_family": "v5.0", "draft_hashes": draft_hashes,
        "review_record_sha256": review["review_record_sha256"],
        "f05_ledger_sha256": sha256_file(f05_run / "artifact_hashes.sha256"),
        "runtime_manifest_sha256": sha256_file(runtime_manifest), "runtime_hash": runtime["runtime_hash"],
        "prospective_collector_route": adjudication["prospective_collector_route"],
        "authorizes_collection": False, "authorizes_training": False,
    }


def load_authorization(root: Path) -> dict[str, Any]:
    value = _json(root / AUTHORIZATION_RELATIVE, "v5 authorization state")
    boolean_fields = {
        "protocol_locked", "forensics_complete", "independent_review_approved",
        "collector_training_authorized", "collector_qualification_authorized", "collection_authorized",
        "phase1_authorized", "parity_authorized", "reference_authorized", "g0_authorized",
        "g1_authorized", "training_authorized", "history_authorized",
        "attack_validation_authorized", "test_access_authorized",
    }
    evidence_fields = {
        "protocol_lock_evidence_sha256", "collector_training_evidence_sha256",
        "collector_qualification_evidence_sha256", "collection_evidence_sha256",
        "phase1_evidence_sha256", "parity_evidence_sha256", "reference_evidence_sha256",
        "g0_evidence_sha256", "mamba_training_evidence_sha256", "history_evidence_sha256",
        "attack_validation_evidence_sha256",
    }
    allowed = {"schema_version", "status", "prospective_collector_route"} | boolean_fields | evidence_fields
    if (set(value) - allowed or value.get("schema_version") != "route-b-v5-authorization-state/v1"
            or any(type(value.get(field)) is not bool for field in boolean_fields)):
        raise V5ProtocolError("v5 authorization state has missing, unknown, or malformed fields")
    for field in set(value) & evidence_fields:
        item = value[field]
        if not isinstance(item, str) or len(item) != 64 or any(char not in "0123456789abcdef" for char in item):
            raise V5ProtocolError(f"v5 authorization evidence hash is malformed: {field}")
    if value["protocol_locked"] is True and value.get("prospective_collector_route") not in {
        "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID", "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT",
    }:
        raise V5ProtocolError("locked v5 authorization has no valid prospective collector route")
    return value


def _ledger_bound_payload(root: Path, evidence: Path, label: str) -> dict[str, Any]:
    resolved_root, resolved = root.resolve(), evidence.resolve()
    if resolved_root != resolved and resolved_root not in resolved.parents:
        raise V5ProtocolError(f"{label} evidence is outside the repository")
    run_directory = None
    for parent in (resolved.parent, *resolved.parents):
        if parent == resolved_root.parent:
            break
        if (parent / "artifact_hashes.sha256").is_file():
            run_directory = parent
            break
    if run_directory is None:
        raise V5ProtocolError(f"{label} evidence is not bound to a SHA-256 artifact ledger")
    try:
        audit_hash_ledger(run_directory)
    except ForensicError as error:
        raise V5ProtocolError(f"{label} artifact ledger is invalid: {error}") from error
    return _json(resolved, f"{label} evidence")


def _require_protocol_lock_evidence(state: dict[str, Any], evidence: Path) -> dict[str, Any]:
    payload = _json(evidence, "protocol-lock evidence")
    if (payload.get("decision") != "READY_FOR_PROSPECTIVE_LOCK"
            or sha256_file(evidence) != state.get("protocol_lock_evidence_sha256")
            or payload.get("prospective_collector_route") != state.get("prospective_collector_route")):
        raise V5ProtocolError("protocol-lock evidence does not match the authorized prospective lock")
    return payload


def authorize_transition(root: Path, transition: str, evidence: Path,
                         *, f05_run: Path | None = None, runtime_manifest: Path | None = None) -> dict[str, Any]:
    base_commit = _clean_commit(root)
    path = root / AUTHORIZATION_RELATIVE
    state = load_authorization(root)
    if transition == "protocol-lock":
        if f05_run is None or runtime_manifest is None:
            raise V5ProtocolError("protocol-lock requires F05 and runtime manifests")
        readiness = audit_lock(root, f05_run, runtime_manifest)
        evidence_payload = _json(evidence, "protocol-lock evidence")
        if evidence_payload != readiness:
            raise V5ProtocolError("protocol-lock evidence does not equal the current lock audit")
        state.update({"status": "PROSPECTIVE_LOCKED", "protocol_locked": True,
                      "forensics_complete": True, "independent_review_approved": True,
                      "prospective_collector_route": readiness["prospective_collector_route"],
                      "protocol_lock_evidence_sha256": sha256_file(evidence)})
    else:
        if state.get("protocol_locked") is not True:
            raise V5ProtocolError("prospective protocol is not locked")
        mapping = {
            "collector-training": ("collector_training_authorized", ()),
            "collector-qualification": ("collector_qualification_authorized", ()),
            "collection": ("collection_authorized", ("collector_qualification_authorized",)),
            "phase1": ("phase1_authorized", ("collection_authorized",)),
            "parity": ("parity_authorized", ("phase1_authorized",)),
            "reference": ("reference_authorized", ("parity_authorized",)),
            "g0": ("g0_authorized", ("collection_authorized", "phase1_authorized",
                                      "parity_authorized", "reference_authorized")),
            "mamba-training": ("training_authorized", ("g0_authorized", "g1_authorized")),
            "history": ("history_authorized", ("g1_authorized", "training_authorized")),
            "attack-validation": ("attack_validation_authorized", ("history_authorized",)),
            "test-access": ("test_access_authorized", ("attack_validation_authorized",)),
        }
        if transition not in mapping:
            raise V5ProtocolError("unsupported authorization transition")
        if transition == "test-access":
            raise V5ProtocolError("G4 cannot authorize locked-test access; a separate confirmatory protocol is required")
        field, prerequisites = mapping[transition]
        if state.get(field) is True:
            raise V5ProtocolError(f"{transition} is already authorized")
        if any(state.get(item) is not True for item in prerequisites):
            raise V5ProtocolError(f"{transition} prerequisites are not authorized")
        if transition == "collector-training" and state.get("prospective_collector_route") != "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID":
            raise V5ProtocolError("collector training is available only for the SMALL-mismatch route")
        route = state.get("prospective_collector_route")
        if transition == "collector-training":
            payload = _require_protocol_lock_evidence(state, evidence)
        elif transition == "collector-qualification" and route == "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT":
            payload = _require_protocol_lock_evidence(state, evidence)
        else:
            payload = _ledger_bound_payload(root, evidence, transition)
            if payload.get("decision") != "PASS":
                raise V5ProtocolError(f"{transition} evidence is not PASS")
            if transition == "collector-qualification":
                if (route != "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
                        or state.get("collector_training_authorized") is not True
                        or payload.get("scientific_evidence") is not False
                        or payload.get("selection_rule") != "earliest minimum trajectory-level validation loss"
                        or payload.get("rollout_based_selection") is not False
                        or payload.get("locked_test_values_accessed") is not False):
                    raise V5ProtocolError("collector training evidence violates the locked bounded-BC-RNN route")
            elif payload.get("scientific_evidence") is not True:
                raise V5ProtocolError(f"{transition} requires independently validated scientific PASS evidence")
            elif payload.get("authorization_transition") != transition:
                raise V5ProtocolError(f"{transition} evidence is bound to a different governance transition")
        state[field] = True
        if transition == "g0":
            state["g1_authorized"] = True
        state[f"{transition.replace('-', '_')}_evidence_sha256"] = sha256_file(evidence)
    atomic_json_write(path, state)
    return {"decision": "AUTHORIZED", "transition": transition, "scientific_evidence": False,
            "base_commit": base_commit, "authorization_state_sha256": sha256_file(path)}


def validate_fresh_namespace(candidate: list[dict[str, Any]], historical: list[dict[str, Any]]) -> None:
    import numpy as np

    fields = ("state_hash", "model_xml_hash", "seed", "state_id")
    if len(candidate) != 50 or len(historical) != 50:
        raise V5ProtocolError("qualification namespace comparison requires 50 candidate and 50 historical states")
    for field in fields:
        left = {item.get(field) for item in candidate}; right = {item.get(field) for item in historical}
        if None in left or len(left) != 50 or left & right:
            raise V5ProtocolError(f"fresh qualification namespace violates identity isolation for {field}")
    qualification_root = np.random.SeedSequence(20260825).spawn(3)[2]
    expected_seeds = {int(child.generate_state(1)[0]) for child in qualification_root.spawn(50)}
    if {item["seed"] for item in candidate} != expected_seeds:
        raise V5ProtocolError("fresh qualification namespace differs from the 50 locked prospective seeds")
