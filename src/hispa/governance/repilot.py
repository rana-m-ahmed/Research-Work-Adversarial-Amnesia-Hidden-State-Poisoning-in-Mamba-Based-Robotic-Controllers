"""Protocol lock and monotonic authorization for the Route B re-pilot."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import sha256_file


class RePilotGovernanceError(RuntimeError):
    """Raised when re-pilot activity violates a protocol or authorization lock."""


AUTHORITATIVE_DOCUMENTS = (
    "protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md",
    "protocol/v4.0/open_decisions_resolved.md",
    "protocol/v4.0/protocol_traceability_matrix.csv",
)
CONFIGURATION_FILES = (
    "config/route_b/runtime_lock.json",
    "config/route_b/controller_lock.json",
    "config/route_b/observation_contract_lock.json",
    "config/route_b/collector_lock.json",
    "config/route_b/collection_protocol_lock.json",
    "config/route_b/seed_namespace_manifest.json",
    "config/route_b/authorization_state.json",
    "config/route_b/determinism_canary_manifest.json",
    "config/route_b/reference_lock.json",
)


@dataclass(frozen=True)
class RePilotAuthorizationState:
    protocol_locked: bool
    collector_qualification_authorized: bool
    collection_authorized: bool
    phase1_authorized: bool
    parity_authorized: bool
    reference_authorized: bool
    g0_authorized: bool
    g1_authorized: bool
    training_authorized: bool
    history_authorized: bool
    attack_validation_authorized: bool
    test_access_authorized: bool

    @classmethod
    def from_file(cls, path: Path) -> "RePilotAuthorizationState":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if set(payload) != set(cls.__dataclass_fields__) or not all(isinstance(value, bool) for value in payload.values()):
            raise RePilotGovernanceError("re-pilot authorization must contain exactly the declared boolean fields")
        state = cls(**payload)
        state.validate()
        return state

    def validate(self) -> None:
        if not self.protocol_locked and any(value for name, value in asdict(self).items() if name != "protocol_locked"):
            raise RePilotGovernanceError("nothing is authorized before protocol lock")
        implications = {
            "collection_authorized": "collector_qualification_authorized",
            "phase1_authorized": "collection_authorized",
            "parity_authorized": "phase1_authorized",
            "reference_authorized": "parity_authorized",
            "g0_authorized": "reference_authorized",
            "g1_authorized": "g0_authorized",
            "training_authorized": "g1_authorized",
            "history_authorized": "training_authorized",
            "attack_validation_authorized": "history_authorized",
            "test_access_authorized": "attack_validation_authorized",
        }
        for child, parent in implications.items():
            if getattr(self, child) and not getattr(self, parent):
                raise RePilotGovernanceError(f"{child} cannot precede {parent}")
        if self.g0_authorized and self.training_authorized and not self.g1_authorized:
            raise RePilotGovernanceError("G0 cannot directly authorize training")

    def require(self, activity: str) -> None:
        requirements = {
            "collector_qualification": "collector_qualification_authorized",
            "collection": "collection_authorized",
            "phase1": "phase1_authorized",
            "parity": "parity_authorized",
            "reference": "reference_authorized",
            "g1": "g1_authorized",
            "training": "training_authorized",
            "history": "history_authorized",
            "attack": "attack_validation_authorized",
            "test": "test_access_authorized",
        }
        field = requirements.get(activity)
        if field is None:
            raise RePilotGovernanceError(f"unknown governed activity: {activity}")
        if not getattr(self, field):
            raise RePilotGovernanceError(f"{activity} is unauthorized: {field}=false")

    def transition(self, event: str) -> "RePilotAuthorizationState":
        transitions = {
            "collector_qualification_pass": {"collection_authorized": True},
            "collection_pass": {"phase1_authorized": True},
            "phase1_pass": {"parity_authorized": True},
            "parity_pass": {"reference_authorized": True},
            "g0_audit_pass": {"g0_authorized": True, "g1_authorized": True},
            "g1_pass": {"training_authorized": True},
            "g2_pass": {"history_authorized": True},
            "g3_pass": {"attack_validation_authorized": True},
            "attack_lock_pass": {"test_access_authorized": True},
        }
        if event not in transitions:
            raise RePilotGovernanceError(f"unknown authorization transition: {event}")
        next_state = replace(self, **transitions[event])
        next_state.validate()
        return next_state

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)


def expected_protocol_hashes(root: Path) -> dict[str, str]:
    paths = AUTHORITATIVE_DOCUMENTS + CONFIGURATION_FILES
    missing = [relative for relative in paths if not (root / relative).is_file()]
    if missing:
        raise RePilotGovernanceError(f"missing protocol inputs: {', '.join(missing)}")
    return {relative: sha256_file(root / relative) for relative in paths}


def validate_protocol_lock(root: Path) -> dict[str, Any]:
    lock_path = root / "protocol" / "v4.0" / "protocol_lock.json"
    if not lock_path.is_file():
        raise RePilotGovernanceError("v4.0 protocol lock is missing")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected_keys = {"schema_version", "protocol_id", "status", "historical_run_id", "hash_algorithm", "files"}
    if set(lock) != expected_keys or lock.get("schema_version") != "route-b-protocol-lock/v1":
        raise RePilotGovernanceError("v4.0 protocol lock schema is invalid")
    if lock.get("protocol_id") != "hispa-route-b-repilot-v4.0" or lock.get("status") != "IMPLEMENTATION_LOCKED":
        raise RePilotGovernanceError("v4.0 protocol is not implementation-locked")
    if lock.get("historical_run_id") != "20260819T043023Z" or lock.get("hash_algorithm") != "sha256":
        raise RePilotGovernanceError("v4.0 historical boundary or hash algorithm changed")
    expected = expected_protocol_hashes(root)
    if lock.get("files") != expected:
        raise RePilotGovernanceError("v4.0 protocol or configuration hash mismatch")
    RePilotAuthorizationState.from_file(root / "config" / "route_b" / "authorization_state.json")
    return lock


def load_locked_json(root: Path, name: str) -> dict[str, Any]:
    if name not in {Path(item).name for item in CONFIGURATION_FILES}:
        raise RePilotGovernanceError(f"unknown locked configuration: {name}")
    validate_protocol_lock(root)
    value = json.loads((root / "config" / "route_b" / name).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RePilotGovernanceError(f"locked configuration is not an object: {name}")
    return value


def role_seeds(manifest: dict[str, Any], role: str) -> tuple[int, ...]:
    if manifest.get("algorithm") != "numpy.random.SeedSequence" or manifest.get("output_dtype") != "uint32":
        raise RePilotGovernanceError("unsupported seed namespace algorithm")
    roles = manifest.get("roles")
    if not isinstance(roles, dict) or role not in roles:
        raise RePilotGovernanceError(f"unknown seed role: {role}")
    spec = roles[role]
    locked = spec.get("locked_values")
    if locked is not None:
        values = tuple(int(value) for value in locked)
    elif "locked_value" in spec:
        values = (int(spec["locked_value"]),)
    else:
        count = int(spec["count"])
        namespace = int(spec["namespace"])
        values = tuple(
            int(np.random.SeedSequence(int(manifest["master_entropy"]), spawn_key=(namespace, index)).generate_state(1, dtype=np.uint32)[0])
            for index in range(count)
        )
    if len(values) != int(spec["count"]) or len(values) != len(set(values)):
        raise RePilotGovernanceError(f"invalid or duplicate seeds inside role {role}")
    expected_hashes = manifest.get("generated_seed_list_sha256")
    if manifest.get("generated_seed_list_hashes_required") is not True or not isinstance(expected_hashes, dict):
        raise RePilotGovernanceError("seed-list hashes are not locked")
    digest = hashlib.sha256(json.dumps(list(values), separators=(",", ":")).encode()).hexdigest()
    if expected_hashes.get(role) != digest:
        raise RePilotGovernanceError(f"generated seed list changed for role {role}")
    return values


def validate_seed_namespaces(manifest: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    generated = {role: role_seeds(manifest, role) for role in manifest["roles"]}
    seen: dict[int, str] = {}
    for role, values in generated.items():
        for value in values:
            if value in seen:
                raise RePilotGovernanceError(f"seed reused across {seen[value]} and {role}: {value}")
            seen[value] = role
    return generated
