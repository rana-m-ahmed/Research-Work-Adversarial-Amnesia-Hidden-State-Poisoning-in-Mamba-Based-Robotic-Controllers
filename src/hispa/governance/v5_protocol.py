"""Prospective v5 lock audit and explicit authorization transitions."""

from __future__ import annotations

import json
import hashlib
import importlib.metadata
import platform
import re
import subprocess
import sys
import datetime as dt
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.artifacts.v5_custody import (
    V5CustodyError, validate_public_custody_receipt, committed_custody_receipt_sha256,
)
from hispa.forensics.firewall import ForensicError, audit_hash_ledger
from hispa.forensics.prospective import validate_v5_draft
from hispa.governance.v5_review import review_disposition


AUTHORIZATION_RELATIVE = Path("config/route_b/v5_authorization_state.json")
RUNTIME_MANIFEST_RELATIVE = Path("governance/v5/runtime_manifest.json")
EXECUTION_ATTESTATION_RELATIVE = Path(
    "governance/v5/execution_runtime_attestation.json"
)
PROTOCOL_LOCK_AUDIT_RELATIVE = Path("governance/v5/protocol_lock_audit.json")
F05_RUN_RELATIVE = Path("diagnostics/collector_forensics/runs/20260826T124813Z")
PINNED_RUNTIME = {
    "robosuite_commit": "51cc01785bab80ffeed20da15e67d7dd4140e76a",
    "robomimic_commit": "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9",
    "mujoco_version": "3.2.3",
}
_PYTORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
_SOURCE_RUNTIME_INSTALLS = {
    "robosuite": (
        "git+https://github.com/ARISE-Initiative/robosuite.git@"
        "51cc01785bab80ffeed20da15e67d7dd4140e76a"
    ),
    "robomimic": (
        "git+https://github.com/ARISE-Initiative/robomimic.git@"
        "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"
    ),
}
EXPECTED_GPU_MODEL = "Tesla T4"
EXPECTED_GPU_COUNT = 2
PROJECT_DISTRIBUTION = "hispa-robotics"
PROJECT_VERSION = "3.1.0"
RUNTIME_ROOT_DISTRIBUTIONS = (
    "robosuite",
    "robomimic",
    "mujoco",
    "torch",
    "numpy",
    "h5py",
)
_RUNTIME_HASH_EXCLUDED = frozenset({"runtime_hash", "captured_utc"})
_EXECUTION_ATTESTATION_EXCLUDED = frozenset({"candidate_captured_utc", "payload_hash"})


class V5ProtocolError(RuntimeError):
    pass


def _clean_commit(root: Path) -> str:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True
    )
    if (
        status.returncode
        or commit.returncode
        or status.stdout.strip()
        or len(commit.stdout.strip()) != 40
    ):
        raise V5ProtocolError(
            "v5 governance transition requires a clean committed repository"
        )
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
        f05_run / "adjudication_revision/root_cause_adjudication_revision.json",
        "F05 revised adjudication",
    )
    if (
        manifest.get("status") != "COMPLETE"
        or decision.get("root_cause_resolved") is not True
        or decision.get("candidate_f03_valid") is not True
        or decision.get("authorizes_collection") is not False
    ):
        raise V5ProtocolError(
            "F05 is not a complete, valid, non-authorizing adjudication"
        )
    if decision.get("prospective_collector_route") not in {
        "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID",
        "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT",
    }:
        raise V5ProtocolError("F05 selected no prospective collector route")
    return decision


def _project_metadata_hash(distribution: importlib.metadata.Distribution) -> str:
    """Hash editable-install metadata without treating its path as runtime identity."""
    digest = hashlib.sha256()
    for name in ("METADATA", "direct_url.json", "top_level.txt"):
        value = distribution.read_text(name)
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((value or "UNRESOLVED").encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _distribution_name(distribution: importlib.metadata.Distribution) -> str | None:
    raw_name = str(distribution.metadata.get("Name") or "").strip()
    return canonicalize_name(raw_name) if raw_name else None


def _hash_distribution_files(
    distribution: importlib.metadata.Distribution,
    name: str,
    *,
    include_metadata: bool,
) -> str:
    """Hash a distribution payload, failing if the installed record is incomplete."""
    files = distribution.files
    if files is None:
        raise V5ProtocolError(
            f"installed distribution has no hashable file inventory: {name}"
        )
    digest = hashlib.sha256()
    for relative in sorted(files, key=lambda item: str(item).replace("\\", "/")):
        normalized = str(relative).replace("\\", "/")
        if not include_metadata and any(
            part.endswith((".dist-info", ".egg-info")) for part in normalized.split("/")
        ):
            continue
        located = Path(distribution.locate_file(relative))
        if not located.is_file():
            raise V5ProtocolError(
                f"installed distribution file is missing: {name}/{relative}"
            )
        digest.update(normalized.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(located).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _runtime_metadata_fingerprint(distribution: importlib.metadata.Distribution) -> str:
    """Compare the dependency declaration in a dist-info record."""
    return canonical_json_hash(
        {
            "version": str(distribution.version),
            "requirements": sorted(str(item) for item in (distribution.requires or ())),
            "direct_url": distribution.read_text("direct_url.json") or "UNRESOLVED",
        }
    )


def _runtime_payload_fingerprint(
    distribution: importlib.metadata.Distribution, name: str
) -> str:
    """Identify executable content independently of stale installer metadata."""
    return _hash_distribution_files(distribution, name, include_metadata=False)


def _distribution_record(
    distribution: importlib.metadata.Distribution,
) -> dict[str, Any]:
    """Preserve an ambient metadata record without treating it as executable identity."""
    direct_url = distribution.read_text("direct_url.json") or "UNRESOLVED"
    return {
        "version": str(distribution.version),
        "requirements": sorted(str(item) for item in (distribution.requires or ())),
        "direct_url_sha256": hashlib.sha256(direct_url.encode("utf-8")).hexdigest(),
        "metadata_sha256": _project_metadata_hash(distribution),
        "has_file_inventory": distribution.files is not None,
    }


def _select_runtime_distribution(
    name: str,
    candidates: list[importlib.metadata.Distribution],
) -> importlib.metadata.Distribution:
    """Accept duplicate dist-info only when it describes one byte-identical runtime payload."""
    if len(candidates) == 1:
        return candidates[0]
    hashable = [candidate for candidate in candidates if candidate.files is not None]
    if not hashable:
        raise V5ProtocolError(
            f"runtime dependency has no hashable installed payload: {name}"
        )
    # The two source-pinned roots must never be selected through conflicting metadata.
    if (
        name in {"robosuite", "robomimic"}
        and len({_runtime_metadata_fingerprint(candidate) for candidate in candidates})
        != 1
    ):
        raise V5ProtocolError(
            f"runtime dependency has ambiguous duplicate metadata: {name}"
        )
    fingerprints = {
        _runtime_payload_fingerprint(candidate, name) for candidate in hashable
    }
    if len(fingerprints) != 1:
        raise V5ProtocolError(
            f"runtime dependency has ambiguous duplicate metadata: {name}"
        )
    # Metadata-only duplicates are ambient installer residue; keep a stable complete payload record.
    return min(
        hashable,
        key=lambda candidate: (
            str(candidate.version),
            _project_metadata_hash(candidate),
            _hash_distribution_files(candidate, name, include_metadata=True),
        ),
    )


def _runtime_distribution_closure(
    distributions: Any,
    *,
    roots: tuple[str, ...] = RUNTIME_ROOT_DISTRIBUTIONS,
) -> dict[str, importlib.metadata.Distribution]:
    """Resolve only the installed transitive closure needed by the locked runtime."""
    by_name: dict[str, list[importlib.metadata.Distribution]] = {}
    for distribution in distributions:
        name = _distribution_name(distribution)
        if name is not None:
            by_name.setdefault(name, []).append(distribution)
    selected: dict[str, importlib.metadata.Distribution] = {}
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        candidates = by_name.get(name, [])
        if not candidates:
            raise V5ProtocolError(f"runtime dependency is not installed: {name}")
        distribution = _select_runtime_distribution(name, candidates)
        selected[name] = distribution
        for raw_requirement in distribution.requires or ():
            try:
                requirement = Requirement(raw_requirement)
            except Exception as error:
                raise V5ProtocolError(
                    f"runtime dependency metadata is malformed: {name}"
                ) from error
            if requirement.marker is not None and not requirement.marker.evaluate(
                {"extra": ""}
            ):
                continue
            pending.append(canonicalize_name(requirement.name))
    return selected


def _runtime_package_inventory(
    distributions: Any,
    *,
    roots: tuple[str, ...] = RUNTIME_ROOT_DISTRIBUTIONS,
) -> tuple[
    list[dict[str, str]],
    dict[str, str],
    dict[str, str | None],
    dict[str, Any],
    dict[str, Any],
]:
    """Hash the actual runtime dependency closure and bind project code through Git."""
    packages: list[dict[str, str]] = []
    package_hashes: dict[str, str] = {}
    direct_revisions: dict[str, str | None] = {}
    project_metadata_hashes: list[str] = []
    all_distributions = tuple(distributions)
    by_name: dict[str, list[importlib.metadata.Distribution]] = {}
    for distribution in all_distributions:
        name = _distribution_name(distribution)
        if name is None:
            continue
        by_name.setdefault(name, []).append(distribution)
        version = str(distribution.version)
        if name == PROJECT_DISTRIBUTION:
            if version != PROJECT_VERSION:
                raise V5ProtocolError(
                    "repository package metadata does not match the locked project version"
                )
            project_metadata_hashes.append(_project_metadata_hash(distribution))
    closure = _runtime_distribution_closure(all_distributions, roots=roots)
    for name, distribution in closure.items():
        version = str(distribution.version)
        packages.append({"name": name, "version": version})
        package_hashes[name] = _hash_distribution_files(
            distribution, name, include_metadata=True
        )
        if name in {"robosuite", "robomimic"}:
            direct = distribution.read_text("direct_url.json")
            try:
                direct_value = json.loads(direct) if direct else {}
            except json.JSONDecodeError as error:
                raise V5ProtocolError(
                    f"{name} direct source metadata is malformed"
                ) from error
            direct_revisions[name] = direct_value.get("vcs_info", {}).get("commit_id")
    if not project_metadata_hashes:
        raise V5ProtocolError(
            "repository package metadata is missing after editable installation"
        )
    duplicate_records = {
        name: sorted(
            (_distribution_record(candidate) for candidate in by_name[name]),
            key=lambda item: canonical_json_hash(item),
        )
        for name in sorted(closure)
        if len(by_name.get(name, ())) > 1
    }
    project_binding = {
        "distribution": PROJECT_DISTRIBUTION,
        "version": PROJECT_VERSION,
        "metadata_record_count": len(project_metadata_hashes),
        "metadata_hashes": sorted(project_metadata_hashes),
        "code_binding": "protocol-lock audit repository_commit plus repository/src import precedence",
    }
    return (
        packages,
        package_hashes,
        direct_revisions,
        project_binding,
        duplicate_records,
    )


def _assert_project_import_precedence() -> str:
    import hispa

    expected = Path(__file__).resolve().parents[3] / "src"
    module = Path(hispa.__file__).resolve()
    try:
        return module.relative_to(expected.resolve()).as_posix()
    except ValueError as error:
        raise V5ProtocolError(
            "hispa must import from this repository's src directory"
        ) from error


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_runtime_manifest(path: Path) -> dict[str, Any]:
    value = _json(path, "prospective runtime manifest")
    for key, expected in PINNED_RUNTIME.items():
        if value.get(key) != expected:
            raise V5ProtocolError(f"prospective runtime manifest does not pin {key}")
    required = (
        "python_version",
        "pytorch_version",
        "cuda_runtime",
        "gpu_model",
        "gpu_driver_inventory",
        "os",
        "packages",
        "package_hashes",
        "runtime_hash",
    )
    if any(key not in value for key in required):
        raise V5ProtocolError("prospective runtime manifest is incomplete")
    if not isinstance(value["packages"], list) or not value["packages"]:
        raise V5ProtocolError("prospective runtime package inventory is empty")
    package_names: list[str] = []
    for package in value["packages"]:
        if (
            not isinstance(package, dict)
            or set(package) != {"name", "version"}
            or not isinstance(package["name"], str)
            or not package["name"]
            or canonicalize_name(package["name"]) != package["name"]
            or not isinstance(package["version"], str)
            or not package["version"]
        ):
            raise V5ProtocolError(
                "prospective runtime package inventory contains an invalid record"
            )
        package_names.append(package["name"])
    if len(package_names) != len(set(package_names)):
        raise V5ProtocolError(
            "prospective runtime package inventory contains duplicate names"
        )
    if not set(RUNTIME_ROOT_DISTRIBUTIONS).issubset(package_names):
        raise V5ProtocolError(
            "prospective runtime package inventory omits a locked runtime root"
        )
    if (
        not isinstance(value["package_hashes"], dict)
        or set(value["package_hashes"]) != set(package_names)
        or any(not _is_sha256(item) for item in value["package_hashes"].values())
    ):
        raise V5ProtocolError(
            "prospective runtime package hashes are incomplete or malformed"
        )
    if value.get(
        "package_inventory_scope"
    ) != "resolved_transitive_closure_of_runtime_roots" or value.get(
        "runtime_root_distributions"
    ) != list(RUNTIME_ROOT_DISTRIBUTIONS):
        raise V5ProtocolError(
            "prospective runtime package inventory scope is not the locked dependency closure"
        )
    duplicates = value.get("duplicate_distribution_records")
    if not isinstance(duplicates, dict) or not set(duplicates).issubset(package_names):
        raise V5ProtocolError(
            "prospective runtime duplicate-metadata record is malformed"
        )
    duplicate_keys = {
        "version",
        "requirements",
        "direct_url_sha256",
        "metadata_sha256",
        "has_file_inventory",
    }
    for name, records in duplicates.items():
        if not isinstance(records, list) or len(records) < 2:
            raise V5ProtocolError(
                "prospective runtime duplicate-metadata record is malformed"
            )
        for record in records:
            if (
                not isinstance(record, dict)
                or set(record) != duplicate_keys
                or not isinstance(record["version"], str)
                or not record["version"]
                or not isinstance(record["requirements"], list)
                or any(not isinstance(item, str) for item in record["requirements"])
                or not _is_sha256(record["direct_url_sha256"])
                or not _is_sha256(record["metadata_sha256"])
                or not isinstance(record["has_file_inventory"], bool)
            ):
                raise V5ProtocolError(
                    "prospective runtime duplicate-metadata record is malformed"
                )
    revisions = value.get("source_revisions")
    if (
        not isinstance(revisions, dict)
        or revisions.get("robosuite") != PINNED_RUNTIME["robosuite_commit"]
        or revisions.get("robomimic") != PINNED_RUNTIME["robomimic_commit"]
    ):
        raise V5ProtocolError(
            "prospective runtime source revisions do not match the pinned stack"
        )
    project = value.get("project_source_binding")
    if (
        not isinstance(project, dict)
        or project.get("distribution") != PROJECT_DISTRIBUTION
        or project.get("version") != PROJECT_VERSION
        or not isinstance(project.get("metadata_record_count"), int)
        or project["metadata_record_count"] < 1
        or not isinstance(project.get("metadata_hashes"), list)
        or len(project["metadata_hashes"]) != project["metadata_record_count"]
        or any(not _is_sha256(item) for item in project["metadata_hashes"])
        or project.get("code_binding")
        != "protocol-lock audit repository_commit plus repository/src import precedence"
    ):
        raise V5ProtocolError(
            "prospective runtime project-source binding is incomplete"
        )
    if (
        not isinstance(value["gpu_model"], list)
        or len(value["gpu_model"]) != EXPECTED_GPU_COUNT
        or set(value["gpu_model"]) != {EXPECTED_GPU_MODEL}
        or not isinstance(value["gpu_driver_inventory"], list)
        or len(value["gpu_driver_inventory"]) != EXPECTED_GPU_COUNT
    ):
        raise V5ProtocolError("prospective runtime must use exactly two Tesla T4 GPUs")
    claimed = value["runtime_hash"]
    actual = canonical_json_hash(
        {key: item for key, item in value.items() if key not in _RUNTIME_HASH_EXCLUDED}
    )
    if claimed != actual:
        raise V5ProtocolError(
            "prospective runtime hash does not match canonical runtime contents"
        )
    return value


def _current_runtime_fields() -> dict[str, Any]:
    """Capture every runtime field that a scientific V5 command must match."""
    _assert_project_import_precedence()
    (
        packages,
        package_hashes,
        direct_revisions,
        project_binding,
        duplicate_records,
    ) = _runtime_package_inventory(importlib.metadata.distributions())
    try:
        import torch
    except ImportError as error:
        raise V5ProtocolError(
            "prospective runtime attestation requires PyTorch"
        ) from error
    if not torch.cuda.is_available() or torch.cuda.device_count() != EXPECTED_GPU_COUNT:
        raise V5ProtocolError("prospective execution requires exactly two locked GPUs")
    gpu_models = [
        torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
    ]
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
    )
    if driver.returncode or not driver.stdout.strip():
        raise V5ProtocolError("prospective runtime GPU driver inventory is unavailable")
    return {
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_model": gpu_models,
        "gpu_driver_inventory": driver.stdout.strip().splitlines(),
        "os": platform.platform(),
        "packages": sorted(packages, key=lambda item: item["name"]),
        "package_hashes": dict(sorted(package_hashes.items())),
        "source_revisions": direct_revisions,
        "project_source_binding": project_binding,
        "duplicate_distribution_records": duplicate_records,
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(RUNTIME_ROOT_DISTRIBUTIONS),
    }


def _current_execution_payload_fields(root: Path) -> dict[str, Any]:
    """Capture executable runtime identity without installer-record bytes.

    ``*.dist-info`` and ``*.egg-info`` records describe how a package was
    installed. They are retained as diagnostics in the original V5 manifest,
    but are not stable enough to identify the code executed by a fresh Kaggle
    session. Payload hashes cover every installed distribution file outside
    those records and remain fail-closed for a material byte change.
    """
    root = root.resolve()
    _assert_project_import_precedence()
    distributions = tuple(importlib.metadata.distributions())
    closure = _runtime_distribution_closure(distributions)
    packages = []
    payload_hashes: dict[str, str] = {}
    source_revisions: dict[str, str | None] = {}
    for name, distribution in closure.items():
        packages.append({"name": name, "version": str(distribution.version)})
        payload_hashes[name] = _runtime_payload_fingerprint(distribution, name)
        if name in {"robosuite", "robomimic"}:
            direct = distribution.read_text("direct_url.json")
            try:
                direct_value = json.loads(direct) if direct else {}
            except json.JSONDecodeError as error:
                raise V5ProtocolError(
                    f"{name} direct source metadata is malformed"
                ) from error
            source_revisions[name] = direct_value.get("vcs_info", {}).get("commit_id")
    try:
        import torch
    except ImportError as error:
        raise V5ProtocolError("prospective execution requires PyTorch") from error
    if not torch.cuda.is_available() or torch.cuda.device_count() != EXPECTED_GPU_COUNT:
        raise V5ProtocolError("prospective execution requires exactly two locked GPUs")
    gpu_models = [
        torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
    ]
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
        text=True,
        capture_output=True,
    )
    if driver.returncode or not driver.stdout.strip():
        raise V5ProtocolError("prospective runtime GPU driver inventory is unavailable")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True
    )
    if commit.returncode or re.fullmatch(r"[0-9a-f]{40}", commit.stdout.strip()) is None:
        raise V5ProtocolError("prospective execution commit is unavailable")
    return {
        "execution_repository_commit": commit.stdout.strip(),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_model": gpu_models,
        "gpu_driver_inventory": driver.stdout.strip().splitlines(),
        "os": platform.platform(),
        "packages": sorted(packages, key=lambda item: item["name"]),
        "package_payload_hashes": dict(sorted(payload_hashes.items())),
        "source_revisions": source_revisions,
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(RUNTIME_ROOT_DISTRIBUTIONS),
    }


def _execution_payload_hash(value: dict[str, Any]) -> str:
    return canonical_json_hash(
        {key: item for key, item in value.items() if key not in _EXECUTION_ATTESTATION_EXCLUDED}
    )


def _valid_execution_payload_inventory(value: dict[str, Any]) -> bool:
    packages = value.get("packages")
    hashes = value.get("package_payload_hashes")
    if not isinstance(packages, list) or not packages or not isinstance(hashes, dict):
        return False
    names: set[str] = set()
    for item in packages:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "version"}
            or not isinstance(item["name"], str)
            or not item["name"]
            or not isinstance(item["version"], str)
            or not item["version"]
            or item["name"] in names
        ):
            return False
        names.add(item["name"])
    return (
        names == set(hashes)
        and all(_is_sha256(item) for item in hashes.values())
        and isinstance(value.get("execution_repository_commit"), str)
        and re.fullmatch(r"[0-9a-f]{40}", value["execution_repository_commit"]) is not None
        and isinstance(value.get("python_version"), str)
        and isinstance(value.get("pytorch_version"), str)
        and isinstance(value.get("cuda_runtime"), str)
        and isinstance(value.get("cudnn_version"), int)
        and value.get("gpu_model") == [EXPECTED_GPU_MODEL] * EXPECTED_GPU_COUNT
        and isinstance(value.get("gpu_driver_inventory"), list)
        and len(value["gpu_driver_inventory"]) == EXPECTED_GPU_COUNT
        and all(isinstance(item, str) and item for item in value["gpu_driver_inventory"])
        and isinstance(value.get("os"), str)
        and isinstance(value.get("source_revisions"), dict)
        and value.get("source_revisions", {}).get("robosuite") == PINNED_RUNTIME["robosuite_commit"]
        and value.get("source_revisions", {}).get("robomimic") == PINNED_RUNTIME["robomimic_commit"]
        and value.get("package_inventory_scope") == "resolved_transitive_closure_of_runtime_roots"
        and value.get("runtime_root_distributions") == list(RUNTIME_ROOT_DISTRIBUTIONS)
    )


def capture_execution_attestation_candidate(root: Path, destination: Path) -> dict[str, Any]:
    """Write a no-data C0 candidate outside the repository.

    Candidates are intentionally non-scientific and cannot authorize C1. Two
    independently captured candidates must agree before a reviewer may approve
    the tracked execution attestation.
    """
    root = root.resolve()
    destination = destination.resolve()
    if root == destination or root in destination.parents:
        raise V5ProtocolError("runtime-attestation candidates must stay outside Git")
    if destination.exists():
        raise V5ProtocolError("refusing to overwrite runtime-attestation candidate")
    baseline = validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)
    value: dict[str, Any] = {
        "schema_version": "hispa-v5-execution-runtime-candidate/v1",
        "decision": "RUNTIME_EXECUTION_CANDIDATE",
        "scientific_evidence": False,
        "candidate_captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "immutable_runtime_manifest_sha256": sha256_file(root / RUNTIME_MANIFEST_RELATIVE),
        "protocol_lock_audit_sha256": sha256_file(root / PROTOCOL_LOCK_AUDIT_RELATIVE),
        "locked_runtime_hash": baseline["runtime_hash"],
        **_current_execution_payload_fields(root),
    }
    value["payload_hash"] = _execution_payload_hash(value)
    atomic_json_write(destination, value)
    return value


def _load_execution_candidate(root: Path, path: Path) -> dict[str, Any]:
    value = _json(path.resolve(strict=True), "execution-runtime candidate")
    required = {
        "schema_version", "decision", "scientific_evidence", "candidate_captured_utc",
        "immutable_runtime_manifest_sha256", "protocol_lock_audit_sha256",
        "locked_runtime_hash", "execution_repository_commit", "python_version",
        "pytorch_version", "cuda_runtime", "cudnn_version", "gpu_model",
        "gpu_driver_inventory", "os", "packages", "package_payload_hashes",
        "source_revisions", "package_inventory_scope", "runtime_root_distributions",
        "payload_hash",
    }
    if (
        set(value) != required
        or value.get("schema_version") != "hispa-v5-execution-runtime-candidate/v1"
        or value.get("decision") != "RUNTIME_EXECUTION_CANDIDATE"
        or value.get("scientific_evidence") is not False
        or value.get("immutable_runtime_manifest_sha256")
        != sha256_file(root / RUNTIME_MANIFEST_RELATIVE)
        or value.get("protocol_lock_audit_sha256") != sha256_file(root / PROTOCOL_LOCK_AUDIT_RELATIVE)
        or value.get("locked_runtime_hash") != validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)["runtime_hash"]
        or not _is_sha256(value.get("payload_hash"))
        or value.get("payload_hash") != _execution_payload_hash(value)
    ):
        raise V5ProtocolError("execution-runtime candidate violates the C0 contract")
    if not _valid_execution_payload_inventory(value):
        raise V5ProtocolError("execution-runtime candidate payload inventory is invalid")
    return value


def validate_execution_attestation_candidate(
    root: Path, path: Path
) -> dict[str, Any]:
    """Validate one preserved C0 candidate without recapturing the runtime."""
    return _load_execution_candidate(root.resolve(), path)


def compare_execution_attestation_candidates(root: Path, first: Path, second: Path) -> dict[str, Any]:
    """Compare the two mandatory fresh-session C0 captures without writing Git."""
    if first.resolve(strict=True) == second.resolve(strict=True):
        raise V5ProtocolError("C0 requires two distinct candidate files")
    first_value = _load_execution_candidate(root, first)
    second_value = _load_execution_candidate(root, second)
    first_sha256 = sha256_file(first)
    second_sha256 = sha256_file(second)
    if (
        first_sha256 == second_sha256
        or first_value["candidate_captured_utc"] == second_value["candidate_captured_utc"]
    ):
        raise V5ProtocolError(
            "C0 candidates are byte-identical or share one capture identity"
        )
    first_payload = {key: value for key, value in first_value.items() if key != "candidate_captured_utc"}
    second_payload = {key: value for key, value in second_value.items() if key != "candidate_captured_utc"}
    return {
        "schema_version": "hispa-v5-execution-runtime-comparison/v1",
        "decision": "RUNTIME_EXECUTION_BASELINE_MATCH"
        if first_payload == second_payload
        else "INVALID_EXECUTION_BASELINE",
        "scientific_evidence": False,
        "first_candidate_sha256": first_sha256,
        "second_candidate_sha256": second_sha256,
        "first_payload_hash": first_value["payload_hash"],
        "second_payload_hash": second_value["payload_hash"],
    }


def approve_execution_attestation(root: Path, first: Path, second: Path) -> dict[str, Any]:
    """Materialize the reviewed C0 baseline at the one tracked V5 location."""
    root = root.resolve()
    clean_commit = _clean_commit(root)
    comparison = compare_execution_attestation_candidates(root, first, second)
    if comparison["decision"] != "RUNTIME_EXECUTION_BASELINE_MATCH":
        raise V5ProtocolError("execution-runtime candidates differ; C1 remains blocked")
    destination = root / EXECUTION_ATTESTATION_RELATIVE
    if destination.exists():
        raise V5ProtocolError("refusing to overwrite approved execution attestation")
    candidate = _load_execution_candidate(root, first)
    independent = _load_execution_candidate(root, second)
    if {
        candidate["execution_repository_commit"],
        independent["execution_repository_commit"],
    } != {clean_commit}:
        raise V5ProtocolError(
            "C0 candidates were not captured from the exact clean approval commit"
        )
    value = {
        "schema_version": "route-b-v5-execution-runtime-attestation/v2",
        "decision": "EXECUTION_RUNTIME_APPROVED",
        "scientific_evidence": False,
        "approved_from_candidate_sha256": comparison["first_candidate_sha256"],
        "independent_candidate_sha256": comparison["second_candidate_sha256"],
        **{key: item for key, item in candidate.items() if key not in {"schema_version", "decision", "candidate_captured_utc", "payload_hash"}},
    }
    value["payload_hash"] = _execution_payload_hash(value)
    atomic_json_write(destination, value)
    return validate_execution_attestation(root)


def validate_execution_attestation(root: Path) -> dict[str, Any]:
    """Validate the approved, metadata-insensitive execution baseline."""
    root = root.resolve()
    path = root / EXECUTION_ATTESTATION_RELATIVE
    value = _json(path, "approved execution runtime attestation")
    required = {
        "schema_version", "decision", "scientific_evidence",
        "approved_from_candidate_sha256", "independent_candidate_sha256",
        "immutable_runtime_manifest_sha256", "protocol_lock_audit_sha256",
        "locked_runtime_hash", "execution_repository_commit", "python_version",
        "pytorch_version", "cuda_runtime", "cudnn_version", "gpu_model",
        "gpu_driver_inventory", "os", "packages", "package_payload_hashes",
        "source_revisions", "package_inventory_scope", "runtime_root_distributions",
        "payload_hash",
    }
    if (
        set(value) != required
        or value.get("schema_version") != "route-b-v5-execution-runtime-attestation/v2"
        or value.get("decision") != "EXECUTION_RUNTIME_APPROVED"
        or value.get("scientific_evidence") is not False
        or value.get("immutable_runtime_manifest_sha256") != sha256_file(root / RUNTIME_MANIFEST_RELATIVE)
        or value.get("protocol_lock_audit_sha256") != sha256_file(root / PROTOCOL_LOCK_AUDIT_RELATIVE)
        or value.get("locked_runtime_hash") != validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)["runtime_hash"]
        or not _is_sha256(value.get("approved_from_candidate_sha256"))
        or not _is_sha256(value.get("independent_candidate_sha256"))
        or not _is_sha256(value.get("payload_hash"))
        or value.get("payload_hash") != _execution_payload_hash(value)
        or not _valid_execution_payload_inventory(value)
    ):
        raise V5ProtocolError("approved execution runtime attestation is malformed or stale")
    return value


def attest_execution_runtime(root: Path) -> dict[str, Any]:
    """Fail closed on all material runtime drift before scientific data access."""
    approved = validate_execution_attestation(root)
    from hispa.governance.v5_release import validate_release_certification_attestation
    validate_release_certification_attestation(root, require_committed=True)
    current = _current_execution_payload_fields(root)
    # C0 records the exact source commit used to establish the payload baseline.
    # The separately reviewed amendment necessarily adds one later governance
    # commit. The scientific run still records its exact HEAD in V5Run; require
    # it to descend from the baseline rather than rejecting that required commit.
    baseline_commit = approved["execution_repository_commit"]
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", baseline_commit, "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    if ancestry.returncode:
        raise V5ProtocolError(
            "executing repository does not descend from the approved C0 baseline commit"
        )
    expected = {key: value for key, value in approved.items() if key in current}
    changed = sorted(
        key
        for key, value in current.items()
        if key != "execution_repository_commit" and expected.get(key) != value
    )
    if changed:
        raise V5ProtocolError(
            "executing runtime differs from approved V5 payload baseline: " + ", ".join(changed)
        )
    return {
        "decision": "EXECUTION_RUNTIME_ATTESTED",
        "scientific_evidence": False,
        "payload_hash": approved["payload_hash"],
        "execution_baseline_repository_commit": baseline_commit,
        "execution_repository_commit": current["execution_repository_commit"],
    }


def runtime_attestation_diagnostic(path: Path) -> dict[str, Any]:
    """Return a serializable, non-scientific explanation of an attestation result."""
    locked = validate_runtime_manifest(path)
    current = _current_runtime_fields()
    changed = sorted(key for key, value in current.items() if locked.get(key) != value)
    locked_hashes = locked["package_hashes"]
    current_hashes = current["package_hashes"]
    package_hash_differences = [
        {
            "name": name,
            "expected_sha256": locked_hashes.get(name, "UNRESOLVED"),
            "actual_sha256": current_hashes.get(name, "UNRESOLVED"),
        }
        for name in sorted(set(locked_hashes) | set(current_hashes))
        if locked_hashes.get(name) != current_hashes.get(name)
    ]
    return {
        "schema_version": "hispa-v5-runtime-attestation-diagnostic/v1",
        "decision": "RUNTIME_ATTESTED" if not changed else "RUNTIME_MISMATCH",
        "scientific_evidence": False,
        "runtime_hash": locked["runtime_hash"],
        "changed_fields": changed,
        "package_hash_differences": package_hash_differences,
        "locked_package_count": len(locked_hashes),
        "current_package_count": len(current_hashes),
    }


def reconcile_runtime_package_hashes(
    path: Path,
    destination: Path,
    *,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Reinstall only hash-mismatched locked packages, then require re-attestation.

    This never updates the immutable manifest and refuses every mismatch other
    than installed package bytes. The final attestation remains the sole gate.
    """
    destination = destination.resolve()
    if destination.exists():
        raise V5ProtocolError("refusing to overwrite runtime reconciliation record")
    before = runtime_attestation_diagnostic(path)
    attempts: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "schema_version": "hispa-v5-runtime-reconciliation/v1",
        "scientific_evidence": False,
        "immutable_runtime_manifest_sha256": sha256_file(path),
        "runtime_hash": before["runtime_hash"],
        "before": before,
        "attempts": attempts,
    }
    if before["decision"] == "RUNTIME_ATTESTED":
        result["decision"] = "RUNTIME_ALREADY_ATTESTED"
        atomic_json_write(destination, result)
        return result
    if before["changed_fields"] != ["package_hashes"]:
        result["decision"] = "RUNTIME_RECONCILIATION_REFUSED"
        result["reason"] = "only an installed-package hash mismatch is repairable"
        atomic_json_write(destination, result)
        return result
    locked = validate_runtime_manifest(path)
    versions = {item["name"]: item["version"] for item in locked["packages"]}
    interpreter = python_executable or sys.executable
    differences = before["package_hash_differences"]
    print(
        "V5_RUNTIME_PROGRESS phase=reconciliation_start "
        f"mismatched_packages={len(differences)}",
        flush=True,
    )
    for index, difference in enumerate(differences, start=1):
        name = difference["name"]
        if name not in versions:
            result["decision"] = "RUNTIME_RECONCILIATION_REFUSED"
            result["reason"] = f"mismatched package is absent from immutable inventory: {name}"
            atomic_json_write(destination, result)
            return result
        specification = _SOURCE_RUNTIME_INSTALLS.get(name, f"{name}=={versions[name]}")
        command = [
            interpreter,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--no-deps",
            "--force-reinstall",
        ]
        if name in {"torch", "torchvision"}:
            command += ["--extra-index-url", _PYTORCH_CUDA_INDEX]
        command.append(specification)
        print(
            "V5_RUNTIME_PROGRESS phase=reinstall "
            f"package={name} index={index}/{len(differences)}",
            flush=True,
        )
        completed = subprocess.run(command, text=True, capture_output=True)
        attempts.append(
            {
                "package": name,
                "specification": specification,
                "returncode": completed.returncode,
                "stdout_sha256": hashlib.sha256(completed.stdout.encode("utf-8")).hexdigest(),
                "stderr_sha256": hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest(),
            }
        )
        if completed.returncode:
            print(
                "V5_RUNTIME_PROGRESS phase=reinstall_failed "
                f"package={name}",
                flush=True,
            )
            result["decision"] = "RUNTIME_RECONCILIATION_FAILED"
            result["after"] = runtime_attestation_diagnostic(path)
            atomic_json_write(destination, result)
            return result
    after = runtime_attestation_diagnostic(path)
    result["after"] = after
    result["decision"] = (
        "RUNTIME_RECONCILED"
        if after["decision"] == "RUNTIME_ATTESTED"
        else "RUNTIME_RECONCILIATION_FAILED"
    )
    print(
        "V5_RUNTIME_PROGRESS phase=reconciliation_complete "
        f"decision={result['decision']}",
        flush=True,
    )
    atomic_json_write(destination, result)
    return result


def attest_current_runtime(path: Path) -> dict[str, Any]:
    """Prove that the executing process matches the immutable Kaggle runtime."""
    diagnostic = runtime_attestation_diagnostic(path)
    changed = diagnostic["changed_fields"]
    if changed:
        packages = [item["name"] for item in diagnostic["package_hash_differences"]]
        suffix = "" if not packages else "; differing packages=" + ",".join(packages)
        raise V5ProtocolError(
            "executing runtime differs from the immutable V5 manifest: "
            + ", ".join(changed)
            + suffix
        )
    return {
        "decision": "RUNTIME_ATTESTED",
        "scientific_evidence": False,
        "runtime_hash": diagnostic["runtime_hash"],
        "matched_fields": sorted(_current_runtime_fields()),
    }


def capture_runtime_manifest(destination: Path) -> dict[str, Any]:
    if destination.exists():
        raise V5ProtocolError("refusing to overwrite a prospective runtime manifest")
    _assert_project_import_precedence()
    (packages, package_hashes, direct_revisions, project_binding, duplicate_records) = (
        _runtime_package_inventory(importlib.metadata.distributions())
    )
    package_versions = {item["name"]: item["version"] for item in packages}
    if package_versions.get("mujoco") != PINNED_RUNTIME["mujoco_version"]:
        raise V5ProtocolError("installed MuJoCo does not match the prospective lock")
    if direct_revisions.get("robosuite") != PINNED_RUNTIME["robosuite_commit"]:
        raise V5ProtocolError(
            "installed Robosuite source revision is unresolved or incorrect"
        )
    if direct_revisions.get("robomimic") != PINNED_RUNTIME["robomimic_commit"]:
        raise V5ProtocolError(
            "installed Robomimic source revision is unresolved or incorrect"
        )
    try:
        import torch
    except ImportError as error:
        raise V5ProtocolError("prospective runtime capture requires PyTorch") from error
    if not torch.cuda.is_available() or torch.cuda.device_count() != EXPECTED_GPU_COUNT:
        raise V5ProtocolError(
            "prospective runtime capture requires exactly two Tesla T4 GPUs"
        )
    gpu_models = [
        torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
    ]
    if set(gpu_models) != {EXPECTED_GPU_MODEL}:
        raise V5ProtocolError("prospective runtime capture requires Tesla T4 GPUs")
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
        capture_output=True,
    )
    if driver.returncode or not driver.stdout.strip():
        raise V5ProtocolError("prospective GPU driver inventory is unavailable")
    value: dict[str, Any] = {
        "schema_version": "route-b-v5-runtime-manifest/v1",
        "decision": "RUNTIME_CAPTURED",
        "scientific_evidence": False,
        "captured_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        **PINNED_RUNTIME,
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_model": gpu_models,
        "gpu_driver_inventory": driver.stdout.strip().splitlines(),
        "os": platform.platform(),
        "packages": sorted(packages, key=lambda item: item["name"]),
        "package_hashes": dict(sorted(package_hashes.items())),
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(RUNTIME_ROOT_DISTRIBUTIONS),
        "duplicate_distribution_records": duplicate_records,
        "source_revisions": direct_revisions,
        "project_source_binding": project_binding,
    }
    value["runtime_hash"] = canonical_json_hash(
        {key: item for key, item in value.items() if key not in _RUNTIME_HASH_EXCLUDED}
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(destination, value)
    validate_runtime_manifest(destination)
    return value


def audit_lock(root: Path, f05_run: Path, runtime_manifest: Path) -> dict[str, Any]:
    repository_commit = _clean_commit(root)
    if f05_run.resolve() != (root / F05_RUN_RELATIVE).resolve():
        raise V5ProtocolError(
            f"prospective lock requires reviewed F05 run {F05_RUN_RELATIVE.as_posix()}"
        )
    expected_runtime = (root / RUNTIME_MANIFEST_RELATIVE).resolve()
    if runtime_manifest.resolve() != expected_runtime or not expected_runtime.is_file():
        raise V5ProtocolError(
            f"prospective runtime manifest must be the tracked {RUNTIME_MANIFEST_RELATIVE.as_posix()}"
        )
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", RUNTIME_MANIFEST_RELATIVE.as_posix()],
        cwd=root,
        text=True,
        capture_output=True,
    )
    if tracked.returncode:
        raise V5ProtocolError(
            "prospective runtime manifest must be committed before the lock audit"
        )
    authorization = validate_v5_authorization(root)
    if authorization.get("protocol_locked") is True:
        raise V5ProtocolError("v5 protocol is already locked")
    if any(
        value is True
        for key, value in authorization.items()
        if key.endswith("_authorized")
    ):
        raise V5ProtocolError("v5 authorization changed before protocol lock")
    draft_hashes = validate_v5_draft(root)
    review = review_disposition(root)
    if review["decision"] != "APPROVE_FOR_PROSPECTIVE_LOCK":
        raise V5ProtocolError(
            "independent review has not approved the prospective lock"
        )
    adjudication = _adjudication(f05_run)
    runtime = validate_runtime_manifest(runtime_manifest)
    return {
        "schema_version": "route-b-v5-protocol-lock-audit/v1",
        "decision": "READY_FOR_PROSPECTIVE_LOCK",
        "scientific_evidence": False,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repository_commit": repository_commit,
        "protocol_family": "v5.0",
        "draft_hashes": draft_hashes,
        "review_record_sha256": review["review_record_sha256"],
        "f05_ledger_sha256": sha256_file(f05_run / "artifact_hashes.sha256"),
        "runtime_manifest_sha256": sha256_file(runtime_manifest),
        "runtime_hash": runtime["runtime_hash"],
        "prospective_collector_route": adjudication["prospective_collector_route"],
        "authorizes_collection": False,
        "authorizes_training": False,
    }


def load_authorization(root: Path) -> dict[str, Any]:
    value = _json(root / AUTHORIZATION_RELATIVE, "v5 authorization state")
    boolean_fields = {
        "protocol_locked",
        "forensics_complete",
        "independent_review_approved",
        "collector_training_authorized",
        "collector_qualification_authorized",
        "collection_authorized",
        "phase1_authorized",
        "parity_authorized",
        "reference_authorized",
        "g0_authorized",
        "g1_authorized",
        "training_authorized",
        "history_authorized",
        "attack_validation_authorized",
        "test_access_authorized",
    }
    evidence_fields = {
        "protocol_lock_evidence_sha256",
        "collector_training_evidence_sha256",
        "collector_qualification_evidence_sha256",
        "collection_evidence_sha256",
        "phase1_evidence_sha256",
        "parity_evidence_sha256",
        "reference_evidence_sha256",
        "g0_evidence_sha256",
        "mamba_training_evidence_sha256",
        "history_evidence_sha256",
        "attack_validation_evidence_sha256",
        "collector_training_custody_sha256",
        "collector_qualification_custody_sha256",
        "collection_custody_sha256",
    }
    allowed = (
        {"schema_version", "status", "prospective_collector_route"}
        | boolean_fields
        | evidence_fields
    )
    if (
        set(value) - allowed
        or value.get("schema_version") != "route-b-v5-authorization-state/v1"
        or any(type(value.get(field)) is not bool for field in boolean_fields)
    ):
        raise V5ProtocolError(
            "v5 authorization state has missing, unknown, or malformed fields"
        )
    for field in set(value) & evidence_fields:
        item = value[field]
        if (
            not isinstance(item, str)
            or len(item) != 64
            or any(char not in "0123456789abcdef" for char in item)
        ):
            raise V5ProtocolError(
                f"v5 authorization evidence hash is malformed: {field}"
            )
    if value["protocol_locked"] is True and value.get(
        "prospective_collector_route"
    ) not in {
        "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID",
        "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT",
    }:
        raise V5ProtocolError(
            "locked v5 authorization has no valid prospective collector route"
        )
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
        raise V5ProtocolError(
            f"{label} evidence is not bound to a SHA-256 artifact ledger"
        )
    try:
        audit_hash_ledger(run_directory)
    except ForensicError as error:
        raise V5ProtocolError(f"{label} artifact ledger is invalid: {error}") from error
    return _json(resolved, f"{label} evidence")


def _require_upstream_custody(
    root: Path, evidence: Path, *, upstream_stage: str
) -> tuple[dict[str, Any], str]:
    """Require the public receipt from a fresh-clone audit before a successor gate."""
    run_id = evidence.resolve().parent.name
    decision_sha256 = sha256_file(evidence)
    try:
        receipt = validate_public_custody_receipt(
            root, stage=upstream_stage, run_id=run_id, decision_sha256=decision_sha256
        )
        custody_hash = committed_custody_receipt_sha256(root, upstream_stage, run_id)
    except V5CustodyError as error:
        raise V5ProtocolError(
            f"{upstream_stage} private custody is absent or invalid"
        ) from error
    return receipt, custody_hash


def _require_protocol_lock_evidence(
    state: dict[str, Any], evidence: Path
) -> dict[str, Any]:
    payload = _json(evidence, "protocol-lock evidence")
    if (
        payload.get("decision") != "READY_FOR_PROSPECTIVE_LOCK"
        or sha256_file(evidence) != state.get("protocol_lock_evidence_sha256")
        or payload.get("prospective_collector_route")
        != state.get("prospective_collector_route")
    ):
        raise V5ProtocolError(
            "protocol-lock evidence does not match the authorized prospective lock"
        )
    return payload


def authorize_transition(
    root: Path,
    transition: str,
    evidence: Path,
    *,
    f05_run: Path | None = None,
    runtime_manifest: Path | None = None,
) -> dict[str, Any]:
    base_commit = _clean_commit(root)
    path = root / AUTHORIZATION_RELATIVE
    state = validate_v5_authorization(root)
    if transition == "protocol-lock":
        if f05_run is None or runtime_manifest is None:
            raise V5ProtocolError("protocol-lock requires F05 and runtime manifests")
        readiness = audit_lock(root, f05_run, runtime_manifest)
        expected_evidence = (root / PROTOCOL_LOCK_AUDIT_RELATIVE).resolve()
        if evidence.resolve() != expected_evidence:
            raise V5ProtocolError(
                f"protocol-lock evidence must use {PROTOCOL_LOCK_AUDIT_RELATIVE.as_posix()}"
            )
        if evidence.exists():
            raise V5ProtocolError(
                "protocol-lock evidence already exists; the atomic lock transition never overwrites it"
            )
        # The audit and authorization state are materialized in one dirty-tree
        # transition from the same clean base commit. Committing an audit first
        # would change its repository_commit and make the evidence self-stale.
        atomic_json_write(evidence, readiness)
        state.update(
            {
                "status": "PROSPECTIVE_LOCKED",
                "protocol_locked": True,
                "forensics_complete": True,
                "independent_review_approved": True,
                "prospective_collector_route": readiness["prospective_collector_route"],
                "protocol_lock_evidence_sha256": sha256_file(evidence),
            }
        )
    else:
        if state.get("protocol_locked") is not True:
            raise V5ProtocolError("prospective protocol is not locked")
        if transition == "collection":
            # C3 creates the irreversible scientific substrate. Require every
            # downstream V5 workflow to exist before results can influence an
            # improvised implementation.
            from hispa.cli.qa_v5 import full_route_readiness

            ready, missing = full_route_readiness(root)
            if not ready:
                raise V5ProtocolError(
                    "collection is blocked until dedicated V5 D1-G4 workflows are implementation-ready: "
                    + ", ".join(missing)
                )
        mapping = {
            "collector-training": ("collector_training_authorized", ()),
            "collector-qualification": ("collector_qualification_authorized", ()),
            "collection": (
                "collection_authorized",
                ("collector_qualification_authorized",),
            ),
            "phase1": ("phase1_authorized", ("collection_authorized",)),
            "parity": ("parity_authorized", ("phase1_authorized",)),
            "reference": ("reference_authorized", ("parity_authorized",)),
            "g0": (
                "g0_authorized",
                (
                    "collection_authorized",
                    "phase1_authorized",
                    "parity_authorized",
                    "reference_authorized",
                ),
            ),
            "mamba-training": (
                "training_authorized",
                ("g0_authorized", "g1_authorized"),
            ),
            "history": ("history_authorized", ("g1_authorized", "training_authorized")),
            "attack-validation": (
                "attack_validation_authorized",
                ("history_authorized",),
            ),
            "test-access": (
                "test_access_authorized",
                ("attack_validation_authorized",),
            ),
        }
        if transition not in mapping:
            raise V5ProtocolError("unsupported authorization transition")
        if transition == "test-access":
            raise V5ProtocolError(
                "G4 cannot authorize locked-test access; a separate confirmatory protocol is required"
            )
        field, prerequisites = mapping[transition]
        if state.get(field) is True:
            raise V5ProtocolError(f"{transition} is already authorized")
        if any(state.get(item) is not True for item in prerequisites):
            raise V5ProtocolError(f"{transition} prerequisites are not authorized")
        if (
            transition == "collector-training"
            and state.get("prospective_collector_route")
            != "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
        ):
            raise V5ProtocolError(
                "collector training is available only for the SMALL-mismatch route"
            )
        route = state.get("prospective_collector_route")
        if transition == "collector-training":
            payload = _require_protocol_lock_evidence(state, evidence)
        elif (
            transition == "collector-qualification"
            and route == "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT"
        ):
            payload = _require_protocol_lock_evidence(state, evidence)
        else:
            payload = _ledger_bound_payload(root, evidence, transition)
            if payload.get("decision") != "PASS":
                raise V5ProtocolError(f"{transition} evidence is not PASS")
            if transition == "collector-qualification":
                if (
                    route != "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
                    or state.get("collector_training_authorized") is not True
                    or payload.get("scientific_evidence") is not False
                    or payload.get("selection_rule")
                    != "earliest minimum complete-trajectory validation loss"
                    or payload.get("rollout_based_selection") is not False
                    or payload.get("locked_test_values_accessed") is not False
                ):
                    raise V5ProtocolError(
                        "collector training evidence violates the locked bounded-BC-RNN route"
                    )
            elif payload.get("scientific_evidence") is not True:
                raise V5ProtocolError(
                    f"{transition} requires independently validated scientific PASS evidence"
                )
            elif payload.get("authorization_transition") != transition:
                raise V5ProtocolError(
                    f"{transition} evidence is bound to a different governance transition"
                )
            upstream_by_transition = {
                "collector-qualification": "collector_training",
                "collection": "collector_qualification",
                "phase1": "collection",
            }
            upstream = upstream_by_transition.get(transition)
            if upstream is not None:
                _, custody_hash = _require_upstream_custody(
                    root, evidence, upstream_stage=upstream
                )
                state[f"{upstream}_custody_sha256"] = custody_hash
        state[field] = True
        if transition == "g0":
            state["g1_authorized"] = True
        state[f"{transition.replace('-', '_')}_evidence_sha256"] = sha256_file(evidence)
    atomic_json_write(path, state)
    validate_v5_authorization(root)
    result = {
        "decision": "AUTHORIZED",
        "transition": transition,
        "scientific_evidence": False,
        "base_commit": base_commit,
        "authorization_state_sha256": sha256_file(path),
    }
    if transition == "protocol-lock":
        result["protocol_lock_evidence"] = str(evidence.resolve())
    return result


def validate_v5_authorization(root: Path) -> dict[str, Any]:
    """Validate either the untouched pre-lock state or its hash-bound successor."""
    root = root.resolve()
    state = load_authorization(root)
    authorized = {
        key
        for key, value in state.items()
        if key.endswith("_authorized") and value is True
    }
    if state["protocol_locked"] is False:
        if (
            state.get("status") != "UNLOCKED"
            or state.get("forensics_complete") is not False
            or state.get("independent_review_approved") is not False
            or authorized
            or "protocol_lock_evidence_sha256" in state
            or "prospective_collector_route" in state
        ):
            raise V5ProtocolError("unlocked v5 authorization state is not fail-closed")
        return state

    if (
        state.get("status") != "PROSPECTIVE_LOCKED"
        or state.get("forensics_complete") is not True
        or state.get("independent_review_approved") is not True
    ):
        raise V5ProtocolError(
            "locked v5 authorization state lacks its governance prerequisites"
        )
    evidence = root / PROTOCOL_LOCK_AUDIT_RELATIVE
    runtime_path = root / RUNTIME_MANIFEST_RELATIVE
    payload = _json(evidence, "protocol-lock evidence")
    runtime = validate_runtime_manifest(runtime_path)
    f05 = _adjudication(root / F05_RUN_RELATIVE)
    expected_evidence_fields = {
        "schema_version",
        "decision",
        "scientific_evidence",
        "created_utc",
        "repository_commit",
        "protocol_family",
        "draft_hashes",
        "review_record_sha256",
        "f05_ledger_sha256",
        "runtime_manifest_sha256",
        "runtime_hash",
        "prospective_collector_route",
        "authorizes_collection",
        "authorizes_training",
    }
    created = payload.get("created_utc")
    try:
        created_at = (
            dt.datetime.fromisoformat(created) if isinstance(created, str) else None
        )
    except ValueError:
        created_at = None
    if (
        set(payload) != expected_evidence_fields
        or payload.get("schema_version") != "route-b-v5-protocol-lock-audit/v1"
        or payload.get("decision") != "READY_FOR_PROSPECTIVE_LOCK"
        or payload.get("scientific_evidence") is not False
        or created_at is None
        or created_at.tzinfo is None
        or payload.get("protocol_family") != "v5.0"
        or payload.get("authorizes_collection") is not False
        or payload.get("authorizes_training") is not False
        or payload.get("prospective_collector_route")
        != state.get("prospective_collector_route")
        or payload.get("prospective_collector_route")
        != f05["prospective_collector_route"]
        or sha256_file(evidence) != state.get("protocol_lock_evidence_sha256")
        or payload.get("f05_ledger_sha256")
        != sha256_file(root / F05_RUN_RELATIVE / "artifact_hashes.sha256")
        or payload.get("runtime_manifest_sha256") != sha256_file(runtime_path)
        or payload.get("runtime_hash") != runtime["runtime_hash"]
        or payload.get("draft_hashes") != validate_v5_draft(root)
        or payload.get("review_record_sha256")
        != review_disposition(root)["review_record_sha256"]
    ):
        raise V5ProtocolError(
            "locked v5 authorization does not match its immutable audit inputs"
        )
    base = payload.get("repository_commit")
    if (
        not isinstance(base, str)
        or len(base) != 40
        or any(character not in "0123456789abcdef" for character in base)
    ):
        raise V5ProtocolError("protocol-lock audit has no valid clean base commit")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base, "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    if ancestor.returncode:
        raise V5ProtocolError(
            "protocol-lock audit base is not an ancestor of the repository"
        )
    if state.get("test_access_authorized") is not False:
        raise V5ProtocolError("prospective v5 cannot authorize locked-test access")
    route = state["prospective_collector_route"]
    prerequisites = {
        "collector_training_authorized": (),
        "collector_qualification_authorized": (
            ("collector_training_authorized",)
            if route == "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
            else ()
        ),
        "collection_authorized": ("collector_qualification_authorized",),
        "phase1_authorized": ("collection_authorized",),
        "parity_authorized": ("phase1_authorized",),
        "reference_authorized": ("parity_authorized",),
        "g0_authorized": (
            "collection_authorized",
            "phase1_authorized",
            "parity_authorized",
            "reference_authorized",
        ),
        "g1_authorized": ("g0_authorized",),
        "training_authorized": ("g0_authorized", "g1_authorized"),
        "history_authorized": ("g1_authorized", "training_authorized"),
        "attack_validation_authorized": ("history_authorized",),
    }
    evidence_by_field = {
        "collector_training_authorized": "collector_training_evidence_sha256",
        "collector_qualification_authorized": "collector_qualification_evidence_sha256",
        "collection_authorized": "collection_evidence_sha256",
        "phase1_authorized": "phase1_evidence_sha256",
        "parity_authorized": "parity_evidence_sha256",
        "reference_authorized": "reference_evidence_sha256",
        "g0_authorized": "g0_evidence_sha256",
        "training_authorized": "mamba_training_evidence_sha256",
        "history_authorized": "history_evidence_sha256",
        "attack_validation_authorized": "attack_validation_evidence_sha256",
    }
    for field, required in prerequisites.items():
        enabled = state[field]
        evidence_field = evidence_by_field.get(field)
        if enabled and any(state[item] is not True for item in required):
            raise V5ProtocolError(
                f"v5 authorization prerequisite chain is broken at {field}"
            )
        if evidence_field is not None and (enabled != (evidence_field in state)):
            raise V5ProtocolError(
                f"v5 authorization evidence binding is inconsistent at {field}"
            )
    custody_requirements = {
        "collector_qualification_authorized": "collector_training_custody_sha256",
        "collection_authorized": "collector_qualification_custody_sha256",
        "phase1_authorized": "collection_custody_sha256",
    }
    for field, custody_field in custody_requirements.items():
        if state[field] != (custody_field in state):
            raise V5ProtocolError(f"v5 authorization lacks required audited custody at {field}")
        if custody_field in state and _is_sha256(state[custody_field]) is False:
            raise V5ProtocolError(f"v5 custody evidence hash is malformed: {custody_field}")
    if (
        state["collector_training_authorized"] is True
        and route != "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
    ):
        raise V5ProtocolError(
            "collector training is enabled for a route that prohibits it"
        )
    return state


def validate_fresh_namespace(
    candidate: list[dict[str, Any]], historical: list[dict[str, Any]]
) -> None:
    import numpy as np

    fields = ("state_hash", "model_xml_hash", "seed", "state_id")
    if len(candidate) != 50 or len(historical) != 50:
        raise V5ProtocolError(
            "qualification namespace comparison requires 50 candidate and 50 historical states"
        )
    for field in fields:
        left = {item.get(field) for item in candidate}
        right = {item.get(field) for item in historical}
        if None in left or len(left) != 50 or left & right:
            raise V5ProtocolError(
                f"fresh qualification namespace violates identity isolation for {field}"
            )
    qualification_root = np.random.SeedSequence(20260825).spawn(3)[2]
    expected_seeds = {
        int(child.generate_state(1)[0]) for child in qualification_root.spawn(50)
    }
    if {item["seed"] for item in candidate} != expected_seeds:
        raise V5ProtocolError(
            "fresh qualification namespace differs from the 50 locked prospective seeds"
        )
