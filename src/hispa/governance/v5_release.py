"""Independent approval and verification of the no-science V5 release certification."""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.mamba_reference.fidelity import PINNED_MAMBA_COMMIT


RELEASE_CERTIFICATION_ATTESTATION_RELATIVE = Path(
    "governance/v5/release_certification_attestation.json"
)
_SCHEMA = "hispa-v5-release-certification-attestation/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


class V5ReleaseError(RuntimeError):
    pass


def _json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.resolve(strict=True).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5ReleaseError(f"{label} is missing or malformed") from error
    if not isinstance(value, dict):
        raise V5ReleaseError(f"{label} is not an object")
    return value


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise V5ReleaseError((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def validate_external_release_certification(
    certification_path: Path, mamba_install_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    certification = _json(certification_path, "release certification")
    mamba = _json(mamba_install_path, "Mamba install record")
    required = {
        "schema_version", "decision", "scientific_evidence", "data_accessed",
        "locked_test_values_accessed", "repository_commit", "no_data_session",
        "portable_checks", "runtime_candidate_sha256", "runtime_payload_hash",
        "mamba_install_record_sha256", "bc_rnn_determinism", "mujoco_integration_replay",
        "mamba_fidelity_smoke", "g4_canary", "custody_canary",
    }
    if (
        set(certification) != required
        or certification.get("schema_version") != "hispa-v5-release-certification/v1"
        or certification.get("decision") != "RELEASE_CERTIFICATION_PASS"
        or certification.get("scientific_evidence") is not False
        or certification.get("data_accessed") is not False
        or certification.get("locked_test_values_accessed") is not False
        or _COMMIT.fullmatch(str(certification.get("repository_commit"))) is None
        or _SHA256.fullmatch(str(certification.get("runtime_candidate_sha256"))) is None
        or _SHA256.fullmatch(str(certification.get("runtime_payload_hash"))) is None
        or _SHA256.fullmatch(
            str(certification.get("mamba_install_record_sha256"))
        ) is None
        or certification.get("mamba_install_record_sha256")
        != sha256_file(mamba_install_path.resolve(strict=True))
    ):
        raise V5ReleaseError("release certification violates its exact approval contract")
    no_data = certification.get("no_data_session")
    if (
        not isinstance(no_data, dict)
        or no_data.get("kaggle_input_file_count") != 0
        or no_data.get("data_accessed") is not False
    ):
        raise V5ReleaseError("release certification was not produced in a no-data session")
    checks = certification.get("portable_checks")
    if (
        not isinstance(checks, dict)
        or set(checks) != {
            "repository_validator", "full_pytest", "notebook_regeneration",
            "release_notebook_regeneration", "managed_notebook_regeneration", "generated_diff", "whitespace", "clean_worktree",
        }
        or any(
            not isinstance(item, dict) or item.get("returncode") != 0
            for item in checks.values()
        )
    ):
        raise V5ReleaseError("release certification portable QA is incomplete or failed")
    determinism = certification.get("bc_rnn_determinism")
    mujoco = certification.get("mujoco_integration_replay")
    fidelity = certification.get("mamba_fidelity_smoke")
    g4 = certification.get("g4_canary")
    custody = certification.get("custody_canary")
    if (
        not isinstance(determinism, dict)
        or determinism.get("decision") != "PASS"
        or determinism.get("independent_process_count") != 2
        or not isinstance(mujoco, dict)
        or mujoco.get("decision") != "PASS"
        or mujoco.get("replica_count") != 3
        or mujoco.get("integration_state_spec") != "mjSTATE_INTEGRATION"
        or not isinstance(fidelity, dict)
        or fidelity.get("decision") != "PASS"
        or fidelity.get("official_commit") != PINNED_MAMBA_COMMIT
        or not isinstance(g4, dict)
        or g4.get("decision") != "PASS"
        or g4.get("objective_sign_mutation_detected") is not True
        or not isinstance(custody, dict)
        or custody.get("decision") != "PASS"
    ):
        raise V5ReleaseError("one or more release-certification canaries did not pass")
    mamba_required = {
        "schema_version", "scientific_evidence", "official_commit", "source_tree",
        "dependency_versions", "nvcc", "pip_returncode", "decision", "import_probe",
    }
    if (
        set(mamba) != mamba_required
        or mamba.get("schema_version") != "hispa-v5-mamba-source-install/v1"
        or mamba.get("scientific_evidence") is not False
        or mamba.get("decision") != "MAMBA_BUILD_IMPORT_PASS"
        or mamba.get("official_commit") != PINNED_MAMBA_COMMIT
        or mamba.get("pip_returncode") != 0
        or not isinstance(mamba.get("import_probe"), dict)
        or mamba["import_probe"].get("mamba_version") != "1.2.2"
    ):
        raise V5ReleaseError("pinned Mamba build/import record is not approved")
    return certification, mamba


def approve_release_certification(
    root: Path,
    certification_path: Path,
    mamba_install_path: Path,
    destination: Path | None = None,
    *, runtime_candidate_path: Path,
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    destination = (
        root / RELEASE_CERTIFICATION_ATTESTATION_RELATIVE
        if destination is None
        else destination.resolve()
    )
    if destination != root / RELEASE_CERTIFICATION_ATTESTATION_RELATIVE:
        raise V5ReleaseError("release attestation must use its canonical repository path")
    if destination.exists():
        raise V5ReleaseError("refusing to overwrite release-certification attestation")
    if _git(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise V5ReleaseError("release approval requires a clean repository before writing")
    head = _git(root, "rev-parse", "HEAD")
    certification, mamba = validate_external_release_certification(
        certification_path, mamba_install_path
    )
    from hispa.governance.v5_protocol import validate_execution_attestation_candidate
    try:
        candidate = validate_execution_attestation_candidate(root, runtime_candidate_path)
    except Exception as error:
        raise V5ReleaseError("certification runtime candidate is invalid") from error
    if (
        sha256_file(runtime_candidate_path) != certification["runtime_candidate_sha256"]
        or candidate["payload_hash"] != certification["runtime_payload_hash"]
        or candidate["execution_repository_commit"] != certification["repository_commit"]
    ):
        raise V5ReleaseError("certification runtime candidate bytes, payload, or commit differ")
    if certification["repository_commit"] != head:
        raise V5ReleaseError(
            "release certification was not executed from the exact approval commit"
        )
    value = {
        "schema_version": _SCHEMA,
        "decision": "RELEASE_CERTIFICATION_APPROVED",
        "scientific_evidence": False,
        "approved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "approved_base_commit": head,
        "certification_sha256": sha256_file(certification_path.resolve(strict=True)),
        "mamba_install_record_sha256": sha256_file(
            mamba_install_path.resolve(strict=True)
        ),
        "runtime_payload_hash": certification["runtime_payload_hash"],
        "official_mamba_commit": mamba["official_commit"],
        "mamba_source_tree": mamba["source_tree"],
        "mamba_dependency_versions": mamba["dependency_versions"],
        "mamba_nvcc_version": mamba["nvcc"]["version"],
        "data_accessed": False,
        "locked_test_access_authorized": False,
    }
    atomic_json_write(destination, value)
    validate_release_certification_attestation(root, require_committed=False)
    return value


def validate_release_certification_attestation(
    root: Path, *, require_committed: bool = True
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    path = root / RELEASE_CERTIFICATION_ATTESTATION_RELATIVE
    value = _json(path, "release-certification attestation")
    required = {
        "schema_version", "decision", "scientific_evidence", "approved_utc",
        "approved_base_commit", "certification_sha256",
        "mamba_install_record_sha256", "runtime_payload_hash",
        "official_mamba_commit", "mamba_source_tree",
        "mamba_dependency_versions", "mamba_nvcc_version", "data_accessed",
        "locked_test_access_authorized",
    }
    if (
        set(value) != required
        or value.get("schema_version") != _SCHEMA
        or value.get("decision") != "RELEASE_CERTIFICATION_APPROVED"
        or value.get("scientific_evidence") is not False
        or _COMMIT.fullmatch(str(value.get("approved_base_commit"))) is None
        or any(
            _SHA256.fullmatch(str(value.get(field))) is None
            for field in (
                "certification_sha256", "mamba_install_record_sha256",
                "runtime_payload_hash",
            )
        )
        or value.get("official_mamba_commit") != PINNED_MAMBA_COMMIT
        or _COMMIT.fullmatch(str(value.get("mamba_source_tree"))) is None
        or not isinstance(value.get("mamba_dependency_versions"), dict)
        or set(value["mamba_dependency_versions"]) != {
            "torch", "packaging", "wheel", "ninja",
            "einops", "triton", "transformers",
        }
        or any(
            not isinstance(item, str) or not item
            for item in value["mamba_dependency_versions"].values()
        )
        or not isinstance(value.get("mamba_nvcc_version"), str)
        or not value["mamba_nvcc_version"]
        or value.get("data_accessed") is not False
        or value.get("locked_test_access_authorized") is not False
    ):
        raise V5ReleaseError("release-certification attestation is malformed")
    try:
        approved = dt.datetime.fromisoformat(str(value["approved_utc"]))
    except ValueError as error:
        raise V5ReleaseError("release-certification approval time is malformed") from error
    if approved.tzinfo is None:
        raise V5ReleaseError("release-certification approval time has no timezone")
    base = value["approved_base_commit"]
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    relative = RELEASE_CERTIFICATION_ATTESTATION_RELATIVE.as_posix()
    if not require_committed:
        if head != base:
            raise V5ReleaseError("pre-commit release approval must remain on certified HEAD")
        dirty = [line for line in status.splitlines() if line]
        if len(dirty) != 1 or not dirty[0].endswith(relative):
            raise V5ReleaseError("pre-commit release approval contains unrelated changes")
        return value
    if status:
        raise V5ReleaseError("committed release approval requires a clean repository")
    # Validate every historical commit, not only the net diff: changed-and-reverted
    # source or approval bytes also invalidate the frozen release.
    if subprocess.run(["git", "merge-base", "--is-ancestor", base, head],
                      cwd=root, capture_output=True).returncode != 0:
        raise V5ReleaseError("certified commit is not an ancestor of HEAD")
    commits = _git(root, "rev-list", "--reverse", f"{base}..{head}").splitlines()
    if not commits:
        raise V5ReleaseError("release approval must be the direct single-file child of the certified commit")
    parent = base
    for index, commit in enumerate(commits):
        parents = _git(root, "rev-list", "--parents", "-n", "1", commit).split()
        changed = set(_git(root, "diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines())
        if parents != [commit, parent]:
            raise V5ReleaseError("release descendants must be a linear fast-forward history")
        if index == 0:
            if changed != {relative}:
                raise V5ReleaseError("release approval must be the direct single-file child of the certified commit")
            # Git hashes the raw blob; this also works with local newline conversion.
            approved_blob = _git(root, "rev-parse", f"{commit}:{relative}")
            if _git(root, "rev-parse", f"HEAD:{relative}") != approved_blob:
                raise V5ReleaseError("release approval bytes changed after certification")
        elif any(path not in {
            "config/route_b/v5_authorization_state.json",
            "governance/v5/execution_runtime_attestation.json",
        } and not path.startswith("evidence/v5/") for path in changed):
            raise V5ReleaseError("release descendant changed frozen source or approval bytes")
        parent = commit
    return value
