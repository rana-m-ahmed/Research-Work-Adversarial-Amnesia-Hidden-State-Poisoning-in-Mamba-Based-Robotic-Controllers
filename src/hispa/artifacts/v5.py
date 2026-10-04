"""Hash-bound prospective V5 run records and independent audits."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.forensics.firewall import ForensicError, audit_hash_ledger, write_hash_ledger
from hispa.governance.v5_protocol import (
    AUTHORIZATION_RELATIVE,
    EXECUTION_ATTESTATION_RELATIVE,
    PROTOCOL_LOCK_AUDIT_RELATIVE,
    RUNTIME_MANIFEST_RELATIVE,
    validate_execution_attestation,
    validate_runtime_manifest,
    validate_v5_authorization,
)


V5_EVIDENCE_RELATIVE = Path("evidence/v5")
_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PRIVATE_SUFFIXES = {".h5", ".hdf5", ".pt", ".pth", ".ckpt"}


class V5ArtifactError(RuntimeError):
    """Raised when prospective evidence is incomplete, stale, or edited."""


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=root, text=True, capture_output=True
    )
    if result.returncode:
        raise V5ArtifactError((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def _is_clean(root: Path) -> bool:
    return _git(root, "status", "--porcelain=v1", "--untracked-files=all") == ""


def _contract_hashes(root: Path) -> dict[str, str]:
    directory = root / "protocol/v5.0-draft"
    paths = sorted(path for path in directory.iterdir() if path.is_file())
    if not paths:
        raise V5ArtifactError("V5 protocol contract directory is empty")
    return {path.name: sha256_file(path) for path in paths}


def _source_records(root: Path, paths: Iterable[Path]) -> dict[str, str]:
    records: dict[str, str] = {}
    for path in sorted({item.resolve(strict=True) for item in paths}):
        try:
            relative = path.relative_to(root.resolve()).as_posix()
        except ValueError as error:
            raise V5ArtifactError(
                "V5 producer source escapes the repository"
            ) from error
        blob = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=root, capture_output=True
        )
        if blob.returncode:
            raise V5ArtifactError(
                f"V5 producer source is not committed at HEAD: {relative}"
            )
        records[relative] = hashlib.sha256(blob.stdout).hexdigest()
    if not records:
        raise V5ArtifactError("V5 producer source inventory is empty")
    return records


def _authorization_snapshot_sha256(value: Any) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def utc_run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@contextlib.contextmanager
def pristine_continuation_checkout(root: Path, original_commit: str):
    """Validate release/runtime in clean original source without hiding draft evidence."""
    root = root.resolve(strict=True)
    if _git(root,"rev-parse","HEAD") != original_commit:
        raise V5ArtifactError("continuation source changed before pristine validation")
    with tempfile.TemporaryDirectory(prefix="hispa-v5-continuation-validation-",dir=root.parent) as name:
        parent = Path(name).resolve(strict=True)
        pristine = parent/"checkout"
        result = subprocess.run(["git","clone","--quiet","--no-hardlinks","--branch","main",str(root),str(pristine)],
                                text=True,capture_output=True)
        if result.returncode:
            raise V5ArtifactError("cannot prepare clean original-source continuation validation")
        if _git(pristine,"rev-parse","HEAD") != original_commit or not _is_clean(pristine):
            raise V5ArtifactError("pristine continuation checkout differs from the original source")
        origin = _git(root,"remote","get-url","origin")
        _git(pristine,"remote","set-url","origin",origin)
        yield pristine
        if not _is_clean(pristine):
            raise V5ArtifactError("continuation validation unexpectedly changed pristine source")


@dataclass(frozen=True)
class V5Run:
    root: Path
    stage: str
    run_id: str
    directory: Path
    manifest: dict[str, Any]

    @classmethod
    def create(
        cls,
        root: Path,
        stage: str,
        *,
        producer_command: str,
        scientific_evidence: bool,
        source_files: Iterable[Path],
        run_id: str | None = None,
    ) -> "V5Run":
        root = root.resolve()
        if not re.fullmatch(r"[a-z][a-z0-9_]*", stage):
            raise V5ArtifactError("V5 evidence stage is not filesystem safe")
        require_stage_not_failed(root, stage)
        identifier = run_id or utc_run_id()
        if _RUN_ID.fullmatch(identifier) is None:
            raise V5ArtifactError("V5 run ID must be UTC-like and filesystem safe")
        if not _is_clean(root):
            raise V5ArtifactError("V5 execution requires a clean committed repository")
        state = validate_v5_authorization(root)
        runtime = validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)
        execution_runtime = validate_execution_attestation(root)
        directory = root / V5_EVIDENCE_RELATIVE / stage / "runs" / identifier
        if directory.exists():
            raise V5ArtifactError(f"refusing to overwrite V5 run {stage}/{identifier}")
        directory.mkdir(parents=True)
        producer_sources = _source_records(root, source_files)
        manifest: dict[str, Any] = {
            "schema_version": "hispa-v5-run-manifest/v2",
            "stage": stage,
            "run_id": identifier,
            "status": "IN_PROGRESS",
            "decision": "IN_PROGRESS",
            "scientific_evidence": bool(scientific_evidence),
            "synthetic_fixture": False,
            "producer_command": producer_command,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "repository_commit": _git(root, "rev-parse", "HEAD"),
            "working_tree_clean_at_start": True,
            "protocol_lock_audit_sha256": sha256_file(
                root / PROTOCOL_LOCK_AUDIT_RELATIVE
            ),
            "runtime_manifest_sha256": sha256_file(root / RUNTIME_MANIFEST_RELATIVE),
            "runtime_hash": runtime["runtime_hash"],
            "execution_runtime_attestation_sha256": sha256_file(
                root / EXECUTION_ATTESTATION_RELATIVE
            ),
            "execution_runtime_payload_hash": execution_runtime["payload_hash"],
            "authorization_state_sha256": sha256_file(root / AUTHORIZATION_RELATIVE),
            "authorization_snapshot": state,
            "contract_hashes": _contract_hashes(root),
            "producer_sources": producer_sources,
            "producer_source_hash": canonical_json_hash(producer_sources),
            "locked_test_values_accessed": False,
        }
        atomic_json_write(directory / "run_manifest.json", manifest)
        return cls(root, stage, identifier, directory, manifest)

    @classmethod
    def resume_in_progress(
        cls, root: Path, stage: str, run_id: str, *, source_files: Iterable[Path],
        retained_files: Iterable[str], optional_files: Iterable[str] = (),
    ) -> "V5Run":
        """Reopen only the same unfinished computation; never a finalized outcome."""
        root = root.resolve(strict=True)
        if stage not in {"collector_training", "g2"} or _RUN_ID.fullmatch(run_id) is None:
            raise V5ArtifactError("continuation stage/run identity is invalid")
        directory = root / V5_EVIDENCE_RELATIVE / stage / "runs" / run_id
        if not directory.is_dir() or not directory.resolve().is_relative_to(root) or any(path.is_symlink() for path in (directory,*directory.parents) if path!=root and root in path.parents):
            raise V5ArtifactError("original in-progress run is absent or outside the repository")
        required = set(retained_files) | {"run_manifest.json"}
        optional = set(optional_files)
        if required & optional or any(not re.fullmatch(r"[a-z][a-z0-9_]*\.json", name) for name in required | optional):
            raise V5ArtifactError("continuation retained-file contract is invalid")
        paths = list(directory.iterdir())
        if any(not path.is_file() or path.is_symlink() for path in paths) or not required <= {path.name for path in paths} <= required | optional:
            raise V5ArtifactError("partial run inventory is incomplete or contains terminal artifacts")
        manifest = json.loads((directory/"run_manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("schema_version") != "hispa-v5-run-manifest/v2"
                or manifest.get("stage") != stage or manifest.get("run_id") != run_id
                or manifest.get("status") != "IN_PROGRESS" or manifest.get("decision") != "IN_PROGRESS"
                or "completed_utc" in manifest
                or manifest.get("synthetic_fixture") is not False
                or manifest.get("scientific_evidence") is not (stage=="g2")
                or manifest.get("locked_test_values_accessed") is not False
                or manifest.get("working_tree_clean_at_start") is not True):
            raise V5ArtifactError("only an unchanged IN_PROGRESS original run can continue")
        if _git(root,"branch","--show-current") != "main" or _git(root,"rev-parse","HEAD") != manifest.get("repository_commit"):
            raise V5ArtifactError("continuation requires the original source commit on main")
        # Preserve the original draft records; permit no unrelated working-tree edit.
        status = subprocess.run(["git","status","--porcelain=v1","-z","--untracked-files=all"],
                                cwd=root,capture_output=True,text=True)
        if status.returncode:
            raise V5ArtifactError("cannot verify continuation working-tree identity")
        allowed = {path.relative_to(root).as_posix() for path in paths}
        for entry in status.stdout.split("\0"):
            if entry and (entry[:2] not in {"??"," M","M ","MM","A ","AM"} or entry[3:] not in allowed):
                raise V5ArtifactError("continuation worktree contains an unrelated edit")
        state = validate_v5_authorization(root)
        authorization,next_gate = ("collector_training_authorized","collector_qualification_authorized") if stage=="collector_training" else ("training_authorized","history_authorized")
        if state.get(authorization) is not True or state.get(next_gate) is not False or state.get("test_access_authorized") is not False:
            raise V5ArtifactError("original stage continuation is not currently authorized")
        runtime = validate_runtime_manifest(root/RUNTIME_MANIFEST_RELATIVE)
        execution = validate_execution_attestation(root)
        current = {
            "authorization_snapshot": state,
            "authorization_state_sha256": sha256_file(root/AUTHORIZATION_RELATIVE),
            "runtime_manifest_sha256": sha256_file(root/RUNTIME_MANIFEST_RELATIVE),
            "runtime_hash": runtime["runtime_hash"],
            "execution_runtime_attestation_sha256": sha256_file(root/EXECUTION_ATTESTATION_RELATIVE),
            "execution_runtime_payload_hash": execution["payload_hash"],
            "protocol_lock_audit_sha256": sha256_file(root/PROTOCOL_LOCK_AUDIT_RELATIVE),
            "contract_hashes": _contract_hashes(root),
            "producer_sources": _source_records(root,source_files),
        }
        current["producer_source_hash"] = canonical_json_hash(current["producer_sources"])
        changed = sorted(key for key,value in current.items() if manifest.get(key) != value)
        if changed:
            raise V5ArtifactError("continuation source/authorization/runtime/protocol changed: "+", ".join(changed))
        return cls(root,stage,run_id,directory,manifest)

    def write_json(self, name: str, value: Any) -> Path:
        if not re.fullmatch(r"[a-z][a-z0-9_]*\.json", name):
            raise V5ArtifactError("V5 JSON artifact name is invalid")
        path = self.directory / name
        if path.exists():
            raise V5ArtifactError(f"refusing to overwrite V5 artifact {name}")
        atomic_json_write(path, value)
        return path

    def finalize(self, decision: str, *, status: str = "COMPLETE") -> None:
        if status not in {"COMPLETE", "INVALID", "FAIL"}:
            raise V5ArtifactError("V5 run status is invalid")
        if decision not in {"PASS", "FAIL", "INVALID"}:
            raise V5ArtifactError("V5 run decision is invalid")
        manifest_path = self.directory / "run_manifest.json"
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        value.update(
            {
                "status": status,
                "decision": decision,
                "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        )
        atomic_json_write(manifest_path, value)
        write_hash_ledger(self.directory)
        audit_v5_run(self.root, self.directory, expected_stage=self.stage)


def audit_v5_run(
    root: Path, run_directory: Path, *, expected_stage: str | None = None
) -> dict[str, Any]:
    root = root.resolve()
    run_directory = run_directory.resolve()
    expected_root = (root / V5_EVIDENCE_RELATIVE).resolve()
    try:
        relative = run_directory.relative_to(expected_root)
    except ValueError as error:
        raise V5ArtifactError("V5 run is outside the public evidence tree") from error
    if (
        len(relative.parts) != 3
        or relative.parts[1] != "runs"
        or _RUN_ID.fullmatch(relative.parts[2]) is None
    ):
        raise V5ArtifactError("V5 run path does not match <stage>/runs/<UTC_RUN_ID>")
    if expected_stage is not None and relative.parts[0] != expected_stage:
        raise V5ArtifactError("V5 run stage differs from the requested audit")
    try:
        audit_hash_ledger(run_directory)
    except ForensicError as error:
        raise V5ArtifactError(str(error)) from error
    manifest_path = run_directory / "run_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5ArtifactError("V5 run manifest is missing or malformed") from error
    required = {
        "schema_version",
        "stage",
        "run_id",
        "status",
        "decision",
        "scientific_evidence",
        "synthetic_fixture",
        "producer_command",
        "created_utc",
        "completed_utc",
        "repository_commit",
        "working_tree_clean_at_start",
        "protocol_lock_audit_sha256",
        "runtime_manifest_sha256",
        "runtime_hash",
        "execution_runtime_attestation_sha256",
        "execution_runtime_payload_hash",
        "authorization_state_sha256",
        "authorization_snapshot",
        "contract_hashes",
        "producer_sources",
        "producer_source_hash",
        "locked_test_values_accessed",
    }
    if (
        set(manifest) != required
        or manifest.get("schema_version") != "hispa-v5-run-manifest/v2"
        or manifest.get("stage") != relative.parts[0]
        or manifest.get("run_id") != relative.parts[2]
        or manifest.get("status") != "COMPLETE"
        or manifest.get("decision") not in {"PASS", "FAIL", "INVALID"}
        or type(manifest.get("scientific_evidence")) is not bool
        or manifest.get("synthetic_fixture") is not False
        or manifest.get("working_tree_clean_at_start") is not True
        or manifest.get("locked_test_values_accessed") is not False
        or _SHA256.fullmatch(str(manifest.get("producer_source_hash"))) is None
        or not isinstance(manifest.get("producer_sources"), dict)
        or not manifest["producer_sources"]
        or canonical_json_hash(manifest["producer_sources"])
        != manifest["producer_source_hash"]
        or _authorization_snapshot_sha256(manifest.get("authorization_snapshot"))
        != manifest.get("authorization_state_sha256")
    ):
        raise V5ArtifactError("V5 run manifest violates its exact contract")
    commit = manifest.get("repository_commit")
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise V5ArtifactError("V5 run repository commit is malformed")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root
    )
    if ancestor.returncode:
        raise V5ArtifactError("V5 run repository commit is stale or unrelated")
    for relative_source, expected_hash in manifest["producer_sources"].items():
        if (
            not isinstance(relative_source, str)
            or not relative_source
            or Path(relative_source).is_absolute()
            or ".." in Path(relative_source).parts
            or _SHA256.fullmatch(str(expected_hash)) is None
        ):
            raise V5ArtifactError("V5 producer source inventory is malformed")
        blob = subprocess.run(
            ["git", "show", f"{commit}:{relative_source}"],
            cwd=root,
            capture_output=True,
        )
        if blob.returncode or hashlib.sha256(blob.stdout).hexdigest() != expected_hash:
            raise V5ArtifactError(
                f"V5 producer source is absent or changed at its recorded commit: {relative_source}"
            )
    runtime = validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)
    execution_runtime = validate_execution_attestation(root)
    if (
        manifest["protocol_lock_audit_sha256"]
        != sha256_file(root / PROTOCOL_LOCK_AUDIT_RELATIVE)
        or manifest["runtime_manifest_sha256"]
        != sha256_file(root / RUNTIME_MANIFEST_RELATIVE)
        or manifest["runtime_hash"] != runtime["runtime_hash"]
        or manifest["execution_runtime_attestation_sha256"]
        != sha256_file(root / EXECUTION_ATTESTATION_RELATIVE)
        or manifest["execution_runtime_payload_hash"] != execution_runtime["payload_hash"]
        or manifest["contract_hashes"] != _contract_hashes(root)
    ):
        raise V5ArtifactError("V5 run immutable protocol or runtime binding is stale")
    snapshot = manifest["authorization_snapshot"]
    stage_requirements = {
        "collector_training": (
            "collector_training_authorized",
            "collector_qualification_authorized",
        ),
        "collector_qualification": (
            "collector_qualification_authorized",
            "collection_authorized",
        ),
        "collection": ("collection_authorized", "phase1_authorized"),
        "phase1": ("phase1_authorized", "parity_authorized"),
        "parity": ("parity_authorized", "reference_authorized"),
        "reference": ("reference_authorized", "g0_authorized"),
        "g0": ("reference_authorized", "g0_authorized"),
        "g1": ("g1_authorized", "training_authorized"),
        "g2": ("training_authorized", "history_authorized"),
        "g3": ("history_authorized", "attack_validation_authorized"),
        "g4": ("attack_validation_authorized", "test_access_authorized"),
    }
    if manifest["stage"] in stage_requirements:
        required_true, required_false = stage_requirements[manifest["stage"]]
        if (
            not isinstance(snapshot, dict)
            or snapshot.get(required_true) is not True
            or snapshot.get(required_false) is not False
            or snapshot.get("test_access_authorized") is not False
        ):
            raise V5ArtifactError(
                "V5 run authorization snapshot is invalid for its stage"
            )
    for path in run_directory.rglob("*"):
        if path.is_symlink() or (
            path.is_file() and path.suffix.lower() in _PRIVATE_SUFFIXES
        ):
            raise V5ArtifactError(
                "V5 public evidence contains a private file or symlink"
            )
        if path.is_file() and path.stat().st_size > 50 * 1024 * 1024:
            raise V5ArtifactError("V5 public evidence contains an oversized blob")
    return manifest


def require_stage_not_failed(root: Path, stage: str) -> None:
    """A finalized bounded FAIL cannot create another scientific attempt."""
    if stage not in {"collector_training", "collector_qualification", "collection", "phase1", "parity", "reference", "g1", "g2", "g3", "g4"}:
        return
    runs = root.resolve() / V5_EVIDENCE_RELATIVE / stage / "runs"
    if not runs.exists():
        return
    for manifest_path in sorted(runs.glob("*/run_manifest.json")):
        if manifest_path.is_symlink():
            raise V5ArtifactError("Prior stage evidence contains a symlink; preserve it for review")
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if value.get("decision") == "FAIL":
            audit_v5_run(root, manifest_path.parent, expected_stage=stage)
            raise V5ArtifactError(f"{stage} already has a finalized scientific FAIL; only audit and custody recovery are permitted")
