"""Fail-closed separation between forensics and scientific evidence."""
from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from hispa.artifacts.records import atomic_json_write, sha256_file


class ForensicError(RuntimeError):
    """Raised when a forensic operation violates governance or provenance."""


ORIGINAL_RUN_ID = "20260819T182222Z"
ORIGINAL_EVIDENCE_COMMIT = "525855676f713cd1638d464d0a11cee0028fff8b"
ORIGINAL_DELIVERY_COMMIT = "4ebdbdeadfb2b869d7e7ac1e1453b984043eac28"
ORIGINAL_RELATIVE = Path("artifacts/collector_qualification") / ORIGINAL_RUN_ID
FORENSIC_RELATIVE = Path("diagnostics/collector_forensics/runs")
FORENSIC_FLAGS: dict[str, bool | str] = {
    "scientific_evidence": False,
    "synthetic_fixture": False,
    "modifies_v4_decision": False,
    "authorizes_collection": False,
    "authorizes_g0": False,
    "authorizes_training": False,
    "uses_locked_test": False,
    "original_run_id": ORIGINAL_RUN_ID,
    "original_run_immutable": True,
}
_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?")
_FORBIDDEN_AUTH_TRUE = {
    "collection_authorized", "phase1_authorized", "parity_authorized",
    "reference_authorized", "g0_authorized", "g1_authorized",
    "training_authorized", "history_authorized", "history_analysis_authorized",
    "attack_validation_authorized", "attacks_authorized", "test_access_authorized",
}


def utc_run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise ForensicError((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def directory_hashes(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        raise ForensicError(f"required immutable directory is missing: {directory}")
    return {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def authorization_hashes(root: Path) -> dict[str, str]:
    paths = [root / "config/route_b/authorization_state.json", root / "config/route_b/v5_authorization_state.json",
             root / "configs/governance_state.json"]
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in paths if path.is_file()}


def assert_downstream_authorization_fail_closed(root: Path) -> None:
    """Require the historical and global scientific gates to remain closed."""
    for relative in ("config/route_b/authorization_state.json", "configs/governance_state.json"):
        path = root / relative
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        enabled = sorted(key for key in _FORBIDDEN_AUTH_TRUE if payload.get(key) is True)
        # The historical v4 permission to *qualify* the already-failed collector is
        # intentionally not treated as downstream scientific authorization.
        if enabled:
            raise ForensicError(f"downstream authorization is unexpectedly enabled in {relative}: {enabled}")


def assert_authorization_fail_closed(root: Path) -> None:
    """Require the stricter pre-lock state used by forensic commands."""
    assert_downstream_authorization_fail_closed(root)
    prospective = root / "config/route_b/v5_authorization_state.json"
    if prospective.is_file():
        payload = json.loads(prospective.read_text(encoding="utf-8"))
        enabled = sorted(key for key, value in payload.items()
                         if (key.endswith("_authorized") or key == "protocol_locked") and value is True)
        if enabled:
            raise ForensicError(f"prospective v5 authorization changed before forensics completed: {enabled}")


def assert_manifest_non_scientific(value: Any) -> None:
    if isinstance(value, dict):
        if value.get("scientific_evidence") is True or value.get("decision") == "PASS":
            raise ForensicError("forensic output cannot be scientific evidence or a scientific PASS")
        for key in _FORBIDDEN_AUTH_TRUE:
            if value.get(key) is True:
                raise ForensicError(f"forensic output cannot set {key}=true")
        for nested in value.values():
            assert_manifest_non_scientific(nested)
    elif isinstance(value, list):
        for nested in value:
            assert_manifest_non_scientific(nested)


def write_forensic_json(path: Path, value: Any, run_directory: Path) -> None:
    resolved_parent = path.parent.resolve()
    resolved_run = run_directory.resolve()
    if resolved_parent != resolved_run and resolved_run not in resolved_parent.parents:
        raise ForensicError("forensic output path escapes its run directory")
    assert_manifest_non_scientific(value)
    atomic_json_write(path, value)


def write_hash_ledger(run_directory: Path) -> None:
    rows = []
    for path in sorted(run_directory.rglob("*")):
        if path.is_file() and path.name != "artifact_hashes.sha256":
            rows.append(f"{sha256_file(path)}  {path.relative_to(run_directory).as_posix()}")
    target = run_directory / "artifact_hashes.sha256"
    atomic_text(target, "\n".join(rows) + "\n")


def audit_hash_ledger(run_directory: Path) -> None:
    ledger = run_directory / "artifact_hashes.sha256"
    if not ledger.is_file():
        raise ForensicError("forensic hash ledger is missing")
    expected: dict[str, str] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        digest, separator, relative = line.partition("  ")
        if separator != "  " or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ForensicError("forensic hash ledger is malformed")
        expected[relative] = digest
    actual = {
        path.relative_to(run_directory).as_posix(): sha256_file(path)
        for path in sorted(run_directory.rglob("*"))
        if path.is_file() and path.name != ledger.name
    }
    if actual != expected:
        raise ForensicError("forensic artifact hash ledger does not match the run")


@dataclass
class ForensicRun:
    root: Path
    run_id: str
    command: str
    directory: Path
    original_hashes: dict[str, str]
    authorization_hashes_before: dict[str, str]

    @classmethod
    def create(cls, root: Path, run_id: str | None, command: str) -> "ForensicRun":
        root = root.resolve()
        identifier = run_id or utc_run_id()
        if not _RUN_ID.fullmatch(identifier):
            raise ForensicError("forensic run ID must be UTC-like and filesystem safe")
        original = root / ORIGINAL_RELATIVE
        directory = root / FORENSIC_RELATIVE / identifier
        if directory.exists():
            raise ForensicError(f"refusing to overwrite forensic run: {identifier}")
        assert_authorization_fail_closed(root)
        original_hashes = directory_hashes(original)
        auth = authorization_hashes(root)
        directory.mkdir(parents=True)
        manifest = dict(FORENSIC_FLAGS) | {
            "schema_version": "hispa-collector-forensics/v1",
            "forensic_run_id": identifier,
            "producer_command": command,
            "repository_commit": _git(root, "rev-parse", "HEAD"),
            "working_tree_clean": _git(root, "status", "--porcelain", "--untracked-files=all") == "",
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "original_artifact_hashes": original_hashes,
            "authorization_hashes_before": auth,
            "status": "IN_PROGRESS",
        }
        write_forensic_json(directory / "manifest.json", manifest, directory)
        return cls(root, identifier, command, directory, original_hashes, auth)

    def subdirectory(self, name: str) -> Path:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ForensicError("invalid forensic subdirectory name")
        path = self.directory / name
        path.mkdir(exist_ok=True)
        return path

    def finalize(self, status: str, blockers: Iterable[str] = ()) -> None:
        if status not in {"COMPLETE", "BLOCKED", "INCOMPLETE"}:
            raise ForensicError("forensic status is not allowed")
        if directory_hashes(self.root / ORIGINAL_RELATIVE) != self.original_hashes:
            raise ForensicError("immutable v4 artifacts changed during forensic command")
        if authorization_hashes(self.root) != self.authorization_hashes_before:
            raise ForensicError("authorization changed during forensic command")
        assert_authorization_fail_closed(self.root)
        manifest_path = self.directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update({
            "status": status,
            "blockers": sorted(set(blockers)),
            "authorization_hashes_after": authorization_hashes(self.root),
            "original_artifacts_verified_unchanged": True,
        })
        write_forensic_json(manifest_path, manifest, self.directory)
        write_hash_ledger(self.directory)
        audit_hash_ledger(self.directory)


def safe_external_label(path: Path, root: Path) -> str:
    """Return a provenance label without committing a personal absolute path."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return f"EXTERNAL/{path.name}"


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, newline="\n") as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_gzip_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                         compresslevel=9, mtime=0) as compressed:
            compressed.write(text.encode("utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
