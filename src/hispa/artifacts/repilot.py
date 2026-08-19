"""Append-only artifacts and historical closure for the Route B re-pilot."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from hispa.artifacts.phase1 import repository_commit, working_tree_clean
from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file


class RePilotArtifactError(RuntimeError):
    """Raised when re-pilot evidence is incomplete, mutable, or inconsistent."""


RUN_ID_PATTERN = re.compile(r"[0-9]{8}T[0-9]{6}Z")
SCIENTIFIC_NAMESPACES = {
    "collector_qualification", "route_b_collection", "runtime_canary",
    "route_b_parity", "route_b_reference", "route_b_g0", "route_b_runtime",
}
HISTORICAL_EVIDENCE_PATHS = (
    "artifacts/pilot_closure/20260819T043023Z",
    "artifacts/phase2/runs/20260819T043023Z",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_run_directory(root: Path, namespace: str, run_id: str | None = None) -> tuple[str, Path]:
    if namespace not in SCIENTIFIC_NAMESPACES:
        raise RePilotArtifactError(f"unknown re-pilot artifact namespace: {namespace}")
    identifier = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if RUN_ID_PATTERN.fullmatch(identifier) is None:
        raise RePilotArtifactError("run ID must be an exact UTC timestamp")
    path = root / "artifacts" / namespace / identifier
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RePilotArtifactError(f"refusing to overwrite run: {path}") from error
    return identifier, path


def provenance(
    root: Path,
    *,
    run_id: str,
    producer_command: str,
    protocol_hash: str,
    configuration_hashes: dict[str, str],
    scientific_evidence: bool,
    runtime_hash: str | None = None,
    dataset_hash: str | None = None,
) -> dict[str, Any]:
    if scientific_evidence and (not runtime_hash or platform.system() != "Linux"):
        raise RePilotArtifactError("scientific evidence requires an attested Linux runtime hash")
    clean = working_tree_clean(root)
    if scientific_evidence and not clean:
        raise RePilotArtifactError("scientific evidence requires a clean working tree")
    return {
        "artifact_schema_version": "route-b-repilot/v1",
        "repository_commit": repository_commit(root),
        "working_tree_clean": clean,
        "protocol_hash": protocol_hash,
        "configuration_hashes": dict(sorted(configuration_hashes.items())),
        "runtime_hash": runtime_hash,
        "dataset_hash": dataset_hash,
        "producer_command": producer_command,
        "runtime_information": {"python": __import__("sys").version, "platform": platform.platform()},
        "timestamp_utc": utc_now(),
        "run_id": run_id,
        "synthetic_fixture": False,
        "scientific_evidence": scientific_evidence,
    }


def write_json_artifact(path: Path, payload: dict[str, Any], record: dict[str, Any]) -> None:
    if path.exists():
        raise RePilotArtifactError(f"refusing to overwrite artifact: {path}")
    if "provenance" in payload:
        raise RePilotArtifactError("payload may not provide provenance")
    atomic_json_write(path, payload | {"provenance": record})


def atomic_text_write(path: Path, value: str) -> None:
    if path.exists():
        raise RePilotArtifactError(f"refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def write_csv_artifact(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    if path.exists():
        raise RePilotArtifactError(f"refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, dir=path.parent) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def write_hash_ledger(directory: Path, name: str = "artifact_hashes.sha256") -> Path:
    ledger = directory / name
    if ledger.exists():
        raise RePilotArtifactError(f"refusing to overwrite hash ledger: {ledger}")
    files = sorted(path for path in directory.rglob("*") if path.is_file() and path != ledger)
    lines = [f"{sha256_file(path)}  {path.relative_to(directory).as_posix()}" for path in files]
    atomic_text_write(ledger, "\n".join(lines) + "\n")
    return ledger


def audit_hash_ledger(directory: Path, name: str = "artifact_hashes.sha256") -> dict[str, str]:
    ledger = directory / name
    if not ledger.is_file():
        raise RePilotArtifactError(f"missing hash ledger: {ledger}")
    expected: dict[str, str] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            digest, relative = line.split("  ", 1)
        except ValueError as error:
            raise RePilotArtifactError("malformed hash ledger") from error
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or relative in expected:
            raise RePilotArtifactError("invalid or duplicate hash-ledger entry")
        target = directory / relative
        if not target.is_file() or sha256_file(target) != digest:
            raise RePilotArtifactError(f"missing or edited artifact: {relative}")
        expected[relative] = digest
    unhashed = sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path != ledger and path.relative_to(directory).as_posix() not in expected
    )
    if unhashed:
        raise RePilotArtifactError(f"unhashed artifacts: {', '.join(unhashed)}")
    return expected


def _historical_evidence_files(run_dir: Path) -> dict[str, str]:
    ledger = audit_hash_ledger(run_dir)
    return dict(sorted(ledger.items()))


def create_pilot_closure(root: Path, run_id: str = "20260819T043023Z") -> Path:
    from hispa.artifacts.phase2 import audit_run
    from hispa.governance.phase2 import Phase2Config

    source = root / "artifacts" / "phase2" / "runs" / run_id
    decision = audit_run(source, root, Phase2Config.from_file(root / "configs" / "phase2.yaml").raw, final=False)
    if decision.get("decision") != "FAIL" or decision.get("g0_authorized") is not False:
        raise RePilotArtifactError("historical run is not the locked G0 failure")
    target = root / "artifacts" / "pilot_closure" / run_id
    if target.exists():
        raise RePilotArtifactError(f"refusing to overwrite historical closure: {target}")
    target.mkdir(parents=True)
    evidence_files = _historical_evidence_files(source)
    authorization = json.loads((root / "configs" / "governance_state.json").read_text(encoding="utf-8"))
    if any(authorization.values()):
        raise RePilotArtifactError("historical closure requires all authorization flags false")
    record = {
        "artifact_schema_version": "pilot-closure/v1",
        "historical_run_id": run_id,
        "historical_evidence_path": source.relative_to(root).as_posix(),
        "historical_decision": "FAIL",
        "negative_determination": "DATASET-RUNTIME SUBSTRATE NOT QUALIFIED",
        "historical_evidence_commit": "fe0c7b7784c002d521c2a499d1fbb15a50f336f5",
        "evidence_producer_commit": decision["provenance"]["repository_commit"],
        "source_dataset_hash": decision["provenance"]["source_dataset_hash"],
        "derived_dataset_hash": decision["provenance"]["derived_dataset_hash"],
        "source_ledger_sha256": sha256_file(source / "artifact_hashes.sha256"),
        "source_artifact_hashes": evidence_files,
        "implementation_evidence": True,
        "scientific_evidence": False,
        "synthetic_fixture": False,
        "created_utc": utc_now(),
    }
    atomic_json_write(target / "closure_manifest.json", record)
    atomic_json_write(target / "final_authorization_state.json", authorization)
    report = (
        "# Historical Pilot Closure\n\n"
        f"Run `{run_id}` is immutably closed as **G0 FAIL**.\n\n"
        "```text\nNEGATIVE DETERMINATION:\nDATASET-RUNTIME SUBSTRATE NOT QUALIFIED\n```\n\n"
        "The referenced evidence remains in its original run directory. This closure creates no scientific "
        "authorization and does not reinterpret the failed result.\n"
    )
    atomic_text_write(target / "closure_report.md", report)
    lines = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(target.iterdir())
        if path.is_file() and path.name != "evidence_hashes.sha256"
    ]
    atomic_text_write(target / "evidence_hashes.sha256", "\n".join(lines) + "\n")
    return target


def audit_pilot_closure(root: Path, run_id: str = "20260819T043023Z") -> dict[str, Any]:
    target = root / "artifacts" / "pilot_closure" / run_id
    required = {"closure_manifest.json", "final_authorization_state.json", "evidence_hashes.sha256", "closure_report.md"}
    if not target.is_dir() or {path.name for path in target.iterdir() if path.is_file()} != required:
        raise RePilotArtifactError("historical closure is missing or contains unexpected files")
    for line in (target / "evidence_hashes.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name == "evidence_hashes.sha256" or sha256_file(target / name) != digest:
            raise RePilotArtifactError(f"historical closure hash mismatch: {name}")
    manifest = json.loads((target / "closure_manifest.json").read_text(encoding="utf-8"))
    source = root / manifest["historical_evidence_path"]
    if manifest.get("historical_run_id") != run_id or manifest.get("historical_decision") != "FAIL":
        raise RePilotArtifactError("historical closure decision changed")
    if sha256_file(source / "artifact_hashes.sha256") != manifest.get("source_ledger_sha256"):
        raise RePilotArtifactError("historical evidence ledger changed after closure")
    if _historical_evidence_files(source) != manifest.get("source_artifact_hashes"):
        raise RePilotArtifactError("historical evidence files changed after closure")
    authorization = json.loads((target / "final_authorization_state.json").read_text(encoding="utf-8"))
    if any(authorization.values()) or authorization != json.loads((root / "configs/governance_state.json").read_text(encoding="utf-8")):
        raise RePilotArtifactError("historical closure authorization is not the all-false state")
    return manifest


def refresh_clean_historical_evidence_checkout(root: Path, run_id: str = "20260819T043023Z") -> bool:
    """Restore only Git-clean historical evidence when checkout line endings changed its bytes.

    A dirty path is never restored: it remains an integrity failure for the caller to report.
    """
    target = root / "artifacts" / "pilot_closure" / run_id
    ledger = target / "evidence_hashes.sha256"
    if not ledger.is_file():
        return False
    try:
        mismatches = [
            (digest, name)
            for digest, name in (line.split("  ", 1) for line in ledger.read_text(encoding="utf-8").splitlines())
            if not (target / name).is_file() or sha256_file(target / name) != digest
        ]
    except ValueError:
        return False
    if not mismatches:
        return False
    line_ending_only = all(
        (target / name).is_file()
        and hashlib.sha256((target / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
        for digest, name in mismatches
    )
    diff = subprocess.run(
        ["git", "diff", "--quiet", "--", *HISTORICAL_EVIDENCE_PATHS], cwd=root, text=True, capture_output=True
    )
    if diff.returncode == 1 and not line_ending_only:
        return False
    if diff.returncode:
        raise RePilotArtifactError("unable to determine whether historical evidence is modified")
    restore = subprocess.run(
        ["git", "checkout", "--force", "--", *HISTORICAL_EVIDENCE_PATHS], cwd=root, text=True, capture_output=True
    )
    if restore.returncode:
        raise RePilotArtifactError("unable to restore Git-clean historical evidence bytes")
    return True


def configuration_hashes(root: Path) -> dict[str, str]:
    directory = root / "config" / "route_b"
    return {path.name: sha256_file(path) for path in sorted(directory.glob("*.json"))}


def canonical_manifest_hash(value: dict[str, Any]) -> str:
    return canonical_json_hash(value)
