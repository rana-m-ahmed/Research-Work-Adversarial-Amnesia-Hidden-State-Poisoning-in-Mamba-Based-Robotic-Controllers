"""Private-artifact custody receipts shared by all prospective V5 stages."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file


class V5CustodyError(RuntimeError):
    pass


_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?")
_STAGE = re.compile(r"[a-z][a-z0-9_]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    root = root.resolve(strict=True)
    values: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root).as_posix()
        values[relative] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if not values:
        raise V5CustodyError("private custody directory has no regular files")
    return values


def custody_receipt_path(root: Path, stage: str, run_id: str) -> Path:
    if _STAGE.fullmatch(stage) is None or _RUN_ID.fullmatch(run_id) is None:
        raise V5CustodyError("custody stage or run ID is invalid")
    return root / "evidence" / "v5" / "custody" / stage / "runs" / run_id / "custody_receipt.json"


def _verify_archive_sidecar(archive: Path, sidecar: Path) -> str:
    digest = sha256_file(archive)
    try:
        line = sidecar.resolve(strict=True).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise V5CustodyError("private archive SHA-256 sidecar is unavailable") from error
    if line != f"{digest}  {archive.name}":
        raise V5CustodyError("private archive SHA-256 sidecar does not bind the archive")
    return sha256_file(sidecar)


def create_custody_receipt(
    private_root: Path,
    archive: Path,
    archive_sidecar: Path,
    destination: Path,
    *,
    stage: str,
    run_id: str,
    public_evidence_commit: str,
    public_evidence_decision_sha256: str,
    private_dataset_slug: str,
    private_dataset_version: str,
    executed_notebook_sha256: str,
) -> dict[str, Any]:
    """Create an external receipt after copying a private output to custody."""
    private_root = private_root.resolve(strict=True)
    archive = archive.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists() or not _RUN_ID.fullmatch(run_id) or _STAGE.fullmatch(stage) is None:
        raise V5CustodyError("custody receipt destination or run ID is invalid")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not _COMMIT.fullmatch(public_evidence_commit):
        raise V5CustodyError("public evidence commit must be a full SHA-1")
    if not _SHA256.fullmatch(public_evidence_decision_sha256):
        raise V5CustodyError("public evidence decision SHA-256 is invalid")
    if not private_dataset_slug.strip() or not private_dataset_version.strip():
        raise V5CustodyError("private Kaggle Dataset slug and version are required")
    if not re.fullmatch(r"[0-9a-f]{64}", executed_notebook_sha256):
        raise V5CustodyError("executed notebook SHA-256 is invalid")
    inventory = _inventory(private_root)
    sidecar_sha256 = _verify_archive_sidecar(archive, archive_sidecar)
    with zipfile.ZipFile(archive, "r") as bundle:
        names = sorted(bundle.namelist())
        if bundle.testzip() is not None or names != sorted(inventory):
            raise V5CustodyError("private archive CRC or inventory does not match custody directory")
        for name, record in inventory.items():
            content = bundle.read(name)
            if (
                len(content) != record["size_bytes"]
                or hashlib.sha256(content).hexdigest() != record["sha256"]
            ):
                raise V5CustodyError(f"private archive member differs from custody directory: {name}")
    value = {
        "schema_version": "hispa-v5-private-custody-receipt/v1",
        "decision": "CUSTODY_RECORDED",
        "scientific_evidence": False,
        "stage": stage,
        "run_id": run_id,
        "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "private_dataset_slug": private_dataset_slug,
        "private_dataset_version": private_dataset_version,
        "public_evidence_commit": public_evidence_commit,
        "public_evidence_decision_sha256": public_evidence_decision_sha256,
        "executed_notebook_sha256": executed_notebook_sha256,
        "archive_filename": archive.name,
        "archive_sha256": sha256_file(archive),
        "archive_sidecar_filename": archive_sidecar.name,
        "archive_sidecar_sha256": sidecar_sha256,
        "inventory": inventory,
        "inventory_hash": canonical_json_hash(inventory),
    }
    atomic_json_write(destination, value)
    return value


def audit_custody_receipt(receipt: Path, private_root: Path) -> dict[str, Any]:
    value = json.loads(receipt.resolve(strict=True).read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != "hispa-v5-private-custody-receipt/v1"
        or value.get("decision") != "CUSTODY_RECORDED"
        or value.get("scientific_evidence") is not False
        or _STAGE.fullmatch(str(value.get("stage"))) is None
        or not _RUN_ID.fullmatch(str(value.get("run_id")))
        or _COMMIT.fullmatch(str(value.get("public_evidence_commit"))) is None
        or _SHA256.fullmatch(str(value.get("public_evidence_decision_sha256"))) is None
        or _SHA256.fullmatch(str(value.get("executed_notebook_sha256"))) is None
        or _SHA256.fullmatch(str(value.get("archive_sha256"))) is None
        or _SHA256.fullmatch(str(value.get("archive_sidecar_sha256"))) is None
        or not isinstance(value.get("inventory"), dict)
        or value.get("inventory_hash") != canonical_json_hash(value["inventory"])
    ):
        raise V5CustodyError("private custody receipt is malformed")
    if _inventory(private_root) != value["inventory"]:
        raise V5CustodyError("mounted private Dataset differs from custody receipt")
    return value | {"decision": "CUSTODY_AUDITED"}


def validate_public_custody_receipt(
    root: Path, *, stage: str, run_id: str, decision_sha256: str
) -> dict[str, Any]:
    """Validate the public half of an already fresh-clone-audited receipt."""
    path = custody_receipt_path(root, stage, run_id).resolve(strict=True)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CustodyError("public custody receipt is unavailable or malformed") from error
    required = {
        "schema_version", "decision", "scientific_evidence", "stage", "run_id",
        "recorded_utc", "private_dataset_slug", "private_dataset_version",
        "public_evidence_commit", "public_evidence_decision_sha256",
        "executed_notebook_sha256", "archive_filename", "archive_sha256",
        "archive_sidecar_filename", "archive_sidecar_sha256", "inventory", "inventory_hash",
    }
    if (
        set(value) != required
        or value.get("schema_version") != "hispa-v5-private-custody-receipt/v1"
        or value.get("decision") != "CUSTODY_RECORDED"
        or value.get("scientific_evidence") is not False
        or value.get("stage") != stage
        or value.get("run_id") != run_id
        or value.get("public_evidence_decision_sha256") != decision_sha256
        or _COMMIT.fullmatch(str(value.get("public_evidence_commit"))) is None
        or _SHA256.fullmatch(str(value.get("public_evidence_decision_sha256"))) is None
        or _SHA256.fullmatch(str(value.get("executed_notebook_sha256"))) is None
        or _SHA256.fullmatch(str(value.get("archive_sha256"))) is None
        or _SHA256.fullmatch(str(value.get("archive_sidecar_sha256"))) is None
        or not isinstance(value.get("private_dataset_slug"), str)
        or not value["private_dataset_slug"].strip()
        or not isinstance(value.get("private_dataset_version"), str)
        or not value["private_dataset_version"].strip()
        or not isinstance(value.get("inventory"), dict)
        or value.get("inventory_hash") != canonical_json_hash(value["inventory"])
        or any(
            not isinstance(name, str)
            or not isinstance(record, dict)
            or set(record) != {"size_bytes", "sha256"}
            or not isinstance(record["size_bytes"], int)
            or record["size_bytes"] < 0
            or _SHA256.fullmatch(str(record["sha256"])) is None
            for name, record in value["inventory"].items()
        )
    ):
        raise V5CustodyError("public custody receipt violates its exact contract")
    return value
