"""Source-bound private-artifact custody receipts for prospective V5 stages."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.artifacts.private_archive import publish_archive, verify_archive
from hispa.kaggle.storage import validate_dataset_receipt


class V5CustodyError(RuntimeError):
    pass


_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?")
_STAGE = re.compile(r"[a-z][a-z0-9_]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SCHEMA = "hispa-v5-private-custody-receipt/v2"
_HANDOFF_SCHEMA = "hispa-v5-private-handoff/v2"


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    root = root.resolve(strict=True)
    values: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise V5CustodyError("private custody Dataset contains a symlink")
        if path.is_file():
            values[path.relative_to(root).as_posix()] = {
                "size_bytes": path.stat().st_size, "sha256": sha256_file(path)
            }
    if not values:
        raise V5CustodyError("private custody directory has no regular files")
    return values


def _member(root: Path, path: Path, label: str) -> str:
    if path.is_symlink():
        raise V5CustodyError(f"{label} is a symlink")
    try:
        item = path.resolve(strict=True)
        relative = item.relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise V5CustodyError(f"{label} is not a member of the mounted private Dataset") from error
    if item.is_symlink() or not item.is_file():
        raise V5CustodyError(f"{label} is not a regular mounted private Dataset file")
    return relative.as_posix()


def _contained(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise V5CustodyError("custody path is not a safe relative path")
    candidate = root / relative
    if candidate.is_symlink():
        raise V5CustodyError("custody path is a symlink")
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root.resolve(strict=True))
    except ValueError as error:
        raise V5CustodyError("custody path escapes mounted Dataset") from error
    return resolved


def _verify_archive(archive: Path, inventory: dict[str, dict[str, Any]]) -> None:
    try:
        verify_archive(archive, inventory)
    except (OSError, ValueError) as error:
        raise V5CustodyError(str(error)) from error


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(["git", *arguments], cwd=root, text=True, capture_output=True)
    if completed.returncode:
        raise V5CustodyError((completed.stderr or completed.stdout).strip())
    return completed.stdout.strip()


def custody_receipt_path(root: Path, stage: str, run_id: str) -> Path:
    if _STAGE.fullmatch(stage) is None or _RUN_ID.fullmatch(run_id) is None:
        raise V5CustodyError("custody stage or run ID is invalid")
    return root / "evidence" / "v5" / "custody" / stage / "runs" / run_id / "custody_receipt.json"


def kaggle_dataset_receipt_path(root: Path, stage: str, run_id: str) -> Path:
    if _STAGE.fullmatch(stage) is None or _RUN_ID.fullmatch(run_id) is None:
        raise V5CustodyError("Kaggle receipt stage or run ID is invalid")
    return (
        root
        / "evidence"
        / "v5"
        / "custody"
        / stage
        / "runs"
        / run_id
        / "kaggle_dataset_receipt.json"
    )


def _validate_public_kaggle_receipt(
    root: Path, custody: dict[str, Any]
) -> dict[str, Any]:
    path = kaggle_dataset_receipt_path(root, custody["stage"], custody["run_id"])
    try:
        value = json.loads(path.resolve(strict=True).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CustodyError(
            "verified Kaggle Dataset receipt is unavailable or malformed"
        ) from error
    try:
        receipt = validate_dataset_receipt(value)
    except Exception as error:
        raise V5CustodyError(str(error)) from error
    if (
        receipt["stage"] != custody["stage"]
        or receipt["run_id"] != custody["run_id"]
        or receipt["dataset_handle"] != custody["private_dataset_slug"]
        or str(receipt["dataset_version"]) != str(custody["private_dataset_version"])
        or receipt["dataset_inventory_hash"] != custody["dataset_inventory_hash"]
        or receipt["dataset_inventory"] != custody["dataset_inventory"]
    ):
        raise V5CustodyError(
            "verified Kaggle Dataset receipt differs from public custody receipt"
        )
    return receipt


def _verify_sidecar(archive: Path, sidecar: Path) -> str:
    digest = sha256_file(archive)
    try:
        text = sidecar.resolve(strict=True).read_text(encoding="utf-8").strip()
    except OSError as error:
        raise V5CustodyError("private archive SHA-256 sidecar is unavailable") from error
    if text != f"{digest}  {archive.name}":
        raise V5CustodyError("private archive SHA-256 sidecar does not bind the archive")
    return sha256_file(sidecar)


def _decision_path(root: Path, stage: str, run_id: str, decision: Path) -> str:
    try:
        relative = decision.resolve(strict=True).relative_to(root.resolve()).as_posix()
    except (OSError, ValueError) as error:
        raise V5CustodyError("public decision escapes the repository") from error
    prefix = f"evidence/v5/{stage}/runs/{run_id}/"
    if not relative.startswith(prefix) or not relative.endswith("_decision.json"):
        raise V5CustodyError("public decision path is not the exact stage decision artifact")
    return relative


def _verify_public_binding(root: Path, commit: str, decision_path: str, decision_sha256: str) -> None:
    if _COMMIT.fullmatch(commit) is None or _SHA256.fullmatch(decision_sha256) is None:
        raise V5CustodyError("public evidence commit or decision hash is invalid")
    _git(root, "rev-parse", "--verify", "origin/main")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], cwd=root)
    if ancestor.returncode:
        raise V5CustodyError("public evidence commit is not reachable from origin/main")
    blob = subprocess.run(["git", "show", f"{commit}:{decision_path}"], cwd=root, capture_output=True)
    if blob.returncode or hashlib.sha256(blob.stdout).hexdigest() != decision_sha256:
        raise V5CustodyError("public evidence commit does not contain the exact decision bytes")


def _committed_decision_sha256(root: Path, commit: str, decision_path: str) -> str:
    blob = subprocess.run(["git", "show", f"{commit}:{decision_path}"], cwd=root, capture_output=True)
    if blob.returncode:
        raise V5CustodyError("public evidence commit does not contain the declared decision")
    return hashlib.sha256(blob.stdout).hexdigest()


def _handoff(
    path: Path, *, stage: str, run_id: str, commit: str, decision_path: str,
    decision_sha256: str, archive: Path, sidecar: Path, notebook: Path,
) -> dict[str, Any]:
    try:
        value = json.loads(path.resolve(strict=True).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CustodyError("private handoff record is unavailable or malformed") from error
    expected = {
        "schema_version": _HANDOFF_SCHEMA, "stage": stage, "run_id": run_id,
        "public_evidence_commit": commit, "public_decision_path": decision_path,
        "public_evidence_decision_sha256": decision_sha256,
        "archive_filename": archive.name, "archive_sha256": sha256_file(archive),
        "archive_sidecar_filename": sidecar.name, "archive_sidecar_sha256": sha256_file(sidecar),
        "executed_notebook_filename": notebook.name, "executed_notebook_sha256": sha256_file(notebook),
    }
    if not isinstance(value, dict) or set(value) != set(expected) | {"scientific_decision"}:
        raise V5CustodyError("private handoff has unknown or missing fields")
    if any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise V5CustodyError("private handoff does not bind the exact public decision and private files")
    if value.get("scientific_decision") not in {"PASS", "FAIL"}:
        raise V5CustodyError("private handoff has no valid scientific decision")
    return value


def create_custody_receipt(
    root: Path, private_dataset_root: Path, private_payload_root: Path, archive: Path,
    archive_sidecar: Path, executed_notebook: Path, private_handoff: Path, destination: Path,
    *, stage: str, run_id: str, public_evidence_commit: str, public_decision: Path,
    private_dataset_slug: str, private_dataset_version: str,
    executed_notebook_sha256: str,
) -> dict[str, Any]:
    """Create a receipt only after verifying public Git and private Dataset bytes."""
    root = root.resolve(strict=True)
    dataset_root = private_dataset_root.resolve(strict=True)
    payload_root = private_payload_root.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists() or _RUN_ID.fullmatch(run_id) is None or _STAGE.fullmatch(stage) is None:
        raise V5CustodyError("custody receipt destination, stage, or run ID is invalid")
    if not private_dataset_slug.strip() or not private_dataset_version.strip():
        raise V5CustodyError("private Kaggle Dataset slug and version are required")
    if _SHA256.fullmatch(executed_notebook_sha256) is None or sha256_file(executed_notebook) != executed_notebook_sha256:
        raise V5CustodyError("executed notebook differs from independently supplied hash")
    try:
        payload_relative = payload_root.relative_to(dataset_root).as_posix()
    except ValueError as error:
        raise V5CustodyError("private payload is outside the mounted private Dataset") from error
    decision_path = _decision_path(root, stage, run_id, public_decision)
    # The committed blob is authoritative. Git installation line-ending policy
    # must not produce a false custody mismatch on an auditor's workstation.
    decision_sha256 = _committed_decision_sha256(root, public_evidence_commit, decision_path)
    _verify_public_binding(root, public_evidence_commit, decision_path, decision_sha256)
    archive_relative = _member(dataset_root, archive, "private archive")
    sidecar_relative = _member(dataset_root, archive_sidecar, "private archive sidecar")
    notebook_relative = _member(dataset_root, executed_notebook, "executed notebook export")
    handoff_relative = _member(dataset_root, private_handoff, "private handoff")
    payload_inventory = _inventory(payload_root)
    sidecar_sha256 = _verify_sidecar(archive, archive_sidecar)
    _verify_archive(archive, payload_inventory)
    handoff = _handoff(private_handoff, stage=stage, run_id=run_id, commit=public_evidence_commit,
             decision_path=decision_path, decision_sha256=decision_sha256, archive=archive,
             sidecar=archive_sidecar, notebook=executed_notebook)
    public = json.loads(_git(root, "show", f"{public_evidence_commit}:{decision_path}"))
    if public.get("decision") != handoff["scientific_decision"]:
        raise V5CustodyError("private handoff decision differs from committed public decision")
    dataset_inventory = _inventory(dataset_root)
    for member in (archive_relative, sidecar_relative, notebook_relative, handoff_relative):
        if member not in dataset_inventory:
            raise V5CustodyError("mounted private Dataset is missing a mandatory custody member")
    value = {
        "schema_version": _SCHEMA, "decision": "CUSTODY_RECORDED", "scientific_evidence": False,
        "stage": stage, "run_id": run_id, "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "private_dataset_slug": private_dataset_slug, "private_dataset_version": private_dataset_version,
        "public_evidence_commit": public_evidence_commit, "public_decision_path": decision_path,
        "public_evidence_decision_sha256": decision_sha256, "private_payload_relative": payload_relative,
        "archive_relative": archive_relative, "archive_sha256": sha256_file(archive),
        "archive_sidecar_relative": sidecar_relative, "archive_sidecar_sha256": sidecar_sha256,
        "executed_notebook_relative": notebook_relative, "executed_notebook_sha256": sha256_file(executed_notebook),
        "private_handoff_relative": handoff_relative, "payload_inventory": payload_inventory,
        "payload_inventory_hash": canonical_json_hash(payload_inventory), "dataset_inventory": dataset_inventory,
        "dataset_inventory_hash": canonical_json_hash(dataset_inventory),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(destination, value)
    return value


def _shape(value: Any) -> dict[str, Any]:
    required = {
        "schema_version", "decision", "scientific_evidence", "stage", "run_id", "recorded_utc",
        "private_dataset_slug", "private_dataset_version", "public_evidence_commit", "public_decision_path",
        "public_evidence_decision_sha256", "private_payload_relative", "archive_relative", "archive_sha256",
        "archive_sidecar_relative", "archive_sidecar_sha256", "executed_notebook_relative",
        "executed_notebook_sha256", "private_handoff_relative", "payload_inventory", "payload_inventory_hash",
        "dataset_inventory", "dataset_inventory_hash",
    }
    if not isinstance(value, dict) or set(value) != required or value.get("schema_version") != _SCHEMA or value.get("decision") != "CUSTODY_RECORDED" or value.get("scientific_evidence") is not False:
        raise V5CustodyError("private custody receipt violates its exact contract")
    if _STAGE.fullmatch(str(value.get("stage"))) is None or _RUN_ID.fullmatch(str(value.get("run_id"))) is None or _COMMIT.fullmatch(str(value.get("public_evidence_commit"))) is None:
        raise V5CustodyError("private custody receipt has malformed stage, run ID, or commit")
    for field in ("public_evidence_decision_sha256", "archive_sha256", "archive_sidecar_sha256", "executed_notebook_sha256"):
        if _SHA256.fullmatch(str(value.get(field))) is None:
            raise V5CustodyError("private custody receipt has malformed hashes")
    for field, hash_field in (("payload_inventory", "payload_inventory_hash"), ("dataset_inventory", "dataset_inventory_hash")):
        if not isinstance(value.get(field), dict) or value.get(hash_field) != canonical_json_hash(value[field]):
            raise V5CustodyError("private custody receipt inventory hashes do not agree")
    return value


def audit_custody_receipt(receipt: Path, private_dataset_root: Path, root: Path | None = None) -> dict[str, Any]:
    try:
        value = json.loads(receipt.resolve(strict=True).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CustodyError("private custody receipt is unavailable or malformed") from error
    value = _shape(value)
    dataset_root = private_dataset_root.resolve(strict=True)
    if _inventory(dataset_root) != value["dataset_inventory"]:
        raise V5CustodyError("mounted private Dataset differs from custody receipt")
    payload = _contained(dataset_root, value["private_payload_relative"])
    if _inventory(payload) != value["payload_inventory"]:
        raise V5CustodyError("mounted private payload differs from custody receipt")
    archive = _contained(dataset_root, value["archive_relative"])
    sidecar = _contained(dataset_root, value["archive_sidecar_relative"])
    notebook = _contained(dataset_root, value["executed_notebook_relative"])
    handoff = _contained(dataset_root, value["private_handoff_relative"])
    if sha256_file(archive) != value["archive_sha256"] or sha256_file(sidecar) != value["archive_sidecar_sha256"] or sha256_file(notebook) != value["executed_notebook_sha256"]:
        raise V5CustodyError("mounted mandatory private custody member changed")
    _verify_sidecar(archive, sidecar)
    _verify_archive(archive, value["payload_inventory"])
    handoff_value = _handoff(handoff, stage=value["stage"], run_id=value["run_id"], commit=value["public_evidence_commit"],
             decision_path=value["public_decision_path"], decision_sha256=value["public_evidence_decision_sha256"],
             archive=archive, sidecar=sidecar, notebook=notebook)
    if root is not None:
        _verify_public_binding(root.resolve(strict=True), value["public_evidence_commit"], value["public_decision_path"], value["public_evidence_decision_sha256"])
        public = json.loads(_git(root, "show", f"{value['public_evidence_commit']}:{value['public_decision_path']}"))
        if public.get("decision") != handoff_value["scientific_decision"]:
            raise V5CustodyError("private handoff decision differs from committed public decision")
    return value | {"decision": "CUSTODY_AUDITED"}


def validate_public_custody_receipt(root: Path, *, stage: str, run_id: str, decision_sha256: str) -> dict[str, Any]:
    path = custody_receipt_path(root, stage, run_id).resolve(strict=True)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CustodyError("public custody receipt is unavailable or malformed") from error
    value = _shape(value)
    if value["stage"] != stage or value["run_id"] != run_id or value["public_evidence_decision_sha256"] != decision_sha256:
        raise V5CustodyError("public custody receipt is not bound to the exact upstream decision")
    _verify_public_binding(root.resolve(strict=True), value["public_evidence_commit"], value["public_decision_path"], decision_sha256)
    _validate_public_kaggle_receipt(root.resolve(strict=True), value)
    return value


def committed_custody_receipt_sha256(root: Path, stage: str, run_id: str) -> str:
    """Hash the exact published receipt, independent of workstation CRLF checkout.

    Only the Git text line-ending conversion is permitted locally. Changed
    receipt contents and unpublished receipts remain invalid. Private files and
    executable payloads are never normalized.
    """
    root = root.resolve(strict=True)
    path = custody_receipt_path(root, stage, run_id)
    if path.is_symlink() or not path.is_file():
        raise V5CustodyError("public custody receipt is absent or a symlink")
    relative = path.relative_to(root).as_posix()
    blob = subprocess.run(["git", "show", "HEAD:" + relative], cwd=root, capture_output=True)
    if blob.returncode:
        raise V5CustodyError("public custody receipt is not committed")
    if path.read_bytes().replace(b"\r\n", b"\n") != blob.stdout:
        raise V5CustodyError("public custody receipt differs from committed bytes")
    return hashlib.sha256(blob.stdout).hexdigest()


def resolve_custody_bound_decision(
    root: Path, *, stage: str, decision_filename: str,
    decision_sha256: str, custody_sha256: str,
) -> Path:
    """Resolve a predecessor by both authorized hashes, retaining historical runs.

    Decision records can be byte-identical across historical run directories.
    The separately approved custody receipt binds the unique run identity.
    Never choose a directory by timestamp or take the first matching decision.
    """
    if (
        _STAGE.fullmatch(stage) is None
        or Path(decision_filename).name != decision_filename
        or not decision_filename.endswith("_decision.json")
        or _SHA256.fullmatch(str(decision_sha256)) is None
        or _SHA256.fullmatch(str(custody_sha256)) is None
    ):
        raise V5CustodyError("predecessor selector requires exact decision and custody identities")
    root = root.resolve(strict=True)
    matches = []
    for path in sorted((root / "evidence/v5" / stage / "runs").glob("*/" + decision_filename)):
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise V5CustodyError("predecessor evidence must be a regular contained file")
        if sha256_file(path) != decision_sha256:
            continue
        receipt = custody_receipt_path(root, stage, path.parent.name)
        if receipt.is_symlink():
            raise V5CustodyError("predecessor custody receipt must not be a symlink")
        if receipt.is_file() and committed_custody_receipt_sha256(root, stage, path.parent.name) == custody_sha256:
            matches.append(path)
    if len(matches) != 1:
        raise V5CustodyError(
            "authorized predecessor decision/custody pair is missing or ambiguous: "
            f"stage={stage}; matching_runs={[p.parent.name for p in matches]}"
        )
    path = matches[0]
    receipt = validate_public_custody_receipt(
        root, stage=stage, run_id=path.parent.name, decision_sha256=decision_sha256
    )
    if receipt["public_decision_path"] != path.relative_to(root).as_posix():
        raise V5CustodyError("custody receipt names a different predecessor decision path")
    return path


def validate_successor_private_input(
    root: Path, *, stage: str, run_id: str, decision_sha256: str,
    private_dataset_root: Path, required_relative_path: str | None = None,
    required_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind a successor's mounted private bytes to the approved public receipt.

    Kaggle does not expose a cryptographic Dataset-version API inside a notebook;
    the reviewed slug/version stay in the receipt while this function makes the
    mounted inventory and every required private input cryptographically exact.
    """
    receipt = validate_public_custody_receipt(
        root, stage=stage, run_id=run_id, decision_sha256=decision_sha256
    )
    audited = audit_custody_receipt(
        custody_receipt_path(root, stage, run_id), private_dataset_root, root
    )
    if audited["dataset_inventory_hash"] != receipt["dataset_inventory_hash"]:
        raise V5CustodyError("mounted private Dataset does not match the approved custody receipt")
    if required_relative_path is not None:
        payload_root = _contained(private_dataset_root, receipt["private_payload_relative"])
        target = _contained(payload_root, required_relative_path)
        try:
            target.relative_to(private_dataset_root.resolve(strict=True))
        except ValueError as error:
            raise V5CustodyError("required successor private input escapes mounted Dataset") from error
        if target.is_symlink() or not target.is_file():
            raise V5CustodyError("required successor private input is absent")
        if required_sha256 is not None and sha256_file(target) != required_sha256:
            raise V5CustodyError("required successor private input hash differs from approved receipt")
        receipt = receipt | {"required_private_input": target, "required_private_input_sha256": sha256_file(target)}
    return receipt


def package_private_payload(private_payload_root: Path, custody_root: Path, *, archive_filename: str) -> dict[str, Any]:
    """Preserve payload independently of Git delivery and final notebook export."""
    if Path(archive_filename).name != archive_filename or not archive_filename.endswith(".zip"):
        raise V5CustodyError("private archive filename must be a ZIP basename")
    custody_root.mkdir(parents=True, exist_ok=True)
    payload = private_payload_root.resolve(strict=True)
    if payload != (custody_root.resolve() / "payload"):
        raise V5CustodyError("private payload must be the payload child of its custody root")
    inventory = _inventory(payload)
    inventory_path = custody_root / "payload_inventory.json"
    if inventory_path.exists():
        if json.loads(inventory_path.read_text(encoding="utf-8")) != inventory:
            raise V5CustodyError("private payload changed since packaging")
    else:
        atomic_json_write(inventory_path, inventory)
    archive = custody_root / archive_filename
    sidecar = publish_archive(payload, archive, inventory)
    return {
        "private_dataset_root": str(custody_root), "private_payload_root": str(payload),
        "archive_filename": archive.name, "archive_path": str(archive),
        "archive_sha256": sha256_file(archive), "archive_sidecar_path": str(sidecar),
        "archive_sidecar_sha256": sha256_file(sidecar),
        "payload_inventory_hash": canonical_json_hash(inventory),
    }


def package_pending_custody(
    private_payload_root: Path, custody_root: Path, *, archive_filename: str,
    executed_notebook_source: Path, stage: str, run_id: str, scientific_decision: str,
    public_evidence_commit: str, public_decision_path: str, public_decision_sha256: str,
) -> dict[str, Any]:
    """Package a Kaggle private-output handoff without hiding a science result.

    This deliberately returns ``CUSTODY_INCOMPLETE`` instead of raising when
    Kaggle does not expose an executed-notebook export or a writable output
    location. The public evidence decision has already been pushed by then.
    """
    result: dict[str, Any] = {
        "custody_complete": False, "private_dataset_root": str(custody_root),
        "private_payload_root": str(private_payload_root), "archive_filename": archive_filename,
    }
    try:
        if scientific_decision not in {"PASS", "FAIL"}:
            raise V5CustodyError("scientific decision cannot be packaged for custody")
        if _STAGE.fullmatch(stage) is None or _RUN_ID.fullmatch(run_id) is None:
            raise V5CustodyError("custody package stage or run ID is invalid")
        prefix = f"evidence/v5/{stage}/runs/{run_id}/"
        if not public_decision_path.startswith(prefix) or not public_decision_path.endswith("_decision.json") or ".." in Path(public_decision_path).parts:
            raise V5CustodyError("handoff requires the full public decision-file path")
        if _COMMIT.fullmatch(public_evidence_commit) is None or _SHA256.fullmatch(public_decision_sha256) is None:
            raise V5CustodyError("handoff public commit or decision hash is invalid")
        result.update(package_private_payload(private_payload_root, custody_root, archive_filename=archive_filename))
        archive = custody_root / archive_filename
        sidecar = archive.with_suffix(".zip.sha256")
        digest = sha256_file(archive)
        if not executed_notebook_source.is_file() or executed_notebook_source.is_symlink():
            result["custody_error"] = "executed Kaggle notebook export is unavailable"
            return result
        notebook = custody_root / "executed_notebook.ipynb"
        if notebook.exists():
            if sha256_file(notebook) != sha256_file(executed_notebook_source):
                raise V5CustodyError("existing executed notebook export differs")
        else:
            import shutil
            shutil.copyfile(executed_notebook_source, notebook)
        handoff = custody_root / "private_handoff.json"
        handoff_value = {
            "schema_version": _HANDOFF_SCHEMA, "stage": stage, "run_id": run_id,
            "scientific_decision": scientific_decision, "public_evidence_commit": public_evidence_commit,
            "public_decision_path": public_decision_path,
            "public_evidence_decision_sha256": public_decision_sha256,
            "archive_filename": archive.name, "archive_sha256": digest,
            "archive_sidecar_filename": sidecar.name, "archive_sidecar_sha256": sha256_file(sidecar),
            "executed_notebook_filename": notebook.name, "executed_notebook_sha256": sha256_file(notebook),
        }
        if handoff.exists():
            if json.loads(handoff.read_text(encoding="utf-8")) != handoff_value:
                raise V5CustodyError("existing private handoff differs")
        else:
            atomic_json_write(handoff, handoff_value)
        return result | {"custody_complete": True, "executed_notebook_path": str(notebook),
                         "executed_notebook_sha256": sha256_file(notebook), "private_handoff_path": str(handoff)}
    except Exception as error:
        return result | {"custody_error": f"{type(error).__name__}: {error}"}


def complete_custody(root: Path, custody_root: Path, *, stage: str, run_id: str,
                     public_evidence_commit: str, public_decision: Path,
                     archive_filename: str, executed_notebook: Path,
                     executed_notebook_sha256: str) -> dict[str, Any]:
    """Complete a preserved run using the final independently hashed export."""
    if _SHA256.fullmatch(executed_notebook_sha256) is None or sha256_file(executed_notebook) != executed_notebook_sha256:
        raise V5CustodyError("executed notebook differs from independently supplied hash")
    relative = _decision_path(root, stage, run_id, public_decision)
    digest = _committed_decision_sha256(root, public_evidence_commit, relative)
    _verify_public_binding(root, public_evidence_commit, relative, digest)
    public = json.loads(_git(root, "show", f"{public_evidence_commit}:{relative}"))
    result = package_pending_custody(
        custody_root / "payload", custody_root, archive_filename=archive_filename,
        executed_notebook_source=executed_notebook, stage=stage, run_id=run_id,
        scientific_decision=public["decision"], public_evidence_commit=public_evidence_commit,
        public_decision_path=relative, public_decision_sha256=digest,
    )
    return result | {"decision": "CUSTODY_COMPLETED" if result["custody_complete"] else "CUSTODY_INCOMPLETE",
                     "scientific_evidence": False}


def restore_saved_custody(source: Path, destination: Path, *, archive_filename: str) -> None:
    """Copy verified read-only saved outputs without modifying their source."""
    import os
    import shutil
    import tempfile

    if Path(archive_filename).name != archive_filename or not archive_filename.endswith('.zip'):
        raise V5CustodyError('private archive must be a ZIP basename')
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise V5CustodyError('saved custody and recovery directory must be disjoint')
    if destination.exists():
        raise V5CustodyError('refusing to overwrite a custody recovery directory')
    inventory = _inventory(source)
    payload = _contained(source, 'payload')
    expected = json.loads((source / 'payload_inventory.json').read_text(encoding='utf-8'))
    if _inventory(payload) != expected:
        raise V5CustodyError('saved private payload differs from immutable inventory')
    archive = _contained(source, archive_filename)
    _verify_archive(archive, expected)
    _verify_sidecar(archive, _contained(source, archive_filename + '.sha256'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.interrupted-custody-copy-', dir=destination.parent))
    shutil.copytree(source, temporary, dirs_exist_ok=True)
    if _inventory(temporary) != inventory:
        raise V5CustodyError('saved custody changed during recovery copy')
    if destination.exists():
        raise V5CustodyError('custody recovery directory appeared during copy')
    os.rename(temporary, destination)
