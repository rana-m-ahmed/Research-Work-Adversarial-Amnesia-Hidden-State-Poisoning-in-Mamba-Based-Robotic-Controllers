"""Source-bound private-artifact custody receipts for prospective V5 stages."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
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
    try:
        item = path.resolve(strict=True)
        relative = item.relative_to(root.resolve(strict=True))
    except (OSError, ValueError) as error:
        raise V5CustodyError(f"{label} is not a member of the mounted private Dataset") from error
    if item.is_symlink() or not item.is_file():
        raise V5CustodyError(f"{label} is not a regular mounted private Dataset file")
    return relative.as_posix()


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(["git", *arguments], cwd=root, text=True, capture_output=True)
    if completed.returncode:
        raise V5CustodyError((completed.stderr or completed.stdout).strip())
    return completed.stdout.strip()


def custody_receipt_path(root: Path, stage: str, run_id: str) -> Path:
    if _STAGE.fullmatch(stage) is None or _RUN_ID.fullmatch(run_id) is None:
        raise V5CustodyError("custody stage or run ID is invalid")
    return root / "evidence" / "v5" / "custody" / stage / "runs" / run_id / "custody_receipt.json"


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
    with zipfile.ZipFile(archive, "r") as bundle:
        if bundle.testzip() is not None or sorted(bundle.namelist()) != sorted(payload_inventory):
            raise V5CustodyError("private archive CRC or inventory does not match private payload")
        for name, record in payload_inventory.items():
            content = bundle.read(name)
            if len(content) != record["size_bytes"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise V5CustodyError(f"private archive member differs from private payload: {name}")
    _handoff(private_handoff, stage=stage, run_id=run_id, commit=public_evidence_commit,
             decision_path=decision_path, decision_sha256=decision_sha256, archive=archive,
             sidecar=archive_sidecar, notebook=executed_notebook)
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
    payload = (dataset_root / value["private_payload_relative"]).resolve(strict=True)
    if _inventory(payload) != value["payload_inventory"]:
        raise V5CustodyError("mounted private payload differs from custody receipt")
    archive = (dataset_root / value["archive_relative"]).resolve(strict=True)
    sidecar = (dataset_root / value["archive_sidecar_relative"]).resolve(strict=True)
    notebook = (dataset_root / value["executed_notebook_relative"]).resolve(strict=True)
    handoff = (dataset_root / value["private_handoff_relative"]).resolve(strict=True)
    if sha256_file(archive) != value["archive_sha256"] or sha256_file(sidecar) != value["archive_sidecar_sha256"] or sha256_file(notebook) != value["executed_notebook_sha256"]:
        raise V5CustodyError("mounted mandatory private custody member changed")
    _verify_sidecar(archive, sidecar)
    with zipfile.ZipFile(archive, "r") as bundle:
        if bundle.testzip() is not None or sorted(bundle.namelist()) != sorted(value["payload_inventory"]):
            raise V5CustodyError("mounted private archive CRC or inventory changed")
    _handoff(handoff, stage=value["stage"], run_id=value["run_id"], commit=value["public_evidence_commit"],
             decision_path=value["public_decision_path"], decision_sha256=value["public_evidence_decision_sha256"],
             archive=archive, sidecar=sidecar, notebook=notebook)
    if root is not None:
        _verify_public_binding(root.resolve(strict=True), value["public_evidence_commit"], value["public_decision_path"], value["public_evidence_decision_sha256"])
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
    return value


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
        target = (private_dataset_root.resolve(strict=True) / receipt["private_payload_relative"] / required_relative_path).resolve(strict=True)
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
        custody_root.mkdir(parents=True, exist_ok=True)
        payload = private_payload_root.resolve(strict=True)
        if payload.parent != custody_root.resolve():
            raise V5CustodyError("private payload must be the payload child of its custody root")
        archive = custody_root / archive_filename
        if archive.exists():
            raise V5CustodyError("refusing to overwrite an existing private custody archive")
        inventory = _inventory(payload)
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for relative in sorted(inventory):
                bundle.write(payload / relative, relative)
        with zipfile.ZipFile(archive, "r") as bundle:
            if bundle.testzip() is not None or sorted(bundle.namelist()) != sorted(inventory):
                raise V5CustodyError("private ZIP inventory or CRC validation failed")
        sidecar = archive.with_suffix(".zip.sha256")
        digest = sha256_file(archive)
        sidecar.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
        result.update({"archive_path": str(archive), "archive_sha256": digest,
                       "archive_sidecar_path": str(sidecar), "archive_sidecar_sha256": sha256_file(sidecar)})
        if not executed_notebook_source.is_file() or executed_notebook_source.is_symlink():
            result["custody_error"] = "executed Kaggle notebook export is unavailable"
            return result
        notebook = custody_root / "executed_notebook.ipynb"
        if notebook.exists():
            raise V5CustodyError("refusing to overwrite an executed notebook export")
        import shutil
        shutil.copyfile(executed_notebook_source, notebook)
        handoff = custody_root / "private_handoff.json"
        handoff.write_text(json.dumps({
            "schema_version": _HANDOFF_SCHEMA, "stage": stage, "run_id": run_id,
            "scientific_decision": scientific_decision, "public_evidence_commit": public_evidence_commit,
            "public_decision_path": public_decision_path,
            "public_evidence_decision_sha256": public_decision_sha256,
            "archive_filename": archive.name, "archive_sha256": digest,
            "archive_sidecar_filename": sidecar.name, "archive_sidecar_sha256": sha256_file(sidecar),
            "executed_notebook_filename": notebook.name, "executed_notebook_sha256": sha256_file(notebook),
        }, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        return result | {"custody_complete": True, "executed_notebook_path": str(notebook),
                         "executed_notebook_sha256": sha256_file(notebook), "private_handoff_path": str(handoff)}
    except Exception as error:
        return result | {"custody_error": f"{type(error).__name__}: {error}"}
