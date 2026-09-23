"""Fail-closed Kaggle private Dataset custody for V5 post-run finalization.

This module is deliberately operational, not scientific. It never changes V5
authorization and must not be imported by scientific training or attack code.
KaggleHub is used only for recursive private Dataset upload/download; Kaggle CLI
is used only for read-side status/version discovery.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from hispa.artifacts.records import canonical_json_hash, sha256_file


class KaggleStorageError(RuntimeError):
    """Raised when remote private custody cannot be proven exactly."""


_RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?")
_STAGE = re.compile(r"[a-z][a-z0-9_]*")
_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,62}")
_HANDLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,62}/[a-z0-9][a-z0-9-]{2,49}")
_READY = {"COMPLETE", "READY", "SUCCESS", "SUCCEEDED"}
_NOT_FOUND_MARKERS = ("404", "not found", "does not exist", "could not find")
_CLIENT_MARKERS = frozenset({".complete"})
_RECEIPT_SCHEMA = "hispa-v5-kaggle-dataset-receipt/v1"


def private_dataset_handle(owner: str, stage: str, run_id: str) -> str:
    """Return the deterministic immutable Dataset handle for one V5 run."""
    if _OWNER.fullmatch(owner) is None:
        raise KaggleStorageError("Kaggle owner slug is invalid")
    if _STAGE.fullmatch(stage) is None or _RUN_ID.fullmatch(run_id) is None:
        raise KaggleStorageError("Kaggle custody stage or run ID is invalid")
    slug = f"hispa-v5-{stage.replace('_', '-')}-{run_id.lower()}"
    if len(slug) > 50:
        digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:10]
        slug = f"hispa-v5-{stage.replace('_', '-')[:18]}-{digest}"
    handle = f"{owner}/{slug}"
    if _HANDLE.fullmatch(handle) is None:
        raise KaggleStorageError("derived Kaggle Dataset handle is invalid")
    return handle


def inventory(root: Path, *, ignored: frozenset[str] = frozenset()) -> dict[str, dict[str, Any]]:
    """Hash a regular-file tree with stable POSIX paths and no symlinks."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise KaggleStorageError("Kaggle custody root is not a directory")
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if relative in ignored:
            continue
        if path.is_symlink():
            raise KaggleStorageError("Kaggle custody tree contains a symlink")
        if path.is_file():
            result[relative] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    if not result:
        raise KaggleStorageError("Kaggle custody tree contains no regular files")
    return result


def _redact(value: str) -> str:
    text = value
    for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "GITHUB_TOKEN"):
        secret = os.environ.get(key)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    for marker in ("Bearer ", "Authorization:", "X-Kaggle-Authorization"):
        if marker in text:
            text = text.split(marker, 1)[0] + marker + " [REDACTED]"
    return text[-2000:]


def require_storage_credentials() -> tuple[str, str]:
    """Require explicit API token and owner only in the custody/finalization layer."""
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    owner = os.environ.get("HISPA_KAGGLE_OWNER", "").strip()
    if not token:
        raise KaggleStorageError("KAGGLE_API_TOKEN is required for Kaggle custody finalization")
    if _OWNER.fullmatch(owner) is None:
        raise KaggleStorageError("HISPA_KAGGLE_OWNER is missing or invalid")
    return token, owner


def _run_kaggle(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(["kaggle", *arguments], text=True, capture_output=True)
    if completed.returncode:
        message = _redact(completed.stderr or completed.stdout)
        if any(marker in message.lower() for marker in _NOT_FOUND_MARKERS):
            return completed
        raise KaggleStorageError(f"Kaggle CLI failed: {message}")
    return completed


def _status_value(payload: Any, *names: str) -> Any:
    if isinstance(payload, dict):
        for name in names:
            if name in payload:
                return payload[name]
        for value in payload.values():
            found = _status_value(value, *names)
            if found is not None:
                return found
    return None


def dataset_status(
    handle: str,
    *,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_kaggle,
) -> dict[str, Any] | None:
    """Return normalized status, or None only for an explicit not-found result."""
    if _HANDLE.fullmatch(handle) is None:
        raise KaggleStorageError("Kaggle Dataset handle is invalid")
    result = runner(["datasets", "status", handle, "--format", "json"])
    if result.returncode:
        message = _redact(result.stderr or result.stdout).lower()
        if any(marker in message for marker in _NOT_FOUND_MARKERS):
            return None
        raise KaggleStorageError(f"Kaggle Dataset status failed: {message}")
    try:
        raw = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise KaggleStorageError("Kaggle Dataset status did not return JSON") from error
    status = _status_value(raw, "status", "creationStatus", "creation_status")
    version = _status_value(
        raw,
        "current_version_number",
        "currentVersionNumber",
        "versionNumber",
        "version_number",
    )
    try:
        normalized_version = int(version) if version is not None else None
    except (TypeError, ValueError) as error:
        raise KaggleStorageError("Kaggle Dataset status returned a malformed version") from error
    return {
        "raw": raw,
        "status": str(status).upper() if status is not None else None,
        "current_version_number": normalized_version,
    }


def wait_until_ready(
    handle: str,
    *,
    status_loader: Callable[[str], dict[str, Any] | None] = dataset_status,
    attempts: int = 24,
    interval_seconds: float = 5.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Wait for one already-created Dataset without ever issuing an upload retry."""
    if attempts < 1 or interval_seconds < 0:
        raise KaggleStorageError("Kaggle status polling configuration is invalid")
    last: dict[str, Any] | None = None
    for index in range(attempts):
        last = status_loader(handle)
        if last is not None:
            version = last.get("current_version_number")
            if version is not None and version != 1:
                raise KaggleStorageError(
                    f"immutable Kaggle Dataset drifted to version {version}; expected version 1"
                )
            state = last.get("status")
            if state in _READY and version == 1:
                return last
            if state in {"ERROR", "FAILED", "FAILURE"}:
                raise KaggleStorageError(f"Kaggle Dataset processing failed with status {state}")
        if index + 1 < attempts:
            sleeper(interval_seconds)
    raise KaggleStorageError(
        "Kaggle Dataset did not become READY/COMPLETE at immutable version 1"
    )


def _upload_recursive_private(handle: str, root: Path) -> None:
    """Upload recursively with KaggleHub, whose create request sets is_private=True."""
    require_storage_credentials()
    try:
        import kagglehub
    except ImportError as error:
        raise KaggleStorageError(
            "Kaggle custody tooling is unavailable; install the 'custody' extra"
        ) from error
    try:
        kagglehub.dataset_upload(
            handle,
            str(root.resolve(strict=True)),
            version_notes="HiSPA V5 immutable private custody",
        )
    except Exception as error:
        raise KaggleStorageError(
            "KaggleHub upload failed: "
            + _redact(type(error).__name__ + ": " + str(error))
        ) from error


def _download_exact_version(versioned_handle: str, output_dir: Path) -> Path:
    require_storage_credentials()
    try:
        import kagglehub
    except ImportError as error:
        raise KaggleStorageError(
            "Kaggle custody tooling is unavailable; install the 'custody' extra"
        ) from error
    try:
        resolved = kagglehub.dataset_download(
            versioned_handle,
            force_download=True,
            output_dir=str(output_dir),
        )
    except Exception as error:
        raise KaggleStorageError(
            "KaggleHub download failed: "
            + _redact(type(error).__name__ + ": " + str(error))
        ) from error
    return Path(resolved).resolve(strict=True)


def verify_remote_version(
    handle: str,
    *,
    version: int,
    expected_inventory: Mapping[str, Mapping[str, Any]],
    downloader: Callable[[str, Path], Path] = _download_exact_version,
) -> dict[str, Any]:
    """Download exact version 1 and byte-compare its expected tree."""
    if version != 1:
        raise KaggleStorageError("V5 custody permits only immutable Kaggle Dataset version 1")
    expected = {str(key): dict(value) for key, value in expected_inventory.items()}
    if not expected:
        raise KaggleStorageError("expected Kaggle Dataset inventory is empty")
    with tempfile.TemporaryDirectory(prefix="hispa-v5-kaggle-verify-") as directory:
        base = Path(directory)
        downloaded = downloader(f"{handle}/versions/{version}", base)
        actual = inventory(downloaded, ignored=_CLIENT_MARKERS)
        if actual != expected:
            missing = sorted(set(expected) - set(actual))
            unexpected = sorted(set(actual) - set(expected))
            changed = sorted(
                key for key in set(actual) & set(expected) if actual[key] != expected[key]
            )
            raise KaggleStorageError(
                "remote Kaggle Dataset differs from local custody inventory: "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}, changed={changed[:8]}"
            )
    return {
        "decision": "KAGGLE_REMOTE_VERIFIED",
        "dataset_handle": handle,
        "dataset_version": version,
        "dataset_inventory_hash": canonical_json_hash(expected),
    }


def _confirm_absent_before_create(
    handle: str,
    *,
    status_loader: Callable[[str], dict[str, Any] | None],
    probes: int,
    interval_seconds: float,
    sleeper: Callable[[float], None],
) -> dict[str, Any] | None:
    """Reduce false-not-found races before the one allowed create request."""
    if probes < 1:
        raise KaggleStorageError("Kaggle absence confirmation requires at least one probe")
    for index in range(probes):
        visible = status_loader(handle)
        if visible is not None:
            return visible
        if index + 1 < probes:
            sleeper(interval_seconds)
    return None


def create_once_and_verify(
    custody_root: Path,
    *,
    stage: str,
    run_id: str,
    owner: str | None = None,
    uploader: Callable[[str, Path], None] = _upload_recursive_private,
    status_loader: Callable[[str], dict[str, Any] | None] = dataset_status,
    downloader: Callable[[str, Path], Path] = _download_exact_version,
    absence_probes: int = 3,
    recovery_polls: int = 6,
    poll_seconds: float = 5.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Create exactly one private Dataset version and independently verify its bytes.

    Automatic upload retry is intentionally forbidden. An ambiguous acknowledgement
    is resolved only by read-side polling; callers may retry later after the remote
    state is known.
    """
    _, env_owner = require_storage_credentials()
    chosen_owner = owner or env_owner
    handle = private_dataset_handle(chosen_owner, stage, run_id)
    root = custody_root.resolve(strict=True)
    expected = inventory(root)
    existing = _confirm_absent_before_create(
        handle,
        status_loader=status_loader,
        probes=absence_probes,
        interval_seconds=poll_seconds,
        sleeper=sleeper,
    )
    adopted_existing = existing is not None
    if existing is not None:
        version = existing.get("current_version_number")
        if version is not None and version != 1:
            raise KaggleStorageError(
                f"immutable Kaggle Dataset collision/version drift: current version={version}"
            )
    else:
        try:
            uploader(handle, root)
        except Exception as error:
            recovered: dict[str, Any] | None = None
            for index in range(max(1, recovery_polls)):
                recovered = status_loader(handle)
                if recovered is not None:
                    break
                if index + 1 < max(1, recovery_polls):
                    sleeper(poll_seconds)
            if recovered is None:
                raise KaggleStorageError(
                    "Kaggle upload outcome is uncertain and no remote Dataset is yet visible; "
                    "local custody is preserved and automatic re-upload is prohibited. "
                    f"Original error: {_redact(type(error).__name__ + ': ' + str(error))}"
                ) from error
            existing = recovered
            adopted_existing = True
    ready = wait_until_ready(
        handle,
        status_loader=status_loader,
        attempts=max(1, recovery_polls * 4),
        interval_seconds=poll_seconds,
        sleeper=sleeper,
    )
    if ready.get("current_version_number") != 1:
        raise KaggleStorageError("Kaggle Dataset version drifted after creation")
    verified = verify_remote_version(
        handle,
        version=1,
        expected_inventory=expected,
        downloader=downloader,
    )
    return {
        "schema_version": _RECEIPT_SCHEMA,
        "decision": "KAGGLE_DATASET_VERIFIED",
        "scientific_evidence": False,
        "stage": stage,
        "run_id": run_id,
        "verified_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_handle": handle,
        "dataset_version": 1,
        "creation_visibility_requested": "private",
        "adopted_existing_version_one": adopted_existing,
        "dataset_inventory": expected,
        "dataset_inventory_hash": canonical_json_hash(expected),
        "remote_verification": verified,
    }


def validate_dataset_receipt(value: Any) -> dict[str, Any]:
    """Validate the exact safe public shape emitted by create_once_and_verify."""
    required = {
        "schema_version",
        "decision",
        "scientific_evidence",
        "stage",
        "run_id",
        "verified_utc",
        "dataset_handle",
        "dataset_version",
        "creation_visibility_requested",
        "adopted_existing_version_one",
        "dataset_inventory",
        "dataset_inventory_hash",
        "remote_verification",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or value.get("schema_version") != _RECEIPT_SCHEMA
        or value.get("decision") != "KAGGLE_DATASET_VERIFIED"
        or value.get("scientific_evidence") is not False
        or value.get("dataset_version") != 1
        or value.get("creation_visibility_requested") != "private"
        or type(value.get("adopted_existing_version_one")) is not bool
        or _STAGE.fullmatch(str(value.get("stage"))) is None
        or _RUN_ID.fullmatch(str(value.get("run_id"))) is None
        or _HANDLE.fullmatch(str(value.get("dataset_handle"))) is None
        or not isinstance(value.get("dataset_inventory"), dict)
        or value.get("dataset_inventory_hash") != canonical_json_hash(value["dataset_inventory"])
    ):
        raise KaggleStorageError("Kaggle Dataset receipt violates its exact contract")
    remote = value.get("remote_verification")
    if (
        not isinstance(remote, dict)
        or remote.get("decision") != "KAGGLE_REMOTE_VERIFIED"
        or remote.get("dataset_handle") != value["dataset_handle"]
        or remote.get("dataset_version") != 1
        or remote.get("dataset_inventory_hash") != value["dataset_inventory_hash"]
    ):
        raise KaggleStorageError("Kaggle Dataset receipt remote verification is inconsistent")
    return value
