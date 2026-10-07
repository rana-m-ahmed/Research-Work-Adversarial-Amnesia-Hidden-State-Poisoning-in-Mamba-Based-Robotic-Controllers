"""Fail-closed Kaggle private Dataset custody for V5 post-run finalization.

This module is deliberately operational, not scientific. It never changes V5
authorization and must not be imported by scientific training or attack code.
KaggleHub handles recursive blob upload/download. Authenticated SDK discovery
proves existence before CLI status polling; SDK creation never creates a version.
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
from urllib.parse import urlsplit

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


def normalize_dataset_identity(value: str) -> str:
    """Normalize a handle or Kaggle Dataset URL without conflating different owners."""
    if not isinstance(value, str):
        raise KaggleStorageError("Kaggle Dataset identity is not a string")
    value = value.strip()
    if "://" in value:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"kaggle.com", "www.kaggle.com"} or parsed.username or parsed.password or parsed.port:
            raise KaggleStorageError("Kaggle Dataset identity URL has an unexpected authority")
        value = parsed.path
    parts = value.strip("/").split("/")
    if parts and parts[0] == "datasets":
        parts = parts[1:]
    handle = "/".join(parts)
    if len(parts) != 2 or _HANDLE.fullmatch(handle) is None:
        raise KaggleStorageError("Kaggle Dataset identity is not an owner/slug handle or Dataset URL")
    return handle.lower()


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


def discover_locked_inputs(input_root: Path, expected: Mapping[str, str]) -> dict[str, Path]:
    """Locate unique exact-byte inputs under both old and nested Kaggle mount layouts."""
    root = input_root.resolve(strict=True)
    found = {}
    for name, digest in expected.items():
        if Path(name).name != name:
            raise KaggleStorageError("Locked input names must be basenames")
        candidates = sorted(path for path in root.rglob(name) if path.is_file() and not path.is_symlink())
        matches = []
        diagnostics = []
        for path in candidates:
            if not path.resolve().is_relative_to(root):
                raise KaggleStorageError("Attached input resolves outside the Kaggle input root")
            actual = sha256_file(path)
            diagnostics.append({"path": str(path), "sha256": actual})
            if actual == digest:
                matches.append(path)
        if len(matches) != 1:
            raise KaggleStorageError(
                f"C1 input preflight expected exactly one hash-valid {name}; found {len(matches)}. "
                f"Expected SHA-256={digest}; searched root={root}; candidates={diagnostics}"
            )
        found[name] = matches[0]
    return found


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


def _lookup_owned_dataset(handle: str) -> dict[str, Any] | None:
    """Prove absence through a successful authenticated MY listing, never a 403."""
    token, owner = require_storage_credentials()
    if handle.split("/", 1)[0].lower() != owner.lower():
        raise KaggleStorageError("Dataset owner must match HISPA_KAGGLE_OWNER")
    try:
        from kagglesdk import KaggleClient
        from kagglesdk.kaggle_env import KaggleEnv
        from kagglesdk.datasets.types.dataset_api_service import (
            ApiGetDatasetRequest, ApiListDatasetsRequest, DatasetSelectionGroup,
        )
        # Explicit token avoids implicit notebook/file credentials selecting another account.
        with KaggleClient(env=KaggleEnv.PROD, api_token=token) as client:
            api = client.datasets.dataset_api_client
            def read_metadata():
                request = ApiGetDatasetRequest()
                request.owner_slug, request.dataset_slug = handle.split("/", 1)
                metadata = api.get_dataset(request)
                actual = normalize_dataset_identity(metadata.ref) if metadata is not None else None
                if actual != handle.lower():
                    raise KaggleStorageError(f"Kaggle Dataset metadata identity differs: expected={handle}; returned={actual}. Preserve the existing Dataset and correct the canonical owner before recovery.")
                if metadata.is_private is not True:
                    raise KaggleStorageError("Kaggle custody Dataset is not private")
                return {"current_version_number": metadata.current_version_number or None, "is_private": True}
            # Newly created Datasets can be readable before the MY listing is indexed.
            import requests
            try:
                return read_metadata()
            except requests.HTTPError as error:
                if error.response is None or error.response.status_code not in {403, 404}:
                    raise
                # A denied/missing direct lookup alone never establishes absence.
            page_token = ""
            seen = set()
            other_owners = set()
            for _ in range(100):
                request = ApiListDatasetsRequest()
                request.group = DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY
                request.page_size = 100
                request.page_token = page_token
                response = api.list_datasets(request)
                if response is None or not isinstance(response.datasets, list):
                    raise KaggleStorageError("Kaggle owned Dataset listing is malformed; absence is unproven")
                identities = {normalize_dataset_identity(item.ref) for item in response.datasets if item is not None}
                other_owners.update(identity for identity in identities if identity.split("/", 1)[1] == handle.split("/", 1)[1] and identity != handle.lower())
                if handle.lower() in identities:
                    return read_metadata()
                page_token = response.next_page_token
                if not page_token:
                    if other_owners:
                        raise KaggleStorageError(f"Run Dataset exists under a different canonical owner: requested={handle}; discovered={sorted(other_owners)}. Preserve it and correct the owner before read-only recovery; do not upload again.")
                    return None
                if page_token in seen:
                    raise KaggleStorageError("Kaggle owned Dataset listing repeated a pagination token")
                seen.add(page_token)
            raise KaggleStorageError("Kaggle owned Dataset listing exceeded the pagination bound")
    except KaggleStorageError:
        raise
    except Exception as error:
        raise KaggleStorageError(
            "Authenticated Kaggle Dataset discovery failed. Enable a current KAGGLE_API_TOKEN "
            "from the same Kaggle account named by HISPA_KAGGLE_OWNER (the profile username, "
            "not a display name). Use an API token, not the key field from legacy kaggle.json. "
            "No Dataset absence was assumed and no upload was attempted by this lookup. "
            + _redact(type(error).__name__ + ": " + str(error))
        ) from None


def dataset_status(
    handle: str,
    *,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_kaggle,
    lookup: Callable[[str], dict[str, Any] | None] = _lookup_owned_dataset,
) -> dict[str, Any] | None:
    """Return normalized status, or None only for an explicit not-found result."""
    if _HANDLE.fullmatch(handle) is None:
        raise KaggleStorageError("Kaggle Dataset handle is invalid")
    metadata = lookup(handle)
    if metadata is None:
        return None
    result = runner(["datasets", "status", handle, "--format", "json"])
    if result.returncode:
        message = _redact(result.stderr or result.stdout).lower()
        if any(marker in message for marker in _NOT_FOUND_MARKERS):
            # The authenticated listing already proved existence. Status may lag creation.
            return {"raw": metadata, "status": None,
                    "current_version_number": metadata.get("current_version_number")}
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
    discovered_version = metadata.get("current_version_number")
    if discovered_version is not None and normalized_version is not None and discovered_version != normalized_version:
        raise KaggleStorageError("Kaggle Dataset version changed between discovery and status polling")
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
    """Upload recursively and issue one private create, with no version fallback."""
    token, _ = require_storage_credentials()
    try:
        from kagglehub.config import set_kaggle_api_token
        from kagglehub.gcs_upload import upload_files_and_directories
        import requests
        from kagglesdk.blobs.types.blob_api_service import ApiBlobType
        from kagglesdk.datasets.types.dataset_api_service import ApiCreateDatasetRequest
    except ImportError as error:
        raise KaggleStorageError(
            "Kaggle custody tooling is unavailable; install the 'custody' extra"
        ) from error
    try:
        set_kaggle_api_token(token)
        uploaded = upload_files_and_directories(
            str(root.resolve(strict=True)), item_type=ApiBlobType.DATASET,
            ignore_patterns=[],
        ).to_proto()
        request = ApiCreateDatasetRequest()
        request.owner_slug, request.slug = handle.split("/", 1)
        request.title = request.slug
        request.files, request.directories = uploaded.files, uploaded.directories
        request.is_private = True
        body = request.to_dict()
        if body.get("ownerSlug") != handle.split("/", 1)[0] or body.get("slug") != handle.split("/", 1)[1] or body.get("isPrivate") is not True:
            raise KaggleStorageError("Kaggle create serialization lost owner/slug/private fields; no create was sent")
        endpoint = request.endpoint()
        if endpoint != "/api/v1/datasets/create/new":
            raise KaggleStorageError("Pinned Kaggle SDK changed the private-create endpoint; no create was sent")
        # Use the SDK-declared REST route. The RPC CreateDataset route rejected
        # this operation in Kaggle despite successful authenticated blob uploads.
        response = requests.post(
            "https://www.kaggle.com" + endpoint, json=body,
            headers={"Authorization": "Bearer " + token},
            timeout=(10, 120), allow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            raise KaggleStorageError(f"Kaggle private create HTTP {response.status_code}: " + _redact(response.text))
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("error") or str(payload.get("status", "")).lower() == "error" or not 200 <= payload.get("code", 200) < 300:
            raise KaggleStorageError("Kaggle private create rejected for " + handle + ": " + _redact(str(payload)))
        returned = {normalize_dataset_identity(payload[key]) for key in ("ref", "url") if payload.get(key)}
        if returned and returned != {handle.lower()}:
            raise KaggleStorageError(f"Kaggle private create returned a different Dataset identity: expected={handle}; returned={sorted(returned)}. Do not create another Dataset; preserve this run and recover read-only.")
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
        # Pinned KaggleHub's output_dir cache adds its own empty completion
        # marker after download. Ignore only that exact version-bound path,
        # only for the built-in KaggleHub downloader and never if declared
        # as Dataset evidence. Other .complete files remain unexpected.
        marker = f".complete/datasets/{handle}/{version}/bundle.complete"
        empty_marker = {"size_bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
        if downloader is _download_exact_version and marker not in expected and actual.get(marker) == empty_marker:
            del actual[marker]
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
    allow_create: bool = True,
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
        if not allow_create:
            raise KaggleStorageError(f"Read-only recovery cannot yet see {handle}; no upload or create was attempted. Preserve the existing Dataset and check its canonical owner/URL.")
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
