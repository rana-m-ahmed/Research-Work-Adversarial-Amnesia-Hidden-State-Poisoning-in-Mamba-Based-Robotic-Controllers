"""Hash-locked compatibility for legacy Panda visual meshes in recorded XML."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable
from urllib.request import urlopen


class LegacyAssetError(RuntimeError):
    """Raised when a recorded model XML requires an untrusted asset rewrite."""


LOCK_RELATIVE = Path("config/route_b/legacy_panda_visual_asset_lock.json")
_ASSET_MARKER = "/robosuite/models/assets/"
_FILE_ATTRIBUTE = re.compile(r"(?P<prefix>\bfile\s*=\s*[\"'])(?P<path>[^\"']+)(?P<suffix>[\"'])")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_legacy_panda_visual_asset_lock(root: Path | None = None) -> dict[str, Any]:
    """Read the exact legacy asset inventory; no filename-only fallback exists."""
    path = (root or _root()) / LOCK_RELATIVE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LegacyAssetError("legacy Panda visual asset lock is missing or malformed") from error
    required = {"schema_version", "purpose", "source_repository", "source_commit", "source_path_prefix", "assets"}
    if set(payload) != required or payload["schema_version"] != "route-b-legacy-panda-visual-asset-lock/v1":
        raise LegacyAssetError("legacy Panda visual asset lock has missing or unknown fields")
    assets = payload["assets"]
    expected = {f"robots/panda/meshes/link{index}_vis.stl" for index in range(8)}
    if (not isinstance(assets, dict) or set(assets) != expected
            or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   for digest in assets.values())
            or payload["source_commit"] != "c7d0b51dfea7784c572fc83066cec97bb7386bdc"):
        raise LegacyAssetError("legacy Panda visual asset lock is not the complete v1.3 visual-mesh inventory")
    return payload


def _safe_child(root: Path, relative: str) -> Path:
    destination = (root / relative).resolve()
    if root.resolve() not in destination.parents:
        raise LegacyAssetError("legacy asset destination escapes the compatibility cache")
    return destination


def provision_legacy_panda_visual_assets(
    destination_root: Path, *, root: Path | None = None,
    fetch: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Provision the eight locked legacy visual meshes with atomic hash checks.

    This never writes into the installed Robosuite package and never accepts an
    asset not named in the lock. The resulting files are runtime cache inputs,
    not Git evidence.
    """
    lock = load_legacy_panda_visual_asset_lock(root)
    cache = destination_root.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    reader = fetch or (lambda url: urlopen(url, timeout=60).read())
    base = (lock["source_repository"].removesuffix(".git").replace("github.com", "raw.githubusercontent.com")
            + f"/{lock['source_commit']}/{lock['source_path_prefix']}")
    resolved: list[dict[str, str | int]] = []
    for relative, expected_hash in sorted(lock["assets"].items()):
        target = _safe_child(cache, relative)
        if target.exists():
            if not target.is_file() or target.is_symlink() or _sha256(target.read_bytes()) != expected_hash:
                raise LegacyAssetError(f"legacy compatibility cache has an invalid asset: {relative}")
            data_size = target.stat().st_size
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"{base}/{Path(relative).name}"
            try:
                data = reader(url)
            except Exception as error:  # network failures must remain visible and fatal
                raise LegacyAssetError(f"unable to retrieve locked legacy asset {relative}") from error
            if not isinstance(data, bytes) or _sha256(data) != expected_hash:
                raise LegacyAssetError(f"legacy asset hash mismatch: {relative}")
            with tempfile.NamedTemporaryFile("wb", delete=False, dir=target.parent) as handle:
                handle.write(data)
                temporary = Path(handle.name)
            try:
                os.replace(temporary, target)
            finally:
                if temporary.exists():
                    temporary.unlink()
            data_size = len(data)
        resolved.append({"relative_path": relative, "sha256": expected_hash, "bytes": int(data_size)})
    return {
        "schema_version": "route-b-legacy-panda-visual-asset-resolution/v1",
        "source_repository": lock["source_repository"], "source_commit": lock["source_commit"],
        "asset_count": len(resolved), "assets": resolved,
        "runtime_cache": "RUNTIME/legacy-panda-visual-assets-v1",
        "recorded_model_xml_modified": False, "installed_robosuite_modified": False,
    }


def _asset_relative(value: str) -> str | None:
    normalized = value.replace("\\", "/")
    marker_index = normalized.find(_ASSET_MARKER)
    if marker_index < 0:
        return None
    relative = normalized[marker_index + len(_ASSET_MARKER):]
    return relative if relative and not relative.startswith("/") else None


def resolve_recorded_model_xml(
    model_xml: str, *, current_asset_root: Path, compatibility_asset_root: Path,
) -> tuple[str, dict[str, Any]]:
    """Rewrite only missing, allowlisted absolute Robosuite asset paths in memory."""
    if not isinstance(model_xml, str) or not model_xml:
        raise LegacyAssetError("recorded model XML is absent")
    current_root = current_asset_root.resolve(); compatibility_root = compatibility_asset_root.resolve()
    rewrites: list[dict[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        source = match.group("path")
        relative = _asset_relative(source)
        if relative is None:
            return match.group(0)
        current = _safe_child(current_root, relative)
        if current.is_file() and not current.is_symlink():
            target = current
        else:
            target = _safe_child(compatibility_root, relative)
            if not target.is_file() or target.is_symlink():
                raise LegacyAssetError(f"recorded model XML requires an unavailable or untrusted asset: {relative}")
            rewrites.append({"relative_path": relative, "source_path": source, "resolved_from": "locked_legacy_visual_asset"})
        return f"{match.group('prefix')}{target.as_posix()}{match.group('suffix')}"

    resolved = _FILE_ATTRIBUTE.sub(replace, model_xml)
    return resolved, {
        "original_model_xml_sha256": _sha256(model_xml.encode("utf-8")),
        "resolved_model_xml_sha256": _sha256(resolved.encode("utf-8")),
        "legacy_asset_rewrites": rewrites,
        "legacy_asset_rewrite_count": len(rewrites),
        "recorded_model_xml_modified_on_disk": False,
    }
