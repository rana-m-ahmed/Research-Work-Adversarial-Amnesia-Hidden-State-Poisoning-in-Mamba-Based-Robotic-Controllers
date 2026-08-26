"""Fail-closed compatibility for recorded legacy Robosuite XML assets.

The candidate F03 corpus carries absolute paths from an older Robosuite asset
tree.  The pinned 1.5.1 runtime must never be edited to accommodate them.
Instead, this module scans the *selected validation XMLs before simulation*,
provisions only source-commit-pinned missing assets into a temporary cache, and
rewrites XML in memory only.  This prevents the audit from discovering one
missing mesh at a time midway through its transition evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote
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
    """Read the compatibility contract; reject any weakened source policy."""
    path = (root or _root()) / LOCK_RELATIVE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LegacyAssetError("legacy Panda visual asset lock is missing or malformed") from error
    required = {
        "schema_version", "purpose", "source_repository", "source_commit", "source_path_prefix",
        "assets", "recorded_xml_asset_policy",
    }
    if set(payload) != required or payload["schema_version"] != "route-b-recorded-model-asset-lock/v2":
        raise LegacyAssetError("legacy Panda visual asset lock has missing or unknown fields")
    assets = payload["assets"]
    expected = {f"robots/panda/meshes/link{index}_vis.stl" for index in range(8)} | {
        "mounts/meshes/rethink_mount/pedestal.stl",
    }
    policy = payload["recorded_xml_asset_policy"]
    if (not isinstance(assets, dict) or set(assets) != expected
            or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                   for digest in assets.values())
            or payload["source_commit"] != "c7d0b51dfea7784c572fc83066cec97bb7386bdc"
            or payload["source_path_prefix"] != "robosuite/models/assets"
            or not isinstance(policy, dict)
            or set(policy) != {"permitted_prefixes", "permitted_extensions", "verification"}
            or policy["permitted_prefixes"] != ["robots/", "mounts/", "grippers/", "objects/", "arenas/"]
            or policy["permitted_extensions"] != [".stl", ".obj"]
            or policy["verification"] != "two_independent_source_streams_sha256"):
        raise LegacyAssetError("recorded-model asset lock is incomplete or weakens source verification")
    return payload


def _safe_child(root: Path, relative: str) -> Path:
    destination = (root / relative).resolve()
    if root.resolve() not in destination.parents:
        raise LegacyAssetError("legacy asset destination escapes the compatibility cache")
    return destination


def _validate_dynamic_relative(relative: str, lock: dict[str, Any]) -> None:
    """Allow a source asset only if it was referenced by recorded XML and is safe."""
    candidate = Path(relative)
    policy = lock["recorded_xml_asset_policy"]
    normalized = relative.replace("\\", "/")
    if (candidate.is_absolute() or ".." in candidate.parts or not normalized
            or not any(normalized.startswith(prefix) for prefix in policy["permitted_prefixes"])
            or Path(normalized).suffix.lower() not in policy["permitted_extensions"]):
        raise LegacyAssetError(f"recorded model XML requests a prohibited compatibility asset: {relative}")


def _source_base(lock: dict[str, Any]) -> str:
    return (lock["source_repository"].removesuffix(".git").replace("github.com", "raw.githubusercontent.com")
            + f"/{lock['source_commit']}/{lock['source_path_prefix']}")


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=target.parent) as handle:
        handle.write(data)
        temporary = Path(handle.name)
    try:
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def provision_legacy_panda_visual_assets(
    destination_root: Path, *, root: Path | None = None,
    fetch: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Provision the committed legacy asset baseline with atomic hash checks.

    This never writes into the installed Robosuite package and never accepts an
    asset not named in the lock. The resulting files are runtime cache inputs,
    not Git evidence.  Selected-XML additions are handled separately by
    :func:`provision_recorded_model_xml_assets`.
    """
    lock = load_legacy_panda_visual_asset_lock(root)
    cache = destination_root.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    reader = fetch or (lambda url: urlopen(url, timeout=60).read())
    base = _source_base(lock)
    resolved: list[dict[str, str | int]] = []
    for relative, expected_hash in sorted(lock["assets"].items()):
        target = _safe_child(cache, relative)
        if target.exists():
            if not target.is_file() or target.is_symlink() or _sha256(target.read_bytes()) != expected_hash:
                raise LegacyAssetError(f"legacy compatibility cache has an invalid asset: {relative}")
            data_size = target.stat().st_size
        else:
            url = f"{base}/{quote(relative, safe='/')}"
            try:
                data = reader(url)
            except Exception as error:  # network failures must remain visible and fatal
                raise LegacyAssetError(f"unable to retrieve locked legacy asset {relative}") from error
            if not isinstance(data, bytes) or _sha256(data) != expected_hash:
                raise LegacyAssetError(f"legacy asset hash mismatch: {relative}")
            _atomic_write(target, data)
            data_size = len(data)
        resolved.append({"relative_path": relative, "sha256": expected_hash, "bytes": int(data_size)})
    return {
        "schema_version": "route-b-recorded-model-asset-resolution/v2",
        "source_repository": lock["source_repository"], "source_commit": lock["source_commit"],
        "asset_count": len(resolved), "assets": resolved,
        "runtime_cache": "RUNTIME/legacy-recorded-model-assets-v2",
        "recorded_model_xml_modified": False, "installed_robosuite_modified": False,
    }


def _referenced_missing_asset_paths(model_xmls: Iterable[str], current_asset_root: Path) -> list[str]:
    """Find every missing packaged asset across the allowed XML set before replay."""
    current = current_asset_root.resolve()
    missing: set[str] = set()
    xml_count = 0
    for model_xml in model_xmls:
        if not isinstance(model_xml, str) or not model_xml:
            raise LegacyAssetError("recorded model XML is absent during compatibility preflight")
        xml_count += 1
        for match in _FILE_ATTRIBUTE.finditer(model_xml):
            relative = _asset_relative(match.group("path"))
            if relative is None:
                continue
            candidate = _safe_child(current, relative)
            if not candidate.is_file() or candidate.is_symlink():
                missing.add(relative)
    if xml_count == 0:
        raise LegacyAssetError("recorded-model asset preflight received no XML documents")
    return sorted(missing)


def provision_recorded_model_xml_assets(
    destination_root: Path, model_xmls: Iterable[str], *, current_asset_root: Path,
    root: Path | None = None, fetch: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Preflight all recorded XML assets and double-verify non-prelocked bytes.

    The committed lock fixes the source repository and immutable commit.  A
    current-runtime-missing path is accepted only when it is directly referenced
    by the selected recorded XML, falls under the narrow asset policy, and two
    independent reads from that exact source commit hash identically.  The
    resulting run manifest records every such dynamically discovered asset.
    """
    materialized_xmls = list(model_xmls)
    lock = load_legacy_panda_visual_asset_lock(root)
    base_attestation = provision_legacy_panda_visual_assets(destination_root, root=root, fetch=fetch)
    cache = destination_root.resolve()
    reader = fetch or (lambda url: urlopen(url, timeout=60).read())
    missing = _referenced_missing_asset_paths(materialized_xmls, current_asset_root)
    dynamic: list[dict[str, Any]] = []
    base = _source_base(lock)
    for relative in missing:
        _validate_dynamic_relative(relative, lock)
        target = _safe_child(cache, relative)
        expected = lock["assets"].get(relative)
        if expected is not None:
            if not target.is_file() or target.is_symlink() or _sha256(target.read_bytes()) != expected:
                raise LegacyAssetError(f"prelocked compatibility asset is invalid: {relative}")
            dynamic.append({"relative_path": relative, "sha256": expected, "bytes": target.stat().st_size,
                            "verification": "committed_sha256_lock"})
            continue
        url = f"{base}/{quote(relative, safe='/')}"
        try:
            first = reader(url); second = reader(url)
        except Exception as error:
            raise LegacyAssetError(f"unable to retrieve recorded XML asset from pinned source: {relative}") from error
        if not isinstance(first, bytes) or not isinstance(second, bytes):
            raise LegacyAssetError(f"recorded XML asset source did not return bytes: {relative}")
        digest = _sha256(first)
        if digest != _sha256(second):
            raise LegacyAssetError(f"recorded XML asset is not stable across independent source reads: {relative}")
        if target.exists() and (not target.is_file() or target.is_symlink() or _sha256(target.read_bytes()) != digest):
            raise LegacyAssetError(f"compatibility cache conflicts with pinned recorded XML asset: {relative}")
        if not target.exists():
            _atomic_write(target, first)
        dynamic.append({"relative_path": relative, "sha256": digest, "bytes": len(first),
                        "verification": "two_independent_source_streams_sha256", "source_url": url})
    return {
        **base_attestation,
        "schema_version": "route-b-recorded-model-asset-preflight/v2",
        "selected_model_xml_count": len(materialized_xmls),
        "missing_current_runtime_asset_count": len(missing),
        "missing_current_runtime_assets": dynamic,
        "preflight_complete_before_simulation": True,
        "recorded_model_xml_modified": False,
        "installed_robosuite_modified": False,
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
            rewrites.append({"relative_path": relative, "source_path": source,
                             "resolved_from": "preflight_verified_legacy_recorded_model_asset"})
        return f"{match.group('prefix')}{target.as_posix()}{match.group('suffix')}"

    resolved = _FILE_ATTRIBUTE.sub(replace, model_xml)
    return resolved, {
        "original_model_xml_sha256": _sha256(model_xml.encode("utf-8")),
        "resolved_model_xml_sha256": _sha256(resolved.encode("utf-8")),
        "legacy_asset_rewrites": rewrites,
        "legacy_asset_rewrite_count": len(rewrites),
        "recorded_model_xml_modified_on_disk": False,
    }
