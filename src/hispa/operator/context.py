"""Cryptographic execution-context binding for V5 operator transactions."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.operator.registry import REGISTRY_RELATIVE


class OperatorContextError(RuntimeError):
    """Raised when a V5 operator context cannot be bound unambiguously."""


def repository_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    value = result.stdout.strip()
    if result.returncode or len(value) != 40 or any(ch not in "0123456789abcdef" for ch in value):
        raise OperatorContextError("operator context has no valid repository commit")
    return value


def _optional_hash(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() and not path.is_symlink() else None


def build_context(
    root: Path,
    *,
    stage: str,
    stage_configuration: Mapping[str, Any] | None = None,
    predecessor_receipts: Sequence[Path] = (),
    private_input_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    registry = root / REGISTRY_RELATIVE
    authorization = root / "config/route_b/v5_authorization_state.json"
    if not registry.is_file() or not authorization.is_file():
        raise OperatorContextError("operator context lacks registry or authorization state")
    receipts: dict[str, str] = {}
    for item in predecessor_receipts:
        resolved = item.resolve(strict=True)
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise OperatorContextError("predecessor receipt is outside the repository") from error
        if relative in receipts:
            raise OperatorContextError("duplicate predecessor receipt")
        receipts[relative] = sha256_file(resolved)
    inputs = dict(sorted((private_input_hashes or {}).items()))
    if any(
        not isinstance(name, str)
        or not name
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(ch not in "0123456789abcdef" for ch in digest)
        for name, digest in inputs.items()
    ):
        raise OperatorContextError("private input hashes are malformed")
    payload = {
        "schema_version": "hispa-v5-operator-context/v1",
        "stage": stage,
        "repository_commit": repository_commit(root),
        "stage_registry_sha256": sha256_file(registry),
        "authorization_state_sha256": sha256_file(authorization),
        "execution_runtime_attestation_sha256": _optional_hash(
            root / "governance/v5/execution_runtime_attestation.json"
        ),
        "stage_configuration": dict(stage_configuration or {}),
        "predecessor_receipts": dict(sorted(receipts.items())),
        "private_input_hashes": inputs,
    }
    payload["context_hash"] = canonical_json_hash(payload)
    return payload


def validate_context(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version",
        "stage",
        "repository_commit",
        "stage_registry_sha256",
        "authorization_state_sha256",
        "execution_runtime_attestation_sha256",
        "stage_configuration",
        "predecessor_receipts",
        "private_input_hashes",
        "context_hash",
    }
    if set(value) != required or value.get("schema_version") != "hispa-v5-operator-context/v1":
        raise OperatorContextError("operator context schema changed")
    claimed = value["context_hash"]
    body = {key: item for key, item in value.items() if key != "context_hash"}
    if claimed != canonical_json_hash(body):
        raise OperatorContextError("operator context hash does not match its contents")
    return dict(value)
