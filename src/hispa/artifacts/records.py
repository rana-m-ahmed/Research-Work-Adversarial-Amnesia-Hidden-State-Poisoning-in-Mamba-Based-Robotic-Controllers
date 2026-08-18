"""Immutable, hash-addressed small-artifact records."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    os.replace(temporary, path)


@dataclass(frozen=True)
class ArtifactRecord:
    path: str
    sha256: str
    repository_commit: str
    configuration_hash: str
    provenance: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    def is_stale(self, current_commit: str, current_configuration_hash: str) -> bool:
        return self.repository_commit != current_commit or self.configuration_hash != current_configuration_hash
