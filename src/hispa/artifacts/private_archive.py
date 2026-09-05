"""Recoverable private archives; only verified complete bytes are published."""

from __future__ import annotations

import hashlib
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from hispa.artifacts.records import sha256_file


def verify_archive(archive: Path, inventory: dict[str, dict[str, Any]]) -> None:
    with zipfile.ZipFile(archive, "r") as bundle:
        if sorted(bundle.namelist()) != sorted(inventory):
            raise ValueError("private archive inventory differs from payload")
        for name, expected in inventory.items():
            digest = hashlib.sha256()
            count = 0
            with bundle.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    count += len(chunk)
                    digest.update(chunk)
            if count != expected["size_bytes"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"private archive member differs from payload: {name}")


def publish_archive(payload: Path, archive: Path, inventory: dict[str, dict[str, Any]]) -> Path:
    """Reuse verified archives; retain interrupted temporary files for diagnosis."""
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    if archive.is_symlink() or sidecar.is_symlink():
        raise ValueError("private archive or sidecar is a symlink")
    if archive.exists():
        verify_archive(archive, inventory)
    else:
        if sidecar.exists():
            raise ValueError("archive is missing but its published sidecar exists")
        descriptor, name = tempfile.mkstemp(prefix=".interrupted-archive-", suffix=".zip", dir=archive.parent)
        os.close(descriptor)
        temporary = Path(name)
        # An exception deliberately leaves temporary bytes available for review.
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for relative in sorted(inventory):
                bundle.write(payload / relative, relative)
        verify_archive(temporary, inventory)
        if archive.exists():
            raise ValueError("private archive appeared during publication")
        os.replace(temporary, archive)
    text = f"{sha256_file(archive)}  {archive.name}\n"
    if sidecar.exists():
        if sidecar.read_text(encoding="utf-8") != text:
            raise ValueError("private archive sidecar changed")
    else:
        descriptor, name = tempfile.mkstemp(prefix=".interrupted-sidecar-", dir=archive.parent)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, sidecar)
    return sidecar
