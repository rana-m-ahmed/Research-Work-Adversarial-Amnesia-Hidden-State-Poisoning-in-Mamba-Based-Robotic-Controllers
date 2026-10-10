"""Opaque closed-episode transport; no upload, deletion, action or authority.

A remotely authenticated receipt must precede restoring this payload. Bundle
hashes preserve wire bytes, while the existing header/tip authenticate semantics.
"""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import zlib
from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.repair.artifacts import private_root
from hispa.repair.journal import audit_closed_episode, MAX_RECORD_BYTES, _binding
from hispa.repair.runner import StopContract
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import validate_codec, decode_record, JSON_CODEC

MAGIC = b"HSPACD01"
CHUNK = 1024 * 1024
SCHEMA = "hispa-repair-closed-bundle/v1"
RECEIPT_SCHEMA = "hispa-repair-closed-bundle-receipt/v1"


def _budget(value):
    if type(value) is not int or not 1024 <= value <= 803 * MAX_RECORD_BYTES:
        raise RepairError("explicit bounded episode byte budget required")


def _names(steps):
    if type(steps) is not int or not 1 <= steps <= 400:
        raise RepairError("closed bundle completed step count differs")
    return (
        {"owner.lock", "header.json"}
        | {f"boundary-{n:06d}.json" for n in range(steps + 1)}
        | {f"intent-{n:06d}.json" for n in range(1, steps + 1)}
    )


def _inventory(root, steps):
    if {p.name for p in root.iterdir()} != _names(steps):
        raise RepairError("closed bundle file population differs")
    out = {}
    for path in sorted(root.iterdir()):
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise RepairError("closed bundle source has unsafe file identity")
        out[path.name] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return out


def _manifest(
    manifest, *, binding, contract, record_limit, record_codec, header, tip, budget
):
    validate_codec(record_codec)
    _budget(budget)
    _binding(binding)
    if type(contract) is not StopContract:
        raise RepairError("explicit closed bundle stop contract required")
    if type(record_limit) is not int or not 1024 <= record_limit <= MAX_RECORD_BYTES:
        raise RepairError("closed bundle record limit differs")
    fields = {
        "schema_version",
        "binding_hash",
        "stop_contract_hash",
        "record_limit",
        "record_codec",
        "header_hash",
        "boundary_hash",
        "completed_steps",
        "total_file_bytes",
        "files",
    }
    if (
        type(manifest) is not dict
        or set(manifest) != fields
        or manifest["schema_version"] != SCHEMA
    ):
        raise RepairError("closed bundle manifest contract differs")
    if (
        manifest["binding_hash"] != canonical_json_hash(binding)
        or manifest["stop_contract_hash"] != contract.hash
        or manifest["record_limit"] != record_limit
        or manifest["record_codec"] != record_codec
        or manifest["header_hash"] != header
        or manifest["boundary_hash"] != tip
        or not digest(header)
        or not digest(tip)
    ):
        raise RepairError("closed bundle reviewed identity differs")
    files = manifest["files"]
    if type(files) is not dict or set(files) != _names(manifest["completed_steps"]):
        raise RepairError("closed bundle manifest file population differs")
    for name, item in files.items():
        maximum = 1 if name == "owner.lock" else record_limit
        if (
            type(item) is not dict
            or set(item) != {"size_bytes", "sha256"}
            or type(item["size_bytes"]) is not int
            or not 1 <= item["size_bytes"] <= maximum
            or not digest(item["sha256"])
        ):
            raise RepairError("closed bundle file bounds or checksum differs")
    total = sum(item["size_bytes"] for item in files.values())
    if (
        type(manifest["total_file_bytes"]) is not int
        or manifest["total_file_bytes"] != total
        or total > budget
    ):
        raise RepairError("closed bundle total exceeds reviewed working budget")
    return total


def pack_closed_episode(
    root,
    target,
    *,
    repository,
    binding,
    contract,
    record_limit,
    record_codec,
    expected_header_hash,
    expected_boundary_hash,
    episode_byte_budget,
):
    _budget(episode_byte_budget)
    root = private_root(Path(root), Path(repository))
    target = private_root(Path(target), Path(repository))
    if (
        target == root
        or root in target.parents
        or target.exists()
        or target.suffix != ".bin"
    ):
        raise RepairError("new opaque transport outside journal required")
    audit = audit_closed_episode(
        root,
        repository=repository,
        binding=binding,
        contract=contract,
        record_limit=record_limit,
        record_codec=record_codec,
        expected_header_hash=expected_header_hash,
        expected_boundary_hash=expected_boundary_hash,
    )
    files = _inventory(root, audit["completed_steps"])
    manifest = {
        "schema_version": SCHEMA,
        "binding_hash": canonical_json_hash(binding),
        "stop_contract_hash": contract.hash,
        "record_limit": record_limit,
        "record_codec": record_codec,
        "header_hash": audit["header_hash"],
        "boundary_hash": audit["boundary_hash"],
        "completed_steps": audit["completed_steps"],
        "total_file_bytes": sum(v["size_bytes"] for v in files.values()),
        "files": files,
    }
    _manifest(
        manifest,
        binding=binding,
        contract=contract,
        record_limit=record_limit,
        record_codec=record_codec,
        header=expected_header_hash,
        tip=expected_boundary_hash,
        budget=episode_byte_budget,
    )
    raw = (
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    ).encode("utf-8")
    if len(raw) > CHUNK:
        raise RepairError("closed bundle manifest exceeds metadata budget")
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < episode_byte_budget * 2 + CHUNK * 2:
        raise RepairError("insufficient transfer storage; original journal preserved")
    compressor = zlib.compressobj(level=1, wbits=31)
    with target.open("xb") as output:
        output.write(MAGIC)
        output.write(compressor.compress(MAGIC + struct.pack(">I", len(raw)) + raw))
        for name, item in sorted(files.items()):
            size = 0
            hasher = hashlib.sha256()
            with (root / name).open("rb") as source:
                while chunk := source.read(CHUNK):
                    size += len(chunk)
                    if size > item["size_bytes"]:
                        raise RepairError("closed source grew during transfer")
                    hasher.update(chunk)
                    output.write(compressor.compress(chunk))
            if size != item["size_bytes"] or hasher.hexdigest() != item["sha256"]:
                raise RepairError("closed source changed during transfer")
        output.write(compressor.flush())
        output.flush()
        os.fsync(output.fileno())
    if _inventory(root, audit["completed_steps"]) != files:
        raise RepairError("closed journal changed during transfer; preserve both")
    return {
        "schema_version": RECEIPT_SCHEMA,
        "bundle_sha256": sha256_file(target),
        "bundle_size_bytes": target.stat().st_size,
        "manifest_hash": canonical_json_hash(manifest),
        "manifest": manifest,
        "scientific_evidence": False,
        "successor_authorized": False,
    }


class _Reader:
    def __init__(self, source, cap):
        self.source = source
        self.cap = cap
        self.total = 0
        self.buffer = b""
        self.iterator = self._chunks()

    def _chunks(self):
        decoder = zlib.decompressobj(wbits=31)
        while wire := self.source.read(CHUNK):
            while wire:
                try:
                    chunk = decoder.decompress(wire, CHUNK)
                except zlib.error as exc:
                    raise RepairError("invalid closed bundle stream") from exc
                wire = decoder.unconsumed_tail
                self.total += len(chunk)
                if self.total > self.cap:
                    raise RepairError("closed bundle expands beyond budget")
                if decoder.eof:
                    if decoder.unused_data or wire or self.source.read(1):
                        raise RepairError("closed bundle has trailing compressed data")
                    if chunk:
                        yield chunk
                    return
                if chunk:
                    yield chunk
        raise RepairError("closed bundle stream is truncated")

    def read(self, n):
        out = []
        remaining = n
        while remaining:
            if not self.buffer:
                self.buffer = next(self.iterator, b"")
                if not self.buffer:
                    raise RepairError("closed bundle payload is truncated")
            take = min(remaining, len(self.buffer))
            out.append(self.buffer[:take])
            self.buffer = self.buffer[take:]
            remaining -= take
        return b"".join(out)

    def finish(self):
        if self.buffer or next(self.iterator, b""):
            raise RepairError("closed bundle has unexpected decoded payload")


def validate_closed_bundle_receipt(
    receipt,
    *,
    expected_receipt_hash,
    binding,
    contract,
    record_limit,
    record_codec,
    expected_header_hash,
    expected_boundary_hash,
    episode_byte_budget,
):
    """Validate public identity and bounded inventory before private access."""
    _budget(episode_byte_budget)
    if (
        type(receipt) is not dict
        or set(receipt)
        != {
            "schema_version",
            "bundle_sha256",
            "bundle_size_bytes",
            "manifest_hash",
            "manifest",
            "scientific_evidence",
            "successor_authorized",
        }
        or receipt["schema_version"] != RECEIPT_SCHEMA
        or receipt["scientific_evidence"] is not False
        or receipt["successor_authorized"] is not False
        or not digest(expected_receipt_hash)
        or canonical_json_hash(receipt) != expected_receipt_hash
        or not digest(receipt["bundle_sha256"])
        or type(receipt["bundle_size_bytes"]) is not int
        or not 1
        <= receipt["bundle_size_bytes"]
        <= episode_byte_budget + episode_byte_budget // 1000 + CHUNK * 2
    ):
        raise RepairError("externally authenticated closed bundle receipt differs")
    manifest = receipt["manifest"]
    total = _manifest(
        manifest,
        binding=binding,
        contract=contract,
        record_limit=record_limit,
        record_codec=record_codec,
        header=expected_header_hash,
        tip=expected_boundary_hash,
        budget=episode_byte_budget,
    )
    if canonical_json_hash(manifest) != receipt["manifest_hash"]:
        raise RepairError("closed bundle manifest hash differs")
    return total


def restore_closed_episode(
    bundle,
    root,
    *,
    repository,
    receipt,
    expected_receipt_hash,
    binding,
    contract,
    record_limit,
    record_codec,
    expected_header_hash,
    expected_boundary_hash,
    episode_byte_budget,
):
    total = validate_closed_bundle_receipt(
        receipt,
        expected_receipt_hash=expected_receipt_hash,
        binding=binding,
        contract=contract,
        record_limit=record_limit,
        record_codec=record_codec,
        expected_header_hash=expected_header_hash,
        expected_boundary_hash=expected_boundary_hash,
        episode_byte_budget=episode_byte_budget,
    )
    manifest = receipt["manifest"]
    bundle = Path(bundle)
    root = private_root(Path(root), Path(repository))
    if (
        bundle.is_symlink()
        or not bundle.is_file()
        or bundle.stat().st_size != receipt["bundle_size_bytes"]
        or sha256_file(bundle) != receipt["bundle_sha256"]
    ):
        raise RepairError("remote closed bundle bytes differ; no extraction performed")
    if root.exists():
        raise RepairError(
            "restore requires fresh private directory; preserve existing files"
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root.parent).free < episode_byte_budget * 2 + CHUNK * 2:
        raise RepairError("insufficient restoration storage; no extraction performed")
    with bundle.open("rb") as source:
        if source.read(8) != MAGIC:
            raise RepairError("opaque closed bundle prefix differs")
        reader = _Reader(source, total + CHUNK + 12)
        if reader.read(8) != MAGIC:
            raise RepairError("closed bundle magic differs")
        length = struct.unpack(">I", reader.read(4))[0]
        if not 1 <= length <= CHUNK:
            raise RepairError("closed bundle metadata exceeds budget")
        encoded_manifest = reader.read(length)
        decoded_manifest = decode_record(
            encoded_manifest, limit=CHUNK, codec=JSON_CODEC
        )
        if decoded_manifest != manifest:
            raise RepairError("closed bundle decoded manifest differs")
        root.mkdir(exist_ok=False)
        for name, item in sorted(manifest["files"].items()):
            remaining = item["size_bytes"]
            hasher = hashlib.sha256()
            with (root / name).open("xb") as output:
                while remaining:
                    chunk = reader.read(min(CHUNK, remaining))
                    remaining -= len(chunk)
                    hasher.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if hasher.hexdigest() != item["sha256"]:
                raise RepairError(
                    "closed bundle file hash differs; preserve extraction"
                )
        reader.finish()
    if _inventory(root, manifest["completed_steps"]) != manifest["files"]:
        raise RepairError("restored closed bundle inventory differs")
    return audit_closed_episode(
        root,
        repository=repository,
        binding=binding,
        contract=contract,
        record_limit=record_limit,
        record_codec=record_codec,
        expected_header_hash=expected_header_hash,
        expected_boundary_hash=expected_boundary_hash,
    )
