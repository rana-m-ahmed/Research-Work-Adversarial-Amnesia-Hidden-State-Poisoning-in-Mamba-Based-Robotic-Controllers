"""Bounded lossless JSON records. No archive expansion, execution or authority."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path
import zlib

from hispa.repair.protocol import RepairError, digest

JSON_CODEC = "json-v1"
ZLIB_CODEC = "json-zlib-base64-v1"
ENVELOPE_SCHEMA = "hispa-repair-lossless-json/v1"
MAX_BYTES = 64 * 1024 * 1024


def validate_codec(codec):
    if type(codec) is not str or codec not in {JSON_CODEC, ZLIB_CODEC}:
        raise RepairError("explicit supported journal record codec required")
    return codec


def _limit(limit):
    if type(limit) is not int or not 1024 <= limit <= MAX_BYTES:
        raise RepairError("bounded decoded/wire record limit required")


def _raw(value):
    if type(value) is not dict or value.get("schema_version") == ENVELOPE_SCHEMA:
        raise RepairError("record must be a plain object, not a nested codec envelope")
    try:
        return (
            json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise RepairError("record cannot be serialized exactly") from exc


def encode_record(value: dict, *, limit: int, codec: str = JSON_CODEC) -> bytes:
    _limit(limit)
    validate_codec(codec)
    raw = _raw(value)
    if len(raw) > limit:
        raise RepairError("decoded journal record exceeds declared budget")
    if codec == JSON_CODEC:
        return raw
    compressed = zlib.compress(raw, level=1)
    envelope = {
        "schema_version": ENVELOPE_SCHEMA,
        "record_codec": ZLIB_CODEC,
        "decoded_size_bytes": len(raw),
        "decoded_sha256": hashlib.sha256(raw).hexdigest(),
        "payload_base64": base64.b64encode(compressed).decode("ascii"),
    }
    wire = (
        json.dumps(envelope, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    if len(wire) > limit:
        raise RepairError("encoded journal record exceeds declared budget")
    return wire


def _loads(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise RepairError("duplicate journal JSON key")
            value[key] = item
        return value

    def constant(value):
        raise RepairError("nonfinite journal JSON")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise RepairError("nonfinite journal JSON number")
        return number

    try:
        value = json.loads(
            raw,
            object_pairs_hook=pairs,
            parse_constant=constant,
            parse_float=finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise RepairError("invalid or interrupted journal JSON; preserve it") from exc
    if type(value) is not dict:
        raise RepairError("journal record must be an object")
    return value


def decode_record(raw: bytes, *, limit: int, codec: str | None = None) -> dict:
    _limit(limit)
    if type(raw) is not bytes or len(raw) > limit:
        raise RepairError("wire journal record exceeds declared budget")
    if codec is not None:
        validate_codec(codec)
    value = _loads(raw)
    encoded = value.get("schema_version") == ENVELOPE_SCHEMA
    if codec == JSON_CODEC and encoded or codec == ZLIB_CODEC and not encoded:
        raise RepairError("journal wire codec differs from reviewed contract")
    if not encoded:
        return value
    if (
        set(value)
        != {
            "schema_version",
            "record_codec",
            "decoded_size_bytes",
            "decoded_sha256",
            "payload_base64",
        }
        or value["record_codec"] != ZLIB_CODEC
        or type(value["decoded_size_bytes"]) is not int
        or not 1 <= value["decoded_size_bytes"] <= limit
        or not digest(value["decoded_sha256"])
        or type(value["payload_base64"]) is not str
        or not value["payload_base64"]
    ):
        raise RepairError("lossless record envelope violates exact contract")
    try:
        compressed = base64.b64decode(value["payload_base64"], validate=True)
        decoder = zlib.decompressobj()
        expanded = decoder.decompress(compressed, limit + 1)
        if (
            len(expanded) != value["decoded_size_bytes"]
            or len(expanded) > limit
            or not decoder.eof
            or decoder.unconsumed_tail
            or decoder.unused_data
            or hashlib.sha256(expanded).hexdigest() != value["decoded_sha256"]
        ):
            raise RepairError(
                "compressed record is truncated, expanded, trailing or changed"
            )
    except (binascii.Error, zlib.error, ValueError) as exc:
        raise RepairError("compressed record is invalid; preserve it") from exc
    decoded = _loads(expanded)
    if decoded.get("schema_version") == ENVELOPE_SCHEMA:
        raise RepairError("nested journal codec envelopes are forbidden")
    return decoded


def read_record(path: Path, *, limit: int, codec: str | None = None) -> dict:
    _limit(limit)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise RepairError("journal file missing, unsafe or oversized")
    try:
        # Bounded read also rejects a file growing after stat.
        with path.open("rb") as handle:
            raw = handle.read(limit + 1)
        return decode_record(raw, limit=limit, codec=codec)
    except OSError as exc:
        raise RepairError("journal read failed; preserve it") from exc


def write_record(
    path: Path, value: dict, *, limit: int, codec: str = JSON_CODEC
) -> None:
    raw = encode_record(value, limit=limit, codec=codec)
    # Interrupted publication remains visible and invalid; never replace it.
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
