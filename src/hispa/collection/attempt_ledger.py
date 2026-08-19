"""Hash-chained, duplicate-safe collection attempt ledger."""
from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable

from hispa.artifacts.records import canonical_json_hash


class AttemptLedgerError(RuntimeError):
    """Raised when an attempt ledger is incomplete, edited, or non-append-only."""


GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AttemptRecord:
    sequence: int
    attempt_id: str
    attempt_index: int
    collection_seed: int
    initial_state_identity: str
    collector_checkpoint_hash: str
    runtime_hash: str
    controller_hash: str
    xml_hashes: dict[str, str]
    start_timestamp_utc: str
    end_timestamp_utc: str
    trajectory_id: str | None
    trajectory_length: int
    success: bool
    success_detector_version: str
    termination_reason: str
    integrity_decision: str
    acceptance_decision: str
    exclusion_reason: str | None
    output_artifact_paths: list[str]
    output_artifact_hashes: dict[str, str]
    previous_record_hash: str
    record_hash: str

    @classmethod
    def build(cls, *, previous_record_hash: str, **values: Any) -> "AttemptRecord":
        payload = dict(values) | {"previous_record_hash": previous_record_hash}
        payload["record_hash"] = canonical_json_hash(payload)
        record = cls(**payload)
        validate_attempt_record(record)
        return record

    def payload_without_hash(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("record_hash")
        return payload


def validate_attempt_record(record: AttemptRecord) -> None:
    if record.sequence < 0 or record.attempt_index != record.sequence:
        raise AttemptLedgerError("attempt sequence and index must be equal and nonnegative")
    expected_id = f"attempt_{record.attempt_index:04d}"
    if record.attempt_id != expected_id:
        raise AttemptLedgerError(f"attempt ID must be {expected_id}")
    if record.collection_seed < 0 or record.collection_seed > 2**32 - 1:
        raise AttemptLedgerError("collection seed must be uint32")
    for digest in (record.collector_checkpoint_hash, record.runtime_hash, record.controller_hash,
                   record.previous_record_hash, record.record_hash, *record.xml_hashes.values(),
                   *record.output_artifact_hashes.values()):
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise AttemptLedgerError("attempt hashes must be lowercase SHA-256 values")
    if record.integrity_decision not in {"PASS", "FAIL", "INVALID"}:
        raise AttemptLedgerError("invalid integrity decision")
    if record.acceptance_decision not in {"ACCEPTED", "REJECTED"}:
        raise AttemptLedgerError("invalid acceptance decision")
    if record.acceptance_decision == "ACCEPTED":
        if not record.success or record.integrity_decision != "PASS" or record.exclusion_reason is not None:
            raise AttemptLedgerError("only successful, integrity-valid attempts may be accepted")
        if not record.trajectory_id or record.trajectory_length <= 0:
            raise AttemptLedgerError("accepted attempt has no valid trajectory")
    elif not record.exclusion_reason:
        raise AttemptLedgerError("rejected attempt requires an exclusion reason")
    if set(record.output_artifact_paths) != set(record.output_artifact_hashes):
        raise AttemptLedgerError("attempt artifact paths and hashes disagree")
    if canonical_json_hash(record.payload_without_hash()) != record.record_hash:
        raise AttemptLedgerError("attempt record hash mismatch")


CSV_FIELDS = [field.name for field in fields(AttemptRecord)]
JSON_FIELDS = {"xml_hashes", "output_artifact_paths", "output_artifact_hashes"}
BOOL_FIELDS = {"success"}
INT_FIELDS = {"sequence", "attempt_index", "collection_seed", "trajectory_length"}


def _serialize(record: AttemptRecord) -> dict[str, str]:
    payload = asdict(record)
    row: dict[str, str] = {}
    for name in CSV_FIELDS:
        value = payload[name]
        if name in JSON_FIELDS:
            row[name] = json.dumps(value, sort_keys=True, separators=(",", ":"))
        elif value is None:
            row[name] = ""
        elif isinstance(value, bool):
            row[name] = "true" if value else "false"
        else:
            row[name] = str(value)
    return row


def _deserialize(row: dict[str, str]) -> AttemptRecord:
    if set(row) != set(CSV_FIELDS):
        raise AttemptLedgerError("attempt ledger header changed")
    payload: dict[str, Any] = dict(row)
    for name in JSON_FIELDS:
        payload[name] = json.loads(payload[name])
    for name in BOOL_FIELDS:
        if payload[name] not in {"true", "false"}:
            raise AttemptLedgerError(f"invalid boolean in attempt ledger: {name}")
        payload[name] = payload[name] == "true"
    for name in INT_FIELDS:
        payload[name] = int(payload[name])
    for name in ("trajectory_id", "exclusion_reason"):
        payload[name] = payload[name] or None
    record = AttemptRecord(**payload)
    validate_attempt_record(record)
    return record


def validate_chain(records: Iterable[AttemptRecord], *, maximum_attempts: int | None = None) -> tuple[AttemptRecord, ...]:
    materialized = tuple(records)
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    seen_trajectories: set[str] = set()
    previous = GENESIS_HASH
    for expected_sequence, record in enumerate(materialized):
        validate_attempt_record(record)
        if record.sequence != expected_sequence or record.previous_record_hash != previous:
            raise AttemptLedgerError("attempt ledger has a gap, deletion, reordering, or broken hash chain")
        if record.attempt_id in seen_ids or record.collection_seed in seen_seeds:
            raise AttemptLedgerError("duplicate attempt ID or collection seed")
        if record.trajectory_id and record.trajectory_id in seen_trajectories:
            raise AttemptLedgerError("duplicate trajectory ID")
        seen_ids.add(record.attempt_id)
        seen_seeds.add(record.collection_seed)
        if record.trajectory_id:
            seen_trajectories.add(record.trajectory_id)
        previous = record.record_hash
    if maximum_attempts is not None and len(materialized) > maximum_attempts:
        raise AttemptLedgerError("attempt ledger exceeds the prospectively locked cap")
    return materialized


class AttemptLedger:
    def __init__(self, path: Path):
        self.path = path

    def read(self) -> tuple[AttemptRecord, ...]:
        if not self.path.exists():
            return ()
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            records = tuple(_deserialize(dict(row)) for row in reader)
        return validate_chain(records)

    def append(self, record: AttemptRecord) -> None:
        existing = self.read()
        expected_previous = existing[-1].record_hash if existing else GENESIS_HASH
        if record.sequence != len(existing) or record.previous_record_hash != expected_previous:
            raise AttemptLedgerError("attempt append is not contiguous with the existing ledger")
        updated = validate_chain((*existing, record))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, dir=self.path.parent) as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="raise")
            writer.writeheader()
            writer.writerows(_serialize(item) for item in updated)
            temporary = Path(handle.name)
        os.replace(temporary, self.path)
