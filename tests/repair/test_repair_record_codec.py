"""Bounded wire format and continuation; no scientific execution."""

import base64
import hashlib
import json
import zlib
import pytest
from hispa.repair.protocol import RepairError
from hispa.repair.record_codec import (
    JSON_CODEC,
    ZLIB_CODEC,
    ENVELOPE_SCHEMA,
    encode_record,
    decode_record,
    read_record,
    write_record,
)
from hispa.repair.journal import JournalledEpisode, audit_closed_episode
from hispa.repair.runner import StopContract
from .test_repair_runner import fixture
from .test_repair_journal import binding
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)

LIMIT = 4 * 1024 * 1024


def test_legacy_bytes_and_compressed_exact_roundtrip(tmp_path):
    value = {
        "nested": {"unicode": "σ", "array": [0.0, -0.0, 123]},
        "padding": "x" * 10000,
    }
    legacy = (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    assert encode_record(value, limit=LIMIT) == legacy
    wire = encode_record(value, limit=LIMIT, codec=ZLIB_CODEC)
    assert len(wire) < len(legacy)
    assert decode_record(wire, limit=LIMIT, codec=ZLIB_CODEC) == value
    for codec in (JSON_CODEC, ZLIB_CODEC):
        path = tmp_path / codec
        write_record(path, value, limit=LIMIT, codec=codec)
        assert read_record(path, limit=LIMIT, codec=codec) == value
        with pytest.raises(FileExistsError):
            write_record(path, value, limit=LIMIT, codec=codec)
        assert read_record(path, limit=LIMIT, codec=codec) == value


@pytest.mark.parametrize(
    "mutation",
    [
        "size",
        "bool_size",
        "hash",
        "base64",
        "truncated",
        "trailing",
        "extra",
        "codec",
        "nested",
        "bomb",
    ],
)
def test_corrupt_or_unbounded_envelopes_rejected(mutation):
    wire = encode_record({"payload": "x" * 100}, limit=4096, codec=ZLIB_CODEC)
    value = json.loads(wire)
    if mutation == "size":
        value["decoded_size_bytes"] += 1
    elif mutation == "bool_size":
        value["decoded_size_bytes"] = True
    elif mutation == "hash":
        value["decoded_sha256"] = "f" * 64
    elif mutation == "base64":
        value["payload_base64"] = "%%%"
    elif mutation in ("truncated", "trailing"):
        compressed = base64.b64decode(value["payload_base64"])
        compressed = (
            compressed[:-1]
            if mutation == "truncated"
            else compressed + zlib.compress(b"extra")
        )
        value["payload_base64"] = base64.b64encode(compressed).decode()
    elif mutation == "extra":
        value["unknown"] = 1
    elif mutation == "codec":
        value["record_codec"] = JSON_CODEC
    else:
        raw = wire if mutation == "nested" else b"x" * 1000000
        value["decoded_size_bytes"] = len(raw) if mutation == "nested" else 4000
        value["decoded_sha256"] = hashlib.sha256(raw).hexdigest()
        value["payload_base64"] = base64.b64encode(zlib.compress(raw)).decode()
    with pytest.raises(RepairError):
        decode_record(json.dumps(value).encode(), limit=4096, codec=ZLIB_CODEC)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a":1,"a":2}',
        b'{"nested":{"a":1,"a":2}}',
        b'{"a":NaN}',
        b'{"a":1e999}',
        b"[]",
        b"\xff",
        b"{",
    ],
)
def test_invalid_plain_and_encoded_json(raw):
    with pytest.raises(RepairError):
        decode_record(raw, limit=4096, codec=JSON_CODEC)
    envelope = {
        "schema_version": ENVELOPE_SCHEMA,
        "record_codec": ZLIB_CODEC,
        "decoded_size_bytes": len(raw),
        "decoded_sha256": hashlib.sha256(raw).hexdigest(),
        "payload_base64": base64.b64encode(zlib.compress(raw)).decode(),
    }
    with pytest.raises(RepairError):
        decode_record(json.dumps(envelope).encode(), limit=4096, codec=ZLIB_CODEC)


def test_limits_and_explicit_codec(tmp_path):
    value = {"data": "a" * 4096}
    for codec in (JSON_CODEC, ZLIB_CODEC):
        with pytest.raises(RepairError):
            encode_record(value, limit=1024, codec=codec)
        wire = encode_record({"ok": 1}, limit=4096, codec=codec)
        other = ZLIB_CODEC if codec == JSON_CODEC else JSON_CODEC
        with pytest.raises(RepairError, match="codec differs"):
            decode_record(wire, limit=4096, codec=other)
    with pytest.raises(RepairError):
        encode_record({}, limit=True)
    with pytest.raises(RepairError):
        encode_record({}, limit=4096, codec="auto")
    path = tmp_path / "oversized"
    path.write_bytes(b"x" * 4097)
    with pytest.raises(RepairError):
        read_record(path, limit=4096)
    with pytest.raises(RepairError):
        encode_record({"schema_version": ENVELOPE_SCHEMA}, limit=4096)


def test_compressed_resume_exact_and_completed_readonly(tmp_path):
    source, _, env, _ = fixture(StopContract(2, False, False))
    root = tmp_path / "journal"
    repo = tmp_path / "repo"
    journal = JournalledEpisode.create(
        root,
        repository=repo,
        binding=binding(source),
        runner=source,
        record_limit=LIMIT,
        record_codec=ZLIB_CODEC,
    )
    journal.step("expert")
    header, tip = journal.header_hash, journal.latest_hash
    snapshot = source.snapshot()
    journal.close()
    expected = source.step("learner")
    expected_snapshot = source.snapshot()
    target, _, target_env, _ = fixture(StopContract(2, False, False))
    with pytest.raises(RepairError, match="codec differs"):
        JournalledEpisode.resume(
            root,
            repository=repo,
            binding=binding(target),
            runner=target,
            record_limit=LIMIT,
            expected_header_hash=header,
            expected_boundary_hash=tip,
        )
    assert target_env.timestep == 0
    with JournalledEpisode.resume(
        root,
        repository=repo,
        binding=binding(target),
        runner=target,
        record_limit=LIMIT,
        expected_header_hash=header,
        expected_boundary_hash=tip,
        record_codec=ZLIB_CODEC,
    ) as recovered:
        assert target.snapshot() == snapshot and target_env.timestep == 1
        assert (
            recovered.step("learner") == expected
            and target.snapshot() == expected_snapshot
        )
        proof = recovered.verify()
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    audit = audit_closed_episode(
        root,
        repository=repo,
        binding=binding(target),
        contract=target.contract,
        record_limit=LIMIT,
        expected_header_hash=header,
        expected_boundary_hash=proof["boundary_hash"],
        record_codec=ZLIB_CODEC,
    )
    from hispa.artifacts.records import canonical_json_hash

    assert audit["completed_steps"] == 2 and canonical_json_hash(
        audit["records"][-1]
    ) == canonical_json_hash(expected)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    assert env.timestep == 2 and target_env.timestep == 2


def test_version2_collection_and_assessment_plans_require_codec():
    from .test_repair_collection import plan
    from hispa.repair.collection import validate_plan

    value = plan()
    value["schema_version"] = "hispa-repair-collection-plan/v2"
    value["record_codec"] = ZLIB_CODEC
    from hispa.artifacts.records import canonical_json_hash

    validate_plan(value, expected_hash=canonical_json_hash(value))
    value["record_codec"] = JSON_CODEC
    with pytest.raises(RepairError):
        validate_plan(value, expected_hash=canonical_json_hash(value))
    value["schema_version"] = "hispa-repair-collection-plan/v1"
    with pytest.raises(RepairError):
        validate_plan(value, expected_hash=canonical_json_hash(value))


def test_compressed_collection_cascades_create_resume_and_finalize(tmp_path):
    from .test_repair_collection import plan, create, open_collection

    source, _, source_env, _ = fixture(StopContract(2, True, False))
    value = plan(source)
    value["schema_version"] = "hispa-repair-collection-plan/v2"
    value["record_codec"] = ZLIB_CODEC
    executor = create(tmp_path, value)
    executor.begin_attempt(lambda _: source)
    executor.step()
    saved = executor.progress()
    executor.close()
    target, _, target_env, _ = fixture(StopContract(2, True, False))
    with open_collection(tmp_path, value, saved["ledger_hash"]) as recovered:
        recovered.resume_attempt(
            target,
            expected_header_hash=saved["journal_header_hash"],
            expected_boundary_hash=saved["journal_boundary_hash"],
        )
        assert target_env.timestep == 1
        recovered.step()
        result = recovered.finish_attempt()
        assert result["completed_steps"] == 2
    assert target_env.timestep == 2 and source_env.timestep == 1
