"""Opaque transport of mechanical journals, never bank or science approval."""

from copy import deepcopy
import hashlib
import io
from types import SimpleNamespace
import zlib
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair import closed_bundle as b
from hispa.repair.journal import JournalledEpisode
from hispa.repair.record_codec import JSON_CODEC, ZLIB_CODEC
from hispa.repair.protocol import RepairError
from hispa.repair.runner import StopContract
from .test_repair_runner import fixture
from .test_repair_journal import binding
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)

LIMIT = 4 * 1024 * 1024
BUDGET = 16 * 1024 * 1024


def make(tmp_path, codec=JSON_CODEC):
    runner, _, env, _ = fixture(StopContract(2, False, False))
    root = tmp_path / "original"
    repo = tmp_path / "repo"
    bundle = tmp_path / "payload.bin"
    journal = JournalledEpisode.create(
        root,
        repository=repo,
        binding=binding(runner),
        runner=runner,
        record_limit=LIMIT,
        record_codec=codec,
    )
    journal.step("expert")
    journal.step("learner")
    proof = journal.verify()
    journal.close()
    kwargs = {
        "repository": repo,
        "binding": binding(runner),
        "contract": runner.contract,
        "record_limit": LIMIT,
        "record_codec": codec,
        "expected_header_hash": proof["header_hash"],
        "expected_boundary_hash": proof["boundary_hash"],
        "episode_byte_budget": BUDGET,
    }
    receipt = b.pack_closed_episode(root, bundle, **kwargs)
    return root, bundle, receipt, kwargs, env


def restore(bundle, root, receipt, kwargs):
    return b.restore_closed_episode(
        bundle,
        root,
        receipt=receipt,
        expected_receipt_hash=canonical_json_hash(receipt),
        **kwargs,
    )


@pytest.mark.parametrize("codec", [JSON_CODEC, ZLIB_CODEC])
def test_exact_wire_bytes_restoration_no_motion(tmp_path, codec):
    root, bundle, receipt, kwargs, env = make(tmp_path, codec)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    assert bundle.read_bytes()[:8] == b.MAGIC
    assert bundle.read_bytes()[:2] != b"\x1f\x8b"
    recovered = tmp_path / "recovered"
    audit = restore(bundle, recovered, receipt, kwargs)
    assert audit["completed_steps"] == 2
    assert {p.name: p.read_bytes() for p in recovered.iterdir()} == before
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before
    assert env.timestep == 2 and receipt["scientific_evidence"] is False
    with pytest.raises(RepairError, match="fresh private"):
        restore(bundle, recovered, receipt, kwargs)
    assert {p.name: p.read_bytes() for p in recovered.iterdir()} == before


@pytest.mark.parametrize(
    "mutation",
    ["identity", "path", "size", "count", "budget", "receipt_hash", "payload_hash"],
)
def test_bad_reviewed_contract_rejected_before_extraction(tmp_path, mutation):
    root, bundle, receipt, kwargs, env = make(tmp_path)
    receipt = deepcopy(receipt)
    kwargs = dict(kwargs)
    output = tmp_path / "recovered"
    if mutation == "identity":
        kwargs["expected_boundary_hash"] = "0" * 64
    elif mutation == "path":
        receipt["manifest"]["files"]["../escape"] = receipt["manifest"]["files"].pop(
            "header.json"
        )
    elif mutation == "size":
        receipt["manifest"]["files"]["header.json"]["size_bytes"] = True
    elif mutation == "count":
        receipt["manifest"]["completed_steps"] = True
    elif mutation == "budget":
        kwargs["episode_byte_budget"] = 1024
    elif mutation == "receipt_hash":
        receipt["scientific_evidence"] = True
    elif mutation == "payload_hash":
        receipt["bundle_sha256"] = "0" * 64
    receipt["manifest_hash"] = canonical_json_hash(receipt["manifest"])
    with pytest.raises(RepairError):
        restore(bundle, output, receipt, kwargs)
    assert (
        not output.exists() and not (tmp_path / "escape").exists() and env.timestep == 2
    )


@pytest.mark.parametrize(
    "mutation", ["truncated", "trailing", "file_hash", "decoded_trailing"]
)
def test_corrupted_stream_preserves_source_and_partial_restore(tmp_path, mutation):
    root, bundle, receipt, kwargs, env = make(tmp_path)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    raw = bundle.read_bytes()
    if mutation == "truncated":
        raw = raw[:-3]
    elif mutation == "trailing":
        raw += zlib.compress(b"other")
    else:
        expanded = zlib.decompress(raw[8:], wbits=31)
        expanded = (
            expanded[:-1] + b"x" if mutation == "file_hash" else expanded + b"extra"
        )
        compressor = zlib.compressobj(level=1, wbits=31)
        raw = b.MAGIC + compressor.compress(expanded) + compressor.flush()
    damaged = tmp_path / "damaged.bin"
    damaged.write_bytes(raw)
    receipt = deepcopy(receipt)
    receipt["bundle_sha256"] = hashlib.sha256(raw).hexdigest()
    receipt["bundle_size_bytes"] = len(raw)
    with pytest.raises(RepairError):
        restore(damaged, tmp_path / "partial", receipt, kwargs)
    assert {
        p.name: p.read_bytes() for p in root.iterdir()
    } == before and env.timestep == 2
    # No automatic replacement of the damaged input or cleanup of uncertain files.
    assert damaged.read_bytes() == raw


def test_expansion_is_bounded():
    compressor = zlib.compressobj(wbits=31)
    raw = compressor.compress(b"x" * 1000000) + compressor.flush()
    reader = b._Reader(io.BytesIO(raw), 1024)
    with pytest.raises(RepairError, match="expands"):
        reader.read(1)


def test_storage_failure_and_interrupted_publication_preserve_original(
    tmp_path, monkeypatch
):
    root, bundle, receipt, kwargs, env = make(tmp_path)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    monkeypatch.setattr(b.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(RepairError, match="insufficient"):
        b.pack_closed_episode(root, tmp_path / "no-space.bin", **kwargs)
    assert not (tmp_path / "no-space.bin").exists()
    with pytest.raises(RepairError, match="insufficient"):
        restore(bundle, tmp_path / "no-space", receipt, kwargs)
    assert not (tmp_path / "no-space").exists()
    assert {
        p.name: p.read_bytes() for p in root.iterdir()
    } == before and env.timestep == 2


def test_open_journal_cannot_be_packed(tmp_path):
    runner, _, env, _ = fixture(StopContract(2, False, False))
    root = tmp_path / "open"
    journal = JournalledEpisode.create(
        root,
        repository=tmp_path / "repo",
        binding=binding(runner),
        runner=runner,
        record_limit=LIMIT,
    )
    header, tip = journal.header_hash, journal.latest_hash
    journal.close()
    with pytest.raises(RepairError, match="terminal"):
        b.pack_closed_episode(
            root,
            tmp_path / "open.bin",
            repository=tmp_path / "repo",
            binding=binding(runner),
            contract=runner.contract,
            record_limit=LIMIT,
            record_codec=JSON_CODEC,
            expected_header_hash=header,
            expected_boundary_hash=tip,
            episode_byte_budget=BUDGET,
        )
    assert not (tmp_path / "open.bin").exists() and env.timestep == 0


def test_interrupted_bundle_publication_is_preserved_and_never_replaced(
    tmp_path, monkeypatch
):
    root, bundle, receipt, kwargs, env = make(tmp_path)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    original = b.zlib.compressobj

    class Interrupted:
        def __init__(self, *args, **kw):
            self.inner = original(*args, **kw)
            self.calls = 0

        def compress(self, value):
            self.calls += 1
            if self.calls == 2:
                raise OSError("simulated write interruption")
            return self.inner.compress(value)

        def flush(self):
            return self.inner.flush()

    monkeypatch.setattr(b.zlib, "compressobj", Interrupted)
    target = tmp_path / "interrupted.bin"
    with pytest.raises(OSError, match="interruption"):
        b.pack_closed_episode(root, target, **kwargs)
    assert target.exists()
    partial = target.read_bytes()
    with pytest.raises(RepairError, match="new opaque"):
        b.pack_closed_episode(root, target, **kwargs)
    assert (
        target.read_bytes() == partial
        and {p.name: p.read_bytes() for p in root.iterdir()} == before
    )
    assert env.timestep == 2
