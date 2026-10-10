"""Real remote Git plus mechanical closed journals; no cloud/science approval."""

from copy import deepcopy
from dataclasses import replace
import json
import shutil
from types import SimpleNamespace
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.kaggle.storage import KaggleStorageError
from hispa.repair import custody_provider as c
from hispa.repair.closed_bundle import pack_closed_episode
from hispa.repair.journal import JournalledEpisode
from hispa.repair.protocol import RepairError
from hispa.repair.runner import EpisodeRunner, StopContract
from .test_repair_reservations import git, remote as remote
from .test_repair_runner import fixture
from .test_repair_journal import binding
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)

LIMIT = 4 * 1024 * 1024
BUDGET = 16 * 1024 * 1024


@pytest.fixture
def delivered(remote, tmp_path):
    repo, reader, head = remote
    runner, adapter, env, base = fixture(StopContract(2, False, False))
    base = replace(base, identity={**base.identity, "source_commit": head})
    runner = EpisodeRunner(
        adapter,
        base,
        runner.contract,
        read_physical=runner.read_physical,
        check_profile=lambda: None,
    )
    jb = binding(runner)
    jb["lineage_id"] = "1" * 64
    original = tmp_path / "original"
    with JournalledEpisode.create(
        original, repository=repo, binding=jb, runner=runner, record_limit=LIMIT
    ) as j:
        j.step("expert")
        j.step("learner")
        proof = j.verify()
    entry = {
        "lineage_id": jb["lineage_id"],
        "header_hash": proof["header_hash"],
        "boundary_hash": proof["boundary_hash"],
        "initial_snapshot_hash": "a" * 64,
    }
    plan = {
        "binding": {
            k: jb[k]
            for k in (
                "study_id",
                "run_id",
                "protocol_hash",
                "source_commit",
                "runtime_hash",
            )
        },
        "bank_hash": jb["bank_hash"],
        "role": jb["role"],
        "checkpoint_hash": jb["checkpoint_hash"],
        "profile_hash": jb["profile_hash"],
        "storage_review_hash": jb["storage_review_hash"],
        "record_limit": LIMIT,
        "stop_contract": vars(runner.contract),
        "episodes": [entry],
    }
    payload = tmp_path / "payload"
    payload.mkdir()
    br = pack_closed_episode(
        original,
        payload / "closed-journal.bin",
        repository=repo,
        binding=jb,
        contract=runner.contract,
        record_limit=LIMIT,
        record_codec="json-v1",
        expected_header_hash=entry["header_hash"],
        expected_boundary_hash=entry["boundary_hash"],
        episode_byte_budget=BUDGET,
    )
    inv = {
        "closed-journal.bin": {
            "sha256": br["bundle_sha256"],
            "size_bytes": br["bundle_size_bytes"],
        }
    }
    handle = "testowner/hispa-v5-repair-closed-test"
    dr = {
        "schema_version": "hispa-v5-kaggle-dataset-receipt/v1",
        "decision": "KAGGLE_DATASET_VERIFIED",
        "scientific_evidence": False,
        "stage": "repair_closed",
        "run_id": "20261010T000000Z",
        "verified_utc": "2026-10-10T00:00:00+00:00",
        "dataset_handle": handle,
        "dataset_version": 1,
        "creation_visibility_requested": "private",
        "adopted_existing_version_one": False,
        "dataset_inventory": inv,
        "dataset_inventory_hash": canonical_json_hash(inv),
        "remote_verification": {
            "decision": "KAGGLE_REMOTE_VERIFIED",
            "dataset_handle": handle,
            "dataset_version": 1,
            "dataset_inventory_hash": canonical_json_hash(inv),
        },
    }
    record = {
        "schema_version": c.SCHEMA,
        "assessment_plan_hash": canonical_json_hash(plan),
        "lineage_id": entry["lineage_id"],
        "bundle_receipt": br,
        "dataset_receipt": dr,
        "scientific_evidence": False,
        "successor_authorized": False,
    }
    path = repo / c.custody_path(jb["study_id"], jb["lineage_id"])
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "public closed custody")
    git(repo, "push", "origin", "main")
    custody = {
        "lineage_id": entry["lineage_id"],
        "bundle_receipt_hash": canonical_json_hash(br),
        "remote_receipt_hash": canonical_json_hash(dr),
        "evidence_commit": git(repo, "rev-parse", "HEAD"),
    }
    calls = []

    def downloader(version, destination):
        calls.append(version)
        shutil.copyfile(
            payload / "closed-journal.bin", destination / "closed-journal.bin"
        )
        return destination

    provider = c.RemoteEpisodeProvider(
        repository=reader,
        workspace=tmp_path / "scratch",
        plan=plan,
        expected_plan_hash=canonical_json_hash(plan),
        episode_byte_budget=BUDGET,
        network_git=lambda args: git(reader, *args),
        downloader=downloader,
        status_loader=lambda handle: {"status": "READY", "current_version_number": 1},
    )
    return SimpleNamespace(
        provider=provider,
        entry=entry,
        custody=custody,
        original=original,
        payload=payload,
        calls=calls,
        record=record,
        path=path,
        repo=repo,
        env=env,
    )


def test_exact_remote_read_restore_cleanup_without_motion(delivered):
    d = delivered
    original = {p.name: p.read_bytes() for p in d.original.iterdir()}
    steps = d.env.timestep
    with d.provider(d.entry, d.custody) as value:
        assert {p.name: p.read_bytes() for p in value["root"].iterdir()} == original
        assert value["remote_receipt_hash"] == d.custody["remote_receipt_hash"]
        assert d.provider.active
        with pytest.raises(RepairError, match="active"):
            with d.provider(d.entry, d.custody):
                pass
    assert not d.provider.last_directory.exists()
    assert not d.provider.poisoned and not d.provider.active
    assert len(d.calls) == 1 and d.calls[0].endswith("/versions/1")
    assert {p.name: p.read_bytes() for p in d.original.iterdir()} == original
    assert d.env.timestep == steps


def test_consumer_interruption_preserves_copy_and_quarantines(delivered):
    d = delivered
    with pytest.raises(RuntimeError, match="consumer"):
        with d.provider(d.entry, d.custody) as value:
            assert value["root"].exists()
            raise RuntimeError("consumer failed")
    assert d.provider.last_directory.exists() and d.provider.poisoned
    with pytest.raises(RepairError, match="quarantined"):
        with d.provider(d.entry, d.custody):
            pass
    assert len(d.calls) == 1 and d.original.exists()


@pytest.mark.parametrize(
    "change",
    [
        "catalog",
        "public",
        "deleted",
        "directory",
        "version",
        "extra",
        "bytes",
        "escape",
        "space",
    ],
)
def test_rejects_proof_or_download_drift_preserves_original(
    delivered, monkeypatch, change
):
    d = delivered
    if change == "catalog":
        d.custody["remote_receipt_hash"] = "0" * 64
    elif change in {"public", "deleted", "directory", "version"}:
        if change == "deleted":
            d.path.unlink()
        elif change == "directory":
            d.path.unlink()
            d.path.mkdir()
            (d.path / "child").write_text("x")
        else:
            record = deepcopy(d.record)
            if change == "public":
                record["successor_authorized"] = True
            else:
                record["dataset_receipt"]["dataset_version"] = True
                d.custody["remote_receipt_hash"] = canonical_json_hash(
                    record["dataset_receipt"]
                )
            d.path.write_text(json.dumps(record), encoding="utf-8")
        git(d.repo, "add", ".")
        git(d.repo, "commit", "-m", "invalid receipt")
        git(d.repo, "push", "origin", "main")
        if change == "version":
            d.custody["evidence_commit"] = git(d.repo, "rev-parse", "HEAD")
    elif change == "space":
        monkeypatch.setattr(c.shutil, "disk_usage", lambda p: SimpleNamespace(free=1))
    else:
        original = d.provider.downloader

        def bad(version, destination):
            out = original(version, destination)
            if change == "extra":
                (out / "unexpected").write_text("extra")
            elif change == "bytes":
                (out / "closed-journal.bin").write_bytes(b"bad")
            else:
                return d.payload
            return out

        d.provider.downloader = bad
    with pytest.raises((RepairError, KaggleStorageError)):
        with d.provider(d.entry, d.custody):
            pass
    assert d.original.exists() and d.provider.poisoned
    if change in {"catalog", "public", "deleted", "directory", "version", "space"}:
        assert not d.calls
    else:
        assert d.provider.last_directory.exists()


@pytest.mark.parametrize(
    "state",
    [
        None,
        {"status": "READY", "current_version_number": 2},
        {"status": "PROCESSING", "current_version_number": 1},
        {"status": "READY", "current_version_number": True},
    ],
)
def test_live_status_rejected_before_download(delivered, state):
    d = delivered
    d.provider.status_loader = lambda handle: state
    with pytest.raises(RepairError, match="immutable"):
        with d.provider(d.entry, d.custody):
            pass
    assert not d.calls and d.provider.last_directory is None and d.original.exists()


def test_version_drift_during_download_preserves_copy(delivered):
    d = delivered
    states = iter(
        [
            {"status": "READY", "current_version_number": 1},
            {"status": "READY", "current_version_number": 2},
        ]
    )
    d.provider.status_loader = lambda handle: next(states)
    with pytest.raises(RepairError, match="immutable"):
        with d.provider(d.entry, d.custody):
            pass
    assert (
        len(d.calls) == 1 and d.provider.last_directory.exists() and d.provider.poisoned
    )


def test_foreign_thread_rejected_before_remote_read(delivered):
    import threading

    d = delivered
    errors = []

    def run():
        try:
            with d.provider(d.entry, d.custody):
                pass
        except RepairError as error:
            errors.append(str(error))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert errors == ["provider requires its sole owner thread"]
    assert not d.calls and not d.provider.active and not d.provider.poisoned


def test_mutated_plan_rejected_before_remote_read(delivered):
    d = delivered
    d.provider.plan["record_limit"] += 1
    with pytest.raises(RepairError, match="changed after binding"):
        with d.provider(d.entry, d.custody):
            pass
    assert not d.calls and d.provider.last_directory is None


@pytest.mark.parametrize(
    "field", ["binding_hash", "header_hash", "boundary_hash", "record_codec", "schema"]
)
def test_public_manifest_rejected_before_private_download(delivered, field):
    d = delivered
    record = deepcopy(d.record)
    br = record["bundle_receipt"]
    if field == "schema":
        br["unexpected"] = True
    elif field == "record_codec":
        br["manifest"][field] = "json-zlib-base64-v1"
    else:
        br["manifest"][field] = "0" * 64
    br["manifest_hash"] = canonical_json_hash(br["manifest"])
    d.custody["bundle_receipt_hash"] = canonical_json_hash(br)
    d.path.write_text(json.dumps(record), encoding="utf-8")
    git(d.repo, "add", ".")
    git(d.repo, "commit", "-m", "cross-lineage public bundle proof")
    git(d.repo, "push", "origin", "main")
    d.custody["evidence_commit"] = git(d.repo, "rev-parse", "HEAD")
    d.provider.status_loader = lambda handle: pytest.fail(
        "private Dataset metadata accessed before public manifest validation"
    )
    with pytest.raises(RepairError):
        with d.provider(d.entry, d.custody):
            pass
    assert not d.calls and d.provider.last_directory is None and d.original.exists()
