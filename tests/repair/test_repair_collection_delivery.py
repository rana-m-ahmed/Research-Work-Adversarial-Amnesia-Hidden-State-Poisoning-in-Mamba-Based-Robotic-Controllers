"""Actual journal bytes and local remote Git; no cloud, retirement or science admission."""
from copy import deepcopy
from dataclasses import replace
import json
import shutil
from types import SimpleNamespace

import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair import collection as c
from hispa.repair import collection_delivery as d
from hispa.repair.closed_bundle import pack_closed_episode
from hispa.repair.custody_provider import custody_path
from hispa.repair.custody_writer import ClosedEpisodeCustodian
from hispa.repair.journal_release import JournalRelease
from hispa.repair.protocol import RepairError
from hispa.repair.runner import EpisodeRunner, StopContract
from .test_repair_collection import plan
from .test_repair_continuation import mechanical_cache_fixture as mechanical_cache_fixture
from .test_repair_reservations import git, remote as remote
from .test_repair_runner import fixture


@pytest.fixture
def delivered_collection(remote, tmp_path):
    publisher, reader, head = remote
    runner, adapter, env, base = fixture(StopContract(1, True, False))
    base = replace(base, identity={**base.identity, "source_commit": head})
    runner = EpisodeRunner(adapter, base, runner.contract, read_physical=runner.read_physical, check_profile=lambda: None)
    value = plan(runner)
    value["binding"]["source_commit"] = head
    for attempt in value["attempts"]:
        attempt["lineage_id"] = canonical_json_hash(attempt["lineage_id"])
    value["prerequisites"]["role_partition_hash"] = canonical_json_hash(
        [{k: a[k] for k in ("index", "lineage_id", "role")} for a in value["attempts"]]
    )
    root = tmp_path / "collection"
    plan_hash = canonical_json_hash(value)
    with c.CollectionExecutor.create(root, repository=reader, plan=value, expected_plan_hash=plan_hash) as executor:
        episode = executor.run_next(lambda assignment: runner)
        tip = executor.latest_hash
    result = json.loads((root / "result-0000.json").read_text())
    projected = d.delivery_plan(value, 0, result, expected_plan_hash=plan_hash)
    entry = projected["episodes"][0]
    payload = tmp_path / "payload"
    payload.mkdir()
    budget = 16 * 1024 * 1024
    br = pack_closed_episode(
        root / "episode-0000", payload / "closed-journal.bin", repository=reader,
        binding=c._journal_binding(value, value["attempts"][0]), contract=runner.contract,
        record_limit=value["record_limit"], record_codec="json-v1",
        expected_header_hash=entry["header_hash"], expected_boundary_hash=entry["boundary_hash"],
        episode_byte_budget=budget,
    )
    inv = {"closed-journal.bin": {"sha256": br["bundle_sha256"], "size_bytes": br["bundle_size_bytes"]}}
    handle = "testowner/hispa-v5-collection-closed-test"
    dr = {
        "schema_version": "hispa-v5-kaggle-dataset-receipt/v1", "decision": "KAGGLE_DATASET_VERIFIED",
        "scientific_evidence": False, "stage": "repair_closed", "run_id": "20261011T000000Z",
        "verified_utc": "2026-10-11T00:00:00+00:00", "dataset_handle": handle, "dataset_version": 1,
        "creation_visibility_requested": "private", "adopted_existing_version_one": False,
        "dataset_inventory": inv, "dataset_inventory_hash": canonical_json_hash(inv),
        "remote_verification": {"decision": "KAGGLE_REMOTE_VERIFIED", "dataset_handle": handle,
                                "dataset_version": 1, "dataset_inventory_hash": canonical_json_hash(inv)},
    }
    record = {
        "schema_version": d.SCHEMA, "collection_delivery_plan_hash": canonical_json_hash(projected),
        "lineage_id": entry["lineage_id"], "bundle_receipt": br, "dataset_receipt": dr,
        "scientific_evidence": False, "successor_authorized": False,
    }
    path = publisher / custody_path(value["binding"]["study_id"], entry["lineage_id"])
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))
    git(publisher, "add", ".")
    git(publisher, "commit", "-m", "collection-specific custody fixture")
    git(publisher, "push", "origin", "main")
    catalog = dict(lineage_id=entry["lineage_id"], bundle_receipt_hash=canonical_json_hash(br),
                   remote_receipt_hash=canonical_json_hash(dr), evidence_commit=git(publisher, "rev-parse", "HEAD"))
    calls = []
    def download(version, destination):
        calls.append(version)
        shutil.copyfile(payload / "closed-journal.bin", destination / "closed-journal.bin")
        return destination
    provider = d.CollectionEpisodeProvider(
        collection_plan=value, index=0, result=result, expected_collection_plan_hash=plan_hash,
        expected_delivery_plan_hash=canonical_json_hash(projected), repository=reader, collection_root=root,
        workspace=tmp_path / "scratch", episode_byte_budget=budget,
        network_git=lambda args: git(reader, *args), downloader=download,
        status_loader=lambda h: {"status": "READY", "current_version_number": 1},
    )
    return SimpleNamespace(root=root, plan=value, result=result, provider=provider, catalog=catalog,
                           tip=tip, reader=reader, env=env, episode=episode, calls=calls,
                           publisher=publisher, public_path=path, public_record=record)


def arguments(value):
    return dict(root=value.root, repository=value.reader, plan=value.plan,
                expected_plan_hash=canonical_json_hash(value.plan), expected_ledger_hash=value.tip,
                providers={0: value.provider}, catalogs={0: value.catalog})


def test_remote_prefix_preserves_failed_attempt_without_local_original(delivered_collection, tmp_path):
    value = delivered_collection
    # Mechanical original is preserved elsewhere, not scientifically retired.
    shutil.move(value.root / "episode-0000", tmp_path / "preserved-original")
    steps = value.env.timestep
    checked = d.audit_remote_collection(**arguments(value))
    assert checked["results"] == [value.episode]
    assert not checked["results"][0]["accepted"]
    assert checked["completed_attempts"] == 1 and checked["ledger_hash"] == value.tip
    assert not checked["scientific_reopen_authorized"]
    assert value.env.timestep == steps and len(value.calls) == 1
    assert not value.provider.last_directory.exists()
    with pytest.raises(RepairError, match="partial"):
        d.export_remote_collection(tmp_path / "export", **arguments(value))
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("change", ["tip", "missing_provider", "extra_catalog", "foreign_provider", "extra_file", "malformed_catalog"])
def test_coverage_rejected_before_remote_download(delivered_collection, change):
    value = delivered_collection
    args = arguments(value)
    if change == "tip":
        args["expected_ledger_hash"] = "f" * 64
    elif change == "missing_provider":
        args["providers"] = {}
    elif change == "extra_catalog":
        args["catalogs"][1] = value.catalog
    elif change == "foreign_provider":
        args["providers"][0] = object()
    elif change == "malformed_catalog":
        args["catalogs"][0] = {"lineage_id": value.catalog["lineage_id"]}
    else:
        (value.root / "unexpected.txt").write_text("preserve")
    with pytest.raises(RepairError):
        d.audit_remote_collection(**args)
    assert not value.calls and value.env.timestep == 1


def test_collection_provider_rejects_plan_mutation(delivered_collection):
    value = delivered_collection
    assert value.provider._record_contract() == (d.SCHEMA, "collection_delivery_plan_hash")
    original = deepcopy(value.provider.plan)
    value.provider.collection_plan["minimum_lift_m"] = 0.02
    with pytest.raises(RepairError, match="changed"):
        value.provider._episode_contract(original["episodes"][0])
    assert not value.calls


def test_collection_provider_cannot_accept_assessment_public_record(delivered_collection):
    value = delivered_collection
    record = deepcopy(value.public_record)
    record["schema_version"] = "hispa-repair-closed-episode-custody/v1"
    record["assessment_plan_hash"] = record.pop("collection_delivery_plan_hash")
    value.public_path.write_text(json.dumps(record))
    git(value.publisher, "add", ".")
    git(value.publisher, "commit", "-m", "legacy-schema negative fixture")
    git(value.publisher, "push", "origin", "main")
    catalog = {**value.catalog, "evidence_commit": git(value.publisher, "rev-parse", "HEAD")}
    with pytest.raises(RepairError, match="public closed custody record differs"):
        value.provider._public(value.provider.plan["episodes"][0], catalog)
    assert not value.calls


def test_unsupported_collection_retirement_rejects_before_upload(delivered_collection, tmp_path):
    value = delivered_collection
    # Exact-type mechanical capability has no admission and cannot execute release.
    capability = object.__new__(JournalRelease)
    writer = ClosedEpisodeCustodian(provider=value.provider, release=capability,
        transport=lambda *a, **k: pytest.fail("unsupported retirement uploaded"))
    with pytest.raises(RepairError, match="intact admitted release"):
        writer.deliver(value.provider.plan["episodes"][0], original=value.root / "episode-0000",
            state=tmp_path / "custody", owner="testowner", stage="repair_closed",
            run_id="20261011T000000Z", expected_head="a" * 40, release_original=True)
    assert (value.root / "episode-0000").exists() and not value.calls
