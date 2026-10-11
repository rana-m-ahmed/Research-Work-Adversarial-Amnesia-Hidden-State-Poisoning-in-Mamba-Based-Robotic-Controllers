"""Mechanical transport fixtures only; no admitted retirement or scientific gate."""

from copy import deepcopy
import json
import shutil
import threading

import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair import collection as c
from hispa.repair import collection_reconciliation as r
from hispa.repair.collection_delivery import delivery_plan
from hispa.repair.protocol import RepairError
from hispa.repair.journal_release import JournalRelease
from .test_repair_collection_delivery import (
    delivered_collection as delivered_collection,
    arguments,
)
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)
from .test_repair_reservations import remote as remote, git


def fixture_record(value):
    # Fictional publication checks Git/read/reopen mechanics only. Admission
    # constructor and real destructive release are deliberately not simulated.
    projected = delivery_plan(
        value.plan, 0, value.result, expected_plan_hash=canonical_json_hash(value.plan)
    )
    return dict(
        schema_version=r.SCHEMA,
        binding=deepcopy(value.plan["binding"]),
        collection_plan_hash=canonical_json_hash(value.plan),
        ledger_hash=value.tip,
        retired=[
            dict(
                index=0,
                lineage_id=value.plan["attempts"][0]["lineage_id"],
                episode_hash=value.result["episode_hash"],
                episode_result_hash=value.tip,
                delivery_plan_hash=canonical_json_hash(projected),
                catalog=deepcopy(value.catalog),
                release_result_hash="1" * 64,
                release_intent_hash="2" * 64,
                filesystem_admission_hash="3" * 64,
            )
        ],
        scientific_evidence=False,
        successor_authorized=False,
    )


def publish_fixture(value, record):
    path = value.publisher / r.reconciliation_path(
        value.plan["binding"]["study_id"], canonical_json_hash(value.plan), value.tip
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    git(value.publisher, "add", ".")
    git(
        value.publisher,
        "commit",
        "-m",
        "mechanical reconciliation fixture; no retirement admission",
    )
    git(value.publisher, "push", "origin", "main")
    return path


def witness(value, record):
    return r.CollectionReconciliation(
        repository=value.reader,
        plan=value.plan,
        expected_record_hash=canonical_json_hash(record),
        ledger_hash=value.tip,
        network_git=lambda args: git(value.reader, *args),
    )


def test_reopen_retains_completed_failure_and_selects_next_attempt(
    delivered_collection, tmp_path
):
    value = delivered_collection
    record = fixture_record(value)
    publish_fixture(value, record)
    checked = witness(value, record)
    shutil.move(value.root / "episode-0000", tmp_path / "preserved-original")
    steps = value.env.timestep
    called = []
    with c.CollectionExecutor.open_reconciled(
        value.root,
        repository=value.reader,
        plan=value.plan,
        expected_plan_hash=canonical_json_hash(value.plan),
        expected_ledger_hash=value.tip,
        reconciliation=checked,
    ) as executor:
        assert (
            executor.results == [value.episode] and not executor.results[0]["accepted"]
        )
        assert executor.latest_hash == value.tip

        def stop_before_runner(assignment):
            called.append(assignment["index"])
            raise RuntimeError("mechanical stop before physical access")

        with pytest.raises(RuntimeError, match="mechanical stop"):
            executor.begin_attempt(stop_before_runner)
    assert called == [1] and value.env.timestep == steps and not value.calls
    assert (tmp_path / "preserved-original").is_dir()


@pytest.mark.parametrize(
    "change",
    [
        "hash",
        "tip",
        "row_index",
        "row_bool",
        "row_lineage",
        "catalog",
        "science",
        "successor",
        "extra",
    ],
)
def test_reconciliation_contract_rejects_substitution(delivered_collection, change):
    value = delivered_collection
    record = fixture_record(value)
    if change == "tip":
        record["ledger_hash"] = "e" * 64
    elif change == "row_index":
        record["retired"][0]["index"] = 1
    elif change == "row_bool":
        record["retired"][0]["index"] = False
    elif change == "row_lineage":
        record["retired"][0]["lineage_id"] = "e" * 64
    elif change == "catalog":
        record["retired"][0]["catalog"]["evidence_commit"] = "e" * 64
    elif change == "science":
        record["scientific_evidence"] = True
    elif change == "successor":
        record["successor_authorized"] = True
    elif change == "extra":
        record["approval"] = True
    expected = "e" * 64 if change == "hash" else canonical_json_hash(record)
    with pytest.raises(RepairError):
        r.validate_reconciliation(record, plan=value.plan, expected_hash=expected)
    assert not value.calls


def test_reopen_present_original_rejected_without_private_download(
    delivered_collection,
):
    value = delivered_collection
    record = fixture_record(value)
    publish_fixture(value, record)
    checked = witness(value, record)
    with pytest.raises(RepairError, match="unexpectedly present"):
        c.CollectionExecutor.open_reconciled(
            value.root,
            repository=value.reader,
            plan=value.plan,
            expected_plan_hash=canonical_json_hash(value.plan),
            expected_ledger_hash=value.tip,
            reconciliation=checked,
        )
    assert not value.calls and (value.root / "episode-0000").is_dir()


def test_unadmitted_release_cannot_generate_reconciliation(delivered_collection):
    value = delivered_collection
    with pytest.raises(RepairError, match="authenticated filesystem release admission"):
        r.prepare_reconciliation(
            release=object(), release_states={0: value.root}, **arguments(value)
        )
    assert not value.calls


def test_reconciliation_rejects_republished_changed_blob(delivered_collection):
    value = delivered_collection
    record = fixture_record(value)
    path = publish_fixture(value, record)
    # Even structurally valid changed bytes cannot replace immutable publication.
    record["retired"][0]["release_result_hash"] = "4" * 64
    path.write_text(json.dumps(record))
    git(value.publisher, "add", ".")
    git(value.publisher, "commit", "-m", "negative substituted reconciliation")
    git(value.publisher, "push", "origin", "main")
    with pytest.raises(RepairError, match="changed after publication"):
        witness(value, record)
    assert not value.calls


def test_parent_release_guard_rechecks_durable_result(delivered_collection):
    value = delivered_collection
    capability = object.__new__(JournalRelease)
    result = value.root / "result-0000.json"
    original = result.read_bytes()
    with pytest.raises(RepairError, match="durable ledger changed"):
        with capability._collection_lock(
            value.provider, value.root / "episode-0000"
        ) as guard:
            changed = deepcopy(value.result)
            changed["claim_hash"] = "7" * 64
            result.write_text(json.dumps(changed))
            guard()
    result.write_bytes(original)
    assert (value.root / "episode-0000").is_dir() and not value.calls


def test_prepare_publish_and_readonly_recovery_mechanics(
    delivered_collection, tmp_path
):
    value = delivered_collection
    # Isolated capability fields and fictional release receipts exercise pure
    # supervisor mechanics. No Linux admission or original deletion is claimed.
    git(value.reader, "pull", "--ff-only", "origin", "main")
    head = git(value.reader, "rev-parse", "HEAD")
    capability = object.__new__(JournalRelease)
    capability.owner, capability.active = threading.current_thread(), False
    capability.repository = value.reader.resolve()
    capability.record = deepcopy(value.plan["binding"])
    capability.admission_hash = canonical_json_hash(capability.record)
    capability.git, capability.audited_head = value.provider.git, head
    preserved = tmp_path / "preserved-original"
    shutil.move(value.root / "episode-0000", preserved)
    release_state = tmp_path / "release-proof"
    release_state.mkdir()
    intent = dict(
        schema_version="hispa-repair-journal-release-intent/v1",
        admission_hash=capability.admission_hash,
        collection_delivery_plan_hash=value.provider.plan_hash,
        lineage_id=value.catalog["lineage_id"],
        catalog=value.catalog,
        original=str(value.root / "episode-0000"),
        directory_identity=[1, 2],
        inventory_hash=canonical_json_hash(
            value.public_record["bundle_receipt"]["manifest"]["files"]
        ),
        scientific_evidence=False,
        successor_authorized=False,
    )
    completed = dict(
        decision="ORIGINAL_JOURNAL_RELEASED",
        release_intent_hash=canonical_json_hash(intent),
        original_journal_released=True,
        scientific_evidence=False,
        successor_authorized=False,
    )
    (release_state / "release-intent.json").write_text(json.dumps(intent))
    (release_state / "release-result.json").write_text(json.dumps(completed))
    args = dict(
        release=capability, release_states={0: release_state}, **arguments(value)
    )
    published = r.publish_reconciliation(
        state=tmp_path / "publication", expected_head=head, **args
    )
    assert (
        not published["scientific_evidence"] and not published["successor_authorized"]
    )
    tips = git(value.reader, "rev-list", "FETCH_HEAD")
    recovered = r.publish_reconciliation(
        state=tmp_path / "publication", expected_head=head, **args
    )
    assert (
        recovered == published and git(value.reader, "rev-list", "FETCH_HEAD") == tips
    )
    checked = r.CollectionReconciliation(
        repository=value.reader,
        plan=value.plan,
        expected_record_hash=published["record_hash"],
        ledger_hash=value.tip,
        network_git=lambda args: git(value.reader, *args),
    )
    with c.CollectionExecutor.open_reconciled(
        value.root,
        repository=value.reader,
        plan=value.plan,
        expected_plan_hash=canonical_json_hash(value.plan),
        expected_ledger_hash=value.tip,
        reconciliation=checked,
    ) as executor:
        assert executor.results == [value.episode]
    assert preserved.is_dir() and value.env.timestep == 1
