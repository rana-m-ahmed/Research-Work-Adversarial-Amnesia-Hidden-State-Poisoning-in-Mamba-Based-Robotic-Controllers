"""Durable recovery regressions; fixtures grant no study/bank authority."""

import json
from types import SimpleNamespace
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError
from hispa.repair.runner import StopContract
from hispa.repair import journal as j
from .test_repair_runner import fixture
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)


def binding(runner):
    return {
        "study_id": "fixture-study",
        "run_id": "fixture-attempt",
        "protocol_hash": "a" * 64,
        "source_commit": runner.binding.identity["source_commit"],
        "runtime_hash": runner.binding.identity["runtime_hash"],
        "bank_hash": "d" * 64,
        "lineage_id": "fixture-lineage",
        "role": "diagnostic",
        "checkpoint_hash": runner.binding.policy.checkpoint_hash,
        "stop_contract_hash": runner.contract.hash,
        "profile_hash": runner.binding.profile_hash,
        "storage_review_hash": "f" * 64,
    }


def create(tmp_path, runner):
    return j.JournalledEpisode.create(
        tmp_path / "journal",
        repository=tmp_path / "repository",
        binding=binding(runner),
        runner=runner,
        record_limit=4 * 1024 * 1024,
    )


def resume(tmp_path, runner, header, tip):
    return j.JournalledEpisode.resume(
        tmp_path / "journal",
        repository=tmp_path / "repository",
        binding=binding(runner),
        runner=runner,
        record_limit=4 * 1024 * 1024,
        expected_header_hash=header,
        expected_boundary_hash=tip,
    )


def test_intent_precedes_action_and_boundary_follows(tmp_path):
    runner, adapter, env, _ = fixture()
    with create(tmp_path, runner) as journal:
        original = journal._publish

        def publication(name, value):
            if name == "intent-000001.json":
                assert env.timestep == 0
            if name == "boundary-000001.json":
                assert env.timestep == 1
                assert (tmp_path / "journal/intent-000001.json").exists()
            return original(name, value)

        journal._publish = publication
        record = journal.step("expert")
        assert journal.count == 1 and env.timestep == 1
        persisted = json.loads((tmp_path / "journal/boundary-000001.json").read_text())
        assert canonical_json_hash(persisted["transition"]) == canonical_json_hash(
            record
        )
        assert persisted["transition_hash"] == canonical_json_hash(record)


def test_exact_latest_boundary_resume_without_repeating_action(tmp_path):
    source, _, env, _ = fixture()
    journal = create(tmp_path, source)
    journal.step("expert")
    header, tip = journal.header_hash, journal.latest_hash
    snapshot = source.snapshot()
    journal.close()
    expected = source.step("learner")
    expected_snapshot = source.snapshot()
    target, _, target_env, _ = fixture()
    with resume(tmp_path, target, header, tip) as recovered:
        assert target_env.timestep == 1 and recovered.count == 1
        assert target.snapshot() == snapshot
        actual = recovered.step("learner")
        assert target_env.timestep == 2 and recovered.count == 2
        assert actual == expected and target.snapshot() == expected_snapshot
    assert env.timestep == 2


@pytest.mark.parametrize("failure", ["before", "after"])
def test_unmatched_intent_quarantines_without_repeating(tmp_path, failure):
    runner, adapter, source_env, _ = fixture()
    journal = create(tmp_path, runner)
    header, tip = journal.header_hash, journal.latest_hash
    original = runner.read_physical
    calls = 0

    def interrupted():
        nonlocal calls
        calls += 1
        if calls == (1 if failure == "before" else 2):
            raise KeyboardInterrupt()
        return original()

    runner.read_physical = interrupted
    with pytest.raises(KeyboardInterrupt):
        journal.step("expert")
    assert source_env.timestep == (0 if failure == "before" else 1)
    journal.close()
    fresh, _, env, _ = fixture()
    before = fresh.snapshot()
    with pytest.raises(RepairError, match="uncertain action"):
        resume(tmp_path, fresh, header, tip)
    assert env.timestep == 0 and fresh.snapshot() == before


def test_storage_failure_is_before_intent_and_action(tmp_path, monkeypatch):
    runner, _, env, _ = fixture()
    with create(tmp_path, runner) as journal:
        monkeypatch.setattr(
            j.shutil, "disk_usage", lambda path: SimpleNamespace(free=0)
        )
        with pytest.raises(RepairError, match="insufficient storage"):
            journal.step("expert")
        assert (
            env.timestep == 0 and not (tmp_path / "journal/intent-000001.json").exists()
        )
        assert not journal.failed


def test_finalized_episode_cannot_resume_or_step(tmp_path):
    runner, _, env, _ = fixture(StopContract(1, False, False))
    journal = create(tmp_path, runner)
    journal.step("expert")
    header, tip = journal.header_hash, journal.latest_hash
    with pytest.raises(RepairError, match="finalized"):
        journal.step("expert")
    journal.close()
    fresh, _, target, _ = fixture(StopContract(1, False, False))
    with pytest.raises(RepairError, match="finalized"):
        resume(tmp_path, fresh, header, tip)
    assert env.timestep == 1 and target.timestep == 0


@pytest.mark.parametrize(
    "mutation", ["header", "tip", "extra", "partial", "transition"]
)
def test_changed_or_incomplete_custody_rejected_before_restore(tmp_path, mutation):
    runner, _, _, _ = fixture()
    journal = create(tmp_path, runner)
    journal.step("expert")
    header, tip = journal.header_hash, journal.latest_hash
    journal.close()
    root = tmp_path / "journal"
    if mutation == "header":
        header = "f" * 64
    elif mutation == "tip":
        tip = "f" * 64
    elif mutation == "extra":
        (root / "extra.txt").write_text("unexpected")
    elif mutation == "partial":
        (root / "boundary-000001.json").write_text("{")
    else:
        p = root / "boundary-000001.json"
        v = json.loads(p.read_text())
        v["transition"]["source"] = "learner"
        p.write_text(json.dumps(v))
    fresh, _, env, _ = fixture()
    before = fresh.snapshot()
    with pytest.raises(RepairError):
        resume(tmp_path, fresh, header, tip)
    assert fresh.snapshot() == before and env.timestep == 0


def test_existing_output_never_overwritten(tmp_path):
    runner, _, _, _ = fixture()
    with create(tmp_path, runner):
        fresh, _, _, _ = fixture()
        with pytest.raises(FileExistsError):
            create(tmp_path, fresh)


def test_private_root_cannot_be_repository(tmp_path):
    runner, _, _, _ = fixture()
    with pytest.raises(RepairError, match="outside Git"):
        j.JournalledEpisode.create(
            tmp_path / "repository/output",
            repository=tmp_path / "repository",
            binding=binding(runner),
            runner=runner,
            record_limit=4 * 1024 * 1024,
        )


def test_second_owner_rejected_before_restore(tmp_path):
    runner, _, _, _ = fixture()
    with create(tmp_path, runner) as journal:
        fresh, _, env, _ = fixture()
        before = fresh.snapshot()
        with pytest.raises(RepairError, match="already owned"):
            resume(tmp_path, fresh, journal.header_hash, journal.latest_hash)
        assert fresh.snapshot() == before and env.timestep == 0


def test_boundary_publication_failure_preserves_prior_progress(tmp_path):
    runner, _, env, _ = fixture()
    journal = create(tmp_path, runner)
    journal.step("expert")
    header, tip = journal.header_hash, journal.latest_hash
    original = journal._publish

    def publication(name, value):
        if name == "boundary-000002.json":
            raise OSError("injected disk failure after second action")
        return original(name, value)

    journal._publish = publication
    with pytest.raises(OSError):
        journal.step("learner")
    assert env.timestep == 2 and (tmp_path / "journal/boundary-000001.json").is_file()
    journal.close()
    fresh, _, target, _ = fixture()
    with pytest.raises(RepairError, match="uncertain action"):
        resume(tmp_path, fresh, header, tip)
    assert target.timestep == 0


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a":1,"a":2}')
    with pytest.raises(RepairError, match="duplicate"):
        j._read(path, 1024)


@pytest.mark.parametrize(
    "field", ["source_commit", "runtime_hash", "checkpoint_hash", "profile_hash"]
)
def test_declared_identity_must_match_live_runner(tmp_path, field):
    runner, _, env, _ = fixture()
    declared = binding(runner)
    declared[field] = "f" * (40 if field == "source_commit" else 64)
    with pytest.raises(RepairError, match="differs from live runner"):
        j.JournalledEpisode.create(
            tmp_path / "journal",
            repository=tmp_path / "repository",
            binding=declared,
            runner=runner,
            record_limit=4 * 1024 * 1024,
        )
    assert env.timestep == 0 and not (tmp_path / "journal").exists()


def test_previous_boundary_change_stops_before_new_action(tmp_path):
    runner, _, env, _ = fixture()
    with create(tmp_path, runner) as journal:
        journal.step("expert")
        path = tmp_path / "journal/boundary-000000.json"
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(RepairError, match="metadata changed"):
            journal.step("learner")
        assert env.timestep == 1 and journal.failed


def test_budget_that_only_fits_initial_state_rejected_before_action(tmp_path):
    runner, _, env, _ = fixture()
    size = len(json.dumps(runner.snapshot()).encode())
    with pytest.raises(RepairError, match="continuation growth"):
        j.JournalledEpisode.create(
            tmp_path / "journal",
            repository=tmp_path / "repository",
            binding=binding(runner),
            runner=runner,
            record_limit=size + 2048,
        )
    assert env.timestep == 0 and not (tmp_path / "journal/intent-000001.json").exists()


def test_full_chain_verified_before_custody(tmp_path):
    runner, _, _, _ = fixture()
    with create(tmp_path, runner) as journal:
        journal.step("expert")
        report = journal.verify()
        assert (
            report["completed_steps"] == 1
            and report["boundary_hash"] == journal.latest_hash
        )
        assert report["successor_authorized"] is False


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_interrupted_custody_audit_poisons_owner(tmp_path, error):
    runner, _, env, _ = fixture()
    with create(tmp_path, runner) as journal:
        journal.step("expert")

        def failed_audit(expected):
            raise error("injected custody audit interruption")

        journal._audit = failed_audit
        with pytest.raises(error):
            journal.verify()
        assert journal.failed and runner.phase == "POISONED" and env.timestep == 1
        with pytest.raises(RepairError):
            journal.step("learner")
