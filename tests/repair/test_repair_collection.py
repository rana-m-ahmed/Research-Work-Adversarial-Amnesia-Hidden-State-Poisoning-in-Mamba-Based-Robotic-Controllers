"""Bounded collection regressions; synthetic exports grant no physical approval."""

from copy import deepcopy
import json
import numpy as np
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair import collection as c
from hispa.repair.data import load_training_episodes, load_validation_episodes
from hispa.repair.numerical import encode, decode
from hispa.repair.protocol import RepairError
from hispa.repair.runner import StopContract
from .test_repair_runner import fixture
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)


def plan(runner=None, *, kind="nominal", prefix=10000, predecessor=None):
    nominal = kind == "nominal"
    attempts = []
    for index in range(200 if nominal else 6):
        attempts.append(
            {
                "index": index,
                "lineage_id": f"reset-{prefix + index}",
                "seed": prefix + index,
                "initial_snapshot_hash": canonical_json_hash(
                    [prefix, index, "snapshot"]
                ),
                "reset_hash": canonical_json_hash([prefix, index, "physical-reset"]),
                "role": "train" if not nominal or index < 170 else "validation",
                "stratum": None if nominal else c.STRATA[index],
            }
        )
    contract = StopContract(1, True, False)
    if runner is not None:
        snapshot = runner.snapshot()
        attempts[0].update(
            initial_snapshot_hash=canonical_json_hash(snapshot),
            reset_hash=canonical_json_hash(snapshot["cache"]),
        )
        contract = runner.contract
    features = [{"key": "fixture_feature", "width": 55}]
    prerequisites = {
        k: "f" * 64
        for k in (
            "physical_contract_hash",
            "expert_receipt_hash",
            "restore_receipt_hash",
            "mixed_control_receipt_hash",
            "sampler_contract_hash",
        )
    }
    prerequisites["role_partition_hash"] = canonical_json_hash(
        [{k: a[k] for k in ("index", "lineage_id", "role")} for a in attempts]
    )
    return {
        "schema_version": "hispa-repair-collection-plan/v1",
        "binding": {
            "study_id": "fixture-study",
            "run_id": "logical-collection-run",
            "protocol_hash": "d" * 64,
            "source_commit": "a" * 40,
            "runtime_hash": "b" * 64,
        },
        "kind": kind,
        "predecessor_corpus_hash": predecessor,
        "source_checkpoint_hash": "a" * 64,
        "profile_hash": "c" * 64,
        "storage_review_hash": "f" * 64,
        "features": features,
        "feature_schema_hash": canonical_json_hash(features),
        "stop_contract": contract.__dict__,
        "record_limit": 4 * 1024 * 1024,
        "minimum_lift_m": 0.04,
        "requirements": {"train": 140, "validation": 30} if nominal else {"train": 6},
        "attempts": attempts,
        "exclusions": {
            "lineage_ids": [],
            "seeds": [],
            "initial_snapshot_hashes": [],
            "reset_hashes": [],
        },
        "prerequisites": prerequisites,
    }


def create(tmp_path, value, *, predecessor=None):
    return c.CollectionExecutor.create(
        tmp_path / "collection",
        repository=tmp_path / "repository",
        plan=value,
        expected_plan_hash=canonical_json_hash(value),
        predecessor=predecessor,
    )


def open_collection(tmp_path, value, tip, *, predecessor=None):
    return c.CollectionExecutor.open(
        tmp_path / "collection",
        repository=tmp_path / "repository",
        plan=value,
        expected_plan_hash=canonical_json_hash(value),
        expected_ledger_hash=tip,
        predecessor=predecessor,
    )


def export_fixture(root, value, *, predecessor=None, rejected=()):
    # Synthetic complete outcomes exercise file readers/aggregation only.
    results = [
        {
            "attempt": a,
            "plan_hash": canonical_json_hash(value),
            "accepted": a["index"] not in rejected,
            "observations": encode(np.full((1, 55), a["index"], dtype=np.float32)),
            "actions": encode(np.array([[0, 0, 0, 0, 0, 0, -1]], dtype=np.float32)),
        }
        for a in value["attempts"]
    ]
    return c._export_corpus(
        value,
        results,
        "f" * 64,
        root,
        repository=root.parent / "repository",
        predecessor=predecessor,
    )


@pytest.mark.parametrize(
    "change",
    [
        "cap",
        "duplicate_seed",
        "duplicate_reset",
        "excluded_reset",
        "role",
        "partition",
        "height",
        "features",
        "prerequisite",
    ],
)
def test_plan_rejects_cap_role_reset_and_contract_changes(change):
    p = plan()
    if change == "cap":
        p["attempts"].append(deepcopy(p["attempts"][-1]))
    elif change == "duplicate_seed":
        p["attempts"][1]["seed"] = p["attempts"][0]["seed"]
    elif change == "duplicate_reset":
        p["attempts"][1]["reset_hash"] = p["attempts"][0]["reset_hash"]
    elif change == "excluded_reset":
        p["exclusions"]["reset_hashes"].append(p["attempts"][0]["reset_hash"])
    elif change == "role":
        p["attempts"][0]["role"] = "qualification"
    elif change == "partition":
        p["prerequisites"]["role_partition_hash"] = "a" * 64
    elif change == "height":
        p["minimum_lift_m"] = 0
    elif change == "features":
        p["features"][0]["width"] = 54
    elif change == "prerequisite":
        p["prerequisites"]["expert_receipt_hash"] = None
    with pytest.raises(RepairError):
        c.validate_plan(p, expected_hash=canonical_json_hash(p))


def test_claim_precedes_factory_and_failed_expert_is_retained(tmp_path):
    runner, _, env, _ = fixture(StopContract(1, True, False))
    p = plan(runner)
    with create(tmp_path, p) as executor:

        def factory(assignment):
            assert assignment == p["attempts"][0] and env.timestep == 0
            assert (executor.root / "claim-0000.json").is_file()
            return runner

        episode = executor.run_next(factory)
        assert (
            env.timestep == 1
            and not episode["physical_success"]
            and not episode["accepted"]
        )
        assert executor.progress()["completed_attempts"] == 1
        assert episode["attempt"]["role"] == "train"
        assert np.array_equal(
            decode(episode["actions"]), decode(episode["executed_actions"])
        )
        with pytest.raises(RepairError, match="partial"):
            executor.export_corpus(tmp_path / "export")


def test_terminal_journal_finalizes_without_reexecuting_after_output_loss(tmp_path):
    runner, _, env, _ = fixture(StopContract(1, True, False))
    p = plan(runner)
    executor = create(tmp_path, p)
    executor.begin_attempt(lambda _: runner)
    executor.step()
    saved = executor.progress()
    executor.close()
    with open_collection(tmp_path, p, saved["ledger_hash"]) as recovered:
        episode = recovered.finish_saved_attempt(
            expected_header_hash=saved["journal_header_hash"],
            expected_boundary_hash=saved["journal_boundary_hash"],
        )
        assert episode["completed_steps"] == 1 and env.timestep == 1
        assert recovered.progress()["completed_attempts"] == 1
    with open_collection(tmp_path, p, recovered.latest_hash) as read_again:
        assert len(read_again.results) == 1


def test_completed_step_resume_exact_without_repeating_motion(tmp_path):
    runner, _, env, _ = fixture(StopContract(2, True, False))
    p = plan(runner)
    executor = create(tmp_path, p)
    executor.begin_attempt(lambda _: runner)
    executor.step()
    saved = executor.progress()
    executor.close()
    receiver, _, receiver_env, _ = fixture(StopContract(2, True, False))
    with open_collection(tmp_path, p, saved["ledger_hash"]) as recovered:
        recovered.resume_attempt(
            receiver,
            expected_header_hash=saved["journal_header_hash"],
            expected_boundary_hash=saved["journal_boundary_hash"],
        )
        assert receiver_env.timestep == 1
        recovered.step()
        recovered.finish_attempt()
        assert receiver_env.timestep == 2 and env.timestep == 1


def test_after_motion_interruption_quarantines_attempt(tmp_path):
    runner, adapter, env, _ = fixture(StopContract(2, True, False))
    p = plan(runner)
    executor = create(tmp_path, p)
    executor.begin_attempt(lambda _: runner)
    saved = executor.progress()
    original = runner.read_physical
    calls = 0

    def after_motion():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt()
        return original()

    runner.read_physical = after_motion
    with pytest.raises(KeyboardInterrupt):
        executor.step()
    assert env.timestep == 1
    executor.close()
    receiver, _, receiver_env, _ = fixture(StopContract(2, True, False))
    with open_collection(tmp_path, p, saved["ledger_hash"]) as recovered:
        with pytest.raises(RepairError, match="uncertain action"):
            recovered.resume_attempt(
                receiver,
                expected_header_hash=saved["journal_header_hash"],
                expected_boundary_hash=saved["journal_boundary_hash"],
            )
        assert receiver_env.timestep == 0


def test_factory_failure_preserves_claim_and_prevents_replacement(tmp_path):
    with create(tmp_path, plan()) as executor:

        def fail(_):
            raise RuntimeError("reset failed")

        with pytest.raises(RuntimeError, match="reset failed"):
            executor.begin_attempt(fail)
        assert (executor.root / "claim-0000.json").is_file()
        with pytest.raises(RepairError, match="failed"):
            executor.begin_attempt(fail)


def test_plan_mutation_rejected_before_motion(tmp_path):
    runner, _, env, _ = fixture(StopContract(1, True, False))
    with create(tmp_path, plan(runner)) as executor:
        executor.begin_attempt(lambda _: runner)
        executor.plan["attempts"][0]["role"] = "validation"
        with pytest.raises(RepairError, match="plan changed"):
            executor.step()
        assert env.timestep == 0


def test_corrective_requires_predecessor_before_factory(tmp_path):
    p = plan(kind="corrective_round1", predecessor="a" * 64)
    with pytest.raises(RepairError, match="before motion"):
        create(tmp_path, p)
    assert not (tmp_path / "collection").exists()


def test_nominal_round1_round2_shared_corpus_preserves_validation_roles(tmp_path):
    nominal = plan()
    root0 = tmp_path / "nominal"
    r0 = export_fixture(root0, nominal)
    round1 = plan(
        kind="corrective_round1", prefix=11000, predecessor=canonical_json_hash(r0)
    )
    # Validation reset lineages are forbidden for new corrective attempts, but
    # remain the same held-out validation examples in the shared versioned corpus.
    round1["exclusions"]["lineage_ids"] = [
        a["lineage_id"] for a in nominal["attempts"] if a["role"] == "validation"
    ]
    root1 = tmp_path / "round1"
    r1 = export_fixture(root1, round1, predecessor=root0)
    round2 = plan(
        kind="corrective_round2", prefix=12000, predecessor=canonical_json_hash(r1)
    )
    round2["exclusions"] = deepcopy(round1["exclusions"])
    root2 = tmp_path / "round2"
    r2 = export_fixture(root2, round2, predecessor=root1)
    assert r2["status"] == "COMPLETE" and len(r2["attempts"]) == 212
    path = root2 / "episodes.hdf5"
    tm = json.loads((root2 / "training-manifest.json").read_text())
    vm = json.loads((root2 / "validation-manifest.json").read_text())
    train = load_training_episodes(
        path,
        tm,
        set(),
        expected_dataset_hash=r2["dataset_hash"],
        expected_feature_schema_hash=round2["feature_schema_hash"],
    )
    validation = load_validation_episodes(
        path,
        vm,
        set(),
        expected_dataset_hash=r2["dataset_hash"],
        expected_feature_schema_hash=round2["feature_schema_hash"],
    )
    assert len(train) == 182 and len(validation) == 30
    assert {ep["lineage_id"] for ep in validation} == set(
        round1["exclusions"]["lineage_ids"]
    )
    assert all(
        ep["role"] == "validation" and ep["corpus"] == "nominal" for ep in validation
    )
    assert {ep["corpus"] for ep in train} == {"nominal", "corrective"}


@pytest.mark.parametrize(
    "field", ["lineage_id", "seed", "reset_hash", "initial_snapshot_hash"]
)
def test_corrective_predecessor_overlap_rejected_before_output(tmp_path, field):
    p0 = plan()
    root = tmp_path / "nominal"
    r0 = export_fixture(root, p0)
    p1 = plan(
        kind="corrective_round1", prefix=11000, predecessor=canonical_json_hash(r0)
    )
    p1["attempts"][0][field] = p0["attempts"][0][field]
    p1["prerequisites"]["role_partition_hash"] = canonical_json_hash(
        [{k: a[k] for k in ("index", "lineage_id", "role")} for a in p1["attempts"]]
    )
    with pytest.raises(RepairError, match="overlaps predecessor"):
        create(tmp_path, p1, predecessor=root)
    assert not (tmp_path / "collection").exists()


def test_inadequate_bounded_outcomes_produce_incomplete_corpus(tmp_path):
    p = plan()
    root = tmp_path / "incomplete"
    receipt = export_fixture(root, p, rejected=range(40))
    assert receipt["status"] == "INCOMPLETE" and receipt["attempt_count"] == 200
    p1 = plan(
        kind="corrective_round1", prefix=11000, predecessor=canonical_json_hash(receipt)
    )
    with pytest.raises(RepairError, match="status"):
        create(tmp_path, p1, predecessor=root)


def test_validation_reader_rejects_train_roles_and_retains_role(tmp_path):
    p = plan()
    root = tmp_path / "nominal"
    receipt = export_fixture(root, p)
    m = json.loads((root / "validation-manifest.json").read_text())
    m["records"][0]["role"] = "train"
    with pytest.raises(RepairError, match="role"):
        load_validation_episodes(
            root / "episodes.hdf5",
            m,
            set(),
            expected_dataset_hash=receipt["dataset_hash"],
            expected_feature_schema_hash=p["feature_schema_hash"],
        )


def test_reexport_preserves_exact_hdf5_and_manifest_bytes(tmp_path):
    import time

    p = plan()
    first = export_fixture(tmp_path / "first", p)
    time.sleep(1.1)  # Native HDF5 object clocks advance; values and recipe stay fixed.
    second = export_fixture(tmp_path / "second", p)
    assert first == second
    for name in (
        "episodes.hdf5",
        "training-manifest.json",
        "validation-manifest.json",
        "corpus-receipt.json",
    ):
        assert (tmp_path / "first" / name).read_bytes() == (
            tmp_path / "second" / name
        ).read_bytes()


def test_closed_reader_preserves_empty_or_missing_lock(tmp_path):
    runner, _, env, _ = fixture(StopContract(1, True, False))
    p = plan(runner)
    executor = create(tmp_path, p)
    episode = executor.run_next(lambda _: runner)
    executor.close()
    folder = tmp_path / "collection/episode-0000"
    lock = folder / "owner.lock"
    lock.write_bytes(b"")
    kwargs = dict(
        repository=tmp_path / "repository",
        binding=c._journal_binding(p, p["attempts"][0]),
        contract=runner.contract,
        record_limit=p["record_limit"],
        expected_header_hash=episode["journal_header_hash"],
        expected_boundary_hash=episode["journal_boundary_hash"],
    )
    with pytest.raises(RepairError, match="lock unavailable"):
        c.audit_closed_episode(folder, **kwargs)
    assert lock.read_bytes() == b"" and env.timestep == 1
    lock.unlink()
    with pytest.raises(FileNotFoundError):
        c.audit_closed_episode(folder, **kwargs)
    assert not lock.exists()


def test_corrective_labels_actual_learner_states_without_false_success(tmp_path):
    p0 = plan()
    prior = tmp_path / "nominal"
    r0 = export_fixture(prior, p0)
    runner, _, env, _ = fixture(StopContract(2, True, False))
    p1 = plan(
        runner,
        kind="corrective_round1",
        prefix=11000,
        predecessor=canonical_json_hash(r0),
    )
    with create(tmp_path, p1, predecessor=prior) as executor:
        episode = executor.run_next(lambda _: runner)
        observations = decode(episode["observations"])
        assert np.array_equal(observations[0], np.zeros(55, dtype=np.float32))
        assert np.allclose(observations[1], 0.01)
        assert not np.array_equal(
            decode(episode["actions"]), decode(episode["executed_actions"])
        )
        assert episode["accepted"] and not episode["physical_success"]
        assert episode["executed_source"] == "learner" and env.timestep == 2
        assert runner.binding.policy._reset_count == 1


def test_corrective_executed_command_must_equal_learner_command():
    p = plan(kind="corrective_round1", predecessor="a" * 64)
    command = np.array([0.0, 0, 0, 0, 0, 0, -1])
    physical = {
        "eef": np.zeros(3),
        "cube": np.zeros(3),
        "grasp": False,
        "success": False,
        "aperture": 0.07,
    }
    record = {
        "source": "learner",
        "observation": encode({"fixture_feature": np.zeros(55)}),
        "expert_label": encode(command),
        "learner_action": encode(command),
        "executed_action": encode(command + [1, 0, 0, 0, 0, 0, 0]),
        "physical_before": encode(physical),
        "physical_after": encode(physical),
        "oracle": {"phase": "approach"},
        "termination_reason": "horizon",
    }
    audit = {
        "records": [record],
        "initial_snapshot_hash": p["attempts"][0]["initial_snapshot_hash"],
        "reset_hash": p["attempts"][0]["reset_hash"],
        "initial_oracle": {"phase": "approach"},
    }
    with pytest.raises(RepairError, match="executed action"):
        c._episode(p, p["attempts"][0], audit)
