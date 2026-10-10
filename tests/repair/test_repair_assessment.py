"""Closed mechanical fixtures; no admitted runtime or scientific bank execution."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair import assessment as a
from hispa.repair import runner as r
from hispa.repair.journal import JournalledEpisode, audit_closed_episode
from hispa.repair.numerical import encode
from hispa.repair.protocol import RepairError
from .test_repair_contracts import bank_manifest
from .test_repair_runner import fixture
from hispa.repair import continuation
from hispa.repair.numerical import decode
import torch


@pytest.fixture(scope="module")
def preserved(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("assessment")
    patch = pytest.MonkeyPatch()
    patch.setattr(
        continuation,
        "export_cache",
        lambda tracker, **identity: {
            "qpos": encode(tracker.sim.data._data.qpos),
            "evaluation_seed": encode(tracker.seed),
        },
    )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        protocol = json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "protocol/collector-repair/repair-20261008-protocol.json"
            ).read_text(encoding="utf-8")
        )
        banks = bank_manifest(protocol)
        role = "expert_smoke"
        population = [v for v in banks["records"] if v["role"] == role]
        contract = r.StopContract(400, True, False)
        runners = []
        weights = None
        for i, registered in enumerate(population):
            runner, adapter, env, binding = fixture(contract)
            if weights is None:
                weights = deepcopy(binding.policy.model.state_dict())
            else:
                binding.policy.model.load_state_dict(weights)
            env.sim.data._data.qpos[:] = i / 1000.0
            env.success_after = 1
            # Before ownership, construct the runner on this distinct fixture reset.
            runner = r.EpisodeRunner(
                adapter,
                binding,
                contract,
                read_physical=runner.read_physical,
                check_profile=lambda: None,
            )
            snapshot = runner.snapshot()
            registered["state_hash"] = canonical_json_hash(snapshot["cache"])
            runners.append((runner, snapshot))
        bank_hash = canonical_json_hash(banks)
        first = runners[0][0]
        binding = {
            "study_id": protocol["study_id"],
            "run_id": "fixture-assessment",
            "protocol_hash": canonical_json_hash(protocol),
            "source_commit": first.binding.identity["source_commit"],
            "runtime_hash": first.binding.identity["runtime_hash"],
        }
        features = [{"key": "fixture_feature", "width": 55}]
        plan = {
            "schema_version": "hispa-repair-journal-assessment/v1",
            "binding": binding,
            "role": role,
            "bank_hash": bank_hash,
            "checkpoint_hash": first.binding.policy.checkpoint_hash,
            "model_payload_hash": runners[0][1]["recurrent"]["model_hash"],
            "profile_hash": first.binding.profile_hash,
            "storage_review_hash": "f" * 64,
            "features": features,
            "feature_schema_hash": canonical_json_hash(features),
            "stop_contract": vars(contract),
            "record_limit": 4 * 1024 * 1024,
            "state_hash_kind": "canonical-physics-cache/v1",
            "safety_contract": "finite-bounded-arms-categorical-grip/v1",
            "episodes": [],
        }
        root = tmp_path / "journals"
        root.mkdir()
        for (runner, snapshot), registered in zip(runners, population, strict=True):
            jb = {
                **binding,
                "bank_hash": bank_hash,
                "lineage_id": registered["lineage_id"],
                "role": role,
                "checkpoint_hash": plan["checkpoint_hash"],
                "stop_contract_hash": contract.hash,
                "profile_hash": plan["profile_hash"],
                "storage_review_hash": plan["storage_review_hash"],
            }
            with JournalledEpisode.create(
                root / registered["lineage_id"],
                repository=tmp_path / "repo",
                binding=jb,
                runner=runner,
                record_limit=plan["record_limit"],
            ) as journal:
                journal.step("expert")
                assert journal.latest["terminal"]
                plan["episodes"].append(
                    {
                        "lineage_id": registered["lineage_id"],
                        "initial_snapshot_hash": canonical_json_hash(snapshot),
                        "header_hash": journal.header_hash,
                        "boundary_hash": journal.latest_hash,
                    }
                )
        yield root, tmp_path / "repo", plan, protocol, banks
    finally:
        patch.undo()
        torch.set_num_threads(previous_threads)


def read(preserved, plan=None):
    root, repo, original, protocol, banks = preserved
    plan = original if plan is None else plan
    return a.audit_journal_assessment(
        root,
        repository=repo,
        plan=plan,
        expected_plan_hash=canonical_json_hash(plan),
        protocol=protocol,
        banks=banks,
        forbidden_lineages=set(),
    )


def first_audit(preserved):
    root, repo, plan, protocol, banks = preserved
    entry = plan["episodes"][0]
    registered = next(
        v for v in banks["records"] if v["lineage_id"] == entry["lineage_id"]
    )
    contract = r.StopContract(**plan["stop_contract"])
    binding = {
        **plan["binding"],
        "bank_hash": plan["bank_hash"],
        "lineage_id": entry["lineage_id"],
        "role": plan["role"],
        "checkpoint_hash": plan["checkpoint_hash"],
        "stop_contract_hash": contract.hash,
        "profile_hash": plan["profile_hash"],
        "storage_review_hash": plan["storage_review_hash"],
    }
    audit = audit_closed_episode(
        root / entry["lineage_id"],
        repository=repo,
        binding=binding,
        contract=contract,
        record_limit=plan["record_limit"],
        expected_header_hash=entry["header_hash"],
        expected_boundary_hash=entry["boundary_hash"],
    )
    return (
        deepcopy(plan),
        deepcopy(entry),
        deepcopy(registered),
        deepcopy(audit),
        contract,
    )


def test_full_closed_bank_has_no_receiver_or_policy_access(preserved, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("action attempted")

    monkeypatch.setattr(r.EpisodeRunner, "step", forbidden)
    receipt = read(preserved)
    assert receipt["assessment"]["successes"] == 20
    assert receipt["assessment"]["states"] == 20
    assert receipt["assessment"]["decision"] == "CRITERION_MET_REQUIRES_REVIEW"
    assert receipt["safety_contract"] == "finite-bounded-arms-categorical-grip/v1"
    assert receipt["successor_authorized"] is False


def test_tampered_or_incomplete_bank_cannot_emit_assessment(preserved):
    root, _, plan, _, _ = preserved
    p = root / plan["episodes"][0]["lineage_id"] / "boundary-000001.json"
    original = p.read_bytes()
    p.write_bytes(original.replace(b'"reward": 0.0', b'"reward": 1.0'))
    with pytest.raises(RepairError):
        read(preserved)
    p.write_bytes(original)
    (root / "unexpected").mkdir()
    with pytest.raises(RepairError, match="missing, extra"):
        read(preserved)
    (root / "unexpected").rmdir()


@pytest.mark.parametrize(
    "field,value",
    [
        ("state_hash_kind", "raw-state"),
        ("safety_contract", "physical-safe"),
        ("model_payload_hash", "bad"),
    ],
)
def test_unreviewed_contract_changes_rejected_before_payload(
    preserved, monkeypatch, field, value
):
    plan = deepcopy(preserved[2])
    plan[field] = value

    def forbidden(*args, **kwargs):
        raise AssertionError("journal opened")

    monkeypatch.setattr(a, "audit_closed_episode", forbidden)
    with pytest.raises(RepairError):
        read(preserved, plan)


def test_partial_order_and_shorter_opportunity_rejected(preserved):
    plan = deepcopy(preserved[2])
    plan["episodes"].reverse()
    with pytest.raises(RepairError, match="ordered registered"):
        read(preserved, plan)
    plan = deepcopy(preserved[2])
    plan["stop_contract"]["horizon"] = 10
    with pytest.raises(RepairError, match="termination"):
        read(preserved, plan)


def test_real_closed_episode_observation_superset_is_valid(preserved):
    plan, entry, registered, audit, contract = first_audit(preserved)
    for k in ("observation", "next_observation"):
        value = decode(audit["records"][0][k])
        value["raw_sensor"] = np.ones((2, 3), dtype=np.float64)
        audit["records"][0][k] = encode(value)
    row = a._episode_result(plan, entry, registered, audit, contract)
    assert row["success"] is True
    # Shape/dtype changes in the extra raw sensor are also rejected.
    value = decode(audit["records"][0]["next_observation"])
    value["raw_sensor"] = np.ones(3)
    audit["records"][0]["next_observation"] = encode(value)
    with pytest.raises(RepairError, match="raw observation schema"):
        a._episode_result(plan, entry, registered, audit, contract)


@pytest.mark.parametrize(
    "mutation",
    [
        "initial_hidden",
        "mid_reset",
        "model",
        "expert_override",
        "executed",
        "predicate",
        "state",
    ],
)
def test_derived_result_rejects_contradictory_telemetry(preserved, mutation):
    plan, entry, registered, audit, contract = first_audit(preserved)
    if mutation == "initial_hidden":
        x = decode(audit["initial_recurrent"]["hidden"])
        x.fill(1)
        audit["initial_recurrent"]["hidden"] = encode(x)
    elif mutation == "mid_reset":
        audit["recurrent_records"][0]["reset_count"] += 1
    elif mutation == "model":
        audit["recurrent_records"][0]["model_hash"] = "b" * 64
    elif mutation == "expert_override":
        plan["role"] = "development"
    elif mutation == "executed":
        audit["records"][0]["executed_action"] = encode(np.array([0, 0, 0, 0, 0, 0, 1]))
    elif mutation == "predicate":
        audit["records"][0]["termination_reason"] = "horizon"
    elif mutation == "state":
        registered["state_hash"] = "b" * 64
    with pytest.raises(RepairError):
        a._episode_result(plan, entry, registered, audit, contract)


def test_two_actual_completed_steps_preserve_alignment_and_recurrence(
    preserved, tmp_path
):
    _, repo, plan, _, banks = preserved
    contract = r.StopContract(**plan["stop_contract"])
    runner, _, env, _ = fixture(contract)
    env.success_after = 2
    # This setup change is before journal ownership; use a fresh runner boundary.
    runner = r.EpisodeRunner(
        runner.adapter,
        runner.binding,
        contract,
        read_physical=runner.read_physical,
        check_profile=lambda: None,
    )
    registered = deepcopy(
        next(v for v in banks["records"] if v["role"] == plan["role"])
    )
    snapshot = runner.snapshot()
    registered["state_hash"] = canonical_json_hash(snapshot["cache"])
    binding = {
        **plan["binding"],
        "bank_hash": plan["bank_hash"],
        "lineage_id": registered["lineage_id"],
        "role": plan["role"],
        "checkpoint_hash": plan["checkpoint_hash"],
        "stop_contract_hash": contract.hash,
        "profile_hash": plan["profile_hash"],
        "storage_review_hash": plan["storage_review_hash"],
    }
    with JournalledEpisode.create(
        tmp_path / "two-step",
        repository=repo,
        binding=binding,
        runner=runner,
        record_limit=plan["record_limit"],
    ) as journal:
        journal.step("expert")
        journal.step("expert")
        entry = {
            "lineage_id": registered["lineage_id"],
            "initial_snapshot_hash": canonical_json_hash(snapshot),
            "header_hash": journal.header_hash,
            "boundary_hash": journal.latest_hash,
        }
    audit = audit_closed_episode(
        tmp_path / "two-step",
        repository=repo,
        binding=binding,
        contract=contract,
        record_limit=plan["record_limit"],
        expected_header_hash=entry["header_hash"],
        expected_boundary_hash=entry["boundary_hash"],
    )
    assert (
        a._episode_result(plan, entry, registered, audit, contract)["success"] is True
    )
    for kind in ("observation", "physical", "gripper", "reset"):
        bad = deepcopy(audit)
        if kind == "observation":
            bad["records"][1]["observation"] = bad["records"][0]["observation"]
        if kind == "physical":
            values = decode(bad["records"][1]["physical_before"])
            values["eef"] += 1
            bad["records"][1]["physical_before"] = encode(values)
        if kind == "gripper":
            bad["records"][1]["learner_action"] = encode(np.zeros(7))
        if kind == "reset":
            bad["recurrent_records"][1]["reset_count"] += 1
        with pytest.raises(RepairError):
            a._episode_result(plan, entry, registered, bad, contract)


def test_version2_lossless_fixture_audit_preserves_legacy_source(preserved, tmp_path):
    # Encode copies of mechanical fixtures, never migrate original scientific journals.
    from hispa.repair.record_codec import ZLIB_CODEC, encode_record

    root, repo, original, protocol, banks = preserved
    source_bytes = {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    plan = deepcopy(original)
    plan["schema_version"] = "hispa-repair-journal-assessment/v2"
    plan["record_codec"] = ZLIB_CODEC
    encoded = tmp_path / "encoded"
    for entry in plan["episodes"]:
        directory = encoded / entry["lineage_id"]
        directory.mkdir(parents=True)
        for source in (root / entry["lineage_id"]).iterdir():
            raw = source.read_bytes()
            if source.name == "owner.lock":
                (directory / source.name).write_bytes(raw)
                continue
            record = json.loads(raw)
            if source.name == "header.json":
                record["schema_version"] = "hispa-repair-episode-journal/v2"
                record["record_codec"] = ZLIB_CODEC
                entry["header_hash"] = canonical_json_hash(record)
            (directory / source.name).write_bytes(
                encode_record(record, limit=plan["record_limit"], codec=ZLIB_CODEC)
            )
    receipt = a.audit_journal_assessment(
        encoded,
        repository=repo,
        plan=plan,
        expected_plan_hash=canonical_json_hash(plan),
        protocol=protocol,
        banks=banks,
        forbidden_lineages=set(),
    )
    legacy = read(preserved)
    assert receipt["assessment"] == legacy["assessment"]
    assert receipt["derived_records_hash"] == legacy["derived_records_hash"]
    assert not receipt["scientific_evidence"] and not receipt["successor_authorized"]
    assert {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    } == source_bytes
    plan["record_codec"] = "json-v1"
    with pytest.raises(RepairError, match="explicit lossless"):
        a.validate_assessment_plan(
            plan,
            expected_hash=canonical_json_hash(plan),
            protocol=protocol,
            banks=banks,
            forbidden_lineages=set(),
        )


def test_streamed_assessment_matches_complete_bank_one_episode_at_a_time(preserved):
    from contextlib import contextmanager

    root, repo, plan, protocol, banks = preserved
    ph = canonical_json_hash(plan)
    catalog = {
        "schema_version": "hispa-repair-closed-custody-catalog/v1",
        "assessment_plan_hash": ph,
        "entries": [
            {
                "lineage_id": e["lineage_id"],
                "bundle_receipt_hash": canonical_json_hash([e, "bundle"]),
                "remote_receipt_hash": canonical_json_hash([e, "remote"]),
                "evidence_commit": "a" * 40,
            }
            for e in plan["episodes"]
        ],
    }
    active = []
    visited = []

    @contextmanager
    def provider(entry, custody):
        assert not active
        active.append(entry["lineage_id"])
        visited.append(entry["lineage_id"])
        try:
            yield {
                "root": root / entry["lineage_id"],
                **{k: v for k, v in custody.items() if k != "lineage_id"},
            }
        finally:
            active.pop()

    receipt = a.audit_streamed_assessment(
        repository=repo,
        plan=plan,
        expected_plan_hash=ph,
        protocol=protocol,
        banks=banks,
        forbidden_lineages=set(),
        custody_catalog=catalog,
        expected_custody_hash=canonical_json_hash(catalog),
        provider=provider,
    )
    legacy = read(preserved)
    assert (
        receipt["assessment"] == legacy["assessment"]
        and receipt["derived_records_hash"] == legacy["derived_records_hash"]
    )
    assert visited == [e["lineage_id"] for e in plan["episodes"]] and not active
    assert not receipt["scientific_evidence"] and not receipt["successor_authorized"]
    # Synthetic catalog proofs exercise binding only; this test is not remote custody.


@pytest.mark.parametrize("mutation", ["order", "missing", "commit", "plan", "provider"])
def test_streamed_custody_rejects_mismatch(preserved, mutation):
    from contextlib import contextmanager

    root, repo, plan, protocol, banks = preserved
    ph = canonical_json_hash(plan)
    catalog = {
        "schema_version": "hispa-repair-closed-custody-catalog/v1",
        "assessment_plan_hash": ph,
        "entries": [
            {
                "lineage_id": e["lineage_id"],
                "bundle_receipt_hash": "b" * 64,
                "remote_receipt_hash": "c" * 64,
                "evidence_commit": "a" * 40,
            }
            for e in plan["episodes"]
        ],
    }
    calls = []

    @contextmanager
    def provider(entry, custody):
        calls.append(entry["lineage_id"])
        delivered = {k: v for k, v in custody.items() if k != "lineage_id"}
        delivered["remote_receipt_hash"] = "0" * 64
        yield {"root": root / entry["lineage_id"], **delivered}

    if mutation == "order":
        catalog["entries"].reverse()
    elif mutation == "missing":
        catalog["entries"].pop()
    elif mutation == "commit":
        catalog["entries"][0]["evidence_commit"] = "unresolved"
    elif mutation == "plan":
        catalog["assessment_plan_hash"] = "0" * 64
    with pytest.raises(RepairError):
        a.audit_streamed_assessment(
            repository=repo,
            plan=plan,
            expected_plan_hash=ph,
            protocol=protocol,
            banks=banks,
            forbidden_lineages=set(),
            custody_catalog=catalog,
            expected_custody_hash=canonical_json_hash(catalog),
            provider=provider,
        )
    assert len(calls) == (1 if mutation == "provider" else 0)
