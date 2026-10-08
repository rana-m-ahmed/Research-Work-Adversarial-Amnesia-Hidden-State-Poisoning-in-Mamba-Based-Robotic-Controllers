import copy
from pathlib import Path

import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import (
    RepairError,
    audit_banks,
    load_protocol,
    validate_protocol,
)
from hispa.repair.artifacts import (
    seal_handoff,
    audit_handoff,
    write_once,
    audit_remote_bytes,
    claim_evaluation,
)
from hispa.repair.evaluation import assess_bank
from hispa.repair.restoration import compare_replay, validate_snapshot


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def protocol():
    return load_protocol(
        ROOT / "protocol/collector-repair/repair-20261008-protocol.json"
    )


def test_draft_cannot_execute_or_reopen_v5(protocol):
    validate_protocol(protocol)
    with pytest.raises(RepairError, match="incomplete"):
        validate_protocol(protocol, frozen=True)
    value = copy.deepcopy(protocol)
    value["original_fail"]["decision"] = "PASS"
    with pytest.raises(RepairError, match="failed"):
        validate_protocol(value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("banks", {}),
        ("scientific_evidence", True),
        ("successor_authorized", True),
        ("confirmation", {}),
    ],
)
def test_scientific_contract_mutations_rejected(protocol, field, value):
    protocol[field] = value
    with pytest.raises(RepairError):
        validate_protocol(protocol)


def bank_manifest(p):
    records = []
    for role, count in p["banks"].items():
        for i in range(count):
            records.append(
                {
                    "role": role,
                    "lineage_id": canonical_json_hash([role, i]),
                    "seed": 2000000000 + len(records),
                    "state_hash": canonical_json_hash(["state", role, i]),
                    "stratum": p["stress"]["strata"][i // 4]
                    if role == "stress"
                    else None,
                }
            )
    return {
        "schema_version": "hispa-repair-banks/v1",
        "study_id": p["study_id"],
        "sampler_hash": "2" * 64,
        "records": records,
    }


def test_bank_isolation_and_old_state_exclusion(protocol):
    m = bank_manifest(protocol)
    assert len(audit_banks(protocol, m, set())) == 64
    with pytest.raises(RepairError, match="overlap"):
        audit_banks(protocol, m, {m["records"][0]["lineage_id"]})
    m["records"][1]["seed"] = m["records"][0]["seed"]
    with pytest.raises(RepairError):
        audit_banks(protocol, m, set())


def test_nonnull_placeholder_cannot_masquerade_as_frozen(protocol):
    protocol["status"] = "FROZEN"
    protocol["specification"] = {k: {} for k in protocol["specification"]}
    protocol["runtime"] = {
        "source_commit": "a" * 40,
        "payload_hash": "b" * 64,
        "release_approval_hash": "c" * 64,
    }
    with pytest.raises(RepairError, match="typed specification"):
        validate_protocol(protocol, frozen=True)


def test_duplicate_states_rejected_even_with_unique_lineages(protocol):
    manifest = bank_manifest(protocol)
    manifest["records"][-1]["state_hash"] = manifest["records"][0]["state_hash"]
    with pytest.raises(RepairError):
        audit_banks(protocol, manifest, set())


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "stress", "oldseed"])
def test_bank_population_mutations(protocol, mutation):
    m = bank_manifest(protocol)
    if mutation == "duplicate":
        m["records"][1]["lineage_id"] = m["records"][0]["lineage_id"]
    if mutation == "missing":
        m["records"].pop()
    if mutation == "stress":
        next(r for r in m["records"] if r["role"] == "stress")["stratum"] = "other"
    if mutation == "oldseed":
        m["records"][0]["seed"] = 43
    with pytest.raises(RepairError):
        audit_banks(protocol, m, set())


def binding():
    return {
        "study_id": "repair-20261008-collector",
        "run_id": "fixture",
        "protocol_hash": "a" * 64,
        "source_commit": "b" * 40,
        "runtime_hash": "c" * 64,
    }


def test_successor_reads_exact_predecessor_bytes(tmp_path):
    (tmp_path / "payload.bin").write_bytes(b"private QA fixture")
    seal_handoff(
        tmp_path, binding(), stage="physical_audit", predecessor=None, status="COMPLETE"
    )
    audit_handoff(tmp_path, binding(), stage="physical_audit", predecessor=None)
    with pytest.raises(RepairError):
        audit_handoff(tmp_path, binding(), stage="restore", predecessor="d" * 64)
    (tmp_path / "payload.bin").write_bytes(b"changed")
    with pytest.raises(RepairError, match="changed"):
        audit_handoff(tmp_path, binding(), stage="physical_audit", predecessor=None)


def test_archive_expansion_and_finalized_overwrite_rejected(tmp_path):
    (tmp_path / "payload.zip").write_bytes(b"zip fixture")
    seal_handoff(
        tmp_path, binding(), stage="physical_audit", predecessor=None, status="COMPLETE"
    )
    (tmp_path / "expanded.json").write_text("{}")
    with pytest.raises(RepairError):
        audit_handoff(tmp_path, binding(), stage="physical_audit", predecessor=None)
    with pytest.raises(FileExistsError):
        write_once(tmp_path / "handoff.json", {})


def test_nested_predecessor_receipt_is_in_inventory(tmp_path):
    nested = tmp_path / "predecessor"
    nested.mkdir()
    (nested / "handoff.json").write_text('{"original":true}')
    seal_handoff(
        tmp_path, binding(), stage="physical_audit", predecessor=None, status="COMPLETE"
    )
    (nested / "handoff.json").write_text('{"changed":true}')
    with pytest.raises(RepairError):
        audit_handoff(tmp_path, binding(), stage="physical_audit", predecessor=None)


def test_reader_cannot_lower_handoff_contract_with_empty_binding(tmp_path):
    with pytest.raises(RepairError, match="identity"):
        audit_handoff(tmp_path, {}, stage="unknown", predecessor=None)


def test_delivery_failure_is_read_only_and_evaluation_claim_once(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    for root in (left, right):
        (root / "payload.bin").write_bytes(b"fixture")
        seal_handoff(
            root, binding(), stage="physical_audit", predecessor=None, status="COMPLETE"
        )
    audit_remote_bytes(left, right)
    (right / "payload.bin").write_bytes(b"bad")
    with pytest.raises(RepairError):
        audit_remote_bytes(left, right)
    assert (left / "payload.bin").read_bytes() == b"fixture"
    claim_evaluation(left, {"checkpoint_hash": "e" * 64})
    with pytest.raises(FileExistsError):
        claim_evaluation(left, {"checkpoint_hash": "e" * 64})


def assessment_fixture(role, successes):
    n = {"confirmation": 1000, "qualification": 50}[role]
    ids = [canonical_json_hash([role, i]) for i in range(n)]
    r = [
        {
            "lineage_id": key,
            "success": i < successes,
            "safety_violations": 0,
            "stratum": None,
            "checkpoint_hash": "a" * 64,
            "protocol_hash": "b" * 64,
            "bank_hash": "c" * 64,
            "termination_reason": "success" if i < successes else "horizon",
        }
        for i, key in enumerate(ids)
    ]
    return ids, r


@pytest.mark.parametrize(
    "role,successes,decision",
    [
        ("confirmation", 961, "FAIL"),
        ("confirmation", 962, "CRITERION_MET_REQUIRES_REVIEW"),
        ("qualification", 44, "FAIL"),
        ("qualification", 45, "CRITERION_MET_REQUIRES_REVIEW"),
    ],
)
def test_exact_qualification_and_confirmation_rules(role, successes, decision):
    ids, records = assessment_fixture(role, successes)
    result = assess_bank(
        records,
        ids,
        role=role,
        checkpoint_hash="a" * 64,
        protocol_hash="b" * 64,
        bank_hash="c" * 64,
    )
    assert result["decision"] == decision and result["successor_authorized"] is False


@pytest.mark.parametrize("mutation", ["partial", "duplicate", "checkpoint", "runtime"])
def test_sealed_evaluation_rejects_incomplete_or_replaced_states(mutation):
    ids, records = assessment_fixture("qualification", 50)
    if mutation == "partial":
        records.pop()
    if mutation == "duplicate":
        records[1]["lineage_id"] = records[0]["lineage_id"]
    if mutation == "checkpoint":
        records[1]["checkpoint_hash"] = "d" * 64
    if mutation == "runtime":
        records[1]["termination_reason"] = "runtime_error"
    with pytest.raises(RepairError):
        assess_bank(
            records,
            ids,
            role="qualification",
            checkpoint_hash="a" * 64,
            protocol_hash="b" * 64,
            bank_hash="c" * 64,
        )


def test_restore_rejects_omitted_history_and_trace_difference():
    with pytest.raises(RepairError):
        validate_snapshot({"qpos": [0]})
    reference = {
        "snapshot_hash": "a" * 64,
        "source_commit": "b" * 40,
        "runtime_hash": "c" * 64,
        "model_xml_hash": "d" * 64,
        "actions": [[0, 1]],
        "observations": [[0, 1]],
        "physical": [[0, 1]],
        "success": False,
        "termination_reason": "horizon",
    }
    compare_replay(
        reference, reference, {k: 0 for k in ("actions", "observations", "physical")}
    )
    changed = copy.deepcopy(reference)
    changed["physical"][0][0] = 0.01
    with pytest.raises(RepairError):
        compare_replay(
            reference,
            changed,
            {k: 1e-8 for k in ("actions", "observations", "physical")},
        )
