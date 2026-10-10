"""Read-only bank assessment from externally authenticated completed journals.

This component grants no bank access or stage authority. Production profile,
private byte custody, sealed-bank reservation and frozen approval are external.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.collection.collector import concatenate_observation
from hispa.repair.artifacts import private_root
from hispa.repair.evaluation import assess_bank
from hispa.repair.journal import MAX_RECORD_BYTES, audit_closed_episode
from hispa.repair.numerical import decode
from hispa.repair.oracle import action, physical
from hispa.repair.protocol import RepairError, audit_banks, digest, validate_protocol
from hispa.repair.record_codec import JSON_CODEC, ZLIB_CODEC
from hispa.repair.runner import StopContract

PLAN_FIELDS = {
    "schema_version",
    "binding",
    "role",
    "bank_hash",
    "checkpoint_hash",
    "model_payload_hash",
    "profile_hash",
    "storage_review_hash",
    "features",
    "feature_schema_hash",
    "stop_contract",
    "record_limit",
    "state_hash_kind",
    "safety_contract",
    "episodes",
}
EPISODE_FIELDS = {"lineage_id", "initial_snapshot_hash", "header_hash", "boundary_hash"}
TRANSITION_FIELDS = {
    "schema_version",
    "completed_steps",
    "previous_transition_hash",
    "stop_contract_hash",
    "source",
    "observation",
    "next_observation",
    "learner_action",
    "expert_label",
    "executed_action",
    "physical_before",
    "physical_after",
    "reward",
    "environment_done",
    "termination_reason",
    "oracle",
}
RECURRENT_FIELDS = {
    "schema_version",
    "model_hash",
    "checkpoint_hash",
    "observation_keys",
    "hidden",
    "cell",
    "device",
    "reset_count",
    "last_raw_action",
}


def validate_assessment_plan(
    plan: dict,
    *,
    expected_hash: str,
    protocol: dict,
    banks: dict,
    forbidden_lineages: set[str],
):
    validate_protocol(protocol)
    version2 = (
        type(plan) is dict
        and plan.get("schema_version") == "hispa-repair-journal-assessment/v2"
    )
    expected_fields = PLAN_FIELDS | ({"record_codec"} if version2 else set())
    if version2 and plan.get("record_codec") != ZLIB_CODEC:
        raise RepairError("version2 plan requires explicit lossless journal codec")
    if (
        type(plan) is not dict
        or set(plan) != expected_fields
        or not digest(expected_hash)
        or canonical_json_hash(plan) != expected_hash
        or plan["schema_version"]
        != (
            "hispa-repair-journal-assessment/v2"
            if version2
            else "hispa-repair-journal-assessment/v1"
        )
    ):
        raise RepairError("assessment plan or externally authenticated hash differs")
    binding = plan["binding"]
    if (
        type(binding) is not dict
        or set(binding)
        != {"study_id", "run_id", "protocol_hash", "source_commit", "runtime_hash"}
        or any(type(v) is not str or not v for v in binding.values())
        or binding["study_id"] != protocol["study_id"]
        or binding["protocol_hash"] != canonical_json_hash(protocol)
        or not digest(binding["source_commit"], 40)
        or not digest(binding["runtime_hash"])
    ):
        raise RepairError("assessment study/source/runtime binding differs")
    if protocol["status"] == "FROZEN" and (
        binding["source_commit"] != protocol["runtime"]["source_commit"]
        or binding["runtime_hash"] != protocol["runtime"]["payload_hash"]
    ):
        raise RepairError("assessment differs from frozen runtime/source")
    if (
        plan["role"] not in protocol["banks"]
        or plan["bank_hash"] != audit_banks(protocol, banks, forbidden_lineages)
        or plan["state_hash_kind"] != "canonical-physics-cache/v1"
        or plan["safety_contract"] != "finite-bounded-arms-categorical-grip/v1"
        or not all(
            digest(plan[k])
            for k in (
                "checkpoint_hash",
                "model_payload_hash",
                "profile_hash",
                "storage_review_hash",
                "feature_schema_hash",
            )
        )
    ):
        raise RepairError("assessment bank/checkpoint/profile/state convention differs")
    features = plan["features"]
    if (
        type(features) is not list
        or not features
        or any(
            type(f) is not dict
            or set(f) != {"key", "width"}
            or type(f["key"]) is not str
            or not f["key"]
            or type(f["width"]) is not int
            or f["width"] <= 0
            for f in features
        )
        or len({f["key"] for f in features}) != len(features)
        or sum(f["width"] for f in features) != 55
        or canonical_json_hash(features) != plan["feature_schema_hash"]
    ):
        raise RepairError("assessment generated feature schema differs")
    stop = plan["stop_contract"]
    if type(stop) is not dict or set(stop) != {
        "horizon",
        "stop_on_success",
        "stop_on_environment_done",
    }:
        raise RepairError("assessment stop contract differs")
    contract = StopContract(**stop)
    if (
        contract.horizon != protocol["training"]["max_episode_steps"]
        or not contract.stop_on_success
        or contract.stop_on_environment_done
    ):
        raise RepairError(
            "assessment requires task-success or explicit horizon termination"
        )
    if (
        type(plan["record_limit"]) is not int
        or not 1024 <= plan["record_limit"] <= MAX_RECORD_BYTES
    ):
        raise RepairError("assessment record budget differs")
    entries = plan["episodes"]
    population = [r for r in banks["records"] if r["role"] == plan["role"]]
    if (
        type(entries) is not list
        or len(entries) != len(population)
        or any(
            type(e) is not dict
            or set(e) != EPISODE_FIELDS
            or not all(digest(v) for v in e.values())
            for e in entries
        )
        or [e["lineage_id"] for e in entries] != [r["lineage_id"] for r in population]
    ):
        raise RepairError("assessment lacks complete ordered registered bank")
    if any(len({e[k] for e in entries}) != len(entries) for k in EPISODE_FIELDS):
        raise RepairError("assessment substituted or repeated episode proof")
    return contract, population


def _recurrent(record, plan, *, initial=None, learner=None):
    keys = [f["key"] for f in plan["features"]]
    if (
        type(record) is not dict
        or set(record) != RECURRENT_FIELDS
        or record["schema_version"] != "hispa-repair-recurrent/v1"
        or record["model_hash"] != plan["model_payload_hash"]
        or record["checkpoint_hash"] != plan["checkpoint_hash"]
        or record["observation_keys"] != keys
        or type(record["device"]) is not str
        or type(record["reset_count"]) is not int
        or record["reset_count"] < 1
    ):
        raise RepairError("assessment recurrent identity differs")
    arrays = [decode(record[k]) for k in ("hidden", "cell")]
    if (
        any(
            type(a) is not np.ndarray
            or a.ndim != 3
            or a.shape[1] != 1
            or a.size == 0
            or a.dtype.kind != "f"
            for a in arrays
        )
        or arrays[0].shape != arrays[1].shape
        or arrays[0].dtype != arrays[1].dtype
    ):
        raise RepairError("assessment recurrent tensor layout differs")
    if initial is None:
        if (
            any(np.any(a != 0) for a in arrays)
            or decode(record["last_raw_action"]) is not None
        ):
            raise RepairError("assessment initial recurrent state was not zero")
    else:
        if any(
            record[k] != initial[k]
            for k in (
                "model_hash",
                "checkpoint_hash",
                "observation_keys",
                "device",
                "reset_count",
            )
        ):
            raise RepairError("assessment reset or changed policy during episode")
        for k, a in zip(("hidden", "cell"), arrays, strict=True):
            b = decode(initial[k])
            if a.shape != b.shape or a.dtype != b.dtype:
                raise RepairError("assessment recurrent layout changed")
        if not np.array_equal(action(decode(record["last_raw_action"])), learner):
            raise RepairError("assessment recurrent last action differs")


def _episode_result(plan, entry, registered, audit, contract):
    records = audit["records"]
    histories = audit["recurrent_records"]
    if (
        audit["initial_snapshot_hash"] != entry["initial_snapshot_hash"]
        or audit["reset_hash"] != registered["state_hash"]
        or not audit["terminal"]
        or not records
        or len(records) != audit["completed_steps"]
        or len(histories) != len(records)
        or len(records) > contract.horizon
    ):
        raise RepairError("assessment episode reset/initial state/completeness differs")
    initial = audit["initial_recurrent"]
    _recurrent(initial, plan)
    source = "expert" if plan["role"] == "expert_smoke" else "learner"
    previous_obs = previous_physical = None
    for i, (record, history) in enumerate(zip(records, histories, strict=True), 1):
        if (
            type(record) is not dict
            or set(record) != TRANSITION_FIELDS
            or record["schema_version"] != "hispa-repair-control-transition/v1"
            or type(record["completed_steps"]) is not int
            or record["completed_steps"] != i
            or record["source"] != source
            or record["stop_contract_hash"] != contract.hash
            or type(record["environment_done"]) is not bool
            or type(record["reward"]) not in (int, float)
            or not np.isfinite(record["reward"])
        ):
            raise RepairError(
                "assessment transition contract or declared control differs"
            )
        obs, next_obs = (
            decode(record["observation"]),
            decode(record["next_observation"]),
        )
        for value in (obs, next_obs):
            if (
                type(value) is not dict
                or not set(initial["observation_keys"]).issubset(value)
                or any(type(a) is not np.ndarray for a in value.values())
                or any(
                    type(value[f["key"]]) is not np.ndarray
                    or value[f["key"]].size != f["width"]
                    for f in plan["features"]
                )
            ):
                raise RepairError("assessment observation layout differs")
            concatenate_observation(value, tuple(initial["observation_keys"]))
        if set(obs) != set(next_obs) or any(
            obs[k].shape != next_obs[k].shape or obs[k].dtype != next_obs[k].dtype
            for k in obs
        ):
            raise RepairError("assessment raw observation schema changed")
        if previous_obs is not None and record["observation"] != previous_obs:
            raise RepairError("assessment observation/action sequence is discontinuous")
        physical(decode(record["physical_before"]))
        after = physical(decode(record["physical_after"]))
        if (
            previous_physical is not None
            and record["physical_before"] != previous_physical
        ):
            raise RepairError("assessment physical sequence is discontinuous")
        learner, expert, executed = [
            action(decode(record[k]))
            for k in ("learner_action", "expert_label", "executed_action")
        ]
        if not np.array_equal(executed, expert if source == "expert" else learner):
            raise RepairError(
                "assessment executed action differs from declared control"
            )
        _recurrent(history, plan, initial=initial, learner=learner)
        reason = (
            "success"
            if after["success"]
            else "horizon"
            if i == contract.horizon
            else None
        )
        if record["termination_reason"] != reason or (
            reason is not None and i != len(records)
        ):
            raise RepairError("assessment terminal task predicate or horizon differs")
        previous_obs, previous_physical = (
            record["next_observation"],
            record["physical_after"],
        )
    if records[-1]["termination_reason"] not in {"success", "horizon"}:
        raise RepairError("assessment episode is not terminal")
    return {
        "lineage_id": entry["lineage_id"],
        "success": after["success"],
        "safety_violations": 0,
        "stratum": registered["stratum"],
        "checkpoint_hash": plan["checkpoint_hash"],
        "protocol_hash": plan["binding"]["protocol_hash"],
        "bank_hash": plan["bank_hash"],
        "termination_reason": records[-1]["termination_reason"],
    }


def audit_journal_assessment(
    root: Path,
    *,
    repository: Path,
    plan: dict,
    expected_plan_hash: str,
    protocol: dict,
    banks: dict,
    forbidden_lineages: set[str],
) -> dict:
    """Derive task counts without invoking a receiver, policy, or simulator."""
    plan, protocol, banks = deepcopy(plan), deepcopy(protocol), deepcopy(banks)
    contract, population = validate_assessment_plan(
        plan,
        expected_hash=expected_plan_hash,
        protocol=protocol,
        banks=banks,
        forbidden_lineages=set(forbidden_lineages),
    )
    root = private_root(Path(root), Path(repository))
    if not root.is_dir() or root.is_symlink():
        raise RepairError("assessment journal root is unsafe")
    expected = {e["lineage_id"] for e in plan["episodes"]}
    if {p.name for p in root.iterdir()} != expected or any(
        p.is_symlink() or not p.is_dir() for p in root.iterdir()
    ):
        raise RepairError("assessment has missing, extra or unsafe journal directories")
    rows = [
        _read_row(
            root / entry["lineage_id"], repository, plan, entry, registered, contract
        )
        for entry, registered in zip(plan["episodes"], population, strict=True)
    ]
    return _receipt(plan, expected_plan_hash, population, rows)


def _read_row(root, repository, plan, entry, registered, contract):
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
        root,
        repository=repository,
        binding=binding,
        contract=contract,
        record_limit=plan["record_limit"],
        record_codec=plan.get("record_codec", JSON_CODEC),
        expected_header_hash=entry["header_hash"],
        expected_boundary_hash=entry["boundary_hash"],
    )
    return _episode_result(plan, entry, registered, audit, contract)


def _receipt(plan, expected_plan_hash, population, rows):
    assessment = assess_bank(
        rows,
        [r["lineage_id"] for r in population],
        role=plan["role"],
        checkpoint_hash=plan["checkpoint_hash"],
        protocol_hash=plan["binding"]["protocol_hash"],
        bank_hash=plan["bank_hash"],
    )
    return {
        "schema_version": "hispa-repair-journal-assessment-receipt/v1",
        "assessment_plan_hash": expected_plan_hash,
        "safety_contract": plan["safety_contract"],
        "bank_hash": plan["bank_hash"],
        "episode_proofs_hash": canonical_json_hash(plan["episodes"]),
        "derived_records_hash": canonical_json_hash(rows),
        "binding": plan["binding"],
        "assessment": assessment,
        "scientific_evidence": False,
        "successor_authorized": False,
    }


def audit_streamed_assessment(
    *,
    repository,
    plan,
    expected_plan_hash,
    protocol,
    banks,
    forbidden_lineages,
    custody_catalog,
    expected_custody_hash,
    provider,
):
    """One closed episode at a time, using an externally authenticated custodian.

    Provider must verify the remote receipt/commit and restore exact bundle bytes
    before yielding. This interface cannot confer that trust on an arbitrary
    callback. It invokes no runner, policy, reset or action; it grants no authority.
    """
    plan, protocol, banks = deepcopy(plan), deepcopy(protocol), deepcopy(banks)
    contract, population = validate_assessment_plan(
        plan,
        expected_hash=expected_plan_hash,
        protocol=protocol,
        banks=banks,
        forbidden_lineages=set(forbidden_lineages),
    )
    catalog = deepcopy(custody_catalog)
    if (
        type(catalog) is not dict
        or set(catalog) != {"schema_version", "assessment_plan_hash", "entries"}
        or catalog["schema_version"] != "hispa-repair-closed-custody-catalog/v1"
        or catalog["assessment_plan_hash"] != expected_plan_hash
        or not digest(expected_custody_hash)
        or canonical_json_hash(catalog) != expected_custody_hash
        or not callable(provider)
    ):
        raise RepairError("externally authenticated streamed custody catalog differs")
    entries = catalog["entries"]
    if type(entries) is not list or len(entries) != len(population):
        raise RepairError("streamed custody lacks complete bank population")
    for entry, custody in zip(plan["episodes"], entries, strict=True):
        if (
            type(custody) is not dict
            or set(custody)
            != {
                "lineage_id",
                "bundle_receipt_hash",
                "remote_receipt_hash",
                "evidence_commit",
            }
            or custody["lineage_id"] != entry["lineage_id"]
            or not digest(custody["bundle_receipt_hash"])
            or not digest(custody["remote_receipt_hash"])
            or not digest(custody["evidence_commit"], 40)
        ):
            raise RepairError("streamed custody lineage/receipt/commit binding differs")
    rows = []
    for entry, registered, custody in zip(
        plan["episodes"], population, entries, strict=True
    ):
        with provider(deepcopy(entry), deepcopy(custody)) as delivery:
            if (
                type(delivery) is not dict
                or set(delivery)
                != {
                    "root",
                    "bundle_receipt_hash",
                    "remote_receipt_hash",
                    "evidence_commit",
                }
                or any(
                    delivery[k] != custody[k]
                    for k in (
                        "bundle_receipt_hash",
                        "remote_receipt_hash",
                        "evidence_commit",
                    )
                )
            ):
                raise RepairError(
                    "streamed provider returned different authenticated custody"
                )
            root = private_root(Path(delivery["root"]), Path(repository))
            rows.append(_read_row(root, repository, plan, entry, registered, contract))
    receipt = _receipt(plan, expected_plan_hash, population, rows)
    receipt["schema_version"] = "hispa-repair-streamed-assessment-receipt/v1"
    receipt["custody_catalog_hash"] = expected_custody_hash
    return receipt
