"""Mutation tests for the v4 genuine same-runtime Route B re-pilot."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from hispa.artifacts.repilot import RePilotArtifactError, atomic_text_write, create_run_directory
from hispa.artifacts.git_push import EvidencePushError, validate_evidence_paths
from hispa.collection.acceptance import accepted_attempts, collection_decision
from hispa.collection.audit import (
    CollectionAuditError,
    QUALIFICATION_REQUIRED,
    _qualification_rows,
    _require_exact_files,
    _validate_qualification_states,
)
from hispa.collection.attempt_ledger import (
    GENESIS_HASH,
    AttemptLedger,
    AttemptLedgerError,
    AttemptRecord,
    validate_chain,
)
from hispa.collection.collector import (
    COLLECTOR_BUNDLE_FILENAMES,
    CollectorError,
    resolve_collector_bundle,
    validate_collector_frozen_config,
    validate_collector_action,
    validate_collector_training_provenance,
)
from hispa.collection.collector_qualification import CollectorQualificationError, qualify_collector
from hispa.collection.trajectory_writer import Trajectory, TrajectoryContractError, validate_trajectory
from hispa.data.phase1 import training_normalization
from hispa.data.route_b import acquire_raw_corpus
from hispa.evaluation.phase2 import Phase2EvaluationError, assert_validation_only
from hispa.governance.repilot import (
    RePilotAuthorizationState,
    RePilotGovernanceError,
    role_seeds,
    validate_protocol_lock,
    validate_seed_namespaces,
)
from hispa.training.reference import ReferencePolicyError, apply_audited_overrides, select_checkpoint
from hispa.training.repilot_reference import RePilotReferenceError, create_training_view
from hispa.training.bootstrap_collector import (
    BootstrapCollectorTrainingError,
    _stable_bootstrap_split,
    audit_bootstrap_collector,
)
from hispa.cli.phase1 import _route
from hispa.cli.result import CLIResultError, RESULT_PREFIX, emit_cli_result, parse_cli_result

ROOT = Path(__file__).resolve().parents[2]
HASH = "1" * 64


def _record(index: int, previous: str, *, success: bool = True, accepted: bool = True,
            seed: int | None = None, trajectory_id: str | None = None) -> AttemptRecord:
    trajectory = trajectory_id if trajectory_id is not None else f"sr_pg_lift_{index:04d}"
    return AttemptRecord.build(
        sequence=index,
        attempt_id=f"attempt_{index:04d}",
        attempt_index=index,
        collection_seed=index + 100 if seed is None else seed,
        initial_state_identity=HASH,
        collector_checkpoint_hash=HASH,
        runtime_hash=HASH,
        controller_hash=HASH,
        xml_hashes={"model": HASH},
        start_timestamp_utc="2026-01-01T00:00:00+00:00",
        end_timestamp_utc="2026-01-01T00:00:01+00:00",
        trajectory_id=trajectory,
        trajectory_length=2,
        success=success,
        success_detector_version=HASH,
        termination_reason="success" if success else "horizon",
        integrity_decision="PASS",
        acceptance_decision="ACCEPTED" if accepted else "REJECTED",
        exclusion_reason=None if accepted else "runtime_success_false",
        output_artifact_paths=[f"attempt_{index:04d}.hdf5"],
        output_artifact_hashes={f"attempt_{index:04d}.hdf5": HASH},
        previous_record_hash=previous,
    )


def _trajectory() -> Trajectory:
    states = np.zeros((3, 32), dtype=np.float64)
    actions = np.zeros((2, 7), dtype=np.float64)
    keys = ("a", "b")
    raw = {"a": np.zeros((3, 30)), "b": np.ones((3, 25))}
    return Trajectory(
        trajectory_id="sr_pg_lift_0000", attempt_id="attempt_0000", initial_state=states[0],
        states=states, actions=actions, next_states=states[1:], raw_observations=raw,
        derived_observations=np.concatenate([raw[key] for key in keys], axis=1), observation_keys=keys,
        success=True, success_label_derivation="runtime", runtime_hash=HASH, controller_hash=HASH,
        model_xml="<mujoco/>", model_xml_hash=__import__("hashlib").sha256(b"<mujoco/>").hexdigest(),
        control_frequency_hz=20, metadata={"synthetic_fixture": True, "scientific_evidence": False},
    )


def _locked_tree(tmp_path: Path) -> Path:
    for relative in ("protocol/v4.0", "config/route_b"):
        shutil.copytree(ROOT / relative, tmp_path / relative)
    return tmp_path


def test_protocol_lock_and_seed_namespaces_validate() -> None:
    assert validate_protocol_lock(ROOT)["status"] == "IMPLEMENTATION_LOCKED"
    manifest = json.loads((ROOT / "config/route_b/seed_namespace_manifest.json").read_text())
    generated = validate_seed_namespaces(manifest)
    assert len(generated["collection_attempts"]) == 250
    assert generated["scientific_model_training"] == (17, 29, 43)


def test_new_policy_generated_dataset_retains_route_b_identity() -> None:
    route, explanation = _route({"root_attributes": {"dataset_name": "SR-PG-Lift-200"}})
    assert route == "Route B — Same-runtime dataset"
    assert "generated by policy execution" in explanation


@pytest.mark.parametrize("relative", [
    "config/route_b/runtime_lock.json",
    "config/route_b/controller_lock.json",
    "config/route_b/reference_lock.json",
    "protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md",
])
def test_locked_input_mutation_is_detected(tmp_path: Path, relative: str) -> None:
    root = _locked_tree(tmp_path)
    with (root / relative).open("a", encoding="utf-8") as handle:
        handle.write("\nmutation")
    with pytest.raises(RePilotGovernanceError, match="hash mismatch"):
        validate_protocol_lock(root)


def test_seed_list_hash_mutation_is_detected() -> None:
    manifest = json.loads((ROOT / "config/route_b/seed_namespace_manifest.json").read_text())
    manifest["roles"]["scientific_model_training"]["locked_values"] = [17, 29, 44]
    with pytest.raises(RePilotGovernanceError, match="seed list changed"):
        role_seeds(manifest, "scientific_model_training")


def test_authorization_blocks_test_and_training_before_gates() -> None:
    state = RePilotAuthorizationState.from_file(ROOT / "config/route_b/authorization_state.json")
    with pytest.raises(RePilotGovernanceError, match="unauthorized"):
        state.require("training")
    with pytest.raises(RePilotGovernanceError, match="unauthorized"):
        state.require("test")
    after_g0 = state.transition("collector_qualification_pass").transition("collection_pass").transition(
        "phase1_pass").transition("parity_pass").transition("g0_audit_pass")
    assert after_g0.g1_authorized and not after_g0.training_authorized


def test_duplicate_attempt_seed_is_detected() -> None:
    first = _record(0, GENESIS_HASH)
    second = _record(1, first.record_hash, seed=first.collection_seed)
    with pytest.raises(AttemptLedgerError, match="duplicate"):
        validate_chain((first, second))


def test_duplicate_trajectory_id_is_detected() -> None:
    first = _record(0, GENESIS_HASH)
    second = _record(1, first.record_hash, trajectory_id=first.trajectory_id)
    with pytest.raises(AttemptLedgerError, match="trajectory"):
        validate_chain((first, second))


def test_deleted_or_missing_attempt_record_is_detected() -> None:
    first = _record(0, GENESIS_HASH)
    second = _record(1, first.record_hash)
    third = _record(2, second.record_hash)
    with pytest.raises(AttemptLedgerError, match="gap, deletion"):
        validate_chain((first, third))


def test_deleted_failed_attempt_is_detected() -> None:
    failed = _record(0, GENESIS_HASH, success=False, accepted=False)
    accepted = _record(1, failed.record_hash)
    with pytest.raises(AttemptLedgerError, match="gap, deletion"):
        validate_chain((accepted,))


def test_post_hoc_acceptance_mutation_is_detected() -> None:
    first = _record(0, GENESIS_HASH, accepted=False, success=False)
    second = _record(1, first.record_hash, accepted=True)
    mutated = replace(first, success=True, acceptance_decision="ACCEPTED", exclusion_reason=None)
    with pytest.raises(AttemptLedgerError, match="hash mismatch"):
        accepted_attempts((mutated, second), target=1)


def test_attempt_cap_mutation_is_detected() -> None:
    first = _record(0, GENESIS_HASH)
    second = _record(1, first.record_hash)
    with pytest.raises(AttemptLedgerError, match="exceeds"):
        validate_chain((first, second), maximum_attempts=1)


def test_incomplete_collection_is_invalid_not_zero_filled() -> None:
    first = _record(0, GENESIS_HASH)
    result = collection_decision((first,), maximum_attempts=250, target=200)
    assert result["decision"] == "INVALID"
    assert result["accepted_count"] == 1


def test_append_only_ledger_rejects_noncontiguous_append(tmp_path: Path) -> None:
    ledger = AttemptLedger(tmp_path / "ledger.csv")
    ledger.append(_record(0, GENESIS_HASH))
    with pytest.raises(AttemptLedgerError, match="contiguous"):
        ledger.append(_record(2, HASH))


def test_nonfinite_state_or_observation_is_detected() -> None:
    trajectory = _trajectory()
    states = trajectory.states.copy()
    states[1, 0] = np.nan
    with pytest.raises(TrajectoryContractError, match="non-finite"):
        validate_trajectory(replace(trajectory, states=states, next_states=states[1:]))


def test_state_action_alignment_mutation_is_detected() -> None:
    trajectory = _trajectory()
    with pytest.raises(TrajectoryContractError, match=r"len\(states\)"):
        validate_trajectory(replace(trajectory, next_states=trajectory.next_states[:1]))


def test_observation_reordering_is_detected() -> None:
    trajectory = _trajectory()
    with pytest.raises(TrajectoryContractError, match="canonical policy loader"):
        validate_trajectory(replace(trajectory, observation_keys=("b", "a")),
                            expected_observation_keys=("a", "b"))


def test_changed_xml_is_detected() -> None:
    trajectory = _trajectory()
    with pytest.raises(TrajectoryContractError, match="XML hash"):
        validate_trajectory(replace(trajectory, model_xml="<mujoco changed='true'/>") )


def test_changed_success_detector_is_detected_by_record_hash() -> None:
    record = _record(0, GENESIS_HASH)
    with pytest.raises(AttemptLedgerError, match="hash mismatch"):
        validate_chain((replace(record, success_detector_version="2" * 64),))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_collector_action_is_detected(value: float) -> None:
    action = np.ones(7)
    action[0] = value
    with pytest.raises(CollectorError, match="finite"):
        validate_collector_action(action)


def test_hidden_arm_clipping_is_prohibited() -> None:
    action = np.ones(7)
    action[0] = 1.01
    with pytest.raises(CollectorError, match="clipping is prohibited"):
        validate_collector_action(action)


def test_missing_collector_gate_field_is_not_defaulted() -> None:
    lock = json.loads((ROOT / "config/route_b/collector_lock.json").read_text())
    rows = [{"state_index": i, "state_hash": HASH, "xml_hash": HASH, "repetition": repetition,
             "success": True, "numerical_failure": False, "invalid_action": False,
             "hidden_clipping_events": 0} for repetition in range(2) for i in range(50)]
    del rows[0]["hidden_clipping_events"]
    with pytest.raises(CollectorQualificationError, match="schema changed"):
        qualify_collector(rows, lock)


def test_collector_gate_rejects_nonboolean_and_changed_state_identity() -> None:
    lock = json.loads((ROOT / "config/route_b/collector_lock.json").read_text())
    rows = [{"state_index": index, "state_hash": HASH, "xml_hash": HASH, "repetition": repetition,
             "success": True, "numerical_failure": False, "invalid_action": False,
             "hidden_clipping_events": 0} for repetition in range(2) for index in range(50)]
    rows[0]["success"] = "true"
    with pytest.raises(CollectorQualificationError, match="types or hashes"):
        qualify_collector(rows, lock)
    rows[0]["success"] = True
    rows[50]["state_hash"] = "2" * 64
    with pytest.raises(CollectorQualificationError, match="identity changed"):
        qualify_collector(rows, lock)


def _write_collector_bundle(directory: Path) -> Path:
    directory.mkdir(parents=True)
    for name in COLLECTOR_BUNDLE_FILENAMES:
        (directory / name).write_bytes(name.encode())
    return directory


def test_collector_bundle_resolver_supports_nested_kaggle_dataset_layout(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    expected = _write_collector_bundle(input_root / "datasets" / "owner" / "hispa-route-b-bootstrap-collector")
    resolved = resolve_collector_bundle(input_root, preferred=input_root / "legacy-short-path")
    assert resolved == expected.resolve()


def test_collector_bundle_resolver_supports_working_session_fallback(tmp_path: Path) -> None:
    working = _write_collector_bundle(tmp_path / "working" / "hispa-route-b-bootstrap-collector")
    assert resolve_collector_bundle(tmp_path / "missing-input", working_fallback=working) == working.resolve()


def test_collector_bundle_resolver_rejects_extra_and_ambiguous_bundles(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    first = _write_collector_bundle(input_root / "datasets" / "owner-a" / "bundle")
    (first / "unexpected.zip").write_bytes(b"extra")
    with pytest.raises(CollectorError, match="no exact collector bundle"):
        resolve_collector_bundle(input_root)
    _write_collector_bundle(input_root / "datasets" / "owner-b" / "bundle")
    _write_collector_bundle(input_root / "models" / "owner-c" / "bundle")
    with pytest.raises(CollectorError, match="multiple exact collector bundles"):
        resolve_collector_bundle(input_root)


def test_qualification_csv_rejects_ambiguous_boolean(tmp_path: Path) -> None:
    path = tmp_path / "qualification.csv"
    path.write_text(
        "state_index,state_hash,xml_hash,repetition,success,numerical_failure,invalid_action,hidden_clipping_events\n"
        f"0,{HASH},{HASH},0,yes,false,false,0\n",
        encoding="utf-8",
    )
    with pytest.raises(CollectionAuditError, match="invalid boolean"):
        _qualification_rows(path)


def test_private_qualification_state_and_xml_hashes_are_recomputed() -> None:
    state = np.asarray([1.0, 2.0], dtype=np.float64)
    state_hash = sha256(state.tobytes()).hexdigest()
    xml = "<mujoco/>"
    xml_hash = sha256(xml.encode()).hexdigest()
    public = [{"state_index": 0, "seed": 7, "state_hash": state_hash, "xml_hash": xml_hash}]
    private = [{"index": 0, "seed": 7, "state": state.tolist(), "model_xml": xml,
                "state_hash": state_hash, "xml_hash": xml_hash}]
    rows = [{"state_index": 0, "state_hash": state_hash, "xml_hash": xml_hash, "repetition": 0,
             "success": True, "numerical_failure": False, "invalid_action": False,
             "hidden_clipping_events": 0}]
    _validate_qualification_states(public, private, rows, (7,), 2)
    private[0]["state_hash"] = "3" * 64
    with pytest.raises(CollectionAuditError, match="does not recompute"):
        _validate_qualification_states(public, private, rows, (7,), 2)


def test_qualification_artifact_contract_retains_runtime_and_rejects_directories(tmp_path: Path) -> None:
    assert {"runtime_attestation.json", "controller_attestation.json"}.issubset(QUALIFICATION_REQUIRED)
    (tmp_path / "artifact_hashes.sha256").write_text("", encoding="utf-8")
    (tmp_path / "unexpected-directory").mkdir()
    with pytest.raises(CollectionAuditError, match="file set mismatch"):
        _require_exact_files(tmp_path, {"artifact_hashes.sha256"})


def test_collector_training_provenance_mutation_is_detected(tmp_path: Path) -> None:
    import hashlib
    checkpoint = tmp_path / "collector.pth"
    checkpoint.write_bytes(b"checkpoint")
    frozen_config = tmp_path / "frozen_bc_rnn_config.json"
    training_log = tmp_path / "collector_training.log"
    frozen_config.write_text(json.dumps({"algo_name": "bc", "algo": {"rnn": {"enabled": True, "horizon": 10}, "gmm": {"enabled": True}}, "train": {"seed": role_seeds(json.loads((ROOT / "config/route_b/seed_namespace_manifest.json").read_text()), "collector_training")[0], "seq_length": 10, "hdf5_filter_key": "train", "hdf5_validation_filter_key": "valid"}, "observation": {"modalities": {"obs": {"low_dim": ["a"]}}}}))
    training_log.write_text('HISPA_COLLECTOR_SELECTION={"checkpoint_candidates":[{"checkpoint":"x","epoch":10,"trajectory_validation_loss":0.1}],"selection":{"checkpoint":"x","epoch":10,"trajectory_validation_loss":0.1},"selection_policy":"earliest_minimum_complete_trajectory_validation_loss"}\n')
    collector_lock = json.loads((ROOT / "config/route_b/collector_lock.json").read_text())
    seeds = json.loads((ROOT / "config/route_b/seed_namespace_manifest.json").read_text())
    payload = {
        "schema_version": collector_lock["training_provenance_schema"],
        "algorithm": collector_lock["family"],
        "training_dataset_sha256": collector_lock["legacy_training_dataset_sha256"],
        "training_seed": role_seeds(seeds, "collector_training")[0],
        "robomimic_commit": "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9",
        "checkpoint_selection": collector_lock["checkpoint_selection"],
        "selected_epoch": 10,
        "selected_trajectory_validation_loss": 0.1,
        "checkpoint_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
        "frozen_config_sha256": hashlib.sha256(frozen_config.read_bytes()).hexdigest(),
        "training_log_sha256": hashlib.sha256(training_log.read_bytes()).hexdigest(),
        "producer_command": "python train.py",
        "created_utc": "2026-01-01T00:00:00Z",
        "synthetic_fixture": False,
        "scientific_evidence": False,
    }
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(payload))
    assert validate_collector_training_provenance(path, checkpoint, collector_lock, seeds)["selected_epoch"] == 10
    payload["checkpoint_selection"] = "best_rollout_success"
    path.write_text(json.dumps(payload))
    with pytest.raises(CollectorError, match="prospective lock"):
        validate_collector_training_provenance(path, checkpoint, collector_lock, seeds)


def test_collector_training_provenance_requires_retained_hash_targets(tmp_path: Path) -> None:
    checkpoint = tmp_path / "collector.pth"
    checkpoint.write_bytes(b"checkpoint")
    collector_lock = json.loads((ROOT / "config/route_b/collector_lock.json").read_text())
    seeds = json.loads((ROOT / "config/route_b/seed_namespace_manifest.json").read_text())
    payload = {
        "schema_version": collector_lock["training_provenance_schema"], "algorithm": collector_lock["family"],
        "training_dataset_sha256": collector_lock["legacy_training_dataset_sha256"],
        "training_seed": role_seeds(seeds, "collector_training")[0],
        "robomimic_commit": "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9",
        "checkpoint_selection": collector_lock["checkpoint_selection"], "selected_epoch": 1,
        "selected_trajectory_validation_loss": 0.1,
        "checkpoint_sha256": __import__("hashlib").sha256(b"checkpoint").hexdigest(),
        "frozen_config_sha256": HASH, "training_log_sha256": HASH,
        "producer_command": "python train.py", "created_utc": "2026-01-01T00:00:00Z",
        "synthetic_fixture": False, "scientific_evidence": False,
    }
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(CollectorError, match="does not validate"):
        validate_collector_training_provenance(path, checkpoint, collector_lock, seeds)


def test_collector_frozen_config_requires_upstream_bc_with_rnn_enabled() -> None:
    with pytest.raises(CollectorError, match="BC-RNN"):
        validate_collector_frozen_config({
            "algo_name": "bc", "algo": {"rnn": {"enabled": False}},
            "train": {"seed": 1, "hdf5_filter_key": "train", "hdf5_validation_filter_key": "valid"},
            "observation": {"modalities": {"obs": {"low_dim": ["a"]}}},
        }, 1)


def test_collector_frozen_config_requires_upstream_rnn_gmm_sequence_contract() -> None:
    valid = {
        "algo_name": "bc",
        "algo": {"rnn": {"enabled": True, "horizon": 10}, "gmm": {"enabled": True}},
        "train": {"seed": 1, "seq_length": 10, "hdf5_filter_key": "train",
                  "hdf5_validation_filter_key": "valid"},
        "observation": {"modalities": {"obs": {"low_dim": ["a"]}}},
    }
    validate_collector_frozen_config(valid, 1)
    for mutation in (
        {"algo": {"rnn": {"enabled": True, "horizon": 9}, "gmm": {"enabled": True}}},
        {"algo": {"rnn": {"enabled": True, "horizon": 10}, "gmm": {"enabled": False}}},
        {"train": {**valid["train"], "seq_length": 9}},
    ):
        changed = json.loads(json.dumps(valid))
        changed.update(mutation)
        with pytest.raises(CollectorError, match="BC-RNN"):
            validate_collector_frozen_config(changed, 1)


def test_cli_result_parser_handles_noisy_legacy_output() -> None:
    noisy = "progress 1/1\nrobomimic info\n{\"decision\": \"PASS\", \"scientific_evidence\": false}\n"
    assert parse_cli_result(noisy) == {"decision": "PASS", "scientific_evidence": False}


def test_cli_result_framing_round_trip(capsys: pytest.CaptureFixture[str]) -> None:
    emit_cli_result({"decision": "PASS", "value": 7})
    output = capsys.readouterr().out
    assert output.startswith(RESULT_PREFIX)
    assert parse_cli_result("unrelated output\n" + output) == {"decision": "PASS", "value": 7}


@pytest.mark.parametrize("output", [
    "progress only\n",
    RESULT_PREFIX + '{"decision":"PASS"}\n' + RESULT_PREFIX + '{"decision":"FAIL"}\n',
    RESULT_PREFIX + "not-json\n",
])
def test_cli_result_parser_fails_closed(output: str) -> None:
    with pytest.raises(CLIResultError):
        parse_cli_result(output)


def test_bootstrap_split_is_stable_complete_and_rejects_wrong_inventory() -> None:
    identifiers = tuple(f"demo_{index}" for index in range(200))
    first = _stable_bootstrap_split(identifiers, 123)
    assert first == _stable_bootstrap_split(tuple(reversed(identifiers)), 123)
    assert len(first["train"]) == 170 and len(first["validation"]) == 30
    assert not set(first["train"]).intersection(first["validation"])
    with pytest.raises(BootstrapCollectorTrainingError, match="200-trajectory"):
        _stable_bootstrap_split(identifiers[:-1], 123)


def test_bootstrap_bundle_recovery_rejects_incomplete_output(tmp_path: Path) -> None:
    (tmp_path / "collector_policy.pth").write_bytes(b"incomplete")
    with pytest.raises(BootstrapCollectorTrainingError, match="bundle file set differs"):
        audit_bootstrap_collector(tmp_path)


def test_bootstrap_bundle_recovery_rejects_extra_directory(tmp_path: Path) -> None:
    for name in ("collector_policy.pth", "collector_training_provenance.json",
                 "frozen_bc_rnn_config.json", "collector_training.log"):
        (tmp_path / name).write_bytes(b"placeholder")
    (tmp_path / "hidden-extra").mkdir()
    with pytest.raises(BootstrapCollectorTrainingError, match="bundle file set differs"):
        audit_bootstrap_collector(tmp_path)


def test_locked_source_acquisition_uses_explicit_path_without_environment_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    locked = tmp_path / "locked.hdf5"
    locked.write_bytes(b"locked-raw-corpus")
    wrong = tmp_path / "wrong.hdf5"
    wrong.write_bytes(b"wrong")
    monkeypatch.setenv("UNTRUSTED_RAW_PATH", str(wrong))
    config = {
        "path_env": "UNTRUSTED_RAW_PATH", "file_size": locked.stat().st_size,
        "sha256": sha256(locked.read_bytes()).hexdigest(), "url": "https://invalid.example/raw.hdf5",
    }
    assert acquire_raw_corpus(config, tmp_path / "cache", supplied_path=locked, use_path_env=False) == locked.resolve()


def test_rollout_based_checkpoint_selection_is_rejected() -> None:
    with pytest.raises(ReferencePolicyError, match="rollout"):
        select_checkpoint([{"epoch": 1, "trajectory_validation_loss": 0.1,
                            "checkpoint": "x", "rollout_success": 1.0}])


def test_undeclared_reference_override_is_rejected() -> None:
    with pytest.raises(ReferencePolicyError, match="undeclared"):
        apply_audited_overrides({"train": {"seed": 1}}, {"train.batch_size": 999}, ["train.seed"])


def test_training_view_rejects_validation_test_overlap(tmp_path: Path) -> None:
    split = {"splits": {"train": [f"t{i}" for i in range(140)],
                        "validation": [f"v{i}" for i in range(30)],
                        "test_locked": ["v0", *[f"x{i}" for i in range(29)]]}}
    with pytest.raises(RePilotReferenceError, match="overlaps"):
        create_training_view(tmp_path / "missing.hdf5", tmp_path / "out.hdf5", split)


def test_normalization_consumes_only_explicit_training_ids(tmp_path: Path) -> None:
    import h5py
    path = tmp_path / "data.hdf5"
    with h5py.File(path, "w") as handle:
        for name, value in (("train", 1.0), ("validation", 100.0), ("test_locked", 1000.0)):
            group = handle.create_group(f"data/{name}/obs")
            group.create_dataset("feature", data=np.full((2, 1), value))
    contract, _ = training_normalization(path, ["train"], 1e-6)
    assert contract["training_ids"] == ["train"]
    assert contract["features"]["feature"]["mean"] == [1.0]


def test_locked_test_access_before_authorization_is_detected() -> None:
    split = {"splits": {"train": ["t"], "validation": [f"v{i}" for i in range(30)],
                        "test_locked": [f"x{i}" for i in range(30)]}}
    with pytest.raises(Phase2EvaluationError, match="all and only"):
        assert_validation_only(split["splits"]["validation"][:-1] + ["x0"], split)


def test_evidence_overwrite_is_rejected(tmp_path: Path) -> None:
    run_id, _ = create_run_directory(tmp_path, "route_b_collection", "20260101T000000Z")
    assert run_id == "20260101T000000Z"
    with pytest.raises(RePilotArtifactError, match="overwrite run"):
        create_run_directory(tmp_path, "route_b_collection", run_id)
    path = tmp_path / "evidence.txt"
    atomic_text_write(path, "one")
    with pytest.raises(RePilotArtifactError, match="overwrite"):
        atomic_text_write(path, "two")


def test_repilot_evidence_path_is_allowlisted_but_hdf5_is_not(tmp_path: Path) -> None:
    run = tmp_path / "artifacts" / "route_b_parity" / "20260101T000000Z"
    run.mkdir(parents=True)
    record = run / "parity_decision.json"
    record.write_text("{}", encoding="utf-8")
    assert validate_evidence_paths(tmp_path, [record], 100) == [
        "artifacts/route_b_parity/20260101T000000Z/parity_decision.json"
    ]
    dataset = run / "derived_dataset.hdf5"
    dataset.write_bytes(b"not-a-dataset")
    with pytest.raises(EvidencePushError, match="HDF5"):
        validate_evidence_paths(tmp_path, [dataset], 100)
