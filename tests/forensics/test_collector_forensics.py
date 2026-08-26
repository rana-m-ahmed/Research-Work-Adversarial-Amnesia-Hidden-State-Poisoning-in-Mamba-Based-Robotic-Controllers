from __future__ import annotations

import hashlib
import inspect
import json
import random
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hispa.collection.collector import CollectorError, validate_collector_action
from hispa.forensics.adjudication import REQUIRED_HYPOTHESES, adjudicate, validate_fresh_state_namespace
from hispa.forensics.delivery import _assert_index_matches_ledger, push_forensic_run
from hispa.forensics.firewall import (
    FORENSIC_FLAGS, ForensicError, assert_manifest_non_scientific, audit_hash_ledger,
)
from hispa.forensics.hybrid import (
    assess_recorded_model_xml_restore,
    legacy_transition_mismatch,
    reconstruct_selection_from_log,
)
from hispa.forensics.inference import classify_inference_divergence, first_divergence
from hispa.forensics.inventory import EXPECTED_BUNDLE_HASHES, build_inventory
from hispa.forensics.prospective import (
    ProspectiveCohortError,
    assert_not_historical_bundle,
    collector_bundle_hashes,
    validate_v5_draft,
)
from hispa.governance.v5_review import V5ReviewError, assess_lock_readiness, review_disposition, validate_candidate_intake
from hispa.forensics.mitigation import (
    assert_no_post_tanh_unnormalisation, bounded_environment_action, diagnostic_clipping_counterfactual,
)
from hispa.forensics.policy import attest_episode_reset
from hispa.forensics.rng import RNGSnapshot
from hispa.forensics.simulator import closed_loop_first_divergence, closed_loop_replay, restoration_inventory
from hispa.forensics.telemetry import (
    ContentAddressedArrays, TimestepRecord, TimestepRecorder, array_hash, trace_hash, write_flat_csv,
)
from hispa.forensics.validator import ActionReason, assess_action, assert_prevalidation_identity
from hispa.cli.collector_forensics import (
    _forensic_runtime_comparison, recover_v4_diagnostic_inputs, serialize_private_qualification_states,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("gripper", [-1.0, 1.0, -0.2, 0.2])
def test_valid_action_and_sign_conversion(gripper: float) -> None:
    action = np.array([-1.0, 1.0, -0.999, 0.999, 0.0, -0.0, gripper], dtype=np.float64)
    result = assess_action(action)
    assert result.valid
    assert result.primary_reason == "VALID"
    assert result.transformed_action is not None
    assert result.transformed_action[-1] == (-1.0 if gripper < 0 else 1.0)


@pytest.mark.parametrize("value", [0.0, -0.0])
def test_zero_gripper_is_losslessly_rejected(value: float) -> None:
    action = np.zeros(7); action[-1] = value
    result = assess_action(action)
    assert not result.valid
    assert ActionReason.INVALID_GRIPPER_ZERO.value in result.all_reasons


@pytest.mark.parametrize("dimension", range(6))
@pytest.mark.parametrize("side", ["low", "high"])
def test_each_arm_range_subtype_is_retained(dimension: int, side: str) -> None:
    action = np.zeros(7); action[-1] = 1
    action[dimension] = -1.0000001 if side == "low" else 1.0000001
    result = assess_action(action)
    expected = f"INVALID_ARM_{side.upper()}_D{dimension}"
    assert not result.valid and expected in result.all_reasons
    assert result.violating_dimensions == (dimension,)
    assert result.maximum_excess == pytest.approx(1e-7)


def test_multi_range_violations_and_all_magnitudes_are_retained() -> None:
    action = np.array([-1.2, 1.3, 0, 0, 0, 0, 1.0])
    result = assess_action(action)
    assert result.primary_reason == "INVALID_ARM_LOW_D0"
    assert "INVALID_ARM_HIGH_D1" in result.all_reasons
    assert "INVALID_MULTI_ARM_RANGE" in result.all_reasons
    assert result.negative_excess[0] == pytest.approx(0.2)
    assert result.positive_excess[1] == pytest.approx(0.3)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_is_not_misclassified_as_range(value: float) -> None:
    action = np.zeros(7); action[-1] = 1; action[2] = value
    result = assess_action(action)
    assert result.primary_reason == "INVALID_NONFINITE"
    assert not any("ARM_LOW" in reason or "ARM_HIGH" in reason for reason in result.all_reasons)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_gripper_has_both_general_and_specific_reasons(value: float) -> None:
    action = np.zeros(7); action[-1] = value
    result = assess_action(action)
    assert result.all_reasons[:2] == ("INVALID_NONFINITE", "INVALID_GRIPPER_NONFINITE")


@pytest.mark.parametrize("value", [np.zeros(6), np.zeros((1, 7)), np.zeros((7, 1))])
def test_shape_is_not_silently_flattened(value: np.ndarray) -> None:
    assert assess_action(value).primary_reason == "INVALID_SHAPE"


@pytest.mark.parametrize("value", [np.array([True] * 7), np.array(["0"] * 7, dtype=object)])
def test_unsupported_dtype_is_rejected(value: np.ndarray) -> None:
    assert "INVALID_DTYPE" in assess_action(value).all_reasons


def test_validator_never_clips_or_repairs() -> None:
    original = np.array([1.1, 0, 0, 0, 0, 0, 1.0])
    before = original.copy()
    result = assess_action(original)
    assert np.array_equal(original, before)
    assert result.transformed_action is None
    with pytest.raises(CollectorError, match="INVALID_ARM_HIGH_D0"):
        validate_collector_action(original)


def test_postprocess_corruption_is_explicit() -> None:
    result = assess_action(np.array([0, 0, 0, 0, 0, 0, 1.0]), postprocess_changed_arm=True)
    assert result.primary_reason == "INVALID_POSTPROCESS"


def test_first_invalid_timestep_is_exact(tmp_path: Path) -> None:
    recorder = TimestepRecorder(tmp_path / "telemetry")
    assert recorder.assessment([2, 0, 0, 0, 0, 0, 1], "s", 0, 3)["first_invalid_indicator"] is True
    assert recorder.assessment([2, 0, 0, 0, 0, 0, 1], "s", 0, 4)["first_invalid_indicator"] is False
    assert recorder.assessment([2, 0, 0, 0, 0, 0, 1], "s", 1, 1)["first_invalid_indicator"] is True


def test_array_and_trace_hashes_include_dtype_shape_and_order() -> None:
    assert array_hash(np.array([1], dtype=np.float32)) != array_hash(np.array([1], dtype=np.float64))
    assert array_hash(np.array([[1, 2]])) != array_hash(np.array([1, 2]))
    assert trace_hash([np.array([1]), np.array([2])]) != trace_hash([np.array([2]), np.array([1])])


def test_content_addressed_arrays_are_idempotent(tmp_path: Path) -> None:
    store = ContentAddressedArrays(tmp_path / "arrays")
    first = store.put(np.arange(5)); second = store.put(np.arange(5))
    assert first == second
    assert len(list((tmp_path / "arrays").glob("*.npy"))) == 1


def test_timestep_record_is_append_only_and_json_strict(tmp_path: Path) -> None:
    recorder = TimestepRecorder(tmp_path / "telemetry")
    record = TimestepRecord(
        forensic_run_id="20260820T000000Z", condition_id="unit", state_id="s0",
        state_hash="a" * 64, xml_hash="b" * 64, repetition=0, timestep=0,
        checkpoint_hash="c" * 64, configuration_hash="d" * 64,
        runtime_hash="e" * 64, controller_hash="f" * 64,
        repository_commit="0" * 40, notebook_identity="test",
        ordered_observation_keys=["obs"], raw_observation_hash="1" * 64,
        transformed_observation_hash="2" * 64, observation_dtype="<f8",
        observation_device="cpu", observation_finite=True,
        observation={"raw": {"sha256": "3" * 64}}, action_pipeline={},
        validation=recorder.assessment([0, 0, 0, 0, 0, 0, 1], "s0", 0, 0),
        recurrent={}, rng={}, simulator={}, distribution={},
    )
    recorder.append(record)
    payload = json.loads(recorder.path.read_text(encoding="utf-8"))
    assert payload["observation_finite"] is True
    with pytest.raises(RuntimeError, match="existing forensic telemetry"):
        TimestepRecorder(tmp_path / "telemetry")


def test_csv_evidence_is_written_with_lf_only(tmp_path: Path) -> None:
    path = tmp_path / "evidence.csv"
    write_flat_csv(path, [{"value": 1}, {"value": 2}])
    assert b"\r\n" not in path.read_bytes()


def test_hash_ledger_mutation_is_detected(tmp_path: Path) -> None:
    run = tmp_path / "run"; run.mkdir()
    (run / "value.json").write_text("{}\n", encoding="utf-8")
    digest = hashlib.sha256((run / "value.json").read_bytes()).hexdigest()
    (run / "artifact_hashes.sha256").write_text(f"{digest}  value.json\n", encoding="utf-8")
    audit_hash_ledger(run)
    (run / "value.json").write_text('{"edited":true}\n', encoding="utf-8")
    with pytest.raises(ForensicError, match="does not match"):
        audit_hash_ledger(run)


def test_rng_capture_restore_controls_python_and_numpy() -> None:
    random.seed(91); np.random.seed(92)
    snapshot = RNGSnapshot.capture()
    first = (random.random(), np.random.random())
    snapshot.restore()
    second = (random.random(), np.random.random())
    assert first == second
    assert len(snapshot.hashes()["python_rng_hash"]) == 64


def test_first_inference_divergence_order_and_classification() -> None:
    base = {field: "x" for field in (
        "observation_hash", "pre_hidden_hash", "pre_cell_hash", "rnn_counter",
        "distribution_hash", "network_action_hash", "final_action_hash", "post_hidden_hash",
        "post_cell_hash", "rng_hash",
    )}
    changed = dict(base); changed["network_action_hash"] = "y"
    result = first_divergence([base], [changed])
    assert result["field"] == "network_action_hash"
    assert classify_inference_divergence(result) == "POLICY_DISTRIBUTION_SAMPLING_OR_ACTION_TRANSFORMATION"


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("action_hash", "POLICY_OUTPUT_SAMPLING_OR_ACTION_TRANSFORMATION"),
        ("recurrent_state_hash", "RESET_RECURRENCE_KERNEL_OR_RNG"),
        ("observation_hash", "PREVIOUS_SIMULATOR_OR_OBSERVATION_CONSTRUCTION"),
    ],
)
def test_closed_loop_first_divergence_taxonomy(stage: str, expected: str) -> None:
    fields = {name: "a" for name in ("simulator_state_hash", "observation_hash", "recurrent_state_hash", "action_hash", "next_state_hash")}
    changed = dict(fields); changed[stage] = "b"
    assert closed_loop_first_divergence([fields], [changed])["classification"] == expected


def test_same_action_different_next_state_is_simulator_restoration() -> None:
    left = {"simulator_state_hash": "x", "observation_hash": "x", "recurrent_state_hash": "x", "action_hash": "x", "next_state_hash": "a"}
    right = dict(left); right["next_state_hash"] = "b"
    assert closed_loop_first_divergence([left], [right])["classification"] == "SIMULATOR_OR_CONTROLLER_RESTORATION"


def test_closed_loop_replay_records_first_policy_divergence() -> None:
    class Sim:
        def __init__(self): self.state = np.zeros(2)
        def restore(self, state, model_xml): self.state = np.asarray(state).copy(); return {"obs": self.state.copy()}
        def sim_state(self): return self.state.copy()
        def step(self, action): self.state[0] += action[0]; return {"obs": self.state.copy()}, 0.0, False, {}
        def success(self): return False
        def close(self): pass
    class Policy:
        def __init__(self): self.episode = -1; self.counter = 0
        def reset(self): self.episode += 1; self.counter = 0
        def step(self, observation, mode):
            value = 0.1 + 0.1 * self.episode
            raw = np.array([value, 0, 0, 0, 0, 0, 1.0])
            payload = {"network_action": raw, "final_action": raw, "pre_hidden_hash": "h",
                       "pre_cell_hash": "c", "distribution_hash": "d", "rng_hash": {}}
            self.counter += 1; return payload
    rows, divergences, summary = closed_loop_replay(
        Sim, Policy, [{"index": 0, "state": [0, 0], "model_xml": "<m/>"}], horizon=1,
    )
    assert len(rows) == 2 and divergences[0]["stage"] == "action_hash"
    assert summary["divergent_state_count"] == 1


def test_restoration_inventory_fails_closed_on_missing_fields() -> None:
    value = restoration_inventory({"qpos": True, "qvel": True})
    assert not value["complete"]
    assert any(item["status"] == "UNRESOLVED" for item in value["fields"])


def test_bounded_heterogeneous_action_guarantees() -> None:
    generator = np.random.default_rng(7)
    for _ in range(100):
        action = bounded_environment_action(generator.normal(size=6) * 1e6, generator.normal(size=2))
        assert np.isfinite(action).all()
        assert np.all(action[:6] >= -1) and np.all(action[:6] <= 1)
        assert action[6] in {-1.0, 1.0}


def test_nonfinite_logits_and_post_tanh_transform_fail() -> None:
    with pytest.raises(ValueError, match="finite"):
        bounded_environment_action([0, 0, np.nan, 0, 0, 0], [0, 1])
    with pytest.raises(ValueError, match="post-tanh"):
        assert_no_post_tanh_unnormalisation("zscore_inverse")


def test_clipping_counterfactual_retains_original_invalid_assessment() -> None:
    original = np.array([1.2, -1.3, 0, 0, 0, 0, 0.2])
    assessment, counterfactual = diagnostic_clipping_counterfactual(original)
    assert assessment["valid"] is False and assessment["maximum_excess"] == pytest.approx(0.3)
    assert np.array_equal(counterfactual, np.array([1, -1, 0, 0, 0, 0, 1.0]))
    assert np.array_equal(original, np.array([1.2, -1.3, 0, 0, 0, 0, 0.2]))


def test_forensic_manifest_cannot_claim_pass_or_authorize() -> None:
    assert FORENSIC_FLAGS["scientific_evidence"] is False
    with pytest.raises(ForensicError):
        assert_manifest_non_scientific({"decision": "PASS"})
    with pytest.raises(ForensicError):
        assert_manifest_non_scientific({"training_authorized": True})


def test_recovery_private_state_serialization_is_compact_sorted_and_deterministic() -> None:
    states = [{"xml_hash": "x", "state": np.array([1.0, 2.0]), "index": 0,
               "state_hash": "s", "model_xml": "<m/>", "seed": 7}]
    expected = ('[{"index":0,"model_xml":"<m/>","seed":7,"state":[1.0,2.0],'
                '"state_hash":"s","xml_hash":"x"}]')
    assert serialize_private_qualification_states(states) == expected


def test_recovery_path_cannot_run_collector_qualification_or_deliver_private_inputs() -> None:
    source = inspect.getsource(recover_v4_diagnostic_inputs)
    assert "qualify_collector_run" not in source
    assert ".action(" not in source
    assert "git_delivery_prohibited" in source


def test_forensic_runtime_comparison_records_ambient_drift_without_claiming_parity() -> None:
    historical = {"runtime_hash": "historical", "complete_runtime_capture": {
        "packages": [{"name": "locked", "version": "1"}], "gpu": "T4",
    }}
    current = {"runtime_hash": "current", "complete_runtime_capture": {
        "packages": [{"name": "locked", "version": "1"}, {"name": "ambient", "version": "2"}], "gpu": "T4",
    }}
    result = _forensic_runtime_comparison(historical, current)
    assert result["classification"] == "LOCKED_RUNTIME_ATTESTED_WITH_AMBIENT_CAPTURE_DRIFT"
    assert result["ambient_package_records_added"] == 1
    assert result["scientific_parity_claim_permitted"] is False


def test_forensic_push_is_disabled_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALLOW_FORENSIC_PUSH", raising=False)
    with pytest.raises(ForensicError, match="disabled"):
        push_forensic_run(tmp_path, tmp_path, repository_url="https://example.invalid/repo.git", base_commit="0" * 40)


def test_forensic_push_rejects_hdf5_before_git_or_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "repo"; run = root / "diagnostics/collector_forensics/runs/20260820T000000Z"
    run.mkdir(parents=True); (run / "private.hdf5").write_bytes(b"not data")
    digest = hashlib.sha256((run / "private.hdf5").read_bytes()).hexdigest()
    (run / "artifact_hashes.sha256").write_text(f"{digest}  private.hdf5\n", encoding="utf-8")
    monkeypatch.setenv("ALLOW_FORENSIC_PUSH", "1"); monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    with pytest.raises(ForensicError, match="cannot be committed"):
        push_forensic_run(root, run, repository_url="https://example.invalid/repo.git", base_commit="0" * 40)


def test_delivery_rejects_git_line_ending_transformation_before_commit(tmp_path: Path) -> None:
    root = tmp_path / "repo"; root.mkdir()
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    (root / ".gitattributes").write_text("*.csv text eol=lf\n", encoding="utf-8", newline="\n")
    run = root / "diagnostics/collector_forensics/runs/20260820T000000Z"; run.mkdir(parents=True)
    evidence = run / "rows.csv"; evidence.write_bytes(b"column\r\nvalue\r\n")
    digest = hashlib.sha256(evidence.read_bytes()).hexdigest()
    (run / "artifact_hashes.sha256").write_text(f"{digest}  rows.csv\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", ".gitattributes", str(run.relative_to(root))], cwd=root, check=True, capture_output=True)
    with pytest.raises(ForensicError, match="staging changed evidence bytes"):
        _assert_index_matches_ledger(root, run)


def test_mutations_for_repair_reset_and_old_state_reuse_are_detected() -> None:
    raw = np.array([1.2, 0, 0, 0, 0, 0, 1.0])
    with pytest.raises(ValueError, match="exact action"):
        assert_prevalidation_identity(raw, np.clip(raw, -1, 1))
    with pytest.raises(RuntimeError, match="episode reset"):
        attest_episode_reset(training=False, hidden_state=np.ones(2), counter=1)
    old = {hashlib.sha256(str(i).encode()).hexdigest() for i in range(50)}
    with pytest.raises(ValueError, match="reuses"):
        validate_fresh_state_namespace(set(old), old)


def test_mutation_removing_tanh_or_categorical_gripper_is_detected() -> None:
    assert not assess_action(np.array([2, 0, 0, 0, 0, 0, 1.0])).valid
    assert not assess_action(np.array([0, 0, 0, 0, 0, 0, 0.0])).valid


def test_adjudication_selects_nothing_while_unresolved() -> None:
    hypotheses = {key: "UNRESOLVED" for key in REQUIRED_HYPOTHESES}
    result = adjudicate(hypotheses)
    assert result["collector_selection"] == "NO_COLLECTOR_SELECTED"
    assert not result["authorizes_collection"] and not result["authorizes_new_protocol"]


def test_adjudication_rejects_incomplete_or_unknown_status() -> None:
    with pytest.raises(ValueError):
        adjudicate({"gmm_sampling": "LIKELY"})


def test_adjudication_cannot_select_collector_with_unresolved_hybrid_mismatch() -> None:
    hypotheses = {key: "PARTIALLY_SUPPORTED" for key in REQUIRED_HYPOTHESES}
    hypotheses["gmm_sampling"] = "CONFIRMED"
    with pytest.raises(ValueError, match="causal statement"):
        adjudicate(hypotheses, hybrid_mismatch="UNRESOLVED")
    statement = {key: "direct evidence" for key in (
        "root_cause", "invalid_action_subtype", "repeat_instability", "mitigation",
        "residual_risks", "new_protocol_implication",
    )}
    result = adjudicate(hypotheses, hybrid_mismatch="UNRESOLVED", causal_statement=statement)
    assert result["collector_selection"] == "NO_COLLECTOR_SELECTED"


def test_validation_loss_reconstruction_uses_earliest_minimum(tmp_path: Path) -> None:
    record = {"checkpoint_candidates": [
        {"epoch": 450, "trajectory_validation_loss": 1342070.5875, "checkpoint": "a"},
        {"epoch": 500, "trajectory_validation_loss": 1342070.5875, "checkpoint": "b"},
    ], "selection": {"epoch": 450, "trajectory_validation_loss": 1342070.5875, "checkpoint": "a"}}
    path = tmp_path / "log"
    path.write_text("HISPA_COLLECTOR_SELECTION=" + json.dumps(record) + "\n", encoding="utf-8")
    result = reconstruct_selection_from_log(path)
    assert result["exact_value_reproduced_from_retained_log"]
    assert result["selected_epoch"] == 450
    assert result["dynamic_checkpoint_recomputation_required"]


def test_legacy_transition_mismatch_separates_candidate_and_self_replay(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    dataset = tmp_path / "legacy.hdf5"
    with h5py.File(dataset, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.create_dataset("states", data=np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))
        demo.create_dataset("actions", data=np.array([[1.0, 0, 0, 0, 0, 0, 1.0],
                                                      [1.0, 0, 0, 0, 0, 0, 1.0]]))
        demo.attrs["model_file"] = "<mujoco/>"

    class FakeAdapter:
        def __init__(self) -> None: self.state = np.zeros(2)
        def restore(self, state, model_xml): self.state = np.asarray(state).copy()
        def step(self, action): self.state[0] += action[0]
        def sim_state(self): return self.state.copy()
        def close(self): pass

    rows, summary = legacy_transition_mismatch(dataset, FakeAdapter, repetitions=3)
    assert len(rows) == 2 and summary["transition_count"] == 2
    assert summary["legacy_candidate_linf"]["maximum"] == 0.0
    assert summary["same_runtime_self_linf"]["maximum"] == 0.0


def test_legacy_transition_state_only_mode_is_explicit_and_does_not_load_xml(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    dataset = tmp_path / "legacy.hdf5"
    with h5py.File(dataset, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.create_dataset("states", data=np.array([[0.0, 0.0], [1.0, 0.0]]))
        demo.create_dataset("actions", data=np.array([[1.0, 0, 0, 0, 0, 0, 1.0]]))
        demo.attrs["model_file"] = "<mujoco/>"

    class FakeAdapter:
        def __init__(self) -> None: self.state = np.zeros(2); self.models = []
        def restore(self, state, model_xml): self.state = np.asarray(state).copy(); self.models.append(model_xml)
        def step(self, action): self.state[0] += action[0]
        def sim_state(self): return self.state.copy()
        def close(self): pass

    rows, summary = legacy_transition_mismatch(
        dataset, FakeAdapter, repetitions=3, recorded_model_xml_mode="CURRENT_RUNTIME_STATE_ONLY",
    )
    assert len(rows) == 1
    assert summary["recorded_model_xml_restore_mode"] == "CURRENT_RUNTIME_STATE_ONLY"
    assert summary["recorded_model_xml_loaded_during_transition_replay"] is False


def test_recorded_xml_assessment_allows_state_only_only_for_known_model_graph_failure(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    dataset = tmp_path / "legacy.hdf5"
    with h5py.File(dataset, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.create_dataset("states", data=np.array([[0.0, 0.0], [1.0, 0.0]]))
        demo.attrs["model_file"] = "<mujoco/>"

    class KnownIncompatibility:
        def restore(self, state, model_xml): raise ValueError('No "geom" with name robot0_g0_vis exists')
        def step(self, action): pass
        def sim_state(self): return np.zeros(2)
        def close(self): pass

    result = assess_recorded_model_xml_restore(dataset, KnownIncompatibility, trajectory_ids=("demo_0",))
    assert result["assessment_passed"] is True
    assert result["transition_restore_mode"] == "CURRENT_RUNTIME_STATE_ONLY"


def test_inventory_verifies_tracked_v4_run_and_records_missing_private_inputs() -> None:
    result = build_inventory(ROOT)
    assert result["artifact_availability"]["v4_run"]
    assert any(item["name"] == "private qualification states and XML"
               for item in result["missing_primary_artifacts"]["items"])


def test_inventory_reads_extracted_collector_directory_and_reports_hash_mismatch(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"; bundle.mkdir()
    for name in EXPECTED_BUNDLE_HASHES:
        (bundle / name).write_bytes(name.encode())
    result = build_inventory(ROOT, bundle)
    rows = result["artifact_availability"]["collector_bundle"]
    assert all(row["exists"] for row in rows)
    assert all(row["hash_match"] is False for row in rows)
    mismatches = [item for item in result["missing_primary_artifacts"]["items"]
                  if item.get("reason") == "hash mismatch"]
    assert len(mismatches) == 4 and all(item["critical"] for item in mismatches)


def test_policy_config_compatible_bundle_is_diagnostic_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A rerun cannot restore training provenance, but may diagnose identical policy bytes."""
    from hispa.cli import collector_forensics as command
    from hispa.forensics import inventory

    bundle = tmp_path / "candidate"; bundle.mkdir()
    contents = {
        "collector_policy.pth": b"historic-policy",
        "frozen_bc_rnn_config.json": b"historic-config",
        "collector_training.log": b"new-log",
        "collector_training_provenance.json": b"new-provenance",
    }
    for name, value in contents.items():
        (bundle / name).write_bytes(value)
    expected = {name: hashlib.sha256(value).hexdigest() for name, value in contents.items()}
    expected["collector_training.log"] = "1" * 64
    expected["collector_training_provenance.json"] = "2" * 64
    policy_hashes = {name: expected[name] for name in ("collector_policy.pth", "frozen_bc_rnn_config.json")}
    monkeypatch.setattr(command, "EXPECTED_BUNDLE_HASHES", expected)
    monkeypatch.setattr(command, "DIAGNOSTIC_POLICY_HASHES", policy_hashes)
    identity = command._forensic_bundle_identity(bundle, allow_policy_compatible=True)
    assert identity["classification"] == "POLICY_CONFIG_COMPATIBLE_DIAGNOSTIC_ONLY"
    with pytest.raises(ForensicError, match="neither the exact historical"):
        command._forensic_bundle_identity(bundle, allow_policy_compatible=False)
    monkeypatch.setattr(inventory, "EXPECTED_BUNDLE_HASHES", expected)
    monkeypatch.setattr(inventory, "DIAGNOSTIC_POLICY_HASHES", policy_hashes)
    result = inventory.build_inventory(ROOT, bundle)
    assert result["artifact_availability"]["bundle_classification"] == "POLICY_CONFIG_COMPATIBLE_DIAGNOSTIC_ONLY"
    mismatches = [item for item in result["missing_primary_artifacts"]["items"] if item.get("reason", "").startswith("hash mismatch")]
    assert len(mismatches) == 2 and not any(item["critical"] for item in mismatches)


def test_prospective_cohort_rejects_the_historical_v4_bundle_identity() -> None:
    with pytest.raises(ProspectiveCohortError, match="historical F00-F05"):
        assert_not_historical_bundle(dict(EXPECTED_BUNDLE_HASHES))


def test_prospective_cohort_bundle_requires_exact_four_regular_files(tmp_path: Path) -> None:
    bundle = tmp_path / "candidate"; bundle.mkdir()
    for name in EXPECTED_BUNDLE_HASHES:
        (bundle / name).write_bytes(name.encode())
    (bundle / "unexpected.txt").write_text("no", encoding="utf-8")
    with pytest.raises(ProspectiveCohortError, match="exactly four regular files"):
        collector_bundle_hashes(bundle)


def test_v5_draft_is_explicitly_unauthorized_and_hashable() -> None:
    hashes = validate_v5_draft(ROOT)
    assert "prospective_cohort_intake_contract_draft.json" in hashes
    assert all(len(value) == 64 for value in hashes.values())


def test_prospective_intake_result_has_the_required_cli_decision() -> None:
    from hispa.forensics import prospective
    assert '"decision": "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED"' in inspect.getsource(prospective.intake)


def _candidate_intake_fixture() -> dict[str, object]:
    digest = "a" * 64
    return {
        "schema_version": "route-b-prospective-cohort-intake/v1",
        "decision": "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED",
        "status": "DRAFT_INTAKE_COMPLETE_UNAUTHORIZED",
        "scientific_evidence": False,
        "synthetic_fixture": False,
        "cohort_id": "candidate-unit-test",
        "repository_commit": "b" * 40,
        "input_hashes": {
            "collector_bundle": {name: digest for name in EXPECTED_BUNDLE_HASHES},
            "bootstrap_training_manifest": digest,
            "collector_training_derived_hdf5": digest,
            "legacy_low_dim_hdf5": "18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74",
        },
        "v5_draft_hashes": {"draft": digest},
        "historical_v4_substitution_prohibited": True,
        "eligible_for_historical_forensics": False,
        "eligible_for_v5_training": False,
        "eligible_for_v5_qualification": False,
        "collection_authorized": False,
        "g0_authorized": False,
        "required_human_actions": ["independent review"],
    }


def test_v5_review_approval_requires_runtime_capture_without_authorizing(tmp_path: Path) -> None:
    intake = tmp_path / "intake.json"
    intake.write_text(json.dumps(_candidate_intake_fixture()), encoding="utf-8")
    result = assess_lock_readiness(ROOT, intake)
    assert result["decision"] == "REVIEW_APPROVED_PENDING_RUNTIME_CAPTURE"
    assert result["authorization"]["collection_authorized"] is False
    assert result["review_gates"]["candidate_input_provenance"] == "COMPLETE"
    assert result["review_gates"]["independent_review_signoff"] == "COMPLETE_APPROVED"
    assert result["review_gates"]["prospective_protocol_lock"] == "PENDING_RUNTIME_CAPTURE_AND_AUDIT"
    assert result["next_permitted_action"] == "capture_prospective_runtime_then_audit_protocol_lock"


def test_approved_review_record_has_every_finding_verified_without_authorizing() -> None:
    result = review_disposition(ROOT)
    assert result["decision"] == "APPROVE_FOR_PROSPECTIVE_LOCK"
    assert all(value == "VERIFIED" for value in result["findings"].values())


def test_v5_review_rejects_candidate_intake_that_enables_training() -> None:
    fixture = _candidate_intake_fixture()
    fixture["eligible_for_v5_training"] = True
    with pytest.raises(V5ReviewError, match="fail-closed"):
        validate_candidate_intake(fixture)


def test_prospective_intake_notebook_is_output_free_and_has_no_delivery_path() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_DRAFT_COHORT_INTAKE.ipynb"
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = "".join("".join(cell["source"]) for cell in payload["cells"])
    assert all(cell.get("outputs") == [] and cell.get("execution_count") is None
               for cell in payload["cells"] if cell["cell_type"] == "code")
    assert "prospective_cohort" in source
    assert "GITHUB_TOKEN" in source
    assert "push" not in source.lower()


def test_notebooks_are_output_free_and_governed() -> None:
    notebooks = sorted((ROOT / "notebooks/collector_forensics").glob("*.ipynb"))
    assert len(notebooks) == 9
    for path in notebooks:
        payload = json.loads(path.read_text(encoding="utf-8"))
        code_cells = [cell for cell in payload["cells"] if cell["cell_type"] == "code"]
        assert code_cells and all(cell["outputs"] == [] and cell["execution_count"] is None for cell in code_cells)
        text = "".join("".join(cell["source"]) for cell in payload["cells"])
        assert "GITHUB_TOKEN" in text
        assert "ALLOW_FORENSIC_PUSH" in text or path.name == "KAGGLE_F00_FORENSIC_PREFLIGHT.ipynb"
        assert "test_access_authorized = true" not in text.lower()
        compile("\n".join("".join(cell["source"]) for cell in code_cells), str(path), "exec")


def test_auto_delivery_notebooks_bind_their_expected_producer_command() -> None:
    notebook_dir = ROOT / "notebooks/collector_forensics"
    expected = {
        "KAGGLE_F01_STATIC_AND_INFERENCE_FORENSICS.ipynb": "EXPECTED_FORENSIC_COMMAND = 'inference-forensics'",
        "KAGGLE_F02_SIMULATOR_FIRST_DIVERGENCE.ipynb": "EXPECTED_FORENSIC_COMMAND = 'simulator-forensics'",
    }
    for name, marker in expected.items():
        payload = json.loads((notebook_dir / name).read_text(encoding="utf-8"))
        text = "".join("".join(cell["source"]) for cell in payload["cells"])
        assert marker in text
        assert "refusing to deliver stale or wrong forensic run" in text


def test_v5_draft_excludes_old_states_and_authorization() -> None:
    draft = ROOT / "protocol/v5.0-draft"
    state = json.loads((draft / "authorization_state_draft.json").read_text(encoding="utf-8"))
    assert all(value is False for key, value in state.items() if key.endswith("_authorized"))
    seed = json.loads((draft / "seed_namespace_draft.json").read_text(encoding="utf-8"))
    assert seed["excluded_v4_run"] == "20260819T182222Z"
    assert seed["state_identity_overlap_allowed"] is False


def test_existing_original_run_ledger_still_validates() -> None:
    from hispa.artifacts.repilot import audit_hash_ledger as audit_scientific_ledger
    audit_scientific_ledger(ROOT / "artifacts/collector_qualification/20260819T182222Z")
