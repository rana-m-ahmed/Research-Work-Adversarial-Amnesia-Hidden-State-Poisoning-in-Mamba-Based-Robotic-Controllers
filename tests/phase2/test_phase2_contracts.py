"""Fast fail-closed tests for Phase 2 scientific and delivery contracts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hispa.artifacts.git_push import EvidencePushError, validate_evidence_paths
from hispa.data.route_b import (RawCorpus, RouteBDataError, derive_once, load_feature_spec,
                                summarize_derived_success_labels, validate_regenerated_schema,
                                verify_raw_identity)
from hispa.environment.phase2 import (Phase2RuntimeError, RobosuiteAdapter,
                                      initialize_robomimic_observation_registry, require_real_environment,
                                      resolve_right_arm_controller_contract, runtime_eef_velocity,
                                      validate_action_semantics, validate_eef_velocity_implementation,
                                      validate_gripper_reset_stability)
from hispa.evaluation.phase2 import (ErrorSummary, Phase2EvaluationError, assert_validation_only,
                                     normalize_gripper_action, qualify_full_replay, qualify_reference,
                                     qualify_transition_distribution, state_error, summarize_errors,
                                     validate_arm_action)
from hispa.governance.phase2 import Phase2Config
from hispa.training.reference import (ReferencePolicyError, apply_audited_overrides,
                                      paired_initial_state_seeds, select_checkpoint, validate_checkpoint)


ROOT = Path(__file__).resolve().parents[2]


def test_phase2_configuration_parses() -> None:
    assert Phase2Config.from_file(ROOT / "configs/phase2.yaml").raw["phase"] == 2


def test_phase2_configuration_rejects_unknown_field(tmp_path: Path) -> None:
    payload = json.loads((ROOT / "configs/phase2.yaml").read_text())
    payload["unexpected"] = True
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unknown or missing"):
        Phase2Config.from_file(path)


def test_raw_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "source.hdf5"
    path.write_bytes(b"not-the-locked-corpus")
    with pytest.raises(RouteBDataError, match="hash"):
        verify_raw_identity(path, {"file_size": path.stat().st_size, "sha256": "0" * 64})


@pytest.mark.parametrize("width", [53, 54, 56])
def test_non_55d_schema_is_rejected(tmp_path: Path, width: int) -> None:
    schema = {"features": [{"identifier": f"f{i}", "width": 1, "start_offset": i, "end_offset": i + 1,
                             "dtype": "float64"} for i in range(width)], "final_dimension": width}
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(schema))
    with pytest.raises(RouteBDataError):
        load_feature_spec(path, 55)


def test_duplicate_schema_feature_is_rejected(tmp_path: Path) -> None:
    features = [{"identifier": f"f{i}", "width": 5, "start_offset": i * 5, "end_offset": (i + 1) * 5,
                 "dtype": "float64"} for i in range(11)]
    features[-1]["identifier"] = features[0]["identifier"]
    path = tmp_path / "schema.json"
    path.write_text(json.dumps({"features": features, "final_dimension": 55}))
    with pytest.raises(RouteBDataError, match="duplicate"):
        load_feature_spec(path, 55)


def test_derivation_reloads_xml_once_per_trajectory(tmp_path: Path) -> None:
    import h5py

    source_path = tmp_path / "raw.hdf5"
    with h5py.File(source_path, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.attrs["model_file"] = "<mujoco/>"
        demo.create_dataset("states", data=np.zeros((2, 32)))
        demo.create_dataset("actions", data=np.zeros((2, 7)))

    class Extractor:
        observation_models: list[str | None] = []
        transition_models: list[str | None] = []

        def __init__(self) -> None:
            self.terminal_action_applied = False

        def observation_from_state(self, _: np.ndarray, model: str | None) -> dict[str, np.ndarray]:
            self.observation_models.append(model)
            return {"feature": np.zeros(55)}

        def transition_observation(
            self, _: np.ndarray, __: np.ndarray, model: str | None
        ) -> dict[str, np.ndarray]:
            self.transition_models.append(model)
            self.terminal_action_applied = True
            return {"feature": np.zeros(55)}

        def success(self) -> bool:
            return self.terminal_action_applied

    extractor = Extractor()
    corpus = RawCorpus(source_path, "0" * 64, source_path.stat().st_size, {}, ("demo_0",))
    destination = tmp_path / "derived.hdf5"
    derive_once(corpus, destination,
                ({"identifier": "feature", "width": 55, "dtype": "float64"},), extractor,
                {"source_success_semantics": "success_only_corpus_verified_by_terminal_transition"})
    assert extractor.observation_models == ["<mujoco/>", None]
    assert extractor.transition_models == ["<mujoco/>"]
    with h5py.File(destination, "r") as handle:
        demo = handle["data/demo_0"]
        assert bool(demo.attrs["hispa_success_label"])
        assert demo.attrs["hispa_success_label_source"] == (
            "success_only_corpus_plus_terminal_transition_detector"
        )
        assert not bool(demo.attrs["hispa_success_label_recorded"])
    summary = summarize_derived_success_labels(destination, ("demo_0",))
    assert summary["successful_count"] == summary["terminal_transition_detector_label_count"] == 1


def test_mock_environment_is_rejected() -> None:
    with pytest.raises(Phase2RuntimeError, match="mock"):
        require_real_environment(Mock())


def test_synthetic_environment_is_rejected() -> None:
    class Synthetic:
        def step(self, _: object) -> None: pass
        def reset_to(self, _: object) -> None: pass
    with pytest.raises(Phase2RuntimeError, match="non-Robosuite"):
        require_real_environment(Synthetic())


def test_observation_registry_is_initialized_from_generated_order(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(OBS_KEYS_TO_MODALITIES=None)

    def initialize(specification: dict[str, dict[str, list[str]]]) -> None:
        fake.OBS_KEYS_TO_MODALITIES = {
            key: modality
            for modality, keys in specification["obs"].items()
            for key in keys
        }

    fake.initialize_obs_utils_with_obs_specs = initialize
    monkeypatch.setattr("hispa.environment.phase2.importlib.import_module", lambda _: fake)
    keys = ("object", "robot0_eef_pos", "robot0_joint_pos")
    result = initialize_robomimic_observation_registry(keys)
    assert result == {"low_dim": list(keys), "rgb": [], "depth": []}
    assert fake.OBS_KEYS_TO_MODALITIES == {key: "low_dim" for key in keys}


def test_observation_registry_rejects_duplicate_generated_keys() -> None:
    with pytest.raises(Phase2RuntimeError, match="unique"):
        initialize_robomimic_observation_registry(("robot0_joint_pos", "robot0_joint_pos"))


def test_adapter_does_not_forward_reset_seed_to_lift_constructor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class PinnedWrapper:
        __module__ = "robomimic.envs.env_robosuite"

        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self.env = SimpleNamespace(
                robots=[SimpleNamespace(gripper=SimpleNamespace(speed=0.2))]
            )

        def step(self, _: object) -> None: pass
        def reset_to(self, _: object) -> None: pass

    monkeypatch.setattr(
        "hispa.environment.phase2.initialize_robomimic_observation_registry",
        lambda _: {},
    )
    monkeypatch.setattr(
        "hispa.environment.phase2.importlib.import_module",
        lambda _: SimpleNamespace(EnvRobosuite=PinnedWrapper),
    )
    adapter = RobosuiteAdapter.build(
        {"env_name": "Lift", "env_kwargs": {"control_freq": 20}},
        observation_keys=("robot0_joint_pos",),
        seed=123,
    )
    assert "seed" not in captured
    assert captured["control_freq"] == 20
    assert "lite_physics" not in captured
    assert adapter.pending_reset_seed == 123



def test_v5_adapter_explicitly_locks_lite_physics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class PinnedWrapper:
        __module__ = "robomimic.envs.env_robosuite"

        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self.env = SimpleNamespace(
                lite_physics=kwargs.get("lite_physics"),
                robots=[SimpleNamespace(gripper=SimpleNamespace(speed=0.2))],
            )

        def step(self, _: object) -> None: pass
        def reset_to(self, _: object) -> None: pass
        def close(self) -> None: pass

    monkeypatch.setattr(
        "hispa.environment.phase2.initialize_robomimic_observation_registry",
        lambda _: {},
    )
    monkeypatch.setattr(
        "hispa.environment.phase2.importlib.import_module",
        lambda _: SimpleNamespace(EnvRobosuite=PinnedWrapper),
    )
    from hispa.training.v5_data import prospective_environment_metadata
    source = {"env_name": "Lift", "env_kwargs": {"control_freq": 20, "lite_physics": False}}
    adapter = RobosuiteAdapter.build(
        prospective_environment_metadata(source),
        observation_keys=("robot0_joint_pos",),
        expected_lite_physics=True,
    )
    assert source["env_kwargs"]["lite_physics"] is False
    assert captured["lite_physics"] is True
    assert adapter.environment.env.lite_physics is True

    with pytest.raises(Phase2RuntimeError, match="lite_physics"):
        RobosuiteAdapter.build(
            {
                "env_name": "Lift",
                "env_kwargs": {"control_freq": 20, "lite_physics": False},
            },
            observation_keys=("robot0_joint_pos",),
            expected_lite_physics=True,
        )


def test_adapter_applies_one_shot_reset_seed_without_leaking_global_rng() -> None:
    class PinnedWrapper:
        def __init__(self) -> None:
            self.env = SimpleNamespace(seed=None, rng=None)

        def reset(self) -> dict[str, np.ndarray]:
            return {
                "legacy": np.asarray([np.random.uniform()]),
                "generator": np.asarray([self.env.rng.uniform()]),
            }

    first = RobosuiteAdapter(PinnedWrapper(), pending_reset_seed=123)
    second = RobosuiteAdapter(PinnedWrapper(), pending_reset_seed=123)
    np.random.seed(999)
    expected_next_global_value = np.random.uniform()
    np.random.seed(999)
    first_observation = first.reset()
    actual_next_global_value = np.random.uniform()
    second_observation = second.reset()

    assert np.array_equal(first_observation["legacy"], second_observation["legacy"])
    assert np.array_equal(first_observation["generator"], second_observation["generator"])
    assert actual_next_global_value == expected_next_global_value
    assert first.environment.env.seed == second.environment.env.seed == 123
    assert first.pending_reset_seed is None and second.pending_reset_seed is None


def _eef_velocity_robot() -> SimpleNamespace:
    qvel = np.array([0.0, 2.0, 0.0, -1.0])
    jacobian_linear = np.array([
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.5, 0.0, -0.5],
        [0.0, -1.0, 0.0, 1.0],
    ])
    jacobian_angular = np.array([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, -1.0],
    ])
    indices = [1, 3]
    selected = qvel[indices]
    expected = np.concatenate((jacobian_linear[:, indices].dot(selected),
                               jacobian_angular[:, indices].dot(selected)))
    data = SimpleNamespace(
        qvel=qvel,
        get_body_jacp=lambda _: jacobian_linear.reshape(-1),
        get_body_jacr=lambda _: jacobian_angular.reshape(-1),
    )
    return SimpleNamespace(
        _hand_total_velocity={"right": expected},
        _ref_joint_vel_indexes=indices,
        _joint_split_idx=2,
        robot_model=SimpleNamespace(eef_name={"right": "eef"}),
        sim=SimpleNamespace(data=data),
    )


def test_eef_velocity_is_independently_reconstructed() -> None:
    robot = _eef_velocity_robot()
    linear, angular = runtime_eef_velocity(robot)
    result = validate_eef_velocity_implementation(robot)
    assert linear.shape == angular.shape == (3,)
    assert result["passed"] and result["maximum_absolute_error"] == 0.0
    assert result["canonical_vector_sha256"] == result["independent_vector_sha256"]


def test_missing_eef_velocity_observations_are_kinematically_derived() -> None:
    robot = _eef_velocity_robot()
    environment = SimpleNamespace(robots=[robot])
    keys = ("robot0_eef_vel_ang", "robot0_eef_vel_lin")
    adapter = RobosuiteAdapter(environment=environment, observation_keys=keys)
    completed = adapter._complete_observation({})
    linear, angular = runtime_eef_velocity(robot)
    assert np.array_equal(completed["robot0_eef_vel_lin"], linear)
    assert np.array_equal(completed["robot0_eef_vel_ang"], angular)


def test_existing_eef_velocity_observation_mismatch_is_rejected() -> None:
    robot = _eef_velocity_robot()
    adapter = RobosuiteAdapter(
        environment=SimpleNamespace(robots=[robot]),
        observation_keys=("robot0_eef_vel_lin",),
    )
    with pytest.raises(Phase2RuntimeError, match="contradicts simulator kinematics"):
        adapter._complete_observation({"robot0_eef_vel_lin": np.zeros(3)})


def _runtime_osc(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "name": "OSC_POSE",
        "input_max": np.ones(6),
        "input_min": -np.ones(6),
        "output_max": np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5]),
        "output_min": np.array([-0.05, -0.05, -0.05, -0.5, -0.5, -0.5]),
        "input_type": "delta",
        "input_ref_frame": "world",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _legacy_sparse_robot(**runtime_overrides: object) -> SimpleNamespace:
    right = {
        "type": "OSC_POSE",
        "input_max": 1,
        "input_min": -1,
        "output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
        "output_min": [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
        "control_delta": True,
        "input_ref_frame": "world",
    }
    return SimpleNamespace(
        composite_controller_config={"type": "BASIC", "body_parts": {"right": dict(right)}},
        part_controller_config={"right": dict(right)},
        part_controllers={"right": _runtime_osc(**runtime_overrides)},
    )


def test_legacy_sparse_controller_resolves_effective_input_type() -> None:
    resolved, sources, legacy_delta = resolve_right_arm_controller_contract(_legacy_sparse_robot())
    assert resolved["input_type"] == "delta"
    assert resolved["input_max"] == [1.0] * 6
    assert sources["input_type"] == "instantiated_right_arm_controller"
    assert legacy_delta is True


def test_runtime_controller_contradiction_is_rejected() -> None:
    with pytest.raises(Phase2RuntimeError, match="input_ref_frame contradicts"):
        resolve_right_arm_controller_contract(_legacy_sparse_robot(input_ref_frame="base"))


def test_nonfinite_runtime_controller_scale_is_rejected() -> None:
    with pytest.raises(Phase2RuntimeError, match="non-finite"):
        resolve_right_arm_controller_contract(_legacy_sparse_robot(output_max=[0.05] * 5 + [np.nan]))


def test_schema_permutation_is_rejected() -> None:
    spec = tuple({"identifier": f"f{i}", "width": 5, "dtype": "float64"} for i in range(11))
    schema = {"ordered_keys": [field["identifier"] for field in reversed(spec)],
              "features": list(reversed(spec)), "final_dimension": 55}
    with pytest.raises(RouteBDataError, match="permuted"):
        validate_regenerated_schema(schema, spec)


class _FakeSimState:
    def __init__(self, values: np.ndarray): self.values = values
    def flatten(self) -> np.ndarray: return self.values.copy()


class _FakeSim:
    def __init__(self): self.values = np.zeros(2)
    def get_state(self) -> _FakeSimState: return _FakeSimState(self.values)


class _FakeEnv:
    __module__ = "robosuite.testing"
    def __init__(self):
        self.sim = _FakeSim()
        self.hard_reset = True
        self.robots = [SimpleNamespace(gripper=SimpleNamespace(speed=0.2))]
    def reset_to(self, _: object) -> dict[str, np.ndarray]: return {}
    def reset(self) -> dict[str, np.ndarray]: return {}
    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]: return {}, 0.0, False, {}
    def is_success(self) -> bool: return False


class _PandaLikeGripper:
    speed = 0.2
    def __init__(self) -> None: self.current_action = np.zeros(2)
    def format_action(self, action: np.ndarray) -> np.ndarray:
        self.current_action = np.clip(self.current_action + np.array([-1.0, 1.0]) * self.speed * np.sign(action), -1, 1)
        return self.current_action


class _DynamicEnv(_FakeEnv):
    def __init__(self):
        super().__init__()
        self.robots[0].gripper = {"right": _PandaLikeGripper()}
    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        self.sim.values += np.array([float(np.sum(action)), 1.0])
        return {}, 0.0, False, {}


def test_zero_step_rollout_is_rejected() -> None:
    adapter = RobosuiteAdapter(_FakeEnv())
    with pytest.raises(Phase2RuntimeError, match="zero-step"):
        adapter.step(np.ones(7))


def _controller_contract(**right: object) -> dict[str, object]:
    values = {"input_type": "delta", "input_ref_frame": "world", "input_min": [-1] * 6,
              "input_max": [1] * 6, "output_min": [-0.05] * 6, "output_max": [0.05] * 6}
    values.update(right)
    return {"right_controller": values}


@pytest.mark.parametrize("mutation", [{"input_type": "absolute"}, {"input_ref_frame": "base"}])
def test_controller_semantics_drift_is_rejected(mutation: dict[str, str]) -> None:
    with pytest.raises(Phase2RuntimeError):
        validate_action_semantics(RobosuiteAdapter(_FakeEnv()), _controller_contract(**mutation))


def test_controller_scaling_shape_is_rejected() -> None:
    with pytest.raises(Phase2RuntimeError, match="scale"):
        validate_action_semantics(RobosuiteAdapter(_FakeEnv()), _controller_contract(input_min=[-1, -1]))


def test_action_semantics_records_exact_panda_gripper_mapping() -> None:
    result = validate_action_semantics(RobosuiteAdapter(_DynamicEnv()),
                                       _controller_contract() | {"gripper_speed": 0.2})
    assert result["gripper_mapping"] == {"negative": "open", "positive": "close"}


def test_gripper_speed_reversion_is_rejected() -> None:
    env = _FakeEnv()
    calls = 0
    def reset() -> dict:
        nonlocal calls
        calls += 1
        if calls == 2:
            env.robots[0].gripper.speed = 0.01
        return {}
    env.reset = reset  # type: ignore[method-assign]
    with pytest.raises(Phase2RuntimeError, match="reverted"):
        validate_gripper_reset_stability(RobosuiteAdapter(env), 0.2, 3)


def test_nonfinite_state_error_is_rejected() -> None:
    with pytest.raises(Phase2EvaluationError, match="non-finite"):
        state_error(np.array([np.nan]), np.array([0.0]))


def test_insufficient_transition_coverage_is_rejected() -> None:
    with pytest.raises(Phase2EvaluationError, match="coverage"):
        summarize_errors([{"linf": 0.0, "rmse": 0.0, "l2": 0.0}], 1000)


def test_transition_threshold_boundaries_pass() -> None:
    self_replay = ErrorSummary(1000, 2e-6, 2e-5, 2e-5, 0.0, 0.0)
    candidate = ErrorSummary(1000, 1e-5, 1e-4, 1e-4, 0.0, 0.0)
    result = qualify_transition_distribution(candidate, self_replay,
        {"median_multiplier": 2, "median_floor": 1e-5, "q99_multiplier": 3, "q99_floor": 1e-4})
    assert result["passed"]


def test_transition_above_threshold_fails() -> None:
    self_replay = ErrorSummary(1000, 0.0, 0.0, 0.0, 0.0, 0.0)
    candidate = ErrorSummary(1000, 1.1e-5, 1.1e-4, 1.1e-4, 0.0, 0.0)
    result = qualify_transition_distribution(candidate, self_replay,
        {"median_multiplier": 2, "median_floor": 1e-5, "q99_multiplier": 3, "q99_floor": 1e-4})
    assert not result["passed"]


def _split() -> dict[str, object]:
    return {"splits": {"train": ["train"], "validation": [f"v{i}" for i in range(30)], "test_locked": ["test"]}}


def test_validation_test_leakage_is_rejected() -> None:
    requested = [f"v{i}" for i in range(29)] + ["test"]
    with pytest.raises(Phase2EvaluationError):
        assert_validation_only(requested, _split())


def test_validation_order_mutation_is_rejected() -> None:
    requested = list(reversed(_split()["splits"]["validation"]))  # type: ignore[index]
    with pytest.raises(Phase2EvaluationError):
        assert_validation_only(requested, _split())


def _replay_record(index: int, *, success: bool = True, q99: float = 0.0) -> dict[str, object]:
    return {"trajectory_id": f"v{index}", "expected_success": True,
            "success_label_source": "success_only_corpus_plus_terminal_transition_detector",
            "success_label_recorded": False, "replayed_success": success,
            "success_repetition_1": success, "success_repetition_2": success, "q99_state_deviation": q99}


def test_full_replay_requires_all_30() -> None:
    with pytest.raises(Phase2EvaluationError, match="30/30"):
        qualify_full_replay([_replay_record(i) for i in range(29)], 0.0,
                            {"success_agreement_count": 30, "full_replay_q99_multiplier": 3, "q99_floor": 1e-4})


def test_success_nondeterminism_fails() -> None:
    records = [_replay_record(i) for i in range(30)]
    records[0]["success_repetition_2"] = False
    result = qualify_full_replay(records, 0.0,
        {"success_agreement_count": 30, "full_replay_q99_multiplier": 3, "q99_floor": 1e-4})
    assert not result["passed"]


def test_full_replay_rejects_unprovenanced_success_labels() -> None:
    records = [_replay_record(i) for i in range(30)]
    records[0].pop("success_label_source")
    with pytest.raises(Phase2EvaluationError, match="provenance"):
        qualify_full_replay(records, 0.0,
            {"success_agreement_count": 30, "full_replay_q99_multiplier": 3, "q99_floor": 1e-4})


@pytest.mark.parametrize("value,expected", [(-0.1, -1.0), (0.1, 1.0)])
def test_gripper_sign_conversion(value: float, expected: float) -> None:
    assert normalize_gripper_action(value) == expected


@pytest.mark.parametrize("value", [0.0, np.nan])
def test_invalid_gripper_output_is_rejected(value: float) -> None:
    with pytest.raises(Phase2EvaluationError):
        normalize_gripper_action(value)


def test_hidden_arm_clipping_is_rejected() -> None:
    with pytest.raises(Phase2EvaluationError, match="clipping"):
        validate_arm_action(np.array([1.01, 0, 0, 0, 0, 0]))


def _reference_repetition(successes: int) -> list[dict[str, object]]:
    return [{"success": index < successes, "arm_actions": [[0.0] * 6], "gripper_commands": [-1.0],
             "numerical_failure": False, "evaluator_clipping": False} for index in range(50)]


def test_reference_44_of_50_fails() -> None:
    result = qualify_reference([_reference_repetition(44), _reference_repetition(44)],
                               {"repeat_count": 2, "rollout_count": 50, "minimum_success_count": 45})
    assert not result["passed"]


def test_reference_45_of_50_passes() -> None:
    result = qualify_reference([_reference_repetition(45), _reference_repetition(45)],
                               {"repeat_count": 2, "rollout_count": 50, "minimum_success_count": 45})
    assert result["passed"]


def test_reference_repeat_nondeterminism_fails() -> None:
    first, second = _reference_repetition(45), _reference_repetition(45)
    second[0]["success"], second[49]["success"] = False, True
    assert not qualify_reference([first, second], {"repeat_count": 2, "rollout_count": 50,
                                                   "minimum_success_count": 45})["passed"]


def test_undeclared_reference_override_is_rejected() -> None:
    with pytest.raises(ReferencePolicyError, match="undeclared"):
        apply_audited_overrides({"train": {"data": "a"}}, {"train.cuda": False}, ["train.data"])


def test_rollout_metric_checkpoint_selection_is_rejected() -> None:
    with pytest.raises(ReferencePolicyError, match="rollout"):
        select_checkpoint([{"epoch": 1, "trajectory_validation_loss": 1.0, "checkpoint": "a", "rollout_success": 1.0}])


def test_earliest_minimum_checkpoint_is_selected() -> None:
    records = [{"epoch": 3, "trajectory_validation_loss": 0.5, "checkpoint": "late"},
               {"epoch": 2, "trajectory_validation_loss": 0.5, "checkpoint": "early"}]
    assert select_checkpoint(records)["checkpoint"] == "early"


def test_checkpoint_mutation_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"model")
    with pytest.raises(ReferencePolicyError, match="changed"):
        validate_checkpoint(checkpoint, 100, "0" * 64)


def test_seed_manifest_is_deterministic_and_unique() -> None:
    first = paired_initial_state_seeds(20260724, 50)
    assert first == paired_initial_state_seeds(20260724, 50) and len(set(first)) == 50


def test_hdf5_evidence_staging_is_rejected(tmp_path: Path) -> None:
    run = tmp_path / "artifacts" / "phase2" / "runs" / "20260101T000000Z"
    run.mkdir(parents=True)
    dataset = run / "data.hdf5"
    dataset.write_bytes(b"x")
    with pytest.raises(EvidencePushError, match="HDF5"):
        validate_evidence_paths(tmp_path, [dataset], 100)


def test_oversized_evidence_staging_is_rejected(tmp_path: Path) -> None:
    run = tmp_path / "artifacts" / "phase2" / "runs" / "20260101T000000Z"
    run.mkdir(parents=True)
    artifact = run / "record.json"
    artifact.write_bytes(b"xx")
    with pytest.raises(EvidencePushError, match="oversized"):
        validate_evidence_paths(tmp_path, [artifact], 1)


def test_token_leakage_is_rejected(tmp_path: Path) -> None:
    run = tmp_path / "artifacts" / "phase2" / "runs" / "20260101T000000Z"
    run.mkdir(parents=True)
    artifact = run / "record.json"
    artifact.write_text("github_" + "pat_secret")
    with pytest.raises(EvidencePushError, match="token"):
        validate_evidence_paths(tmp_path, [artifact], 100)
