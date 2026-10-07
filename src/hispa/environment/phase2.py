"""Real Robosuite adapter and Phase 2 runtime/action/reset validation."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np

from hispa.environment.legacy_assets import (
    LegacyAssetError,
    provision_legacy_panda_visual_assets,
    provision_recorded_model_xml_assets,
    resolve_recorded_model_xml,
)


def _close_environment(environment: Any) -> None:
    """Robomimic has no close method; release its underlying Robosuite env."""
    close = getattr(environment, "close", None)
    if not callable(close):
        close = getattr(getattr(environment, "env", None), "close", None)
    if callable(close):
        close()


class Phase2RuntimeError(RuntimeError):
    """Raised when a pinned real simulator invariant is not met."""


_RIGHT_CONTROLLER_FIELDS = (
    "input_max",
    "input_min",
    "output_max",
    "output_min",
    "input_type",
    "input_ref_frame",
)
_EEF_LINEAR_VELOCITY_SUFFIX = "eef_vel_lin"
_EEF_ANGULAR_VELOCITY_SUFFIX = "eef_vel_ang"
_EEF_POSITION_SUFFIX = "eef_pos"


def _right_arm_config(config: Any) -> Mapping[str, Any] | None:
    """Return the right-arm leaf from supported Robosuite config layouts."""
    if not isinstance(config, Mapping):
        return None
    candidates = (
        config.get("right"),
        config.get("arms", {}).get("right") if isinstance(config.get("arms"), Mapping) else None,
    )
    body_parts = config.get("body_parts")
    if isinstance(body_parts, Mapping):
        candidates += (
            body_parts.get("right"),
            body_parts.get("arms", {}).get("right")
            if isinstance(body_parts.get("arms"), Mapping)
            else None,
        )
    return next((candidate for candidate in candidates if isinstance(candidate, Mapping)), None)


def _evidence_value(value: Any) -> Any:
    """Convert a controller value to deterministic JSON-compatible evidence."""
    if isinstance(value, Mapping):
        return {str(key): _evidence_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_evidence_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise Phase2RuntimeError(f"controller field has unsupported runtime type {type(value).__name__}")


def _controller_values_equal(declared: Any, runtime: Any) -> bool:
    if isinstance(declared, str) or isinstance(runtime, str):
        return declared == runtime
    try:
        left = np.asarray(declared)
        right = np.asarray(runtime)
        left, right = np.broadcast_arrays(left, right)
    except (TypeError, ValueError):
        return declared == runtime
    return bool(np.array_equal(left, right))


def resolve_right_arm_controller_contract(robot: Any) -> tuple[dict[str, Any], dict[str, str], bool | None]:
    """Resolve declared and effective OSC_POSE fields without inventing defaults.

    Robosuite 1.5.1 retains the dataset's sparse composite configuration while
    the instantiated part controller holds effective constructor defaults. Both
    layers are audited, and any overlapping values must agree.
    """
    composite = _right_arm_config(getattr(robot, "composite_controller_config", None))
    postprocessed = _right_arm_config(getattr(robot, "part_controller_config", None))
    part_controllers = getattr(robot, "part_controllers", None)
    runtime = part_controllers.get("right") if isinstance(part_controllers, Mapping) else None
    if composite is None or postprocessed is None or runtime is None:
        raise Phase2RuntimeError("right-arm controller declaration, postprocessed config, or runtime instance is unavailable")

    declared_types = [source.get("type") for source in (composite, postprocessed) if source.get("type") is not None]
    runtime_name = getattr(runtime, "name", None)
    if isinstance(runtime_name, str):
        declared_types.append(runtime_name)
    if not declared_types or any(value != "OSC_POSE" for value in declared_types):
        raise Phase2RuntimeError("constructed controller is not consistently OSC_POSE")

    legacy_delta_values = [source.get("control_delta") for source in (composite, postprocessed)
                           if "control_delta" in source]
    if any(not isinstance(value, (bool, np.bool_)) for value in legacy_delta_values):
        raise Phase2RuntimeError("legacy control_delta declaration is not boolean")
    if legacy_delta_values and len(set(bool(value) for value in legacy_delta_values)) != 1:
        raise Phase2RuntimeError("legacy control_delta declarations contradict each other")
    legacy_delta = bool(legacy_delta_values[0]) if legacy_delta_values else None

    resolved = _evidence_value(composite)
    if not isinstance(resolved, dict):  # pragma: no cover - guaranteed by _right_arm_config
        raise Phase2RuntimeError("right-arm controller declaration is not a mapping")
    resolved["type"] = "OSC_POSE"
    sources: dict[str, str] = {"type": "declared_and_instantiated" if isinstance(runtime_name, str) else "declared"}
    for field in _RIGHT_CONTROLLER_FIELDS:
        declarations = [(name, source[field]) for name, source in (
            ("composite_controller_config", composite),
            ("part_controller_config", postprocessed),
        ) if field in source]
        runtime_value = getattr(runtime, field, None)
        runtime_available = runtime_value is not None
        if not runtime_available:
            if not declarations:
                raise Phase2RuntimeError(f"OSC_POSE runtime field {field} is unresolved")
            runtime_value = declarations[-1][1]
            field_source = declarations[-1][0]
        else:
            field_source = "instantiated_right_arm_controller"
        if field in {"input_max", "input_min", "output_max", "output_min"}:
            try:
                finite = np.isfinite(np.asarray(runtime_value, dtype=np.float64)).all()
            except (TypeError, ValueError) as exc:
                raise Phase2RuntimeError(f"OSC_POSE {field} is not numeric") from exc
            if not finite:
                raise Phase2RuntimeError(f"OSC_POSE {field} contains non-finite values")
        if runtime_available:
            for name, declared in declarations:
                if not _controller_values_equal(declared, runtime_value):
                    raise Phase2RuntimeError(f"OSC_POSE {field} contradicts {name}")
        resolved[field] = _evidence_value(runtime_value)
        sources[field] = field_source

    if legacy_delta is not None:
        expected_input_type = "delta" if legacy_delta else "absolute"
        if resolved["input_type"] != expected_input_type:
            raise Phase2RuntimeError("legacy control_delta and effective input_type contradict each other")
    return resolved, sources, legacy_delta


def _distribution_commit(distribution: str) -> str | None:
    try:
        text = importlib.metadata.distribution(distribution).read_text("direct_url.json")
        payload = json.loads(text) if text else {}
        return payload.get("vcs_info", {}).get("commit_id")
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError):
        return None


def validate_runtime_lock(config: dict[str, Any]) -> dict[str, Any]:
    if platform.system() != "Linux" or not Path("/kaggle").exists():
        raise Phase2RuntimeError("scientific Phase 2 execution requires the locked Linux runtime")
    installed = {
        "robosuite": importlib.metadata.version("robosuite"),
        "robomimic": importlib.metadata.version("robomimic"),
        "mujoco": importlib.metadata.version("mujoco"),
    }
    for name in installed:
        expected = str(config[f"{name}_version"])
        if installed[name] != expected:
            raise Phase2RuntimeError(f"{name} version {installed[name]} does not match locked {expected}")
    commits = {name: _distribution_commit(name) for name in ("robosuite", "robomimic")}
    for name, commit in commits.items():
        if commit != config[f"{name}_commit"]:
            raise Phase2RuntimeError(f"{name} source commit is absent or does not match the lock")
    packages = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        record = distribution.read_text("RECORD")
        packages.append({"name": name, "version": distribution.version,
                         "record_sha256": hashlib.sha256(record.encode()).hexdigest() if record else "UNRESOLVED"})
    packages.sort(key=lambda item: (str(item["name"]).lower(), str(item["version"])))
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True, capture_output=True, timeout=10, check=True,
        ).stdout.strip().splitlines()
    except (FileNotFoundError, subprocess.SubprocessError):
        gpu = []
    try:
        torch = importlib.import_module("torch")
        cuda = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "gpu_available": torch.cuda.is_available()}
    except ImportError:
        cuda = {"torch": "UNRESOLVED", "cuda_runtime": "UNRESOLVED", "cudnn": "UNRESOLVED", "gpu_available": False}
    os_release_path = Path("/etc/os-release")
    os_release = os_release_path.read_text(encoding="utf-8") if os_release_path.is_file() else "UNRESOLVED"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "kernel": platform.release(), "libc": platform.libc_ver(),
        "os_release": os_release,
        "installed": installed,
        "source_commits": commits,
        "packages": packages,
        "cuda": cuda,
        "gpu_and_driver": gpu,
    }


def require_real_environment(environment: Any) -> None:
    module = type(environment).__module__
    if isinstance(environment, Mock) or module.startswith("unittest.mock"):
        raise Phase2RuntimeError("mock environment is forbidden in scientific Phase 2 commands")
    if not (module.startswith("robomimic") or module.startswith("robosuite")):
        raise Phase2RuntimeError(f"non-Robosuite environment is forbidden: {module}")
    if not callable(getattr(environment, "step", None)) or not callable(getattr(environment, "reset_to", None)):
        raise Phase2RuntimeError("real environment lacks reset_to or step")


def initialize_robomimic_observation_registry(observation_keys: tuple[str, ...]) -> dict[str, list[str]]:
    """Initialize Robomimic's global modality map from the generated schema."""
    if not observation_keys or len(observation_keys) != len(set(observation_keys)):
        raise Phase2RuntimeError("observation registry requires unique generated schema keys")
    if any(not isinstance(key, str) or not key for key in observation_keys):
        raise Phase2RuntimeError("observation registry contains an invalid generated schema key")
    obs_utils = importlib.import_module("robomimic.utils.obs_utils")
    initializer = getattr(obs_utils, "initialize_obs_utils_with_obs_specs", None)
    if not callable(initializer):
        raise Phase2RuntimeError("pinned Robomimic observation initializer is unavailable")
    specification = {"obs": {"low_dim": list(observation_keys), "rgb": [], "depth": []}}
    initializer(specification)
    mapping = getattr(obs_utils, "OBS_KEYS_TO_MODALITIES", None)
    if not isinstance(mapping, Mapping) or any(mapping.get(key) != "low_dim" for key in observation_keys):
        raise Phase2RuntimeError("Robomimic observation registry initialization did not take effect")
    return specification["obs"]


def runtime_eef_velocity(robot: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read the pinned Robosuite EEF velocity implementation at current state."""
    velocities = getattr(robot, "_hand_total_velocity", None)
    if not isinstance(velocities, Mapping) or "right" not in velocities:
        raise Phase2RuntimeError("Robosuite right-arm EEF velocity source is unavailable")
    value = np.asarray(velocities["right"], dtype=np.float64).reshape(-1)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise Phase2RuntimeError("Robosuite right-arm EEF velocity is not finite 6-D data")
    return value[:3].copy(), value[3:].copy()


def validate_eef_velocity_implementation(robot: Any) -> dict[str, Any]:
    """Independently reconstruct Robosuite's Jacobian-based EEF velocity."""
    linear, angular = runtime_eef_velocity(robot)
    sim = getattr(robot, "sim", None)
    model = getattr(robot, "robot_model", None)
    eef_names = getattr(model, "eef_name", None)
    indices = getattr(robot, "_ref_joint_vel_indexes", None)
    split = getattr(robot, "_joint_split_idx", None)
    if sim is None or not isinstance(eef_names, Mapping) or "right" not in eef_names:
        raise Phase2RuntimeError("EEF velocity Jacobian source metadata is unavailable")
    if (not isinstance(indices, (list, tuple, np.ndarray))
            or not isinstance(split, (int, np.integer)) or int(split) <= 0):
        raise Phase2RuntimeError("right-arm velocity-index layout is unresolved")
    right_indices = np.asarray(indices[:int(split)], dtype=np.int64)
    qvel = np.asarray(sim.data.qvel[right_indices], dtype=np.float64)
    body_name = eef_names["right"]
    jacobian_linear = np.asarray(sim.data.get_body_jacp(body_name), dtype=np.float64).reshape(3, -1)
    jacobian_angular = np.asarray(sim.data.get_body_jacr(body_name), dtype=np.float64).reshape(3, -1)
    independent = np.concatenate((
        jacobian_linear[:, right_indices].dot(qvel),
        jacobian_angular[:, right_indices].dot(qvel),
    ))
    canonical = np.concatenate((linear, angular))
    tolerance = max(10 * np.finfo(canonical.dtype).eps, 1e-7)
    maximum_error = float(np.max(np.abs(canonical - independent)))
    if not np.isfinite(independent).all() or maximum_error > tolerance:
        raise Phase2RuntimeError("independent EEF velocity reconstruction disagrees with Robosuite")
    return {
        "source": "robosuite.robots.robot.Robot._hand_total_velocity[right]",
        "independent_reconstruction": "MuJoCo body Jacobians multiplied by right-arm joint velocities",
        "canonical_vector_sha256": hashlib.sha256(canonical.tobytes()).hexdigest(),
        "independent_vector_sha256": hashlib.sha256(independent.tobytes()).hexdigest(),
        "maximum_absolute_error": maximum_error,
        "tolerance": tolerance,
        "passed": True,
    }


def validate_eef_position_implementation(robot: Any) -> dict[str, Any]:
    """Compare Robosuite's canonical right EEF position with MuJoCo body state."""
    positions = getattr(robot, "_hand_pos", None)
    canonical_value = positions.get("right") if isinstance(positions, Mapping) else positions
    canonical = np.asarray(canonical_value, dtype=np.float64).reshape(-1)
    sim = getattr(robot, "sim", None); model = getattr(robot, "robot_model", None)
    eef_names = getattr(model, "eef_name", None)
    body_name = eef_names.get("right") if isinstance(eef_names, Mapping) else eef_names
    if canonical.shape != (3,) or not np.isfinite(canonical).all() or sim is None or not isinstance(body_name, str):
        raise Phase2RuntimeError("right-arm EEF position source metadata is unavailable")
    getter = getattr(sim.data, "get_body_xpos", None)
    if callable(getter):
        independent = np.asarray(getter(body_name), dtype=np.float64).reshape(-1)
    else:
        body_id = int(sim.model.body_name2id(body_name))
        independent = np.asarray(sim.data.body_xpos[body_id], dtype=np.float64).reshape(-1)
    tolerance = max(10 * np.finfo(canonical.dtype).eps, 1e-7)
    maximum_error = float(np.max(np.abs(canonical - independent))) if independent.shape == (3,) else float("inf")
    if independent.shape != (3,) or not np.isfinite(independent).all() or maximum_error > tolerance:
        raise Phase2RuntimeError("independent EEF position reconstruction disagrees with Robosuite")
    return {
        "source": "robosuite.robots.robot.Robot._hand_pos[right]",
        "independent_reconstruction": "MuJoCo EEF body position",
        "canonical_vector_sha256": hashlib.sha256(canonical.tobytes()).hexdigest(),
        "independent_vector_sha256": hashlib.sha256(independent.tobytes()).hexdigest(),
        "maximum_absolute_error": maximum_error, "tolerance": tolerance, "passed": True,
    }


@dataclass
class RobosuiteAdapter:
    environment: Any
    expected_gripper_speed: float | None = None
    observation_keys: tuple[str, ...] = ()
    pending_reset_seed: int | None = None
    legacy_asset_compatibility: dict[str, Any] | None = None
    legacy_asset_root: Path | None = None
    model_xml_resolutions: list[dict[str, Any]] | None = None

    @classmethod
    def build(
        cls,
        env_metadata: dict[str, Any],
        *,
        observation_keys: tuple[str, ...],
        seed: int | None = None,
        enable_legacy_panda_xml_assets: bool = False,
        expected_lite_physics: bool | None = None,
    ) -> "RobosuiteAdapter":
        initialize_robomimic_observation_registry(observation_keys)
        module = importlib.import_module("robomimic.envs.env_robosuite")
        env_name = env_metadata.get("env_name")
        env_kwargs = env_metadata.get("env_kwargs")
        if not isinstance(env_name, str) or not isinstance(env_kwargs, dict):
            raise Phase2RuntimeError("raw corpus lacks env_name or env_kwargs")
        if seed is not None:
            if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
                    or not 0 <= int(seed) <= np.iinfo(np.uint32).max):
                raise Phase2RuntimeError("reset seed must be an unsigned 32-bit integer")
        construction_kwargs = dict(env_kwargs)
        if expected_lite_physics is not None:
            declared_lite_physics = construction_kwargs.get("lite_physics")
            if (
                declared_lite_physics is not None
                and type(declared_lite_physics) is not bool
            ):
                raise Phase2RuntimeError("lite_physics must be an explicit boolean")
            if (
                declared_lite_physics is not None
                and declared_lite_physics is not expected_lite_physics
            ):
                raise Phase2RuntimeError(
                    "environment metadata conflicts with the V5 lite_physics lock"
                )
            construction_kwargs["lite_physics"] = expected_lite_physics
        environment = module.EnvRobosuite(
            env_name=env_name,
            render=False,
            render_offscreen=False,
            use_image_obs=False,
            use_depth_obs=False,
            **construction_kwargs,
        )
        require_real_environment(environment)
        base = getattr(environment, "env", environment)
        if (
            expected_lite_physics is not None
            and bool(getattr(base, "lite_physics", not expected_lite_physics))
            is not expected_lite_physics
        ):
            _close_environment(environment)
            raise Phase2RuntimeError(
                "constructed environment violates the V5 lite_physics lock"
            )
        grippers = base.robots[0].gripper
        gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
        compatibility: dict[str, Any] | None = None
        legacy_root: Path | None = None
        if enable_legacy_panda_xml_assets:
            # The legacy XML names Panda visual STL files removed after
            # Robosuite v1.3. Provision only their locked bytes outside the
            # installed pinned 1.5.1 package.
            legacy_root = Path(tempfile.gettempdir()) / "hispa-legacy-panda-assets-v1"
            try:
                compatibility = provision_legacy_panda_visual_assets(legacy_root)
            except LegacyAssetError as error:
                _close_environment(environment)
                raise Phase2RuntimeError(f"legacy Panda XML compatibility provisioning failed: {error}") from error
        return cls(
            environment=environment,
            expected_gripper_speed=float(gripper.speed),
            observation_keys=observation_keys,
            pending_reset_seed=None if seed is None else int(seed),
            legacy_asset_compatibility=compatibility,
            legacy_asset_root=legacy_root,
            model_xml_resolutions=[],
        )

    def reset(self) -> dict[str, np.ndarray]:
        """Hard-reset the pinned runtime, applying a one-shot deterministic seed.

        Robosuite's pinned Lift constructor does not accept ``seed`` even though
        its MujocoEnv base owns ``seed`` and ``rng``. Its object-placement
        sampler also consumes NumPy's legacy process-global RNG. Apply both
        sources immediately around reset, then restore the caller's global RNG
        state so one environment cannot perturb later seed namespaces.
        """
        seed = self.pending_reset_seed
        if seed is None:
            observation = self.environment.reset()
        else:
            base = getattr(self.environment, "env", self.environment)
            legacy_state = np.random.get_state()
            try:
                base.seed = seed
                base.rng = np.random.default_rng(seed)
                np.random.seed(seed)
                observation = self.environment.reset()
            finally:
                np.random.set_state(legacy_state)
            self.pending_reset_seed = None
        if not isinstance(observation, Mapping):
            raise Phase2RuntimeError("runtime reset did not return an observation mapping")
        self._assert_gripper_speed("after reset")
        return self._complete_observation(observation)

    def observation_derivation_contract(self) -> dict[str, dict[str, Any]]:
        contract: dict[str, dict[str, Any]] = {}
        for key in self.observation_keys:
            if key.endswith(_EEF_LINEAR_VELOCITY_SUFFIX):
                component = "linear[0:3]"
            elif key.endswith(_EEF_ANGULAR_VELOCITY_SUFFIX):
                component = "angular[3:6]"
            elif key.endswith(_EEF_POSITION_SUFFIX):
                contract[key] = {
                    "classification": "kinematically_derived",
                    "source": "robosuite.robots.robot.Robot._hand_pos[right]",
                    "component": "position[0:3]",
                    "parents": ["MuJoCo simulator state", "robot model XML"],
                    "recomputation": "hispa.environment.phase2.validate_eef_position_implementation",
                }
                continue
            else:
                continue
            contract[key] = {
                "classification": "kinematically_derived",
                "source": "robosuite.robots.robot.Robot._hand_total_velocity[right]",
                "component": component,
                "parents": ["MuJoCo EEF body Jacobian", "right-arm joint velocity"],
                "recomputation": "hispa.environment.phase2.validate_eef_velocity_implementation",
            }
        return contract

    def validate_observation_derivations(self) -> dict[str, Any]:
        base = getattr(self.environment, "env", self.environment)
        velocity_contract = self.observation_derivation_contract()
        if velocity_contract:
            velocity_keys = [key for key in velocity_contract if key.endswith(
                (_EEF_LINEAR_VELOCITY_SUFFIX, _EEF_ANGULAR_VELOCITY_SUFFIX)
            )]
            position_keys = [key for key in velocity_contract if key.endswith(_EEF_POSITION_SUFFIX)]
            validation = validate_eef_velocity_implementation(base.robots[0]) if velocity_keys else {
                "passed": True, "not_required": True,
            }
            position_validation = validate_eef_position_implementation(base.robots[0]) if position_keys else {
                "passed": True, "not_required": True,
            }
        else:
            validation = {"passed": True, "not_required": True}
            position_validation = {"passed": True, "not_required": True}
        return {"features": velocity_contract, "eef_velocity": validation,
                "eef_position": position_validation, "passed": True}

    def _complete_observation(self, observation: Mapping[str, Any]) -> dict[str, np.ndarray]:
        result = {str(key): np.asarray(value) for key, value in observation.items()}
        velocity_keys = [key for key in self.observation_keys
                         if key.endswith((_EEF_LINEAR_VELOCITY_SUFFIX, _EEF_ANGULAR_VELOCITY_SUFFIX))]
        if not velocity_keys:
            return result
        base = getattr(self.environment, "env", self.environment)
        linear, angular = runtime_eef_velocity(base.robots[0])
        for key in velocity_keys:
            expected = linear if key.endswith(_EEF_LINEAR_VELOCITY_SUFFIX) else angular
            if key in result:
                tolerance = max(10 * np.finfo(expected.dtype).eps, 1e-7)
                actual = np.asarray(result[key], dtype=np.float64).reshape(-1)
                if (actual.shape != (3,) or not np.isfinite(actual).all()
                        or float(np.max(np.abs(actual - expected))) > tolerance):
                    raise Phase2RuntimeError(f"runtime observation {key} contradicts simulator kinematics")
            else:
                result[key] = expected
        return result

    def observation_from_state(self, state: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]:
        payload: dict[str, Any] = {"states": np.asarray(state)}
        if model_xml is not None:
            if self.legacy_asset_root is None:
                payload["model"] = model_xml
            else:
                package = importlib.import_module("robosuite")
                current_root = Path(package.__file__).resolve().parent / "models" / "assets"
                try:
                    resolved_xml, attestation = resolve_recorded_model_xml(
                        model_xml,
                        current_asset_root=current_root,
                        compatibility_asset_root=self.legacy_asset_root,
                    )
                except LegacyAssetError as error:
                    raise Phase2RuntimeError(f"recorded model XML asset resolution failed: {error}") from error
                payload["model"] = resolved_xml
                if self.model_xml_resolutions is not None:
                    self.model_xml_resolutions.append(attestation)
        result = self.environment.reset_to(payload)
        if not isinstance(result, dict):
            result = self.environment.get_observation()
        return self._complete_observation(result)

    def preflight_recorded_model_xml_assets(self, model_xmls: list[str] | tuple[str, ...]) -> dict[str, Any]:
        """Resolve the complete selected XML asset inventory before any replay.

        It deliberately accepts only the already selected (validation) XMLs;
        callers must never use this structural preflight to inspect locked-test
        data.
        """
        if self.legacy_asset_root is None:
            raise Phase2RuntimeError("recorded-model XML compatibility layer was not enabled")
        package = importlib.import_module("robosuite")
        current_root = Path(package.__file__).resolve().parent / "models" / "assets"
        try:
            compatibility = provision_recorded_model_xml_assets(
                self.legacy_asset_root, model_xmls, current_asset_root=current_root,
            )
        except LegacyAssetError as error:
            raise Phase2RuntimeError(f"recorded model XML asset preflight failed: {error}") from error
        self.legacy_asset_compatibility = compatibility
        return compatibility

    def restore(self, state: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]:
        return self.observation_from_state(state, model_xml)

    def transition_observation(self, state: np.ndarray, action: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]:
        self.restore(state, model_xml)
        observation, _, _, _ = self.step(action)
        return {str(key): np.asarray(value) for key, value in observation.items()}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._assert_gripper_speed("before action")
        before = self.sim_state()
        observation, reward, done, info = self.environment.step(np.asarray(action, dtype=np.float64))
        after = self.sim_state()
        self._assert_gripper_speed("after action")
        if np.any(action != 0.0) and np.array_equal(before, after):
            raise Phase2RuntimeError("nonzero action produced a zero-step rollout")
        return self._complete_observation(observation), reward, done, info

    def _assert_gripper_speed(self, location: str) -> None:
        if self.expected_gripper_speed is None:
            return
        base = getattr(self.environment, "env", self.environment)
        grippers = base.robots[0].gripper
        gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
        if float(gripper.speed) != self.expected_gripper_speed:
            raise Phase2RuntimeError(f"gripper speed changed {location}")

    def sim_state(self) -> np.ndarray:
        base = getattr(self.environment, "env", self.environment)
        state = base.sim.get_state().flatten()
        value = np.asarray(state, dtype=np.float64)
        if not np.isfinite(value).all():
            raise Phase2RuntimeError("simulator returned non-finite state")
        return value

    def integration_state(self) -> np.ndarray:
        """Capture MuJoCo's complete integration state for exact continuation."""
        import mujoco

        base = getattr(self.environment, "env", self.environment)
        model = getattr(base.sim.model, "_model", None)
        data = getattr(base.sim.data, "_data", None)
        if model is None or data is None:
            raise Phase2RuntimeError(
                "MuJoCo integration-state pointers are unavailable"
            )
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        size = int(mujoco.mj_stateSize(model, spec))
        if size <= 0:
            raise Phase2RuntimeError("MuJoCo integration-state size is invalid")
        value = np.empty(size, dtype=np.float64)
        mujoco.mj_getState(model, data, value, spec)
        if not np.isfinite(value).all():
            raise Phase2RuntimeError("MuJoCo integration state is non-finite")
        return value

    def model_xml(self) -> str:
        """Capture generated MJCF without the compiled-model writer's rounding."""
        import mujoco
        from xml.etree import ElementTree

        base = getattr(self.environment, "env", self.environment)
        xml = base.model.get_xml()
        if not isinstance(xml, str) or not xml.strip():
            raise Phase2RuntimeError("generated model XML is unavailable")
        model = base.sim.model._model
        # reset()/visualize() changes site colors in mjModel, not generated MJCF.
        tree = ElementTree.fromstring(xml)
        for site in tree.findall('.//worldbody//site'):
            name = site.get('name')
            if name:
                index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
                if index < 0:
                    raise Phase2RuntimeError(f"generated XML site is absent from runtime: {name}")
                site.set('rgba', ' '.join(format(float(v), '.17g') for v in model.site_rgba[index]))
        xml = ElementTree.tostring(tree, encoding='unicode')
        rebuilt = mujoco.MjModel.from_xml_string(xml)
        # Refuse to serialize a model with unrepresented runtime mutations.
        # Check every numerical array, including visual and executable physics data.
        for name in dir(model):
            actual = getattr(model, name)
            if isinstance(actual, np.ndarray) and actual.dtype.kind in 'biuf':
                restored = getattr(rebuilt, name)
                if not np.array_equal(actual, restored):
                    raise Phase2RuntimeError(f"generated XML differs from runtime model array: {name}")
        for name in dir(model.opt):
            actual = getattr(model.opt, name)
            if isinstance(actual, (int, float, np.ndarray)) and not np.array_equal(actual, getattr(rebuilt.opt, name)):
                raise Phase2RuntimeError(f"generated XML differs from runtime model option: {name}")
        return xml

    def restore_with_integration_state(
        self,
        state: np.ndarray,
        integration_state: np.ndarray,
        model_xml: str | None,
    ) -> dict[str, np.ndarray]:
        """Restore compact compatibility state, then the complete integration state."""
        import mujoco

        self.observation_from_state(state, model_xml)
        base = getattr(self.environment, "env", self.environment)
        model = getattr(base.sim.model, "_model", None)
        data = getattr(base.sim.data, "_data", None)
        if model is None or data is None:
            raise Phase2RuntimeError(
                "MuJoCo integration-state pointers are unavailable during restore"
            )
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        expected = int(mujoco.mj_stateSize(model, spec))
        value = np.asarray(integration_state, dtype=np.float64).reshape(-1)
        if value.size != expected or not np.isfinite(value).all():
            raise Phase2RuntimeError(
                "recorded MuJoCo integration state has the wrong size or non-finite values"
            )
        mujoco.mj_setState(model, data, value, spec)
        base.sim.forward()
        observation = self.environment.get_observation()
        if not isinstance(observation, Mapping):
            raise Phase2RuntimeError(
                "runtime full-state restore did not return an observation mapping"
            )
        return self._complete_observation(observation)

    def success(self) -> bool:
        value = self.environment.is_success()
        if isinstance(value, dict):
            return bool(value.get("task", value.get("success", False)))
        return bool(value)

    def close(self) -> None:
        _close_environment(self.environment)


def capture_controller_contract(adapter: RobosuiteAdapter) -> dict[str, Any]:
    base = getattr(adapter.environment, "env", adapter.environment)
    robot = base.robots[0]
    controller = robot.composite_controller
    config = getattr(robot, "composite_controller_config", None)
    if not isinstance(config, dict):
        raise Phase2RuntimeError("nested BASIC/right/OSC_POSE controller configuration is unavailable")
    serialized = json.loads(json.dumps(config, default=str))
    if serialized.get("type") != "BASIC":
        raise Phase2RuntimeError("constructed composite controller is not BASIC")
    right, right_sources, legacy_control_delta = resolve_right_arm_controller_contract(robot)
    grippers = robot.gripper
    gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
    speed = getattr(gripper, "speed", None)
    if speed is None:
        raise Phase2RuntimeError("dataset-native gripper speed is unresolved")
    model = base.sim.model
    objects = list(getattr(base.model, "mujoco_objects", []))
    action_low, action_high = base.action_spec
    action_low, action_high = np.asarray(action_low), np.asarray(action_high)
    if action_low.shape != (7,) or action_high.shape != (7,) or not np.allclose(action_low, -1.0) or not np.allclose(action_high, 1.0):
        raise Phase2RuntimeError("constructed environment does not expose the locked normalized 7-D action range")
    return {
        "composite_type": serialized.get("type"),
        "right_controller": right,
        "right_controller_field_sources": right_sources,
        "legacy_control_delta": legacy_control_delta,
        "control_frequency": getattr(base, "control_freq", None),
        "model_timestep": getattr(base, "model_timestep", None),
        "control_timestep": getattr(base, "control_timestep", None),
        "hard_reset": bool(getattr(base, "hard_reset", False)),
        "lite_physics": bool(getattr(base, "lite_physics", False)),
        "gripper_speed": float(speed),
        "actuator_control_limits": np.asarray(model.actuator_ctrlrange).tolist(),
        "policy_action_low": action_low.tolist(), "policy_action_high": action_high.tolist(),
        "reset_initial_joint_position": np.asarray(robot.init_qpos).tolist(),
        "gripper_rotation_offset": np.asarray(gripper.rotation_offset).tolist(),
        "state_layout": {
            "nq": int(model.nq),
            "nv": int(model.nv),
            "flattened_dimension": int(adapter.sim_state().size),
            "integration_state_spec": "mjSTATE_INTEGRATION",
            "integration_state_dimension": int(adapter.integration_state().size),
        },
        "source_hashes": _source_hashes(base, robot, robot.robot_model, controller, gripper, *objects),
        "success_detector": f"{type(base).__module__}.{type(base).__qualname__}._check_success",
    }


def validate_gripper_reset_stability(adapter: RobosuiteAdapter, expected_speed: float, reset_count: int) -> dict[str, Any]:
    base = getattr(adapter.environment, "env", adapter.environment)
    if not bool(getattr(base, "hard_reset", False)):
        raise Phase2RuntimeError("100-reset gripper qualification requires real hard resets")
    observed: list[float] = []
    for _ in range(reset_count):
        adapter.reset()
        grippers = base.robots[0].gripper
        gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
        speed = float(gripper.speed)
        observed.append(speed)
        if speed != expected_speed:
            raise Phase2RuntimeError("gripper speed reverted during hard-reset stress test")
    return {"reset_count": reset_count, "expected_speed": expected_speed, "observed_unique": sorted(set(observed)), "passed": True}


def validate_action_semantics(adapter: RobosuiteAdapter, controller_contract: dict[str, Any]) -> dict[str, Any]:
    right = controller_contract["right_controller"]
    if right.get("input_type") != "delta" or right.get("input_ref_frame") != "world":
        raise Phase2RuntimeError("OSC_POSE action delta/frame semantics differ from the locked contract")
    low = np.asarray(right["input_min"], dtype=float).reshape(-1)
    high = np.asarray(right["input_max"], dtype=float).reshape(-1)
    output_low = np.asarray(right["output_min"], dtype=float).reshape(-1)
    output_high = np.asarray(right["output_max"], dtype=float).reshape(-1)
    if any(value.size not in (1, 6) for value in (low, high, output_low, output_high)):
        raise Phase2RuntimeError("controller scale vectors do not describe six arm dimensions")
    base = getattr(adapter.environment, "env", adapter.environment)
    grippers = base.robots[0].gripper
    gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
    previous = np.asarray(gripper.current_action).copy()
    gripper.current_action = np.zeros_like(previous)
    negative = np.asarray(gripper.format_action(np.asarray([-1.0]))).copy()
    gripper.current_action = np.zeros_like(previous)
    positive = np.asarray(gripper.format_action(np.asarray([1.0]))).copy()
    gripper.current_action = previous
    speed = float(controller_contract["gripper_speed"])
    if negative.shape != (2,) or positive.shape != (2,) or not np.allclose(negative, [speed, -speed]) or not np.allclose(positive, [-speed, speed]):
        raise Phase2RuntimeError("Panda gripper sign mapping differs from the locked open/close interpretation")
    state_change_linf: list[float] = []
    for dimension in range(7):
        adapter.reset()
        before = adapter.sim_state()
        probe = np.zeros(7, dtype=np.float64)
        probe[dimension] = 0.25
        adapter.step(probe)
        state_change_linf.append(float(np.max(np.abs(adapter.sim_state() - before))))
    if any(change <= 0.0 for change in state_change_linf):
        raise Phase2RuntimeError("one or more action dimensions did not change real simulator state")
    return {
        "position_dimensions": [0, 1, 2],
        "orientation_dimensions": [3, 4, 5],
        "orientation_representation": "axis_angle_delta",
        "gripper_dimension": 6,
        "gripper_mapping": {"negative": "open", "positive": "close"},
        "gripper_negative_formatted_action": negative.tolist(),
        "gripper_positive_formatted_action": positive.tolist(),
        "input_min": low.tolist(), "input_max": high.tolist(),
        "output_min": output_low.tolist(), "output_max": output_high.tolist(),
        "evaluator_clipping": False,
        "per_dimension_state_change_linf": state_change_linf,
    }


def _source_hashes(*objects: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in objects:
        module = inspect.getmodule(type(item))
        path = Path(module.__file__).resolve() if isinstance(module, ModuleType) and module.__file__ else None
        if path and path.is_file():
            result[f"{type(item).__module__}.{type(item).__qualname__}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
