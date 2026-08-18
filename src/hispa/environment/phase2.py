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
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np


class Phase2RuntimeError(RuntimeError):
    """Raised when a pinned real simulator invariant is not met."""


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


@dataclass
class RobosuiteAdapter:
    environment: Any
    expected_gripper_speed: float | None = None

    @classmethod
    def build(cls, env_metadata: dict[str, Any], *, seed: int | None = None) -> "RobosuiteAdapter":
        module = importlib.import_module("robomimic.envs.env_robosuite")
        env_name = env_metadata.get("env_name")
        env_kwargs = env_metadata.get("env_kwargs")
        if not isinstance(env_name, str) or not isinstance(env_kwargs, dict):
            raise Phase2RuntimeError("raw corpus lacks env_name or env_kwargs")
        construction_kwargs = dict(env_kwargs)
        if seed is not None:
            construction_kwargs["seed"] = seed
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
        grippers = base.robots[0].gripper
        gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
        return cls(environment, float(gripper.speed))

    def observation_from_state(self, state: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]:
        payload: dict[str, Any] = {"states": np.asarray(state)}
        if model_xml is not None:
            payload["model"] = model_xml
        result = self.environment.reset_to(payload)
        if not isinstance(result, dict):
            result = self.environment.get_observation()
        return {str(key): np.asarray(value) for key, value in result.items()}

    def restore(self, state: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]:
        return self.observation_from_state(state, model_xml)

    def transition_observation(self, state: np.ndarray, action: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]:
        self.restore(state, model_xml)
        observation, _, _, _ = self.step(action)
        return {str(key): np.asarray(value) for key, value in observation.items()}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self._assert_gripper_speed("before action")
        before = self.sim_state()
        output = self.environment.step(np.asarray(action, dtype=np.float64))
        after = self.sim_state()
        self._assert_gripper_speed("after action")
        if np.any(action != 0.0) and np.array_equal(before, after):
            raise Phase2RuntimeError("nonzero action produced a zero-step rollout")
        return output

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

    def success(self) -> bool:
        value = self.environment.is_success()
        if isinstance(value, dict):
            return bool(value.get("task", value.get("success", False)))
        return bool(value)

    def close(self) -> None:
        close = getattr(self.environment, "close", None)
        if callable(close):
            close()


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
    body_parts = serialized.get("body_parts", {})
    right = body_parts.get("arms", {}).get("right") or body_parts.get("right") or serialized.get("right")
    if not isinstance(right, dict) or right.get("type") != "OSC_POSE":
        raise Phase2RuntimeError("constructed controller is not nested BASIC/right/OSC_POSE")
    required = ("input_max", "input_min", "output_max", "output_min", "input_type", "input_ref_frame")
    if any(key not in right for key in required):
        raise Phase2RuntimeError("OSC_POSE scaling, delta semantics, or reference frame is unresolved")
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
        "control_frequency": getattr(base, "control_freq", None),
        "model_timestep": getattr(base, "model_timestep", None),
        "control_timestep": getattr(base, "control_timestep", None),
        "hard_reset": bool(getattr(base, "hard_reset", False)),
        "gripper_speed": float(speed),
        "actuator_control_limits": np.asarray(model.actuator_ctrlrange).tolist(),
        "policy_action_low": action_low.tolist(), "policy_action_high": action_high.tolist(),
        "reset_initial_joint_position": np.asarray(robot.init_qpos).tolist(),
        "gripper_rotation_offset": np.asarray(gripper.rotation_offset).tolist(),
        "state_layout": {"nq": int(model.nq), "nv": int(model.nv), "flattened_dimension": int(adapter.sim_state().size)},
        "source_hashes": _source_hashes(base, robot, robot.robot_model, controller, gripper, *objects),
        "success_detector": f"{type(base).__module__}.{type(base).__qualname__}._check_success",
    }


def validate_gripper_reset_stability(adapter: RobosuiteAdapter, expected_speed: float, reset_count: int) -> dict[str, Any]:
    base = getattr(adapter.environment, "env", adapter.environment)
    if not bool(getattr(base, "hard_reset", False)):
        raise Phase2RuntimeError("100-reset gripper qualification requires real hard resets")
    observed: list[float] = []
    for _ in range(reset_count):
        adapter.environment.reset()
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
        adapter.environment.reset()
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
