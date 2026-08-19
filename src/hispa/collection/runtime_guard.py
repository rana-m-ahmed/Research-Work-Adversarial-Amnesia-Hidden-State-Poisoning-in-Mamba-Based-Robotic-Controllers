"""Exact runtime and controller attestation for scientific Route B sessions."""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import platform
import sys
from pathlib import Path
from typing import Any, Mapping

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.environment.phase2 import (
    RobosuiteAdapter,
    capture_controller_contract,
    require_real_environment,
    validate_runtime_lock as capture_phase2_runtime,
)


class RuntimeGuardError(RuntimeError):
    """Raised when a scientific session differs from the prospective lock."""


def locked_environment_metadata(runtime_lock: dict[str, Any], controller_lock: dict[str, Any]) -> dict[str, Any]:
    environment = runtime_lock["environment"]
    arm = controller_lock["arm_controller"]
    return {
        "env_name": environment["name"],
        "env_version": environment["version"],
        "type": 1,
        "robosuite_version": runtime_lock["packages"]["robosuite"]["version"],
        "robomimic_version": runtime_lock["packages"]["robomimic"]["version"],
        "mujoco_version": runtime_lock["packages"]["mujoco"]["version"],
        "env_kwargs": {
            "robots": [environment["robot"]],
            "controller_configs": {
                "type": controller_lock["composite_type"],
                "body_parts": {"right": {
                    "type": arm["type"], "input_max": arm["input_max"], "input_min": arm["input_min"],
                    "output_max": arm["output_max"], "output_min": arm["output_min"],
                    "input_ref_frame": arm["input_ref_frame"], "control_delta": arm["control_delta"],
                    "interpolation": arm["interpolation"], "ramp_ratio": arm["ramp_ratio"],
                    "kp": arm["kp"], "damping": arm["damping"], "uncouple_pos_ori": arm["uncouple_pos_ori"],
                    "impedance_mode": "fixed", "kp_limits": [0, 300], "damping_limits": [0, 10],
                    "position_limits": None, "orientation_limits": None, "gripper": {"type": "GRIP"},
                }},
            },
            "control_freq": environment["control_frequency_hz"],
            "hard_reset": environment["hard_reset"],
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": environment["camera_observations"],
            "use_object_obs": environment["object_observations"],
            "reward_shaping": environment["reward_shaping"],
            "ignore_done": environment["ignore_done"],
            "camera_names": "agentview", "camera_heights": 84, "camera_widths": 84, "camera_depths": False,
            "lite_physics": False,
        },
    }


def _package_versions(lock: dict[str, Any]) -> dict[str, str]:
    actual: dict[str, str] = {}
    for name, expected in lock["packages"].items():
        try:
            value = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeGuardError(f"locked package is unavailable: {name}") from error
        if value != expected["version"]:
            raise RuntimeGuardError(f"locked package version mismatch for {name}: {value} != {expected['version']}")
        actual[name] = value
    return actual


def _gpu_identity() -> dict[str, Any]:
    import torch  # type: ignore
    if not torch.cuda.is_available():
        raise RuntimeGuardError("the locked scientific runtime requires CUDA")
    return {
        "gpu_count": torch.cuda.device_count(),
        "gpu_models": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def attest_runtime(lock: dict[str, Any]) -> dict[str, Any]:
    if platform.system() != "Linux":
        raise RuntimeGuardError("scientific runtime attestation requires Linux")
    actual_python = ".".join(str(item) for item in sys.version_info[:3])
    if actual_python != lock["python"]:
        raise RuntimeGuardError(f"Python mismatch: {actual_python} != {lock['python']}")
    packages = _package_versions(lock)
    source_capture = capture_phase2_runtime({
        "scientific_platform": "kaggle_linux",
        "robosuite_commit": lock["source_commits"]["robosuite"],
        "robomimic_commit": lock["source_commits"]["robomimic"],
        "robosuite_version": lock["packages"]["robosuite"]["version"],
        "robomimic_version": lock["packages"]["robomimic"]["version"],
        "mujoco_version": lock["packages"]["mujoco"]["version"],
    })
    installed_records = {
        str(item["name"]).lower(): item for item in source_capture["packages"]
        if isinstance(item.get("name"), str)
    }
    for name, expected in lock["packages"].items():
        actual = installed_records.get(name.lower())
        if actual is None or actual.get("version") != expected["version"] or actual.get("record_sha256") != expected["record_sha256"]:
            raise RuntimeGuardError(f"installed package content differs from the lock: {name}")
    os_lock = lock["operating_system"]
    if platform.release() != os_lock["kernel"] or "22.04.5 LTS" not in source_capture["os_release"]:
        raise RuntimeGuardError("operating-system identity differs from the lock")
    libc_name, libc_version = platform.libc_ver()
    if f"{libc_name}-{libc_version}" != os_lock["libc"]:
        raise RuntimeGuardError("libc identity differs from the lock")
    gpu = _gpu_identity()
    expected_gpu = lock["accelerator"]
    if gpu["gpu_count"] != expected_gpu["gpu_count"] or any(name != expected_gpu["gpu_model"] for name in gpu["gpu_models"]):
        raise RuntimeGuardError("GPU identity differs from the locked candidate runtime")
    if gpu["cuda_runtime"] != expected_gpu["cuda_runtime"] or gpu["cudnn"] != expected_gpu["cudnn"]:
        raise RuntimeGuardError("CUDA or cuDNN identity differs from the lock")
    expected_gpu_lines = [f"{expected_gpu['gpu_model']}, {expected_gpu['driver']}"] * expected_gpu["gpu_count"]
    if source_capture.get("gpu_and_driver") != expected_gpu_lines:
        raise RuntimeGuardError("GPU driver identity differs from the lock")
    attestation = {
        "schema_version": "route-b-runtime-attestation/v1",
        "platform": platform.platform(),
        "python": actual_python,
        "packages": packages,
        "source_commits": source_capture["source_commits"],
        "gpu": gpu,
        "complete_runtime_capture": source_capture,
    }
    attestation["environment_digest"] = canonical_json_hash(source_capture)
    attestation["runtime_hash"] = canonical_json_hash(attestation)
    return attestation


def _source_hash(value: Any) -> str:
    return hashlib.sha256(inspect.getsource(value).encode()).hexdigest()


def attest_controller(adapter: RobosuiteAdapter, lock: dict[str, Any]) -> dict[str, Any]:
    require_real_environment(adapter.environment)
    captured = capture_controller_contract(adapter)
    expected = lock["arm_controller"]
    right = captured["right_controller"]
    comparisons = {
        "type": right.get("type") == expected["type"],
        "control_delta": bool(right.get("control_delta")) == expected["control_delta"],
        "input_type": right.get("input_type") == expected["input_type"],
        "input_ref_frame": right.get("input_ref_frame") == expected["input_ref_frame"],
        "input_min": right.get("input_min") == expected["input_min"],
        "input_max": right.get("input_max") == expected["input_max"],
        "output_min": right.get("output_min") == expected["output_min"],
        "output_max": right.get("output_max") == expected["output_max"],
        "interpolation": right.get("interpolation") == expected["interpolation"],
        "ramp_ratio": right.get("ramp_ratio") == expected["ramp_ratio"],
        "gripper_speed": captured.get("gripper_speed") == lock["gripper"]["runtime_speed"],
        "control_frequency": captured.get("control_frequency") == 20,
        "model_timestep": captured.get("model_timestep") == 0.002,
        "state_dimension": captured.get("state_layout", {}).get("flattened_dimension") == lock["state"]["dimension"],
    }
    if not all(comparisons.values()):
        failed = ", ".join(name for name, passed in comparisons.items() if not passed)
        raise RuntimeGuardError(f"controller lock mismatch: {failed}")
    if captured.get("source_hashes") != {
        "robosuite.controllers.composite.composite_controller.CompositeController": lock["source_hashes"]["composite_controller"],
        "robosuite.environments.manipulation.lift.Lift": lock["source_hashes"]["lift_environment"],
        "robosuite.models.grippers.panda_gripper.PandaGripper": lock["source_hashes"]["panda_gripper"],
        "robosuite.models.objects.primitive.box.BoxObject": lock["source_hashes"]["box_object"],
        "robosuite.models.robots.manipulators.panda_robot.Panda": lock["source_hashes"]["panda_robot"],
        "robosuite.robots.fixed_base_robot.FixedBaseRobot": lock["source_hashes"]["fixed_base_robot"],
    }:
        raise RuntimeGuardError("controller or model implementation source hash changed")
    import robosuite  # type: ignore
    assets = Path(robosuite.__file__).resolve().parent / "models" / "assets"
    actual_asset_hashes = {
        relative: sha256_file(assets / relative)
        for relative in lock["asset_xml_sha256"]
        if (assets / relative).is_file()
    }
    if actual_asset_hashes != lock["asset_xml_sha256"]:
        raise RuntimeGuardError("robot, gripper, or arena XML asset hash changed")
    base = getattr(adapter.environment, "env", adapter.environment)
    xml = base.sim.model.get_xml()
    if not isinstance(xml, str) or not xml:
        raise RuntimeGuardError("constructed model XML is unavailable")
    success_method = getattr(type(base), "_check_success", None)
    if success_method is None:
        raise RuntimeGuardError("success detector is unavailable")
    stable_identity = {
        "captured_contract": captured,
        "comparisons": comparisons,
        "success_detector": f"{type(base).__module__}.{type(base).__qualname__}._check_success",
        "success_detector_source_sha256": _source_hash(success_method),
    }
    result = {
        "schema_version": "route-b-controller-attestation/v1",
        **stable_identity,
        "constructed_model_xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "asset_xml_sha256": actual_asset_hashes,
    }
    result["controller_hash"] = canonical_json_hash(stable_identity)
    return result


def assert_runtime_identity(current: Mapping[str, Any], expected_hash: str) -> None:
    if current.get("runtime_hash") != expected_hash:
        raise RuntimeGuardError("runtime hash changed within the scientific session")
