"""Fresh Panda/Lift receiver fields; profile admission remains external.

No action, controller call, simulator advancement or random draw is performed.
Call only after a fresh adapter reset, before any policy/control operation.
"""

from __future__ import annotations
import importlib.metadata
import json
import threading
import numpy as np
import torch
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.continuation import capture, _mutable_identity
from hispa.repair.protocol import RepairError
from hispa.repair.numerical import encode

ROBOSUITE_COMMIT = "51cc01785bab80ffeed20da15e67d7dd4140e76a"
ROBOMIMIC_COMMIT = "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"


def _pinned_types():
    for package, expected in {
        "robosuite": ROBOSUITE_COMMIT,
        "robomimic": ROBOMIMIC_COMMIT,
    }.items():
        try:
            record = json.loads(
                importlib.metadata.distribution(package).read_text("direct_url.json")
            )
        except (
            importlib.metadata.PackageNotFoundError,
            TypeError,
            ValueError,
        ) as error:
            raise RepairError(
                "receiver source metadata is missing or malformed"
            ) from error
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("vcs_info"), dict)
            or record["vcs_info"].get("commit_id") != expected
        ):
            raise RepairError("receiver requires exact pinned robotics source")
    from hispa.environment.phase2 import RobosuiteAdapter
    from robomimic.envs.env_robosuite import EnvRobosuite
    from robosuite.environments.manipulation.lift import Lift
    from robosuite.models.robots.manipulators.panda_robot import Panda
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    from robosuite.controllers.parts.gripper.simple_grip import SimpleGripController
    from robosuite.controllers.composite.composite_controller import CompositeController
    from robosuite.models.grippers.panda_gripper import PandaGripper

    return (
        RobosuiteAdapter,
        EnvRobosuite,
        Lift,
        Panda,
        OperationalSpaceController,
        SimpleGripController,
        CompositeController,
        PandaGripper,
    )


def _scale_values(controller, dimension):
    if controller.control_dim != dimension or any(
        getattr(controller, key) is not None
        for key in ("action_scale", "action_input_transform", "action_output_transform")
    ):
        raise RepairError("receiver scaling is initialized or dimension differs")
    arrays = [
        getattr(controller, key)
        for key in ("input_min", "input_max", "output_min", "output_max")
    ]
    if any(
        type(value) is not np.ndarray
        or value.shape != (dimension,)
        or value.dtype != np.dtype("float64")
        or not np.isfinite(value).all()
        for value in arrays
    ):
        raise RepairError("receiver scale calibration is not finite float64")
    low, high, out_low, out_high = arrays
    if not np.all(low < high) or not np.all(out_low < out_high):
        raise RepairError("receiver calibration interval is invalid")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            values = {
                "action_scale": abs(out_high - out_low) / abs(high - low),
                "action_output_transform": (out_high + out_low) / 2.0,
                "action_input_transform": (high + low) / 2.0,
            }
        except FloatingPointError as error:
            raise RepairError("receiver scale arithmetic overflow") from error
    if any(not np.isfinite(value).all() for value in values.values()):
        raise RepairError("receiver scale arithmetic is not finite")
    return values


def _plans(adapter, binding):
    Adapter, Wrapper, Lift, Panda, Arm, Grip, Composite, PhysicalGrip = _pinned_types()
    if (
        type(adapter) is not Adapter
        or type(adapter.environment) is not Wrapper
        or type(adapter.environment.env) is not Lift
    ):
        raise RepairError("receiver requires actual pinned adapter/wrapper/Lift")
    env = adapter.environment.env
    if (
        len(env.robots) != 1
        or type(env.robots[0].robot_model) is not Panda
        or set(env.robots[0].part_controllers) != {"right", "right_gripper"}
    ):
        raise RepairError("receiver requires one Panda arm/gripper")
    robot = env.robots[0]
    arm = robot.part_controllers["right"]
    grip = robot.part_controllers["right_gripper"]
    if (
        type(arm) is not Arm
        or type(grip) is not Grip
        or arm.impedance_mode != "fixed"
        or arm.joint_dim != 7
        or grip.joint_dim != 2
    ):
        raise RepairError("receiver controller profile differs")
    if (
        arm.interpolator_pos is not None
        or arm.interpolator_ori is not None
        or grip.interpolator is not None
        or not grip.use_action_scaling
    ):
        raise RepairError("receiver interpolator/scaling mode differs")
    if (
        binding.tracker.sim is not env.sim
        or binding.generator is not env.rng
        or adapter.pending_reset_seed is not None
    ):
        raise RepairError("receiver adapter/tracker/reset binding differs")
    if (
        binding.policy._last_raw_action is not None
        or binding.policy._reset_count != 1
        or any(torch.count_nonzero(value).item() for value in binding.policy._state)
    ):
        raise RepairError("receiver policy history is not fresh")
    if (
        binding.oracle.phase != "approach"
        or binding.oracle.counter != 0
        or binding.oracle.attempt_steps != 0
        or binding.oracle.lift_target is not None
        or binding.oracle.last_transition_hash is not None
    ):
        raise RepairError("receiver oracle history is not fresh")
    if (
        type(env.timestep) is not int
        or type(env.cur_time) not in (int, float)
        or env.timestep != 0
        or env.cur_time != 0
        or env.sim.data.time != 0
        or arm.torques is not None
        or "vels" in vars(grip)
    ):
        raise RepairError("receiver must be untouched after fresh reset")
    if not all(
        any(obj is expected for obj in binding.roots.values())
        for expected in (adapter, adapter.environment, env, arm, grip)
    ):
        raise RepairError("receiver roots exclude required adapter/wrapper/controllers")
    if any(
        robot._enabled_parts.get(name) is not True
        for name in ("right", "right_gripper")
    ):
        raise RepairError("receiver control parts are not enabled")
    composite = robot.composite_controller
    if (
        type(composite) is not Composite
        or list(composite.part_controllers) != ["right", "right_gripper"]
        or composite.part_controllers["right"] is not arm
        or composite.part_controllers["right_gripper"] is not grip
        or type(composite._applied_action_dict) is not dict
        or composite._applied_action_dict
    ):
        raise RepairError("receiver composite mapping is not pristine")
    if not any(obj is composite for obj in binding.roots.values()):
        raise RepairError("receiver roots exclude composite")
    if (
        set(robot.gripper) != {"right"}
        or type(robot.gripper["right"]) is not PhysicalGrip
    ):
        raise RepairError("receiver physical gripper differs")
    physical_grip = robot.gripper["right"]
    if (
        not any(obj is physical_grip for obj in binding.roots.values())
        or type(physical_grip.current_action) is not np.ndarray
        or physical_grip.current_action.dtype != np.dtype("float64")
        or physical_grip.current_action.shape != (1,)
        or not np.array_equal(physical_grip.current_action, np.zeros(1))
    ):
        raise RepairError("receiver gripper accumulator is not pristine")
    arm_values = _scale_values(arm, 6)
    grip_values = _scale_values(grip, 2)
    arm_values["torques"] = np.zeros(7, dtype=np.float64)
    grip_values["vels"] = np.zeros(2, dtype=np.float64)
    return [
        (env, {"cur_time": 0.0}),
        (arm, arm_values),
        (grip, grip_values),
        (physical_grip, {"current_action": np.zeros(2, dtype=np.float64)}),
    ], (
        composite._applied_action_dict,
        {"right": arm_values["torques"], "right_gripper": grip_values["vels"]},
    )


def _assign(obj, values):
    vars(obj).update(values)


def _plan_value(value):
    descriptor = {"value": encode(value)}
    if type(value) is np.ndarray:
        descriptor.update(
            strides=list(value.strides), writeable=bool(value.flags.writeable)
        )
    return descriptor


def _plan_hash(plans, mapping):
    return canonical_json_hash(
        {
            "fields": [
                [[name, _plan_value(value)] for name, value in values.items()]
                for _, values in plans
            ],
            "mapping": [
                [name, _plan_value(value)] for name, value in mapping[1].items()
            ],
        }
    )


class PreparedReceiver:
    def __init__(self, adapter, binding):
        self.binding = binding
        self.thread = threading.get_ident()
        self.state = "PREPARING"
        self.before = capture(binding)
        self.before_hash = canonical_json_hash(self.before)
        self.identities, self.anchors = _mutable_identity(binding)
        self.old_data = binding.tracker.sim.data._data
        self.plans, self.mapping = _plans(adapter, binding)
        self.old_mapping = self.mapping[0].copy()
        self.plan_hash = _plan_hash(self.plans, self.mapping)
        self.plan_targets = tuple(id(obj) for obj, _ in self.plans) + (
            id(self.mapping[0]),
        )
        self.original = [(obj, vars(obj).copy()) for obj, _ in self.plans]
        if (
            binding.tracker.sim.data._data is not self.old_data
            or canonical_json_hash(capture(binding)) != self.before_hash
            or _mutable_identity(binding)[0] != self.identities
        ):
            raise RepairError("receiver changed during preparation")
        self.state = "PREPARED"

    def commit(self):
        if self.state != "PREPARED" or threading.get_ident() != self.thread:
            raise RepairError("receiver plan consumed or wrong thread")
        binding = self.binding
        if (
            binding.tracker.sim.data._data is not self.old_data
            or _mutable_identity(binding)[0] != self.identities
            or canonical_json_hash(capture(binding)) != self.before_hash
        ):
            self.state = "STALE"
            raise RepairError("receiver changed after preparation")
        if (
            _plan_hash(self.plans, self.mapping) != self.plan_hash
            or tuple(id(obj) for obj, _ in self.plans) + (id(self.mapping[0]),)
            != self.plan_targets
        ):
            self.state = "STALE"
            raise RepairError("prepared receiver operations changed")
        self.state = "COMMITTING"
        try:
            for obj, values in self.plans:
                _assign(obj, values)
            self.mapping[0].update(self.mapping[1])
            after = capture(binding)
            if _plan_hash(self.plans, self.mapping) != self.plan_hash:
                raise RepairError("receiver planned calibration changed")
            if binding.tracker.sim.data._data is not self.old_data:
                raise RepairError("receiver native object changed")
            if (
                list(self.mapping[0]) != list(self.mapping[1])
                or any(
                    self.mapping[0][key] is not value
                    for key, value in self.mapping[1].items()
                )
                or self.mapping[0]["right"] is not self.plans[1][0].torques
                or self.mapping[0]["right_gripper"] is not self.plans[2][0].vels
            ):
                raise RepairError("receiver mapping aliases differ")
            if any(
                after[key] != self.before[key]
                for key in ("cache", "recurrent", "oracle", "rng", "profile_hash")
            ):
                raise RepairError(
                    "receiver initialization changed physical/history state"
                )
            for (obj, values), (_, original) in zip(self.plans, self.original):
                if set(vars(obj)) != set(original) | set(values):
                    raise RepairError("receiver field coverage changed")
                for key, value in vars(obj).items():
                    expected = values.get(key, original.get(key))
                    if key in values:
                        if isinstance(expected, np.ndarray):
                            if value is not expected or not np.array_equal(
                                value, expected
                            ):
                                raise RepairError("receiver readback differs")
                        elif type(value) is not type(expected) or value != expected:
                            raise RepairError("receiver scalar readback differs")
                    elif value is not expected:
                        raise RepairError("receiver changed unrelated object identity")
        except BaseException as original_error:
            self.state = "ROLLING_BACK"
            try:
                for obj, values in self.original:
                    vars(obj).clear()
                    vars(obj).update(values)
                self.mapping[0].clear()
                self.mapping[0].update(self.old_mapping)
                if (
                    binding.tracker.sim.data._data is not self.old_data
                    or canonical_json_hash(capture(binding)) != self.before_hash
                    or _mutable_identity(binding)[0] != self.identities
                ):
                    raise RepairError("receiver rollback readback differs")
            except BaseException as rollback_error:
                self.state = "POISONED"
                binding.tracker.sim._hispa_repair_restore_poisoned = True
                raise RepairError(
                    "receiver rollback failed; discard bound session"
                ) from rollback_error
            self.state = "ROLLED_BACK"
            raise original_error
        self.state = "COMMITTED"


def prepare_receiver(adapter, binding):
    return PreparedReceiver(adapter, binding)
