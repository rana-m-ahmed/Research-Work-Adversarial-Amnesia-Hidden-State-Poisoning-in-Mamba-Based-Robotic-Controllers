"""Mechanical sequencing fixtures; actual Panda checks are separate."""

from types import SimpleNamespace
import numpy as np
import pytest
from hispa.repair.continuation import capture
from hispa.repair.protocol import RepairError

from hispa.repair import receiver as r
from .test_repair_continuation import binding as make_binding
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)


class Adapter(SimpleNamespace):
    pass


class Wrapper(SimpleNamespace):
    pass


class Lift(SimpleNamespace):
    pass


class Panda(SimpleNamespace):
    pass


class Arm(SimpleNamespace):
    pass


class Grip(SimpleNamespace):
    pass


class Composite(SimpleNamespace):
    pass


class PhysicalGrip(SimpleNamespace):
    pass


def fixture(monkeypatch):
    monkeypatch.setattr(
        r,
        "_pinned_types",
        lambda: (Adapter, Wrapper, Lift, Panda, Arm, Grip, Composite, PhysicalGrip),
    )
    binding = make_binding()
    binding.tracker.sim.data.time = 0.0

    def values(dimension):
        return dict(
            control_dim=dimension,
            input_min=np.full(dimension, -1.0),
            input_max=np.full(dimension, 1.0),
            output_min=np.full(dimension, -0.05),
            output_max=np.full(dimension, 0.05),
            action_scale=None,
            action_input_transform=None,
            action_output_transform=None,
            torques=None,
        )

    arm = Arm(
        **values(6),
        impedance_mode="fixed",
        joint_dim=7,
        interpolator_pos=None,
        interpolator_ori=None,
    )
    grip = Grip(**values(2), joint_dim=2, interpolator=None, use_action_scaling=True)
    model = Panda()
    parts = {"right": arm, "right_gripper": grip}
    composite = Composite(part_controllers=parts, _applied_action_dict={})
    robot = SimpleNamespace(
        robot_model=model,
        part_controllers=parts,
        composite_controller=composite,
        _enabled_parts={"right": True, "right_gripper": True},
        gripper={"right": PhysicalGrip(current_action=np.zeros(1))},
    )
    env = Lift(
        robots=[robot],
        sim=binding.tracker.sim,
        rng=binding.generator,
        timestep=0,
        cur_time=0,
    )
    wrapper = Wrapper(env=env)
    adapter = Adapter(environment=wrapper, pending_reset_seed=None)
    binding.roots.update(
        environment=env,
        robot=robot,
        arm=arm,
        grip=grip,
        wrapper=wrapper,
        adapter=adapter,
        composite=composite,
        physical_grip=robot.gripper["right"],
    )
    binding.references.update(sim=env.sim, rng=env.rng, model=model)
    return adapter, binding, env, arm, grip


def test_preparation_preserves_history_then_one_shot_materialization(monkeypatch):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    before = capture(binding)
    native = binding.tracker.sim.data._data
    plan = r.prepare_receiver(adapter, binding)
    assert capture(binding) == before and "vels" not in vars(grip)
    plan.commit()
    after = capture(binding)
    assert plan.state == "COMMITTED" and type(env.cur_time) is float
    for ctrl, size in ((arm, 6), (grip, 2)):
        assert np.array_equal(ctrl.action_scale, np.full(size, 0.05))
        assert np.array_equal(ctrl.action_input_transform, np.zeros(size))
        assert np.array_equal(ctrl.action_output_transform, np.zeros(size))
    assert np.array_equal(arm.torques, np.zeros(7)) and np.array_equal(
        grip.vels, np.zeros(2)
    )
    assert (
        env.robots[0].composite_controller._applied_action_dict["right"] is arm.torques
    )
    assert (
        env.robots[0].composite_controller._applied_action_dict["right_gripper"]
        is grip.vels
    )
    assert binding.tracker.sim.data._data is native
    for key in ("cache", "rng", "oracle", "recurrent"):
        assert after[key] == before[key]
    with pytest.raises(RepairError):
        plan.commit()
    with pytest.raises(RepairError):
        r.prepare_receiver(adapter, binding)


@pytest.mark.parametrize(
    "change",
    [
        lambda e, a, g, b: setattr(e, "timestep", 1),
        lambda e, a, g, b: setattr(e, "cur_time", 0.05),
        lambda e, a, g, b: setattr(e.sim.data, "time", 0.001),
        lambda e, a, g, b: setattr(a, "torques", np.zeros(7)),
        lambda e, a, g, b: setattr(g, "vels", np.zeros(2)),
        lambda e, a, g, b: setattr(a, "impedance_mode", "variable"),
        lambda e, a, g, b: setattr(a, "input_min", a.input_max.copy()),
        lambda e, a, g, b: setattr(a, "input_min", a.input_min.astype(np.float32)),
        lambda e, a, g, b: setattr(g, "use_action_scaling", False),
        lambda e, a, g, b: setattr(b.policy, "_last_raw_action", np.zeros(7)),
        lambda e, a, g, b: b.policy._state[0].fill_(1.0),
        lambda e, a, g, b: setattr(b.oracle, "counter", 1),
    ],
)
def test_invalid_or_used_receiver_is_rejected_without_further_mutation(
    monkeypatch, change
):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    change(env, arm, grip, binding)
    before = capture(binding)
    with pytest.raises(RepairError):
        r.prepare_receiver(adapter, binding)
    assert capture(binding) == before


@pytest.mark.parametrize(
    "failure", [RuntimeError("partial application"), KeyboardInterrupt()]
)
def test_partial_application_restores_original_fields_and_identity(
    monkeypatch, failure
):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    before = capture(binding)
    old_input = arm.input_min
    native = binding.tracker.sim.data._data
    plan = r.prepare_receiver(adapter, binding)
    assign = r._assign
    calls = 0

    def fail(obj, values):
        nonlocal calls
        assign(obj, values)
        calls += 1
        if calls == 2:
            raise failure

    monkeypatch.setattr(r, "_assign", fail)
    with pytest.raises(type(failure)):
        plan.commit()
    assert plan.state == "ROLLED_BACK" and capture(binding) == before
    assert arm.input_min is old_input and binding.tracker.sim.data._data is native
    assert type(env.cur_time) is int and "vels" not in vars(grip)


@pytest.mark.parametrize("native_replacement", [False, True])
def test_equal_byte_replacement_rejected_without_overwriting_replacement(
    monkeypatch, native_replacement
):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    plan = r.prepare_receiver(adapter, binding)
    if native_replacement:
        replacement = SimpleNamespace(qpos=binding.tracker.sim.data._data.qpos.copy())
        binding.tracker.sim.data._data = replacement
    else:
        replacement = arm.input_min.copy()
        arm.input_min = replacement
    with pytest.raises(RepairError):
        plan.commit()
    assert plan.state == "STALE" and "vels" not in vars(grip)
    assert (
        binding.tracker.sim.data._data if native_replacement else arm.input_min
    ) is replacement


def test_failed_rollback_poison_blocks_future_capture(monkeypatch):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    plan = r.prepare_receiver(adapter, binding)
    original = r.capture
    calls = 0

    def fail_readback(value):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RepairError("forced readback failure")
        return original(value)

    monkeypatch.setattr(r, "capture", fail_readback)
    with pytest.raises(RepairError, match="discard"):
        plan.commit()
    assert plan.state == "POISONED"
    with pytest.raises(RepairError, match="poisoned"):
        capture(binding)


def test_changed_prepared_calibration_is_rejected_before_application(monkeypatch):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    before = capture(binding)
    plan = r.prepare_receiver(adapter, binding)
    plan.plans[1][1]["action_scale"].fill(123.0)
    with pytest.raises(RepairError, match="operations changed"):
        plan.commit()
    assert plan.state == "STALE" and capture(binding) == before


def test_full_readback_failure_restores_mapping_and_gripper_shapes(monkeypatch):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    before = capture(binding)
    physical = env.robots[0].gripper["right"]
    old_action = physical.current_action
    mapping = env.robots[0].composite_controller._applied_action_dict
    plan = r.prepare_receiver(adapter, binding)
    original = r.capture
    calls = 0

    def fail(value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RepairError("forced full readback failure")
        return original(value)

    monkeypatch.setattr(r, "capture", fail)
    with pytest.raises(RepairError, match="full readback"):
        plan.commit()
    assert plan.state == "ROLLED_BACK" and capture(binding) == before
    assert (
        env.robots[0].composite_controller._applied_action_dict is mapping
        and mapping == {}
    )
    assert physical.current_action is old_action and old_action.shape == (1,)


def test_corruption_during_application_is_detected_and_rolled_back(monkeypatch):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    before = capture(binding)
    plan = r.prepare_receiver(adapter, binding)
    assign = r._assign
    calls = 0

    def corrupt(obj, values):
        nonlocal calls
        assign(obj, values)
        calls += 1
        if calls == 4:
            plan.plans[1][1]["action_scale"].fill(123.0)

    monkeypatch.setattr(r, "_assign", corrupt)
    with pytest.raises(RepairError, match="calibration changed"):
        plan.commit()
    assert plan.state == "ROLLED_BACK" and capture(binding) == before


@pytest.mark.parametrize(
    "change",
    [
        lambda e, a, g, b: setattr(e, "cur_time", False),
        lambda e, a, g, b: setattr(
            e.robots[0].gripper["right"], "current_action", np.ones(1)
        ),
        lambda e, a, g, b: e.robots[0]._enabled_parts.update(right=False),
        lambda e, a, g, b: setattr(a, "control_dim", 7),
    ],
)
def test_invalid_boundary_shape_or_enabled_parts_rejected_without_mutation(
    monkeypatch, change
):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    change(env, arm, grip, binding)
    before = capture(binding)
    with pytest.raises(RepairError):
        r.prepare_receiver(adapter, binding)
    assert capture(binding) == before


@pytest.mark.parametrize("change", ["mapping_order", "field_order", "writeable"])
def test_prepared_structure_changes_rejected_before_application(monkeypatch, change):
    adapter, binding, env, arm, grip = fixture(monkeypatch)
    before = capture(binding)
    plan = r.prepare_receiver(adapter, binding)
    if change == "mapping_order":
        values = plan.mapping[1]
        items = list(values.items())[::-1]
        values.clear()
        values.update(items)
    elif change == "field_order":
        values = plan.plans[1][1]
        items = list(values.items())[::-1]
        values.clear()
        values.update(items)
    else:
        plan.plans[1][1]["action_scale"].flags.writeable = False
    with pytest.raises(RepairError, match="operations changed"):
        plan.commit()
    assert plan.state == "STALE" and capture(binding) == before
