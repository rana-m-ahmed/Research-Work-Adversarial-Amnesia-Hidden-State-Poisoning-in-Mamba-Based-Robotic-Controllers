"""Runner sequencing fixtures; native qualification is a separate check."""

from dataclasses import replace
from types import SimpleNamespace
import threading
import numpy as np
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.collection.prospective_policy import BoundedDeterministicBCRNNPolicy
from hispa.repair.continuation import capture
from hispa.repair.protocol import RepairError

from hispa.repair import runner as r
from .test_repair_continuation import binding as make_binding
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)


class Adapter:
    def __init__(self, env, keys, callback=None):
        self.environment = SimpleNamespace(env=env)
        self.keys = keys
        self.callback = callback
        self.failure = None
        self.mutate_action = False

    def step(self, command):
        if self.callback is not None:
            self.callback()
        if self.failure == "before":
            raise RuntimeError("before fake step")
        env = self.environment.env
        env.timestep += 1
        env.sim.data._data.qpos += command[:3]
        if self.failure == "after":
            raise KeyboardInterrupt()
        observation = {self.keys[0]: np.full(55, env.timestep / 100.0)}
        if self.mutate_action:
            command.fill(0)
        return observation, 0.0, env.timestep == env.done_after, {}


def fixture(contract=None, callback=None, check=None):
    base = make_binding()
    keys = ("fixture_feature",)
    policy = BoundedDeterministicBCRNNPolicy(
        base.policy.model.state_dict(), keys, "a" * 64
    )
    policy.start_episode()
    env = SimpleNamespace(
        sim=base.tracker.sim, timestep=0, done_after=100, success_after=100
    )
    adapter = Adapter(env, keys, callback)
    contract = contract or r.StopContract(4, True, True)
    state = r.initial_state({keys[0]: np.zeros(55)}, keys, contract)
    refs = {"sim": env.sim}
    if callback is not None:
        refs["callback"] = callback
    binding = replace(
        base,
        policy=policy,
        roots={
            "adapter": adapter,
            "wrapper": adapter.environment,
            "env": env,
            "runner": state,
        },
        references=refs,
    )

    def signals():
        return {
            "eef": np.zeros(3),
            "cube": np.zeros(3),
            "grasp": False,
            "success": env.timestep >= env.success_after,
            "aperture": 0.07,
        }

    runner = r.EpisodeRunner(
        adapter,
        binding,
        contract,
        read_physical=signals,
        check_profile=check or (lambda: None),
    )
    return runner, adapter, env, binding


def test_wrapper_done_false_cannot_bypass_explicit_horizon():
    runner, adapter, env, binding = fixture()
    records = [runner.step("learner") for _ in range(4)]
    assert all(not value["environment_done"] for value in records)
    assert runner.state.termination_reason == "horizon" and env.timestep == 4
    before = runner.snapshot()
    with pytest.raises(RepairError, match="terminated"):
        runner.step("expert")
    assert runner.snapshot() == before
    assert records[-1]["previous_transition_hash"] == canonical_json_hash(records[-2])
    assert binding.oracle.last_transition_hash[0] == 3


@pytest.mark.parametrize("source", ["learner", "expert"])
def test_both_control_sources_advance_policy_once_and_oracle_only_on_motion(source):
    runner, adapter, env, binding = fixture()
    initial = tuple(value.clone() for value in binding.policy._state)
    record = runner.step(source)
    assert (
        runner.state.completed_steps == 1
        and binding.oracle.last_transition_hash[0] == 0
    )
    assert binding.policy._reset_count == 1 and any(
        not np.array_equal(a.numpy(), b.numpy())
        for a, b in zip(initial, binding.policy._state)
    )
    assert (
        record["executed_action"]
        == record["learner_action" if source == "learner" else "expert_label"]
    )


@pytest.mark.parametrize(
    "kind,enabled,reason",
    [
        ("success", True, "success"),
        ("done", True, "environment_done"),
        ("success", False, None),
        ("done", False, None),
    ],
)
def test_stop_predicates_are_explicit(kind, enabled, reason):
    contract = r.StopContract(
        4, enabled if kind == "success" else False, enabled if kind == "done" else False
    )
    runner, adapter, env, binding = fixture(contract)
    # Changes before ownership are declared construction settings. Rebind owner
    # to its changed boundary for this sequencing fixture only.
    setattr(env, "success_after" if kind == "success" else "done_after", 1)
    runner.boundary_hash = canonical_json_hash(capture(binding))
    result = runner.step("expert")
    assert result["termination_reason"] == reason
    assert runner.state.terminal == (reason is not None)


@pytest.mark.parametrize("failure", ["before", "after"])
def test_failed_or_interrupted_transition_discards_session(failure):
    runner, adapter, env, binding = fixture()
    adapter.failure = failure
    runner.boundary_hash = canonical_json_hash(capture(binding))
    with pytest.raises((RuntimeError, KeyboardInterrupt)):
        runner.step("expert")
    assert runner.phase == "POISONED" and runner.state.phase == "POISONED"
    assert env.timestep == (1 if failure == "after" else 0)
    with pytest.raises(RepairError):
        runner.snapshot()
    with pytest.raises(RepairError):
        capture(binding)


def test_unknown_source_does_not_advance_any_history():
    runner, adapter, env, binding = fixture()
    before = runner.snapshot()
    with pytest.raises(RepairError, match="source"):
        runner.step("unknown")
    assert runner.snapshot() == before


def test_external_history_mutation_is_detected_before_an_action():
    runner, adapter, env, binding = fixture()
    env.sim.data._data.qpos[0] = 1
    with pytest.raises(RepairError, match="outside"):
        runner.step("learner")
    assert runner.phase == "POISONED" and env.timestep == 0


def test_foreign_thread_cannot_capture_or_execute():
    runner, adapter, env, binding = fixture()
    errors = []

    def foreign():
        for fn in (runner.snapshot, lambda: runner.step("expert")):
            try:
                fn()
            except RepairError:
                errors.append(True)

    thread = threading.Thread(target=foreign)
    thread.start()
    thread.join()
    assert (
        len(errors) == 2
        and runner.state.completed_steps == 0
        and runner.phase == "BOUNDARY"
    )


def test_reentrant_capture_during_step_is_rejected():
    owner = []
    runner, adapter, env, binding = fixture(callback=lambda: owner[0].snapshot())
    owner.append(runner)
    with pytest.raises(RepairError, match="in flight"):
        runner.step("learner")
    assert runner.phase == "POISONED" and env.timestep == 0


def test_modified_action_cannot_be_recorded_as_if_it_were_executed():
    runner, adapter, env, binding = fixture()
    adapter.mutate_action = True
    runner.boundary_hash = canonical_json_hash(capture(binding))
    with pytest.raises(RepairError, match="modified"):
        runner.step("expert")
    assert runner.phase == "POISONED" and env.timestep == 1


def test_owned_restore_reproduces_original_mixed_control_trace():
    source, *_ = fixture(r.StopContract(8, False, False))
    source.step("expert")
    record = source.snapshot()
    expected = [source.step(mode) for mode in ("learner", "expert", "learner")]
    target, *_ = fixture(r.StopContract(8, False, False))
    target.restore(record, expected_hash=canonical_json_hash(record))
    assert [target.step(mode) for mode in ("learner", "expert", "learner")] == expected


def test_invalid_restore_boundary_rejected_before_live_mutation():
    source, *_ = fixture()
    source.step("learner")
    record = source.snapshot()
    record["graph"]["roots"]["runner"]["attributes"]["completed_steps"] = {"value": 2}
    target, adapter, env, binding = fixture()
    before = target.snapshot()
    with pytest.raises(RepairError, match="boundary"):
        target.restore(record, expected_hash=canonical_json_hash(record))
    assert target.snapshot() == before and target.phase == "BOUNDARY"


@pytest.mark.parametrize(
    "contract",
    [
        lambda: r.StopContract(True, True, True),
        lambda: r.StopContract(0, True, True),
        lambda: r.StopContract(4, 1, True),
    ],
)
def test_invalid_stop_contract_rejected(contract):
    with pytest.raises(RepairError):
        contract()


@pytest.mark.parametrize("change", ["values", "identity"])
def test_post_step_profile_checker_cannot_mutate_history(change):
    owner = []
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 3:
            binding = owner[0]
            if change == "values":
                binding.policy._state[0].fill_(123.0)
            else:
                binding.roots["runner"].last_observation = {
                    key: value.copy()
                    for key, value in binding.roots["runner"].last_observation.items()
                }

    runner, adapter, env, binding = fixture(check=check)
    owner.append(binding)
    with pytest.raises(RepairError, match="profile check changed"):
        runner.step("expert")
    assert runner.phase == "POISONED" and env.timestep == 1


def test_other_runner_cannot_reenter_a_process_global_control_transition():
    owner = []
    source, adapter, env, binding = fixture(callback=lambda: owner[0].step("expert"))
    target, *_ = fixture()
    owner.append(target)
    source.boundary_hash = canonical_json_hash(capture(binding))
    with pytest.raises(RepairError, match="in flight"):
        source.step("expert")
    assert source.phase == "POISONED" and env.timestep == 0
    assert target.phase == "BOUNDARY" and target.state.completed_steps == 0


@pytest.mark.parametrize(
    "source", [np.asarray(["learner"]), np.str_("expert"), None, 1]
)
def test_non_string_source_rejected_before_any_mutation(source):
    runner, adapter, env, binding = fixture()
    before = runner.snapshot()
    with pytest.raises(RepairError, match="source"):
        runner.step(source)
    assert runner.snapshot() == before


@pytest.mark.parametrize("change", ["observation", "native"])
def test_equal_byte_external_object_replacement_rejected(change):
    runner, adapter, env, binding = fixture()
    if change == "observation":
        runner.state.last_observation = {
            key: value.copy() for key, value in runner.state.last_observation.items()
        }
    else:
        env.sim.data._data = SimpleNamespace(qpos=env.sim.data._data.qpos.copy())
    with pytest.raises(RepairError, match="outside"):
        runner.step("learner")
    assert runner.phase == "POISONED" and env.timestep == 0


def test_full_returned_observation_retained_without_expanding_policy_features():
    keys = ("fixture_feature",)
    state = r.initial_state(
        {"fixture_feature": np.zeros(55), "auxiliary_sensor": np.ones(3)},
        keys,
        r.StopContract(4, False, False),
    )
    assert tuple(state.last_observation) == ("fixture_feature", "auxiliary_sensor")
    assert state.last_observation["auxiliary_sensor"].shape == (3,)


def test_missing_generated_feature_is_rejected():
    with pytest.raises(RepairError, match="coverage"):
        r.initial_state(
            {"auxiliary_sensor": np.ones(3)},
            ("fixture_feature",),
            r.StopContract(4, False, False),
        )
