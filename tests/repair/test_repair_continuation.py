import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.numerical import encode, decode
from hispa.repair.oracle import MotionOracle, OracleConfig
from hispa.repair.protocol import RepairError
from hispa.repair.training import seeded_model

from hispa.repair import continuation


@pytest.fixture(autouse=True)
def mechanical_cache_fixture(monkeypatch):
    # Transaction tests exercise sequencing/rollback. They do not emulate or
    # qualify MuJoCo; a separate actual Panda probe verifies native integration.
    def export(tracker, **identity):
        return {
            "qpos": encode(tracker.sim.data._data.qpos),
            "evaluation_seed": encode(tracker.seed),
        }

    def prepare(model, record, **identity):
        if set(record) != {"qpos", "evaluation_seed"}:
            raise RepairError("fixture cache fields differ")
        return SimpleNamespace(qpos=decode(record["qpos"]))

    monkeypatch.setattr(continuation, "export_cache", export)
    monkeypatch.setattr(continuation, "prepare_cache", prepare)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def binding(value=0.0):
    native = SimpleNamespace(qpos=np.full(3, value))
    sim = SimpleNamespace(
        data=SimpleNamespace(_data=native), model=SimpleNamespace(_model=object())
    )
    tracker = SimpleNamespace(sim=sim, seed=np.zeros(3))
    matrix = np.full((2, 3), value)
    shared = {"matrix": matrix}
    root = SimpleNamespace(
        qpos=native.qpos, matrix=matrix, shared=shared, same=shared, steps=2
    )
    model = seeded_model(37)
    model.eval()
    shape = (model.rnn.num_layers, 1, model.rnn.hidden_size)
    policy = SimpleNamespace(
        model=model,
        checkpoint_hash="a" * 64,
        observation_keys=("fixture_feature",),
        _state=(torch.full(shape, value), torch.full(shape, value)),
        _reset_count=1,
        _last_raw_action=None,
    )
    oracle = MotionOracle(
        OracleConfig(0.05, 0.08, 0.015, 0.01, 0.006, 0.15, 2, 2, 0.06, 12)
    )
    return continuation.Binding(
        tracker,
        {"runner": root},
        {},
        policy,
        oracle,
        np.random.default_rng(7),
        {
            "model_xml": "fixture XML",
            "source_commit": "a" * 40,
            "runtime_hash": "b" * 64,
        },
        "c" * 64,
    )


def test_combined_prepare_no_mutation_commit_exact_and_consumed():
    source, target = binding(2.0), binding(0.0)
    record = continuation.capture(source)
    before = continuation.capture(target)
    old_native = target.tracker.sim.data._data
    plan = continuation.prepare(
        target, record, expected_hash=canonical_json_hash(record)
    )
    assert continuation.capture(target) == before
    assert target.tracker.sim.data._data is old_native
    plan.commit()
    assert continuation.capture(target) == record
    assert plan.state == "COMMITTED"
    assert target.roots["runner"].shared is target.roots["runner"].same
    assert target.roots["runner"].qpos is not old_native.qpos
    assert np.shares_memory(
        target.roots["runner"].qpos, target.tracker.sim.data._data.qpos
    )
    with pytest.raises(RepairError, match="consumed"):
        plan.commit()


@pytest.mark.parametrize("component", ["cache", "graph", "recurrent", "oracle", "rng"])
def test_invalid_late_component_cannot_modify_any_live_state(component):
    source, target = binding(2.0), binding(0.0)
    record = copy.deepcopy(continuation.capture(source))
    before = continuation.capture(target)
    native, matrix = target.tracker.sim.data._data, target.roots["runner"].matrix
    if component == "cache":
        record[component]["unexpected"] = 1
    elif component == "graph":
        record[component]["roots"]["runner"]["attributes"]["steps"] = {"value": "bad"}
    elif component == "recurrent":
        record[component]["device"] = "cuda:0"
    elif component == "oracle":
        record[component]["phase"] = "lift"
    else:
        record[component]["environment"] = {"dict": {"bit_generator": "unknown"}}
    with pytest.raises(RepairError):
        continuation.prepare(target, record, expected_hash=canonical_json_hash(record))
    assert (
        target.tracker.sim.data._data is native
        and target.roots["runner"].matrix is matrix
    )
    assert continuation.capture(target) == before


def test_changed_live_history_rejects_stale_plan_without_overwriting_change():
    source, target = binding(2.0), binding(0.0)
    record = continuation.capture(source)
    plan = continuation.prepare(
        target, record, expected_hash=canonical_json_hash(record)
    )
    target.roots["runner"].steps += 1
    changed = continuation.capture(target)
    with pytest.raises(RepairError, match="changed after"):
        plan.commit()
    assert plan.state == "STALE" and continuation.capture(target) == changed


@pytest.mark.parametrize("failure", ["graph", "policy", "rng", "readback", "interrupt"])
def test_apply_failure_rolls_back_exact_original_objects_and_history(
    monkeypatch, failure
):
    source, target = binding(2.0), binding(0.0)
    record = continuation.capture(source)
    before = continuation.capture(target)
    native, matrix, recurrent = (
        target.tracker.sim.data._data,
        target.roots["runner"].matrix,
        target.policy._state,
    )
    plan = continuation.prepare(
        target, record, expected_hash=canonical_json_hash(record)
    )

    def fail(*args):
        if failure == "interrupt":
            raise KeyboardInterrupt("fixture interruption")
        raise RuntimeError("fixture apply failure")

    if failure in {"graph", "interrupt"}:
        original_graph = continuation.apply_prepared_graph

        def apply_graph(plans):
            original_graph(plans[:1])
            fail()

        monkeypatch.setattr(continuation, "apply_prepared_graph", apply_graph)
    elif failure == "policy":
        original = continuation.apply_prepared_recurrent

        def apply(policy, prepared):
            if prepared is plan.recurrent:
                original(policy, prepared)
                fail()
            original(policy, prepared)

        monkeypatch.setattr(continuation, "apply_prepared_recurrent", apply)
    elif failure == "rng":
        original = continuation.apply_prepared_rng

        def apply(generator, prepared):
            original(generator, prepared)
            if prepared is plan.rng:
                fail()

        monkeypatch.setattr(continuation, "apply_prepared_rng", apply)
    else:
        # Simulate corruption of an internal prepared value to require readback
        # rollback. Such plans are never accepted from portable input.
        plan.graph[-1][1]["steps"] += 1
    with pytest.raises((RepairError, RuntimeError, KeyboardInterrupt)):
        plan.commit()
    assert plan.state == "ROLLED_BACK"
    assert target.tracker.sim.data._data is native
    assert target.roots["runner"].matrix is matrix
    assert target.policy._state is recurrent
    assert continuation.capture(target) == before
    with pytest.raises(RepairError, match="consumed"):
        plan.commit()


def test_failed_rollback_poison_marks_bound_simulator_and_prevents_new_restore(
    monkeypatch,
):
    source, target = binding(2.0), binding(0.0)
    record = continuation.capture(source)
    plan = continuation.prepare(
        target, record, expected_hash=canonical_json_hash(record)
    )

    def fail(*args):
        raise RuntimeError("fixture permanent generator failure")

    monkeypatch.setattr(continuation, "apply_prepared_rng", fail)
    with pytest.raises(RepairError, match="rollback failed"):
        plan.commit()
    assert (
        plan.state == "POISONED" and target.tracker.sim._hispa_repair_restore_poisoned
    )
    with pytest.raises(RepairError, match="poisoned"):
        continuation.capture(target)
    with pytest.raises(RepairError, match="poisoned"):
        continuation.prepare(target, record, expected_hash=canonical_json_hash(record))


def test_commit_on_different_thread_rejected_before_mutation():
    import concurrent.futures

    source, target = binding(2.0), binding(0.0)
    record, before = continuation.capture(source), continuation.capture(target)
    plan = continuation.prepare(
        target, record, expected_hash=canonical_json_hash(record)
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(RepairError, match="different thread"):
            executor.submit(plan.commit).result()
    assert continuation.capture(target) == before


@pytest.mark.parametrize(
    "replacement",
    ["policy", "matrix", "container", "oracle_config", "native_model", "data_wrapper"],
)
def test_equal_byte_identity_replacement_invalidates_plan_without_discarding_new_alias(
    replacement,
):
    from dataclasses import replace

    source, target = binding(2.0), binding(0.0)
    record = continuation.capture(source)
    plan = continuation.prepare(
        target, record, expected_hash=canonical_json_hash(record)
    )
    if replacement == "policy":
        target.policy._state = tuple(tensor.clone() for tensor in target.policy._state)
        new = target.policy._state
    elif replacement == "matrix":
        target.roots["runner"].matrix = target.roots["runner"].matrix.copy()
        new = target.roots["runner"].matrix
    elif replacement == "container":
        root = target.roots["runner"]
        root.shared = dict(root.shared)
        root.same = root.shared
        new = root.shared
    elif replacement == "oracle_config":
        target.oracle.config = replace(target.oracle.config)
        new = target.oracle.config
    elif replacement == "native_model":
        target.tracker.sim.model._model = object()
        new = target.tracker.sim.model._model
    else:
        target.tracker.sim.data = SimpleNamespace(_data=target.tracker.sim.data._data)
        new = target.tracker.sim.data
    changed = continuation.capture(target)
    with pytest.raises(RepairError, match="changed after"):
        plan.commit()
    assert continuation.capture(target) == changed
    assert {
        "policy": target.policy._state,
        "matrix": target.roots["runner"].matrix,
        "container": target.roots["runner"].shared,
        "oracle_config": target.oracle.config,
        "native_model": target.tracker.sim.model._model,
        "data_wrapper": target.tracker.sim.data,
    }[replacement] is new
