import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.history import (
    export_rng,
    restore_rng,
    export_recurrent,
    restore_recurrent,
    export_numerical_object,
    restore_numerical_object,
)
from hispa.repair.protocol import RepairError
from hispa.repair.training import seeded_model


def policy():
    model = seeded_model(37)
    model.eval()
    shape = (model.rnn.num_layers, 1, model.rnn.hidden_size)
    return SimpleNamespace(
        model=model,
        checkpoint_hash="a" * 64,
        observation_keys=("fixture_generated_feature",),
        _state=(torch.zeros(shape), torch.zeros(shape)),
        _reset_count=1,
        _last_raw_action=None,
    )


def infer(p, vector):
    with torch.no_grad():
        result = p.model(vector, p._state)
    p._state = result["state"]
    p._last_raw_action = result["action"][0, -1].numpy().astype(np.float64)
    return result["action"]


def test_recurrent_restore_matches_next_action_and_exact_history():
    p = policy()
    infer(p, torch.randn(1, 3, 55))
    record = export_recurrent(p)
    vector = torch.randn(1, 2, 55)
    expected = infer(p, vector)
    q = policy()
    restore_recurrent(q, record, expected_hash=canonical_json_hash(record))
    assert export_recurrent(q) == record
    torch.testing.assert_close(infer(q, vector), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reset_count", 0),
        ("device", "cuda:0"),
        ("checkpoint_hash", "b" * 64),
        ("observation_keys", ["changed"]),
    ],
)
def test_recurrent_wrong_identity_rejected_before_mutation(field, value):
    p = policy()
    record = export_recurrent(p)
    before = copy.deepcopy(record)
    record[field] = value
    with pytest.raises(RepairError):
        restore_recurrent(p, record, expected_hash=canonical_json_hash(record))
    assert export_recurrent(p) == before


def test_rng_all_local_generators_resume_exactly():
    env = np.random.default_rng(98)
    record = export_rng(env)
    expected = (random.random(), np.random.random(), env.random(), torch.rand(5))
    restore_rng(env, record, expected_hash=canonical_json_hash(record))
    assert (random.random(), np.random.random(), env.random()) == expected[:3]
    torch.testing.assert_close(torch.rand(5), expected[3], rtol=0, atol=0)


def test_rng_invalid_late_component_leaves_all_generators_unchanged():
    env = np.random.default_rng(98)
    record = export_rng(env)
    bad = copy.deepcopy(record)
    bad["environment"] = {"dict": {"bit_generator": "unknown"}}
    with pytest.raises(RepairError):
        restore_rng(env, bad, expected_hash=canonical_json_hash(bad))
    assert export_rng(env) == record


def test_controller_exports_every_numeric_attribute_and_preserves_reference():
    sim = object()
    controller = SimpleNamespace(
        sim=sim,
        goal=np.array([1.0, 2.0, 3.0]),
        integrator=np.array([0.2]),
        new_update=True,
    )
    state = export_numerical_object(controller, references={"sim": sim})
    controller.goal[:] = 9
    restore_numerical_object(
        controller,
        state,
        references={"sim": sim},
        expected_hash=canonical_json_hash(state),
    )
    np.testing.assert_array_equal(controller.goal, [1, 2, 3])
    assert controller.sim is sim
    controller.custom_interpolator = object()
    with pytest.raises(RepairError):
        export_numerical_object(controller, references={"sim": sim})


def test_controller_wrong_field_coverage_or_shape_rejected_before_mutation():
    sim = object()
    controller = SimpleNamespace(sim=sim, goal=np.zeros(3))
    state = export_numerical_object(controller, references={"sim": sim})
    bad = copy.deepcopy(state)
    bad["attributes"]["new_integrator"] = None
    with pytest.raises(RepairError):
        restore_numerical_object(
            controller,
            bad,
            references={"sim": sim},
            expected_hash=canonical_json_hash(bad),
        )
    assert export_numerical_object(controller, references={"sim": sim}) == state


def test_controller_nested_schema_and_numpy_scalar_types_preserved():
    from hispa.repair.numerical import encode

    controller = SimpleNamespace(state={"value": [np.zeros(2), np.float64(0.5)]})
    record = export_numerical_object(controller, references={})
    restore_numerical_object(
        controller, record, references={}, expected_hash=canonical_json_hash(record)
    )
    assert type(controller.state["value"][1]) is np.float64
    bad = copy.deepcopy(record)
    bad["attributes"]["state"] = encode({"value": [np.zeros(3), np.float64(0.5)]})
    with pytest.raises(RepairError):
        restore_numerical_object(
            controller, bad, references={}, expected_hash=canonical_json_hash(bad)
        )
    assert export_numerical_object(controller, references={}) == record
