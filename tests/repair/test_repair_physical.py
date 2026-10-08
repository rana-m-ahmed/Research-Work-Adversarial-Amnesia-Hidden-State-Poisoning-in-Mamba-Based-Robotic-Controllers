import copy

import numpy as np
import pytest

from hispa.repair.numerical import decode, encode
from hispa.repair.oracle import MotionOracle, OracleConfig, action
from hispa.repair.protocol import RepairError


def oracle():
    return MotionOracle(
        OracleConfig(0.05, 0.08, 0.015, 0.01, 0.006, 0.15, 2, 2, 0.06, 12)
    )


def p(z, grasp=False):
    return {
        "eef": [0, 0, z],
        "cube": [0, 0, 0],
        "grasp": grasp,
        "success": False,
        "aperture": 0.02 if grasp else 0.07,
    }


@pytest.mark.parametrize("dtype", ["float64", "float32", "uint8", "int64", "bool"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 3)])
def test_array_codec_exact(dtype, shape):
    array = np.zeros(shape, dtype=dtype)
    actual = decode(encode(array))
    assert actual.dtype == array.dtype and actual.shape == array.shape
    assert actual.tobytes() == array.tobytes()


def test_nested_codec_preserves_rng_and_tag_keys():
    value = {"array": (np.arange(3), [False, None, "x"]), "tuple": {"dict": 1}}
    actual = decode(encode(value))
    assert isinstance(actual["array"], tuple)
    np.testing.assert_array_equal(actual["array"][0], value["array"][0])
    assert actual["tuple"] == value["tuple"]
    rng = np.random.get_state()
    result = decode(encode(rng))
    assert result[0] == rng[0] and result[2:] == rng[2:]
    np.testing.assert_array_equal(result[1], rng[1])


@pytest.mark.parametrize(
    "bad", [float("nan"), np.array([float("inf")]), np.array([object()]), object()]
)
def test_codec_rejects_unsafe_objects(bad):
    with pytest.raises(RepairError):
        encode(bad)


@pytest.mark.parametrize(
    "key,value",
    [
        ("dtype", "|O8"),
        ("shape", [-1]),
        ("shape", [True]),
        ("hex", "00"),
        ("hex", "gg" * 8),
    ],
)
def test_codec_rejects_invalid_arrays(key, value):
    record = encode(np.zeros(1))["array"]
    record[key] = value
    with pytest.raises(RepairError):
        decode({"array": record})


def test_proposed_labels_never_advance_expert():
    expert = oracle()
    before = copy.deepcopy(expert.export())
    for _ in range(50):
        proposal = expert.propose(p(0.08))
        assert proposal[6] == -1
    assert expert.export() == before
    expert.observe(proposal, p(0.09), p(0.08), transition_id="0")
    assert expert.phase == "descend"


def test_close_requires_actual_gripper_and_contact_then_lift_is_frozen():
    expert = oracle()
    expert.observe([0] * 6 + [-1], p(0.09), p(0.08), transition_id="0")
    expert.observe([0] * 6 + [-1], p(0.08), p(0.015), transition_id="1")
    assert expert.phase == "close"
    for i in range(2, 10):
        expert.propose(p(0.015))
        expert.observe([0] * 6 + [1], p(0.015), p(0.015), transition_id=str(i))
    assert expert.phase == "close" and expert.counter == 0
    expert.observe([0] * 6 + [1], p(0.015), p(0.015, True), transition_id="10")
    expert.observe([0] * 6 + [1], p(0.015, True), p(0.016, True), transition_id="11")
    assert expert.phase == "lift"
    target = expert.lift_target.copy()
    expert.propose(p(0.03, True))
    np.testing.assert_array_equal(expert.lift_target, target)
    expert.observe([0] * 6 + [1], p(0.03, True), p(0.04, False), transition_id="12")
    assert expert.phase == "reopen" and expert.lift_target is None
    assert expert.propose(p(0.04))[6] == -1


def test_mixed_control_early_close_reopens_and_requires_actual_open():
    expert = oracle()
    expert.observe([0] * 6 + [1], p(0.2), p(0.18), transition_id="0")
    assert expert.phase == "reopen"
    expert.observe([0] * 6 + [1], p(0.18), p(0.1), transition_id="1")
    assert expert.counter == 0
    expert.observe([0] * 6 + [-1], p(0.1), p(0.09), transition_id="2")
    expert.observe([0] * 6 + [-1], p(0.09), p(0.08), transition_id="3")
    assert expert.phase == "approach"


def test_duplicate_transition_rejected_before_mutation_and_restore_continues():
    expert = oracle()
    expert.observe([0] * 6 + [-1], p(0.09), p(0.08), transition_id="0")
    state = copy.deepcopy(expert.export())
    with pytest.raises(RepairError):
        expert.observe([0] * 6 + [1], p(0.08), p(0.02), transition_id="0")
    assert expert.export() == state
    restored = oracle()
    restored.restore(state)
    np.testing.assert_array_equal(restored.propose(p(0.08)), expert.propose(p(0.08)))
    restored.observe([0] * 6 + [-1], p(0.08), p(0.015), transition_id="1")
    assert restored.phase == "close"


@pytest.mark.parametrize(
    "bad", [[0] * 6 + [0], [2] + [0] * 5 + [1], [float("nan")] * 7, [0] * 6]
)
def test_actions_are_rejected_never_clipped(bad):
    with pytest.raises(RepairError):
        action(bad)


@pytest.mark.parametrize(
    "key,value",
    [
        ("close_contact_steps", True),
        ("reopen_steps", 0),
        ("grasp_offset", 0.2),
        ("lift_height", float("inf")),
    ],
)
def test_unreviewed_geometry_or_counts_rejected(key, value):
    values = oracle().config.__dict__.copy()
    values[key] = value
    with pytest.raises(RepairError):
        OracleConfig(**values)


def test_reopen_requires_measured_aperture_not_only_lost_contact():
    expert = oracle()
    expert.observe([0] * 6 + [1], p(0.2), p(0.18), transition_id="0")
    closed = p(0.08)
    closed["aperture"] = 0.01
    for i in range(1, 5):
        expert.observe([0] * 6 + [-1], closed, closed, transition_id=str(i))
    assert expert.phase == "reopen" and expert.counter == 0
    expert.observe([0] * 6 + [-1], closed, p(0.08), transition_id="5")
    expert.observe([0] * 6 + [-1], p(0.08), p(0.08), transition_id="6")
    assert expert.phase == "approach"


def test_missing_contact_has_bounded_reopen_recovery():
    expert = oracle()
    expert.observe([0] * 6 + [-1], p(0.09), p(0.08), transition_id="0")
    expert.observe([0] * 6 + [-1], p(0.08), p(0.015), transition_id="1")
    for i in range(expert.config.close_attempt_cap):
        expert.observe([0] * 6 + [1], p(0.015), p(0.015), transition_id=str(i + 2))
    assert expert.phase == "reopen" and expert.attempt_steps == 0
    assert expert.propose(p(0.015))[6] == -1


@pytest.mark.parametrize(
    "field,value",
    [
        ("counter", 999),
        ("attempt_steps", 999),
        ("last_transition", (0, "z" * 64)),
        ("phase", "lift"),
    ],
)
def test_unreachable_oracle_history_rejected_without_mutation(field, value):
    expert = oracle()
    expert.observe([0] * 6 + [-1], p(0.09), p(0.08), transition_id="0")
    before = expert.export()
    bad = copy.deepcopy(before)
    bad[field] = value
    with pytest.raises(RepairError):
        expert.restore(bad)
    assert expert.export() == before


def test_encoder_rejects_undecodable_dimensions():
    with pytest.raises(RepairError):
        encode(np.zeros((1,) * 9))
