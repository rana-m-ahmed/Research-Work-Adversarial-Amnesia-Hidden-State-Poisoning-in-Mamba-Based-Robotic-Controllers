import copy
from types import SimpleNamespace

import numpy as np
import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError
from hispa.repair.numerical import MAX_ARRAY_BYTES

from hispa.repair import graph


def fixture():
    native = np.arange(12, dtype=np.float64)
    base = np.arange(12, dtype=np.float64).reshape(3, 4)
    frozen = base[0].view()
    frozen.setflags(write=False)
    shared = {"matrix": base}
    obj = SimpleNamespace(
        full=base,
        same=base,
        column=base[:, 1],
        reverse=base[:, ::-1],
        frozen=frozen,
        native=native[2:5],
        dictionary=shared,
        shared_dictionary=shared,
        last=7,
    )
    return obj, native


def export(obj, native):
    return graph.export_graph(
        {"robot": obj}, references={}, native_arrays={"qpos": native}
    )


def test_shared_strided_containers_and_native_views_survive_prepare_and_apply():
    source, native = fixture()
    target, old_native = fixture()
    scratch_native = native.copy()
    payload = export(source, native)
    before = export(target, old_native)
    plans = graph.prepare_graph(
        {"robot": target},
        payload,
        references={},
        native_arrays={"qpos": scratch_native},
        expected_hash=canonical_json_hash(payload),
    )
    assert export(target, old_native) == before
    graph.apply_prepared_graph(plans)
    assert target.full is target.same
    assert target.dictionary is target.shared_dictionary
    assert target.dictionary["matrix"] is target.full
    target.full[1, 1] = 999
    assert target.column[1] == 999 and target.reverse[1, 2] == 999
    scratch_native[2] = 777
    assert target.native[0] == 777 and old_native[2] != 777
    assert target.frozen.flags.writeable is False
    with pytest.raises(ValueError):
        target.frozen[0] = 22


@pytest.mark.parametrize(
    "mutation",
    [
        "checksum",
        "offset",
        "stride",
        "shape",
        "extra",
        "late",
        "native",
        "unused",
        "cycle",
        "writeable",
    ],
)
def test_bad_graph_fails_before_any_live_history_mutation(mutation):
    source, native = fixture()
    target, target_native = fixture()
    payload = export(source, native)
    before = export(target, target_native)
    bad = copy.deepcopy(payload)
    if mutation == "checksum":
        checksum = "a" * 64
    elif mutation == "offset":
        bad["arrays"]["array0"]["offset"] = 999999
    elif mutation == "stride":
        bad["arrays"]["array0"]["strides"][0] = 1
    elif mutation == "shape":
        bad["arrays"]["array0"]["shape"] = [-1, 4]
    elif mutation == "extra":
        bad["roots"]["robot"]["attributes"]["hidden"] = {"value": 4}
    elif mutation == "late":
        bad["roots"]["robot"]["attributes"]["last"] = {"value": "wrong-type"}
    elif mutation == "native":
        for record in bad["storage"].values():
            if record["kind"] == "native":
                record["name"] = "unbound"
    elif mutation == "unused":
        bad["containers"]["unused"] = {"kind": "list", "items": []}
    elif mutation == "cycle":
        bad["containers"]["container0"]["items"][0][1] = {"container_ref": "container0"}
    else:
        bad["arrays"]["array0"]["writeable"] = "true"
    if mutation != "checksum":
        checksum = canonical_json_hash(bad)
    with pytest.raises(RepairError):
        graph.prepare_graph(
            {"robot": target},
            bad,
            references={},
            native_arrays={"qpos": target_native},
            expected_hash=checksum,
        )
    assert export(target, target_native) == before


def test_repeated_container_cannot_hide_changed_nested_target_schema():
    source, native = fixture()
    target, target_native = fixture()
    target.shared_dictionary = {"matrix": "unsupported-second-instance"}
    payload = export(source, native)
    before = export(target, target_native)
    with pytest.raises(RepairError, match="alias identity"):
        graph.prepare_graph(
            {"robot": target},
            payload,
            references={},
            native_arrays={"qpos": target_native},
            expected_hash=canonical_json_hash(payload),
        )
    assert export(target, target_native) == before


def test_broadcast_logical_size_cannot_bypass_storage_limit():
    huge = np.broadcast_to(np.array([1.0]), (MAX_ARRAY_BYTES,))
    with pytest.raises(RepairError, match="codec bounds"):
        export(SimpleNamespace(view=huge), np.zeros(1))
    source = SimpleNamespace(view=np.broadcast_to(np.array([1.0]), (4,)))
    target = SimpleNamespace(view=np.broadcast_to(np.array([1.0]), (4,)))
    payload = export(source, np.zeros(1))
    payload["arrays"]["array0"]["shape"] = [MAX_ARRAY_BYTES]
    with pytest.raises(RepairError, match="codec bounds"):
        graph.prepare_graph(
            {"robot": target},
            payload,
            references={},
            native_arrays={"qpos": np.zeros(1)},
            expected_hash=canonical_json_hash(payload),
        )


def test_shared_readonly_none_sentinel_keeps_identity_and_flags():
    value = np.array(None, dtype=object)
    value.setflags(write=False)
    source = SimpleNamespace(current=value, last=value)
    target = SimpleNamespace(
        current=np.array(None, dtype=object), last=np.array(None, dtype=object)
    )
    payload = export(source, np.zeros(1))
    plans = graph.prepare_graph(
        {"robot": target},
        payload,
        references={},
        native_arrays={"qpos": np.zeros(1)},
        expected_hash=canonical_json_hash(payload),
    )
    graph.apply_prepared_graph(plans)
    assert target.current is target.last
    assert target.current.flags.writeable is False


@pytest.mark.parametrize(
    "kind,malformation",
    [
        ("DeltaBuffer", "shape"),
        ("DeltaBuffer", "dtype"),
        ("RingBuffer", "shape"),
        ("RingBuffer", "dtype"),
    ],
)
def test_buffer_declared_dimensions_reject_identically_malformed_receiver(
    kind, malformation
):
    # Structural fixture only; the private robot probe separately uses pinned
    # Robosuite. This test requires no simulator package or research input.
    cls = type(kind, (), {"__module__": "robosuite.utils.buffers"})
    source_buffer, target_buffer = cls(), cls()
    for buffer in (source_buffer, target_buffer):
        buffer.dim = 2
        if kind == "DeltaBuffer":
            buffer.current, buffer.last = np.zeros(2), np.zeros(2)
        else:
            buffer.length, buffer.ptr, buffer._size = 3, 2, 0
            buffer.buf = np.zeros((3, 2))
    attribute = "current" if kind == "DeltaBuffer" else "buf"
    shape = (3,) if kind == "DeltaBuffer" else (3, 7)
    if malformation == "dtype":
        shape = (2,) if kind == "DeltaBuffer" else (3, 2)
    for buffer in (source_buffer, target_buffer):
        setattr(
            buffer,
            attribute,
            np.zeros(
                shape, dtype=np.float32 if malformation == "dtype" else np.float64
            ),
        )
    source, target = (
        SimpleNamespace(buffer=source_buffer),
        SimpleNamespace(buffer=target_buffer),
    )
    native = np.zeros(1)
    payload = export(source, native)
    before = export(target, native)
    with pytest.raises(RepairError, match="buffer"):
        graph.prepare_graph(
            {"robot": target},
            payload,
            references={},
            native_arrays={"qpos": native},
            expected_hash=canonical_json_hash(payload),
        )
    assert export(target, native) == before
