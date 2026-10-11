"""Synthetic snapshot mechanics only; no pinned native/profile admission."""

import _io

import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.native_reader import NativeDispatchReader
from hispa.repair.protocol import RepairError

from hispa.repair import semantics as s


def no_motion():
    return None


@pytest.fixture
def synthetic_reader(monkeypatch):
    reader = object.__new__(NativeDispatchReader)
    reader.admission = {"schema_version": "hispa-repair-native-inspector-admission/v3"}
    reader.admission_hash = "a" * 64
    reader.io_module = _io
    reader.io_types = (
        _io.StringIO,
        _io._TextIOBase,
        _io._IOBase,
        _io.UnsupportedOperation,
    )
    reader.dispatcher = object
    activity = []
    mutation = {}

    def guard(value):
        assert value is reader
        activity.append("guard")

    def read(value, original):
        assert value is reader and activity[-1] == "guard"
        activity.append("snapshot")
        exception = original is _io.UnsupportedOperation
        chain = (
            (_io.UnsupportedOperation, OSError, ValueError, Exception, BaseException)
            if exception
            else reader.io_types[:3]
        )
        rows = []
        for cls in chain:
            row = dict(
                type=cls,
                bases=cls.__bases__,
                mro=cls.__mro__,
                namespace=dict(vars(cls)),
                slots={},
                methods=[],
                getsets=[],
                flags=cls.__flags__,
                basicsize=cls.__basicsize__,
                itemsize=cls.__itemsize__,
                dictoffset=cls.__dictoffset__,
                weaklistoffset=cls.__weakrefoffset__,
                vectorcall_offset=0,
                members=[dict(name="fixture_member", type=1, offset=0, flags=1)],
            )
            rows.append(row)
        if "member" in mutation:
            rows[0]["members"] = mutation["member"]
        if "foreign_descriptor" in mutation:
            rows[0]["namespace"]["foreign"] = vars(BaseException)["args"]
        if "unknown_namespace" in mutation:
            rows[0]["namespace"]["unknown"] = mutation["unknown_namespace"]
        key = "exception_types" if exception else "native_types"
        return {key: tuple(rows)}, {
            "executable_owners": (),
            "module_definition_owner": {
                "payload_sha256": "b" * 64,
                "relative_address": 0,
                "permissions": "rw-p",
            },
        }

    monkeypatch.setattr(NativeDispatchReader, "_io_guard", guard)
    monkeypatch.setattr(NativeDispatchReader, "read_io_bindings", read)
    return reader, activity, mutation


def export(reader):
    return s.export_semantics(
        callables={"no_motion": no_motion},
        links={},
        constants={
            "stream_type": _io.StringIO,
            "exception_type": _io.UnsupportedOperation,
        },
        numpy_reader=reader,
    )


def test_fresh_snapshot_metadata_does_not_replace_live_identity_anchors(
    synthetic_reader,
):
    reader, activity, _ = synthetic_reader
    # Warm fixture type lookup caches before the externally supplied fixture graph.
    export(reader)
    expected, _ = export(reader)
    guard = s.SemanticGuard(
        lambda: export(reader),
        expected=expected,
        expected_hash=canonical_json_hash(expected),
    )
    guard()
    guard()
    assert activity.count("snapshot") >= 6
    assert expected["callables"]["callable1"]["kind"] == "native_io_type"


def test_mutable_exception_namespace_change_rejects_fixture_expectation(
    synthetic_reader,
):
    reader, _, _ = synthetic_reader
    export(reader)
    expected, _ = export(reader)
    guard = s.SemanticGuard(
        lambda: export(reader),
        expected=expected,
        expected_hash=canonical_json_hash(expected),
    )
    setattr(_io.UnsupportedOperation, "hispa_diagnostic_marker", 42)
    try:
        with pytest.raises(RepairError, match="semantic"):
            guard()
    finally:
        delattr(_io.UnsupportedOperation, "hispa_diagnostic_marker")


def test_unknown_namespace_value_is_not_executed(synthetic_reader):
    reader, _, mutation = synthetic_reader

    class Trap:
        @property
        def dangerous(self):
            pytest.fail("custom descriptor executed")

    mutation["unknown_namespace"] = property(lambda _: pytest.fail("getter executed"))
    with pytest.raises(RepairError, match="unresolved semantic"):
        export(reader)


def test_foreign_native_descriptor_rejected(synthetic_reader):
    reader, _, mutation = synthetic_reader
    mutation["foreign_descriptor"] = True
    with pytest.raises(RepairError, match="foreign native type"):
        export(reader)


@pytest.mark.parametrize(
    "member",
    [
        None,
        {},
        [dict(name="x", type=True, offset=0, flags=1)],
        [dict(name="x", type=1, offset=0, flags=1, extra=0)],
        [dict(name="x" * 256, type=1, offset=0, flags=1)],
    ],
)
def test_malformed_member_metadata_rejected(synthetic_reader, member):
    reader, _, mutation = synthetic_reader
    mutation["member"] = member
    with pytest.raises(RepairError, match="member metadata"):
        export(reader)


def test_older_reader_cannot_export_io_semantics(synthetic_reader):
    reader, _, _ = synthetic_reader
    reader.admission["schema_version"] = "hispa-repair-native-inspector-admission/v2"
    with pytest.raises(RepairError, match="unresolved semantic"):
        export(reader)
