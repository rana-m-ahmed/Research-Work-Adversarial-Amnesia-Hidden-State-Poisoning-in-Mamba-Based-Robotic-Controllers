"""Mechanical semantic guards, not runtime admission or scientific evidence."""

import sys
import types
import numpy as np
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError
from hispa.repair import semantics as m



def factory(value):
    def callback(x=1, *, scale=2):
        return np.sin(x) * scale + value

    return callback


def make_guard(callback, constants=None, links=None):
    def provider():
        return m.export_semantics(
            {"sensor": callback}, links=links or {}, constants=constants or {}
        )

    expected, _ = provider()
    return m.SemanticGuard(
        provider, expected=expected, expected_hash=canonical_json_hash(expected)
    )


def test_unchanged_and_export_does_not_execute():
    callback = factory(3)
    guard = make_guard(callback)
    for _ in range(3):
        guard()


@pytest.mark.parametrize(
    "mutation", ["closure", "defaults", "kwdefaults", "metadata", "annotations", "code"]
)
def test_live_mutation_rejected(mutation):
    callback = factory(3)
    guard = make_guard(callback)
    if mutation == "closure":
        callback.__closure__[0].cell_contents = 4
    elif mutation == "defaults":
        callback.__defaults__ = (2,)
    elif mutation == "kwdefaults":
        callback.__kwdefaults__["scale"] = 3
    elif mutation == "metadata":
        callback.__modality__ = "changed"
    elif mutation == "annotations":
        callback.__annotations__["return"] = "changed"
    else:
        callback.__code__ = factory(3).__code__.replace(co_consts=(None, 9))
    with pytest.raises(RepairError):
        guard()


def test_native_global_mutation(monkeypatch):
    guard = make_guard(factory(3))
    monkeypatch.setattr(np, "sin", np.cos)
    with pytest.raises(RepairError):
        guard()


def test_equal_byte_function_rebinding():
    callbacks = {"sensor": factory(3)}

    def provider():
        return m.export_semantics(callbacks, links={}, constants={})

    expected, _ = provider()
    guard = m.SemanticGuard(
        provider, expected=expected, expected_hash=canonical_json_hash(expected)
    )
    callbacks["sensor"] = factory(3)
    assert canonical_json_hash(provider()[0]) == canonical_json_hash(expected)
    with pytest.raises(RepairError):
        guard()


class Root:
    def sensor(self):
        return self.value


def test_bound_root_links():
    root = Root()
    root.value = 3
    guard = make_guard(root.sensor, links={"root": root})
    guard()
    with pytest.raises(RepairError):
        make_guard(root.sensor)


@pytest.mark.parametrize("kind", ["cycle", "depth", "opaque", "bad_name"])
def test_unsupported_values_fail_closed(kind):
    value = []
    if kind == "cycle":
        value.append(value)
    elif kind == "depth":
        for _ in range(m.MAX_DEPTH + 1):
            value = [value]
    elif kind == "opaque":
        value = object()
    constants = {1: value} if kind == "bad_name" else {"value": value}
    with pytest.raises(RepairError):
        make_guard(factory(3), constants=constants)


def bare_module():
    return np


def test_bare_module_rejected():
    with pytest.raises(RepairError, match="bare module"):
        make_guard(bare_module)


def test_wrong_namespace_rejected():
    fn = types.FunctionType(factory(3).__code__, {}, closure=factory(3).__closure__)
    with pytest.raises(RepairError):
        make_guard(fn)


def test_array_identity_and_payload():
    array = np.array([1.0, 2.0])
    guard = make_guard(factory(3), constants={"array": array})
    guard()
    array[0] = 4
    with pytest.raises(RepairError):
        guard()


def never_execute():
    raise RuntimeError("inspection executed callback")


def test_inspection_is_not_execution():
    guard = make_guard(never_execute)
    guard()


def helper(x):
    return x + 1


def dependent(x):
    return helper(x)


def replacement_helper(x):
    return x + 2


def test_transitive_python_helper_rebinding(monkeypatch):
    guard = make_guard(dependent)
    monkeypatch.setattr(sys.modules[__name__], "helper", replacement_helper)
    with pytest.raises(RepairError):
        guard()


def test_source_unavailable_rejected():
    callback = factory(3)
    callback.__code__ = callback.__code__.replace(co_filename="<not-a-source-file>")
    with pytest.raises(RepairError, match="source file unavailable"):
        make_guard(callback)


def nested_global(values):
    return sum(np.sin(value) for value in values)


def test_nested_code_global_mutation(monkeypatch):
    guard = make_guard(nested_global)
    monkeypatch.setattr(np, "sin", np.cos)
    with pytest.raises(RepairError):
        guard()


def test_nested_code_depth_is_bounded():
    callback = factory(3)
    code = callback.__code__
    for _ in range(m.MAX_DEPTH + 1):
        code = code.replace(co_consts=(None, code))
    callback.__code__ = code
    with pytest.raises(RepairError, match="traversal exceeds bounds"):
        make_guard(callback)


def test_aggregate_bytes_budget(monkeypatch):
    monkeypatch.setattr(m, "MAX_BYTES", 10)
    inspector = m.Inspector({})
    inspector.value("123456")
    with pytest.raises(RepairError, match="aggregate"):
        inspector.value("123456")


def test_numpy_scalar_subclass_rejected_without_execution():
    calls = []

    class InjectedScalar(np.float64):
        def tobytes(self):
            calls.append("executed")
            return super().tobytes()

    with pytest.raises(RepairError, match="unresolved semantic value"):
        m.Inspector({}).value(InjectedScalar(1))
    assert calls == []
