"""Admission barriers before private binary loading; no native artifact needed."""

from pathlib import Path
import pytest
from hispa.repair import native_reader as n
from hispa.repair.protocol import RepairError
from hispa.repair.semantics import Inspector


def test_unfrozen_study_rejects_before_binary_or_network(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setattr(
        n, "private_root", lambda *_: pytest.fail("private binary access")
    )
    with pytest.raises(RepairError):
        n.NativeDispatchReader(
            repository=root,
            protocol_path=root
            / "protocol/collector-repair/repair-20261008-protocol.json",
            stage="physical_audit",
            artifact=tmp_path / "untrusted.so",
            expected_admission_hash="a" * 64,
            network_git=lambda _: pytest.fail("network before protocol approval"),
        )


def test_arbitrary_numpy_inspection_backend_rejected():
    with pytest.raises(RepairError, match="explicit admitted NumPy reader"):
        Inspector({}, numpy_reader=object())


def test_function_metadata_subclass_rejects_without_custom_hash():
    class Foreign(str):
        def __hash__(self):
            pytest.fail("foreign module hash invoked")

    def callback():
        return 1

    callback.__module__ = Foreign(__name__)
    with pytest.raises(RepairError, match="exact strings"):
        Inspector({}).callable(callback)


@pytest.mark.parametrize("failure_phase", ["create", "execute"])
def test_native_load_failure_is_durable_and_cannot_retry(
    tmp_path, monkeypatch, failure_phase
):
    import json
    import sys
    import types

    name = "_hispa_test_native_failure_" + failure_phase
    state = tmp_path / "load-state"
    calls = []
    admission = {
        "source_commit": "a" * 40,
        "runtime_hash": "b" * 64,
        "inspector_binary_sha256": "c" * 64,
    }

    class Loader:
        def create_module(self, spec):
            calls.append("create")
            assert name in sys.modules
            assert (state / "load-intent.json").is_file()
            if failure_phase == "create":
                raise RuntimeError("native create failed")
            return types.ModuleType(name)

        def exec_module(self, module):
            calls.append("execute")
            raise RuntimeError("native execute failed")

    spec = n.importlib.util.spec_from_loader(name, Loader())
    monkeypatch.setattr(n.importlib.util, "spec_from_file_location", lambda *_: spec)
    try:
        with pytest.raises(RuntimeError, match="native"):
            n._load_once(name, tmp_path / "native.so", state, admission, "d" * 64)
        assert type(sys.modules[name]) is types.ModuleType
        assert (
            json.loads((state / "load-intent.json").read_text())["admission_hash"]
            == "d" * 64
        )
        with pytest.raises(RepairError, match="already attempted"):
            n._load_once(name, tmp_path / "native.so", state, admission, "d" * 64)
        del sys.modules[name]
        with pytest.raises(RepairError, match="already attempted"):
            n._load_once(name, tmp_path / "native.so", state, admission, "d" * 64)
        assert calls == (
            ["create"] if failure_phase == "create" else ["create", "execute"]
        )
    finally:
        sys.modules.pop(name, None)


def test_native_load_missing_parent_rejected_before_initialization(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        n.importlib.util,
        "spec_from_file_location",
        lambda *_: pytest.fail("native initialization"),
    )
    state = tmp_path / "absent-parent" / "attempt"
    with pytest.raises(RepairError, match="existing qualified parent"):
        n._load_once(
            "_hispa_missing_parent", tmp_path / "native.so", state, {}, "a" * 64
        )
    assert not state.parent.exists()


@pytest.mark.parametrize(
    "schema, providers",
    [("v1", (object(),)), ("v2", []), ("v2", (object(), object(), object()))],
)
def test_mapped_provider_cannot_be_arbitrary_or_extend_v1(schema, providers):
    # Synthetic guard fixture never loads a payload or invokes a callback.
    reader = object.__new__(n.NativeDispatchReader)
    reader.mapped_payloads = providers
    reader.admission = {
        "schema_version": "hispa-repair-native-inspector-admission/" + schema,
        "interpreter_library_path": "/qualified/libpython3.12.so.1.0",
        "interpreter_library_sha256": "a" * 64,
        "inspector_binary_sha256": "b" * 64,
        "numpy_native_sha256": "c" * 64,
    }
    reader.artifact, reader.native_file = Path("/inspector.so"), Path("/numpy.so")
    with pytest.raises(RepairError):
        n.NativeDispatchReader._mapping_guard(reader)


@pytest.mark.parametrize(
    "method", ["guard", "_stamp", "_mappings", "owners", "_owner", "__init__"]
)
def test_mapping_class_method_replacement_rejects_without_invocation(
    monkeypatch, method
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("substituted mapping method was invoked")

    monkeypatch.setattr(n.MAPPED_TYPE, method, forbidden)
    with pytest.raises(
        RepairError, match="inspection (methods|class namespace) changed"
    ):
        n.NativeDispatchReader._mapping_methods_unchanged()


def test_mapping_method_code_replacement_rejects_without_invocation(monkeypatch):
    function = vars(n.MAPPED_TYPE)["guard"]

    def substituted(self):
        pytest.fail("substituted code was invoked")

    monkeypatch.setattr(function, "__code__", substituted.__code__)
    with pytest.raises(
        RepairError, match="inspection (methods|class namespace) changed"
    ):
        n.NativeDispatchReader._mapping_methods_unchanged()


def test_equal_declaration_provider_replacement_cannot_rebaseline():
    reader = object.__new__(n.NativeDispatchReader)

    def fixture():
        # Same exact class and declarations; neither instance is admitted.
        payload = object.__new__(n.MAPPED_TYPE)
        payload.path, payload.sha256 = Path("/same.so"), "a" * 64
        return payload

    original = (fixture(), fixture(), fixture())
    reader._mapped_originals = original
    reader._mapped_baselines = ((), (), ())
    reader.mapped_payloads = (fixture(), fixture(), fixture())
    reader.admission = {"schema_version": "hispa-repair-native-inspector-admission/v2"}
    with pytest.raises(RepairError, match="replaced after admission"):
        n.NativeDispatchReader._mapping_guard(reader)


def test_mutated_mapping_row_cannot_change_retained_baseline():
    import threading

    payload = object.__new__(n.MAPPED_TYPE)
    payload.path, payload.sha256 = Path("/diagnostic.so"), "a" * 64
    payload.thread = threading.current_thread()
    payload.stamp = (1, 2, 3, 4, 5, 1)
    payload.base = 0x1000
    payload.mappings = (
        {
            "start": 0x1000,
            "end": 0x2000,
            "permissions": "r-xp",
            "offset": 0,
            "device": (8, 1),
            "inode": 42,
            "path": "/diagnostic.so",
        },
    )
    before = n.NativeDispatchReader._mapping_baseline(payload)
    payload.mappings[0]["end"] = 0x3000
    after = n.NativeDispatchReader._mapping_baseline(payload)
    assert before != after
    assert before[4][0][1] == 0x2000


@pytest.mark.parametrize("hook", ["__getattribute__", "path"])
def test_mapping_class_lookup_hook_rejects_before_provider_access(monkeypatch, hook):
    def forbidden(*_):
        pytest.fail("foreign class lookup hook was invoked")

    replacement = forbidden if hook == "__getattribute__" else property(forbidden)
    monkeypatch.setattr(n.MAPPED_TYPE, hook, replacement, raising=False)
    with pytest.raises(RepairError, match="class namespace changed"):
        n.NativeDispatchReader._mapping_methods_unchanged()
