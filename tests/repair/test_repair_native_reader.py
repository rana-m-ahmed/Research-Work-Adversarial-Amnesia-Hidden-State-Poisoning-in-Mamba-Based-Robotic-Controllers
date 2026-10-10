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
