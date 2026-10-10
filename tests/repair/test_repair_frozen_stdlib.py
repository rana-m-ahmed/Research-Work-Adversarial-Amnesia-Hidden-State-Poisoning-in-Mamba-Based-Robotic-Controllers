"""Actual frozen helper provenance and rejection without callback invocation."""

import hashlib
import ntpath
from pathlib import Path
import sys
import types
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.frozen_stdlib import FrozenSourceRegistry, _same_code_value
from hispa.repair.protocol import RepairError
from hispa.repair.semantics import export_semantics, SemanticGuard


def registry():
    source = Path(ntpath.__file__)
    return FrozenSourceRegistry(
        expected_python=tuple(sys.version_info[:3]),
        registrations={
            "ntpath": {
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "functions": ("split", "_get_bothseps", "splitroot"),
            }
        },
    )


def test_reviewed_frozen_helper_and_transitive_dependencies():
    r = registry()

    def provider():
        return export_semantics(
            {"split": ntpath.split}, links={}, constants={}, frozen_registry=r
        )

    value, _ = provider()
    guard = SemanticGuard(
        provider, expected=value, expected_hash=canonical_json_hash(value)
    )
    guard()
    assert len(value["callables"]) >= 3
    assert any(v.get("qualname") == "splitroot" for v in value["callables"].values())


def test_default_still_rejects_unregistered_frozen_helpers():
    with pytest.raises(RepairError, match="source file unavailable"):
        export_semantics({"split": ntpath.split}, links={}, constants={})


def test_equal_code_replacement_slot_is_rejected(monkeypatch):
    r = registry()
    fn = ntpath.split
    clone = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    clone.__qualname__ = fn.__qualname__
    clone.__module__ = fn.__module__
    monkeypatch.setattr(ntpath, "split", clone)
    with pytest.raises(RepairError, match="registered binding changed"):
        r.source_for(fn)
    with pytest.raises(RepairError, match="not explicitly registered"):
        r.source_for(clone)


def test_wrong_reviewed_source_rejected_before_registration():
    with pytest.raises(RepairError, match="source hash differs"):
        FrozenSourceRegistry(
            expected_python=tuple(sys.version_info[:3]),
            registrations={
                "ntpath": {"source_sha256": "0" * 64, "functions": ("split",)},
            },
        )


def test_code_comparator_never_invokes_foreign_equality():
    class Foreign:
        def __eq__(self, other):
            pytest.fail("foreign equality executed")

    fn = ntpath.split.__code__
    modified = fn.replace(co_consts=(Foreign(), *fn.co_consts[1:]))
    assert not _same_code_value(modified, fn)
