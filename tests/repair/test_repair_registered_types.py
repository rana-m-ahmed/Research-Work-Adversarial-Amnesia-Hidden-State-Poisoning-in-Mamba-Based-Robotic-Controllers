"""Real read-only ElementTree bindings; no XML parser or scientific action."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import xml.etree.ElementTree as et
import _elementtree
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.registered_types import RegisteredTypes
from hispa.repair.semantics import export_semantics, SemanticGuard, Inspector
from hispa.repair.protocol import RepairError


def records():
    def sha(module):
        return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()

    return {
        "xml.etree.ElementTree." + name: {
            "kind": "immutable_native_class",
            "alias_module": "xml.etree.ElementTree",
            "symbol": name,
            "alias_source_sha256": sha(et),
            "payload_module": "_elementtree",
            "payload_sha256": sha(_elementtree),
        }
        for name in ("XMLParser", "TreeBuilder", "Element")
    }


def registry(value=None):
    value = records() if value is None else value
    return RegisteredTypes(
        expected_python=tuple(sys.version_info[:3]),
        registrations=value,
        expected_registration_hash=canonical_json_hash(value),
    )


def test_actual_xml_constructor_graph_exports_without_callback_execution():
    reg = registry()

    def provider():
        return export_semantics(
            {"xml": et.XML}, links={}, constants={}, type_registry=reg
        )

    descriptor, anchors = provider()
    assert len(descriptor["callables"]) == 3
    assert reg in anchors
    guard = SemanticGuard(
        provider, expected=descriptor, expected_hash=canonical_json_hash(descriptor)
    )
    guard()


def test_default_class_guard_remains_closed():
    with pytest.raises(RepairError, match="unresolved semantic value"):
        export_semantics({"xml": et.XML}, links={}, constants={})


def test_parser_alias_replacement_rejected_without_invoking_replacement(monkeypatch):
    reg = registry()

    class Foreign:
        def __init__(self, *args, **kwargs):
            pytest.fail("foreign parser invoked")

    monkeypatch.setattr(et, "XMLParser", Foreign)
    with pytest.raises(RepairError, match="members changed"):
        reg.read(_elementtree.XMLParser)


def test_declared_native_payload_hash_must_match_actual_bytes():
    value = records()
    value["xml.etree.ElementTree.XMLParser"]["payload_sha256"] = "a" * 64
    with pytest.raises(RepairError, match="reviewed bytes"):
        registry(value)


def test_subclasses_are_not_registered_native_symbols():
    reg = registry()

    class Child(_elementtree.TreeBuilder):
        pass

    assert not reg.contains(Child)
    with pytest.raises(RepairError, match="original explicitly registered"):
        reg.read(Child)


def test_changed_declaration_rejects_before_payload_read():
    reg = registry()
    reg.registrations = deepcopy(reg.registrations)
    reg.registrations["xml.etree.ElementTree.Element"]["payload_sha256"] = "b" * 64
    with pytest.raises(RepairError, match="declarations or Python changed"):
        reg.read(_elementtree.Element)


def test_arbitrary_registry_backend_rejected():
    with pytest.raises(RepairError, match="source-bound type registry"):
        Inspector({}, type_registry=object())


@pytest.mark.parametrize("shadow", ["instance", "class"])
def test_inspection_method_shadow_never_executes_callback(monkeypatch, shadow):
    reg = registry()
    calls = []

    def foreign(*args):
        calls.append(args)
        pytest.fail("inspection shadow executed")

    if shadow == "instance":
        reg.contains = foreign
    else:
        monkeypatch.setattr(RegisteredTypes, "contains", foreign)
    with pytest.raises(RepairError, match="methods or namespace changed"):
        export_semantics({"xml": et.XML}, links={}, constants={}, type_registry=reg)
    assert calls == []
