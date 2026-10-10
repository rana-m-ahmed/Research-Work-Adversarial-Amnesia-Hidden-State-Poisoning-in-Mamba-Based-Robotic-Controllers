"""Explicit source-bound types for semantic inspection; no runtime admission.

Native immutable classes are tied to reviewed interpreter/extension bytes and
exact module slots. Python classes still require every method's transitive graph
inspection. Unregistered types and metaclass hooks remain unsupported.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import types

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError, digest

MAX_PAYLOAD = 64 * 1024 * 1024
_DESCRIPTOR_TYPES = (
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.MemberDescriptorType,
    types.GetSetDescriptorType,
)


def _file(module, expected):
    if (
        type(module) is not types.ModuleType
        or type(vars(module).get("__file__")) is not str
    ):
        raise RepairError("registered type requires an exact loaded payload module")
    path = Path(vars(module)["__file__"])
    if (
        path.is_symlink()
        or not path.is_file()
        or not 1 <= path.stat().st_size <= MAX_PAYLOAD
    ):
        raise RepairError("registered type payload is unsafe or oversized")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RepairError("registered type payload differs from reviewed bytes")
    return path.resolve()


class RegisteredTypes:
    """Mechanics only: independent pinned runtime admission is still required."""

    def __init__(self, *, expected_python, registrations, expected_registration_hash):
        if (
            type(expected_python) is not tuple
            or len(expected_python) != 3
            or any(type(v) is not int for v in expected_python)
            or expected_python != tuple(sys.version_info[:3])
            or type(registrations) is not dict
            or not 1 <= len(registrations) <= 16
            or any(type(k) is not str for k in registrations)
            or not digest(expected_registration_hash)
            or canonical_json_hash(registrations) != expected_registration_hash
        ):
            raise RepairError(
                "explicit reviewed type registrations and Python required"
            )
        self.methods = tuple(
            (name, vars(RegisteredTypes)[name])
            for name in ("contains", "read", "descriptor")
        )
        self.python = expected_python
        self.registration_hash = expected_registration_hash
        self.entries = {}
        self.anchors = []
        self.registrations = {}
        for label, record in sorted(registrations.items()):
            if (
                type(record) is not dict
                or set(record)
                != {
                    "kind",
                    "alias_module",
                    "symbol",
                    "alias_source_sha256",
                    "payload_module",
                    "payload_sha256",
                }
                or record["kind"] not in {"python_class", "immutable_native_class"}
                or any(
                    type(record[k]) is not str
                    or re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*", record[k]) is None
                    for k in ("alias_module", "payload_module", "symbol")
                )
                or "." in record["symbol"]
                or label != record["alias_module"] + "." + record["symbol"]
                or any(
                    not digest(record[k])
                    for k in ("alias_source_sha256", "payload_sha256")
                )
            ):
                raise RepairError("registered type declaration differs")
            alias = sys.modules.get(record["alias_module"])
            payload = sys.modules.get(record["payload_module"])
            alias_path = _file(alias, record["alias_source_sha256"])
            payload_path = _file(payload, record["payload_sha256"])
            value = vars(alias).get(record["symbol"])
            if type(value) is not type or value.__bases__ != (object,):
                raise RepairError("exact registered type with object base required")
            if record["kind"] == "immutable_native_class":
                if (
                    not value.__flags__ & (1 << 8)
                    or vars(payload).get(record["symbol"]) is not value
                ):
                    raise RepairError(
                        "registered native class is not the immutable payload slot"
                    )
            elif (
                type(value.__module__) is not str
                or value.__module__ != record["alias_module"]
                or payload is not alias
            ):
                raise RepairError(
                    "registered Python class must own its source namespace"
                )
            members = dict(vars(value))
            if len(members) > 256 or any(type(k) is not str for k in members):
                raise RepairError("registered type namespace exceeds bounds")
            self.registrations[label] = dict(record)
            self.entries[id(value)] = (
                label,
                value,
                alias,
                payload,
                alias_path,
                payload_path,
                members,
            )
            self.anchors.extend(
                (value, alias, vars(alias), payload, vars(payload), *members.values())
            )

    def contains(self, value):
        return type(value) is type and id(value) in self.entries

    def read(self, value):
        if (
            tuple(sys.version_info[:3]) != self.python
            or canonical_json_hash(self.registrations) != self.registration_hash
        ):
            raise RepairError("registered type declarations or Python changed")
        entry = self.entries.get(id(value))
        if type(value) is not type or entry is None or entry[1] is not value:
            raise RepairError("type is not an original explicitly registered object")
        label, original, alias, payload, alias_path, payload_path, members = entry
        record = self.registrations[label]
        if (
            type(alias) is not types.ModuleType
            or type(payload) is not types.ModuleType
            or sys.modules.get(record["alias_module"]) is not alias
            or sys.modules.get(record["payload_module"]) is not payload
            or vars(alias).get(record["symbol"]) is not original
            or _file(alias, record["alias_source_sha256"]) != alias_path
            or _file(payload, record["payload_sha256"]) != payload_path
            or value.__bases__ != (object,)
            or set(vars(value)) != set(members)
            or any(vars(value)[k] is not v for k, v in members.items())
        ):
            raise RepairError(
                "registered type module, payload, base or members changed"
            )
        if record["kind"] == "immutable_native_class" and (
            not value.__flags__ & (1 << 8)
            or vars(payload).get(record["symbol"]) is not value
        ):
            raise RepairError(
                "registered native class identity or immutability changed"
            )
        return {
            "label": label,
            "kind": record["kind"],
            "registration_hash": self.registration_hash,
            "alias_source_sha256": record["alias_source_sha256"],
            "payload_sha256": record["payload_sha256"],
        }, members

    @staticmethod
    def descriptor(value, owner):
        """Read exact C descriptor metadata, never descriptor invocation."""
        if type(value) in _DESCRIPTOR_TYPES:
            if value.__objclass__ is not owner:
                raise RepairError("registered descriptor belongs to another type")
            return {"kind": type(value).__name__, "name": value.__name__}
        if type(value) is types.BuiltinFunctionType:
            if value.__self__ is not owner:
                raise RepairError("registered constructor is not owned by its type")
            return {"kind": "native_type_constructor", "name": value.__name__}
        return None
