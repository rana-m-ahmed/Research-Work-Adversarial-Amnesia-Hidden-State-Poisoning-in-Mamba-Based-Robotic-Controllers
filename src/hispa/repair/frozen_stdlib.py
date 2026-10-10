"""Explicit source-backed frozen stdlib helpers; not runtime admission by itself.

Compile reviewed source to compare code only; never execute the source, function
or callbacks. Registration is performed before execution. Guards only verify the
sealed original module/function/code bindings and source file bytes.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
import sys
import sysconfig
import types

from hispa.repair.protocol import RepairError, digest

ALLOWED = {"ntpath", "posixpath", "genericpath"}


def _same_code_value(left, right, depth=0):
    # Marshal wire bytes include interning/reference tags. Compare every code
    # field and exact typed constant instead, without invoking user __eq__.
    if depth > 64 or type(left) is not type(right):
        return False
    if type(left) is types.CodeType:
        names = (
            "co_name",
            "co_qualname",
            "co_filename",
            "co_firstlineno",
            "co_flags",
            "co_nlocals",
            "co_argcount",
            "co_posonlyargcount",
            "co_kwonlyargcount",
            "co_stacksize",
            "co_code",
            "co_consts",
            "co_names",
            "co_varnames",
            "co_freevars",
            "co_cellvars",
            "co_linetable",
            "co_exceptiontable",
        )
        return all(
            _same_code_value(getattr(left, k), getattr(right, k), depth + 1)
            for k in names
        )
    if type(left) is tuple:
        return (
            len(left) == len(right)
            and len(left) <= 16384
            and all(_same_code_value(a, b, depth + 1) for a, b in zip(left, right))
        )
    if type(left) is float:
        return struct.pack(">d", left) == struct.pack(">d", right)
    if type(left) is complex:
        return _same_code_value(left.real, right.real, depth + 1) and _same_code_value(
            left.imag, right.imag, depth + 1
        )
    if left is None or left is Ellipsis:
        return left is right
    if type(left) in (str, bytes, int, bool):
        return left == right
    return False


class FrozenSourceRegistry:
    """Register exact top-level helper slots from independently reviewed hashes.

    expected_python and registrations belong to the approved runtime profile;
    deriving them from the live receiver is not independent admission. Interpreter
    and native payload attestation still belongs to the governing runtime gate.
    No generic '<frozen ...>' or missing-source exception is provided.
    """

    def __init__(self, *, expected_python, registrations):
        if (
            type(expected_python) is not tuple
            or len(expected_python) != 3
            or any(type(v) is not int for v in expected_python)
            or expected_python != tuple(sys.version_info[:3])
            or type(registrations) is not dict
            or not registrations
            or len(registrations) > 16
            or any(type(name) is not str for name in registrations)
        ):
            raise RepairError("frozen helper runtime or registration differs")
        self.python = expected_python
        self.entries = []
        self.modules = []
        stdlib = Path(sysconfig.get_path("stdlib")).resolve()
        for name, record in sorted(registrations.items()):
            if (
                name not in ALLOWED
                or type(record) is not dict
                or set(record) != {"source_sha256", "functions"}
                or type(record["source_sha256"]) is not str
                or not digest(record["source_sha256"])
                or type(record["functions"]) is not tuple
                or not 1 <= len(record["functions"]) <= 32
                or any(
                    type(k) is not str or not k.isidentifier()
                    for k in record["functions"]
                )
                or len(set(record["functions"])) != len(record["functions"])
            ):
                raise RepairError("unsupported frozen helper registration")
            module = sys.modules.get(name)
            if type(module) is not types.ModuleType:
                raise RepairError("frozen helper module must already be loaded")
            namespace = vars(module)
            source = stdlib / (name + ".py")
            if (
                source.is_symlink()
                or not source.is_file()
                or type(namespace.get("__file__")) is not str
                or Path(namespace["__file__"]).resolve() != source
                or source.stat().st_size > 1024 * 1024
            ):
                raise RepairError("frozen helper source is not canonical stdlib")
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["source_sha256"]:
                raise RepairError("frozen helper reviewed source hash differs")
            filename = "<frozen " + name + ">"
            # Compile only: this does not import or execute the source module.
            compiled = compile(raw, filename, "exec", dont_inherit=True, optimize=0)
            codes = [v for v in compiled.co_consts if type(v) is types.CodeType]
            self.modules.append(
                (name, module, namespace, source, record["source_sha256"])
            )
            for slot in record["functions"]:
                fn = namespace.get(slot)
                matches = [
                    c for c in codes if c.co_name == slot and c.co_qualname == slot
                ]
                if (
                    type(fn) is not types.FunctionType
                    or type(fn.__module__) is not str
                    or type(fn.__qualname__) is not str
                    or type(fn.__code__.co_filename) is not str
                    or fn.__globals__ is not namespace
                    or fn.__module__ != name
                    or fn.__qualname__ != slot
                    or fn.__code__.co_filename != filename
                    or len(matches) != 1
                    or not _same_code_value(fn.__code__, matches[0])
                ):
                    raise RepairError(
                        "frozen helper does not match reviewed compiled source: "
                        + name
                        + "."
                        + slot
                    )
                self.entries.append(
                    (fn, fn.__code__, name, slot, source, record["source_sha256"])
                )

    def source_for(self, fn):
        if tuple(sys.version_info[:3]) != self.python:
            raise RepairError("frozen helper interpreter identity changed")
        for name, module, namespace, source, expected_hash in self.modules:
            if (
                sys.modules.get(name) is not module
                or vars(module) is not namespace
                or source.is_symlink()
                or not source.is_file()
                or source.stat().st_size > 1024 * 1024
                or hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash
            ):
                raise RepairError("frozen helper namespace or source changed")
        for original, code, name, slot, source, expected_hash in self.entries:
            if original is fn:
                if (
                    vars(sys.modules[name]).get(slot) is not original
                    or original.__code__ is not code
                    or original.__globals__ is not vars(sys.modules[name])
                ):
                    raise RepairError("frozen helper registered binding changed")
                return source, expected_hash
        raise RepairError("source-less helper is not explicitly registered")
