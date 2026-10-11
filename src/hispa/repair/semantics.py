"""Live callable semantics descriptors; these do not grant profile admission.

Never deserialize executable objects. Unknown dependencies fail closed. Native
symbols rely on the caller's independently attested package/runtime payload;
Numba dependencies require a separately admitted inspection provider; this
component never invokes dispatcher inspection methods.
"""

from __future__ import annotations
import dis
import hashlib
from pathlib import Path
import struct
import sys
import types
import numpy as np
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError, digest

MAX_NODES = 4096
MAX_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 64
MAX_VALUES = 16384


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _class(value):
    return type(value).__module__ + "." + type(value).__qualname__


class Inspector:
    def __init__(
        self, links, *, frozen_registry=None, numpy_reader=None, type_registry=None
    ):
        if type(links) is not dict or any(
            type(name) is not str or not name for name in links
        ):
            raise RepairError("semantic links require explicit names")
        from hispa.repair.frozen_stdlib import FrozenSourceRegistry

        if (
            frozen_registry is not None
            and type(frozen_registry) is not FrozenSourceRegistry
        ):
            raise RepairError("explicit frozen stdlib registry required")
        from hispa.repair.native_reader import NativeDispatchReader

        if numpy_reader is not None and type(numpy_reader) is not NativeDispatchReader:
            raise RepairError("explicit admitted NumPy reader required")
        from hispa.repair.registered_types import RegisteredTypes

        if type_registry is not None and type(type_registry) is not RegisteredTypes:
            raise RepairError("explicit source-bound type registry required")
        self.type_registry = type_registry
        self.frozen_registry = frozen_registry
        self.numpy_reader = numpy_reader
        self.links = links
        self.link_names = {}
        for name, value in sorted(links.items()):
            self.link_names.setdefault(id(value), []).append(name)
        self.nodes, self.seen = {}, {}
        self.anchors = []
        self.active = set()
        self.source_cache = {}
        self.depth = 0
        self.value_count = 0
        self.consumed_bytes = 0

    def consume(self, size):
        self.consumed_bytes += size
        if self.consumed_bytes > MAX_BYTES:
            raise RepairError("semantic aggregate bytes exceed bounds")

    def anchor(self, value):
        self.anchors.append(value)

    def code(self, value):
        self.value_count += 1
        self.depth += 1
        try:
            if self.value_count > MAX_VALUES or self.depth > MAX_DEPTH:
                raise RepairError("semantic code traversal exceeds bounds")
            return self._code(value)
        finally:
            self.depth -= 1

    def _code(self, value):
        if type(value) is not types.CodeType:
            raise RepairError("Python callback code object differs")
        self.consume(
            len(value.co_code) + len(value.co_linetable) + len(value.co_exceptiontable)
        )
        for names in (
            value.co_names,
            value.co_varnames,
            value.co_freevars,
            value.co_cellvars,
        ):
            for name in names:
                self.consume(len(name.encode("utf-8")))
        self.anchor(value)
        constants = []
        for item in value.co_consts:
            constants.append(
                self.code(item) if type(item) is types.CodeType else self.value(item)
            )
        return {
            "bytecode": value.co_code.hex(),
            "constants": constants,
            "names": list(value.co_names),
            "varnames": list(value.co_varnames),
            "freevars": list(value.co_freevars),
            "cellvars": list(value.co_cellvars),
            "argcount": value.co_argcount,
            "posonlyargcount": value.co_posonlyargcount,
            "kwonlyargcount": value.co_kwonlyargcount,
            "flags": value.co_flags,
            "stacksize": value.co_stacksize,
            "firstlineno": value.co_firstlineno,
            "linetable": value.co_linetable.hex(),
            "exceptiontable": value.co_exceptiontable.hex(),
        }

    def value(self, value):
        self.value_count += 1
        self.depth += 1
        try:
            if self.value_count > MAX_VALUES or self.depth > MAX_DEPTH:
                raise RepairError("semantic value traversal exceeds bounds")
            return self._value(value)
        finally:
            self.depth -= 1

    def _value(self, value):
        names = self.link_names.get(id(value))
        if names:
            self.anchor(value)
            return {"links": names, "class": _class(value)}
        if type(value) is str:
            self.consume(len(value.encode("utf-8")))
        if type(value) is int and value.bit_length() > 4096:
            raise RepairError("semantic integer exceeds bounds")
        if value is None or type(value) in (bool, int, str):
            return {"type": type(value).__name__, "value": value}
        if value is Ellipsis:
            return {"type": "ellipsis"}
        if type(value) is float:
            return {"type": "float", "bits": struct.pack(">d", value).hex()}
        if type(value) is complex:
            return {
                "type": "complex",
                "real": self.value(value.real),
                "imag": self.value(value.imag),
            }
        if type(value) is bytes:
            self.consume(len(value))
            if len(value) > MAX_BYTES:
                raise RepairError("semantic bytes exceed bounds")
            return {"type": "bytes", "sha256": _sha(value), "length": len(value)}
        if type(value) is np.ndarray:
            if (
                value.dtype.kind not in "biuf"
                or value.nbytes > MAX_BYTES
                or value.ndim > 8
            ):
                raise RepairError("unsupported immutable array")
            self.consume(value.nbytes)
            self.anchor(value)
            return {
                "type": "array",
                "dtype": value.dtype.str,
                "shape": list(value.shape),
                "strides": list(value.strides),
                "writeable": bool(value.flags.writeable),
                "sha256": _sha(value.tobytes(order="C")),
            }
        if type(value) in (
            np.bool_,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.float16,
            np.float32,
            np.float64,
        ):
            return {
                "type": "numpy_scalar",
                "dtype": value.dtype.str,
                "bits": value.tobytes().hex(),
            }
        if type(value) in (tuple, list, dict):
            if len(value) > MAX_VALUES:
                raise RepairError("semantic container exceeds bounds")
            if id(value) in self.active:
                raise RepairError("cyclic immutable container unsupported")
            self.anchor(value)
            self.active.add(id(value))
            try:
                if type(value) is dict:
                    if any(type(key) is not str for key in value):
                        raise RepairError("immutable dictionary keys must be strings")
                    for key in value:
                        self.consume(len(key.encode("utf-8")))
                    children = [
                        [key, self.value(child)] for key, child in value.items()
                    ]
                else:
                    children = [self.value(child) for child in value]
                return {"type": type(value).__name__, "items": children}
            finally:
                self.active.remove(id(value))
        if (
            type(value) in (types.FunctionType, types.MethodType)
            or (self.registered(value))
            or self.native_io(value)
            or self.native(value)
            or _class(value) == "numba.core.registry.CPUDispatcher"
            or (
                self.numpy_reader is not None
                and type(value) is self.numpy_reader.dispatcher
            )
        ):
            return self.callable(value)
        raise RepairError("unresolved semantic value: " + _class(value))

    @staticmethod
    def native(value):
        return type(value) in (
            types.BuiltinFunctionType,
            types.BuiltinMethodType,
            np.ufunc,
        ) or (type(value) is type and value.__module__ in ("builtins", "numpy"))

    def _function(self, fn):
        if type(fn.__module__) is not str or type(fn.__qualname__) is not str:
            raise RepairError("callback module/name must be exact strings")
        module = sys.modules.get(fn.__module__)
        if type(module) is not types.ModuleType or fn.__globals__ is not vars(module):
            raise RepairError("callback globals are not its loaded module namespace")
        path = Path(fn.__code__.co_filename)
        if not path.is_file():
            if self.frozen_registry is None:
                raise RepairError("callback source file unavailable")
            from hispa.repair.frozen_stdlib import FrozenSourceRegistry

            path, _ = FrozenSourceRegistry.source_for(self.frozen_registry, fn)
            self.anchor(self.frozen_registry)
        if path not in self.source_cache:
            if path.stat().st_size > MAX_BYTES:
                raise RepairError("callback source exceeds bounds")
            self.consume(path.stat().st_size)
            self.source_cache[path] = _sha(path.read_bytes())
        closure = fn.__closure__ or ()
        if len(closure) != len(fn.__code__.co_freevars):
            raise RepairError("callback closure coverage differs")
        fields = {
            "kind": "python",
            "module": fn.__module__,
            "qualname": fn.__qualname__,
            "source_sha256": self.source_cache[path],
            "code": self.code(fn.__code__),
            "closure": [
                [name, self.value(cell.cell_contents)]
                for name, cell in zip(fn.__code__.co_freevars, closure)
            ],
            "defaults": self.value(fn.__defaults__),
            "kwdefaults": self.value(fn.__kwdefaults__),
            "attributes": self.value(vars(fn)),
            "annotations": self.value(fn.__annotations__),
            "globals": {},
        }

        def nested_instructions(code):
            yield from dis.get_instructions(code)
            for constant in code.co_consts:
                if type(constant) is types.CodeType:
                    yield from nested_instructions(constant)

        instructions = list(nested_instructions(fn.__code__))
        paths = {}
        for index, instruction in enumerate(instructions):
            if instruction.opname != "LOAD_GLOBAL":
                continue
            name = instruction.argval
            namespace = fn.__globals__ if name in fn.__globals__ else fn.__builtins__
            if type(namespace) is not dict or name not in namespace:
                raise RepairError("unresolved callback global: " + name)
            value = namespace[name]
            self.anchor(namespace)
            attributes = []
            for following in instructions[index + 1 :]:
                if following.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
                    break
                attributes.append(following.argval)
            if type(value) is types.ModuleType:
                if not attributes:
                    raise RepairError(
                        "bare module escapes dependency inspection: " + name
                    )
                self.anchor(value)
                for attribute in attributes:
                    if type(value) is not types.ModuleType or attribute not in vars(
                        value
                    ):
                        raise RepairError(
                            "unresolved module attribute: " + name + "." + attribute
                        )
                    value = vars(value)[attribute]
                    self.anchor(value)
                if type(value) is types.ModuleType:
                    raise RepairError("module dependency is not a resolved leaf")
            elif attributes:
                # Attribute chains on root/constant values need explicit semantic
                # providers. Never infer arbitrary property/getattr behavior.
                raise RepairError(
                    "non-module global attribute requires an explicit provider: " + name
                )
            paths[name + "." + ".".join(attributes)] = self.value(value)
        fields["globals"] = {name: paths[name] for name in sorted(paths)}
        return fields

    def registered(self, value):
        registry = self.type_registry
        if registry is None:
            return False
        from hispa.repair.registered_types import RegisteredTypes

        if (
            type(registry) is not RegisteredTypes
            or type(vars(registry).get("methods")) is not tuple
            or len(registry.methods) != 3
            or type(registry.entries) is not dict
            or any(
                name in vars(registry) for name in ("contains", "read", "descriptor")
            )
            or any(
                type(pair) is not tuple
                or len(pair) != 2
                or type(pair[0]) is not str
                or vars(RegisteredTypes).get(pair[0]) is not pair[1]
                for pair in registry.methods
            )
            or tuple(pair[0] for pair in registry.methods)
            != ("contains", "read", "descriptor")
        ):
            raise RepairError("registered type inspection methods or namespace changed")
        self.anchor(registry.methods)
        for _, method in registry.methods:
            self.anchor(method)
        return RegisteredTypes.contains(registry, value)

    def native_io(self, value):
        """Recognize only original types owned by the separately admitted reader."""
        reader = self.numpy_reader
        if reader is None or type(value) is not type:
            return False
        from hispa.repair.native_reader import NativeDispatchReader

        if type(reader) is not NativeDispatchReader:
            raise RepairError("native IO semantics requires the exact admitted reader")
        admission = vars(reader).get("admission")
        if type(admission) is not dict:
            raise RepairError("native IO reader admission is not an exact record")
        if (
            admission.get("schema_version")
            != "hispa-repair-native-inspector-admission/v3"
        ):
            return False
        NativeDispatchReader._io_guard(reader)
        return any(value is original for original in reader.io_types)

    def _io_fields(self, value):
        """Describe native layout and live namespace; invoke no IO operations.

        This uses the reader's checked pointer snapshot. It supplies semantics
        for comparison with an independently reviewed expected graph, never
        derives approval from the current receiver's observed namespace.
        """
        from hispa.repair.native_reader import NativeDispatchReader

        reader = self.numpy_reader
        raw, owners = NativeDispatchReader.read_io_bindings(reader, value)
        key = "exception_types" if "exception_types" in raw else "native_types"
        rows = raw[key]
        pointers = []
        for row in rows:
            pointers.extend(p for p in row["slots"].values() if p is not None)
            pointers.extend(item["native"] for item in row["methods"])
            for item in row["getsets"]:
                pointers.extend(item[k] for k in ("get", "set") if item[k] is not None)
        if len(pointers) != len(owners["executable_owners"]):
            raise RepairError("IO semantics pointer ownership count differs")
        checked = {}
        for pointer, binding in zip(pointers, owners["executable_owners"], strict=True):
            identity = tuple(
                pointer[k]
                for k in ("path", "library_base", "address", "relative_address")
            )
            previous = checked.setdefault(identity, binding)
            if previous != binding:
                raise RepairError("IO pointer has inconsistent checked owners")

        def native_pointer(pointer):
            if pointer is None:
                return None
            identity = tuple(
                pointer[k]
                for k in ("path", "library_base", "address", "relative_address")
            )
            if identity not in checked:
                raise RepairError("IO semantic pointer was not verified")
            return dict(checked[identity])

        def label(original):
            if (
                type(original) is not type
                or type(original.__module__) is not str
                or type(original.__qualname__) is not str
            ):
                raise RepairError("IO type name is not a standard type namespace")
            self.anchor(original)
            return original.__module__ + "." + original.__qualname__

        native_descriptors = (
            types.MethodDescriptorType,
            types.WrapperDescriptorType,
            types.MemberDescriptorType,
            types.GetSetDescriptorType,
        )
        described = []
        for row in rows:
            original = row["type"]
            namespace = row["namespace"]
            if (
                type(namespace) is not dict
                or len(namespace) > 256
                or any(type(name) is not str for name in namespace)
            ):
                raise RepairError("IO semantic namespace exceeds its exact bound")
            members = {}
            for name, item in sorted(namespace.items()):
                self.consume(len(name.encode("utf-8")))
                self.anchor(item)
                if type(item) in native_descriptors:
                    if (
                        item.__objclass__ is not original
                        or type(item.__name__) is not str
                    ):
                        raise RepairError(
                            "IO descriptor belongs to a foreign native type"
                        )
                    members[name] = {"kind": type(item).__name__, "name": item.__name__}
                elif type(item) is types.BuiltinFunctionType:
                    if item.__self__ is not original or type(item.__name__) is not str:
                        raise RepairError(
                            "IO native constructor is not owned by its type"
                        )
                    members[name] = {
                        "kind": "native_type_constructor",
                        "name": item.__name__,
                    }
                else:
                    members[name] = self.value(item)
            described.append(
                {
                    "type": label(original),
                    "bases": [label(t) for t in row["bases"]],
                    "mro": [label(t) for t in row["mro"]],
                    "layout": {
                        name: row[name]
                        for name in (
                            "flags",
                            "basicsize",
                            "itemsize",
                            "dictoffset",
                            "weaklistoffset",
                            "vectorcall_offset",
                        )
                    },
                    "namespace": members,
                    "slots": {
                        name: native_pointer(pointer)
                        for name, pointer in sorted(row["slots"].items())
                    },
                    "methods": [
                        {
                            "name": item["name"],
                            "flags": item["flags"],
                            "native": native_pointer(item["native"]),
                        }
                        for item in row["methods"]
                    ],
                    "getsets": [
                        {
                            "name": item["name"],
                            "get": native_pointer(item["get"]),
                            "set": native_pointer(item["set"]),
                            "closure_address": item["closure_address"],
                        }
                        for item in row["getsets"]
                    ],
                    "members": self._io_member_metadata(row["members"]),
                }
            )
        for original in (reader, reader.io_module, *reader.io_types):
            self.anchor(original)
        NativeDispatchReader._io_guard(reader)
        return {
            "kind": "native_io_type",
            "admission_hash": reader.admission_hash,
            "requested_type": label(value),
            "types": described,
            "module_definition_owner": owners["module_definition_owner"],
        }

    def _io_member_metadata(self, records):
        # These are newly allocated C diagnostic rows, not live research objects.
        # Describe their bounded primitives without anchoring fresh row identities.
        if type(records) is not list or len(records) > 128:
            raise RepairError("IO native member metadata exceeds its bound")
        result = []
        for row in records:
            if (
                type(row) is not dict
                or set(row) != {"name", "type", "offset", "flags"}
                or type(row["name"]) is not str
                or len(row["name"].encode("utf-8")) > 255
                or any(type(row[key]) is not int for key in ("type", "offset", "flags"))
            ):
                raise RepairError("IO native member metadata differs")
            self.consume(len(row["name"].encode("utf-8")))
            result.append(dict(row))
        return result

    def callable(self, value):
        if type(value) is types.MethodType:
            self.anchor(value.__self__)
            return {
                "method": self.callable(value.__func__),
                "bound_self": self.value(value.__self__),
            }
        token = self.seen.get(id(value))
        if token is not None:
            return {"callable_ref": token}
        if len(self.nodes) >= MAX_NODES:
            raise RepairError("callable dependency graph exceeds bounds")
        token = "callable" + str(len(self.nodes))
        self.seen[id(value)] = token
        self.anchor(value)
        self.nodes[token] = None
        if self.native_io(value):
            fields = self._io_fields(value)
        elif self.registered(value):
            from hispa.repair.registered_types import RegisteredTypes

            registry = self.type_registry
            fields, members = RegisteredTypes.read(registry, value)
            self.anchor(registry)
            for item in registry.anchors:
                self.anchor(item)
            described = {}
            for name, item in sorted(members.items()):
                self.anchor(item)
                native = RegisteredTypes.descriptor(item, value)
                if native is not None:
                    described[name] = native
                elif type(item) is types.FunctionType:
                    described[name] = self.callable(item)
                elif type(item) in (staticmethod, classmethod):
                    if type(item.__func__) is not types.FunctionType:
                        raise RepairError(
                            "registered class wrapper requires Python source"
                        )
                    described[name] = {
                        "kind": type(item).__name__,
                        "function": self.callable(item.__func__),
                    }
                elif type(item) is property:
                    described[name] = {
                        "kind": "property",
                        "doc": self.value(item.__doc__),
                    }
                    for slot in ("fget", "fset", "fdel"):
                        function = getattr(item, slot)
                        if (
                            function is not None
                            and type(function) is not types.FunctionType
                        ):
                            raise RepairError(
                                "registered property requires Python source"
                            )
                        described[name][slot] = (
                            None if function is None else self.callable(function)
                        )
                else:
                    described[name] = self.value(item)
            fields["members"] = described
        elif type(value) is types.FunctionType:
            fields = self._function(value)
        elif (
            self.numpy_reader is not None
            and type(value) is self.numpy_reader.dispatcher
        ):
            from hispa.repair.native_reader import NativeDispatchReader

            reader = self.numpy_reader
            raw = NativeDispatchReader.read(reader, value)
            for item in (
                reader,
                reader.module,
                reader.reader,
                reader.numpy_module,
                reader.numpy_native,
                reader.dispatcher,
            ):
                self.anchor(item)
            fields = {
                "kind": "numpy_array_function_dispatch",
                "admission_hash": reader.admission_hash,
                "implementation": self.callable(raw["implementation"]),
                "relevant_args": None
                if raw["relevant_args"] is None
                else self.callable(raw["relevant_args"]),
                "metadata": self.value(raw["metadata"]),
            }
        elif _class(value) == "numba.core.registry.CPUDispatcher":
            # Inspection is executable: canonical dispatcher types can still
            # shadow instance methods and transitive library hooks. No trusted
            # inspection provider has been admitted by this component.
            raise RepairError(
                "Numba dependency requires independently admitted inspection provider"
            )
        elif self.native(value):
            owner = getattr(value, "__self__", None)
            if owner is not None and type(owner) is not types.ModuleType:
                raise RepairError("native bound object requires explicit admission")
            fields = {
                "kind": "native",
                "class": _class(value),
                "module": getattr(value, "__module__", None),
                "name": getattr(value, "__name__", None),
                "qualname": getattr(value, "__qualname__", None),
            }
            if type(value) is np.ufunc:
                fields.update(
                    nin=value.nin,
                    nout=value.nout,
                    types=list(value.types),
                    identity=self.value(value.identity),
                    signature=value.signature,
                )
        else:
            raise RepairError("unsupported callable dependency: " + _class(value))
        self.nodes[token] = fields
        return {"callable_ref": token}


def export_semantics(
    callables,
    *,
    links,
    constants,
    frozen_registry=None,
    numpy_reader=None,
    type_registry=None,
):
    if type(callables) is not dict or not callables or type(constants) is not dict:
        raise RepairError("semantic providers require explicit dictionaries")
    if any(type(name) is not str or not name for name in (*callables, *constants)):
        raise RepairError("semantic provider names must be nonempty strings")
    inspector = Inspector(
        links,
        frozen_registry=frozen_registry,
        numpy_reader=numpy_reader,
        type_registry=type_registry,
    )
    roots = {
        name: inspector.callable(value) for name, value in sorted(callables.items())
    }
    values = {name: inspector.value(value) for name, value in sorted(constants.items())}
    result = {
        "schema_version": "hispa-repair-live-semantics/v1",
        "python": list(sys.version_info[:3]),
        "implementation": sys.implementation.name,
        "callbacks": roots,
        "callables": inspector.nodes,
        "constants": values,
    }
    return result, tuple(inspector.anchors)


class SemanticGuard:
    """Compare to externally supplied expected semantics, without authority."""

    def __init__(self, provider, *, expected, expected_hash):
        if (
            not callable(provider)
            or not digest(expected_hash)
            or canonical_json_hash(expected) != expected_hash
        ):
            raise RepairError("expected semantic descriptor or checksum differs")
        self.provider, self.expected_hash = provider, expected_hash
        actual, self.anchors = provider()
        if canonical_json_hash(actual) != expected_hash:
            raise RepairError("live semantics differs from supplied descriptor")
        self.identities = tuple(id(value) for value in self.anchors)

    def __call__(self):
        actual, anchors = self.provider()
        if (
            canonical_json_hash(actual) != self.expected_hash
            or tuple(id(value) for value in anchors) != self.identities
        ):
            raise RepairError("live semantic values or object bindings changed")
