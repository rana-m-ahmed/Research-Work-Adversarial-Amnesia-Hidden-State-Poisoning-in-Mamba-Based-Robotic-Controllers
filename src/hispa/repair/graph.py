"""Prepared numerical object graph with explicit structural references and aliases.

This is a component reader. Its caller must supply an independently qualified
robot profile and immutable reference identities; this module grants no authority.
No executable object or native pointer is deserialized.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.numerical import decode, encode, MAX_ARRAY_BYTES
from hispa.repair.protocol import RepairError, digest


BUFFERS = {
    "robosuite.utils.buffers.DeltaBuffer",
    "robosuite.utils.buffers.RingBuffer",
}


def class_name(obj):
    return type(obj).__module__ + "." + type(obj).__qualname__


def export_graph(roots: dict, *, references: dict, native_arrays: dict) -> dict:
    if not roots or set(roots) & set(references):
        raise RepairError("root/reference names overlap or roots are empty")
    objects = {id(value): ("root", name) for name, value in roots.items()}
    objects.update(
        {id(value): ("reference", name) for name, value in references.items()}
    )
    if len(objects) != len(roots) + len(references):
        raise RepairError("duplicate structural object identity")
    storage, arrays, buffers, containers = {}, {}, {}, {}
    array_ids, buffer_ids, container_ids, null_ids = {}, {}, {}, {}
    active = set()

    def array(value):
        if id(value) in array_ids:
            return {"array_ref": array_ids[id(value)]}
        if (
            value.ndim > 8
            or value.nbytes > MAX_ARRAY_BYTES
            or any(n > MAX_ARRAY_BYTES for n in value.shape)
        ):
            raise RepairError("logical array view exceeds codec bounds")
        pointer = value.__array_interface__["data"][0]
        candidates = [
            (name, native)
            for name, native in native_arrays.items()
            if np.shares_memory(value, native)
        ]
        if candidates:
            name, base = min(candidates, key=lambda pair: pair[0])
            key, kind = name, "native"
        else:
            base = value
            while isinstance(base.base, np.ndarray):
                base = base.base
            if (
                not (base.flags.c_contiguous or base.flags.f_contiguous)
                or base.dtype.kind not in "biuf"
            ):
                raise RepairError("unsupported shared-array storage")
            key, kind = str(id(base)), "python"
        token = kind + ":" + key
        if token not in storage:
            storage[token] = {
                "kind": kind,
                "name": key,
                "payload": encode(base.ravel(order="K")) if kind == "python" else None,
            }
        offset = pointer - base.__array_interface__["data"][0]
        bounds = (
            [(n - 1) * s for n, s in zip(value.shape, value.strides)]
            if value.size
            else []
        )
        low = offset + sum(min(0, span) for span in bounds)
        high = (
            offset
            + sum(max(0, span) for span in bounds)
            + (value.dtype.itemsize if value.size else 0)
        )
        if low < 0 or high > base.nbytes or value.dtype != base.dtype:
            raise RepairError("array view lies outside admitted storage")
        name = "array" + str(len(arrays))
        array_ids[id(value)] = name
        arrays[name] = {
            "storage": token,
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "strides": list(value.strides),
            "offset": offset,
            "writeable": bool(value.flags.writeable),
        }
        return {"array_ref": name}

    def visit(value):
        known = objects.get(id(value))
        if known:
            return {known[0]: known[1]}
        if isinstance(value, np.ndarray):
            if (
                value.dtype == np.dtype("object")
                and value.shape == ()
                and value.item() is None
            ):
                # Pinned DeltaBuffer.push(None) creates exactly this sentinel.
                # Never admit arbitrary object arrays or pickle their payloads.
                if id(value) not in null_ids:
                    null_ids[id(value)] = "null" + str(len(null_ids))
                return {
                    "null_array": {
                        "id": null_ids[id(value)],
                        "writeable": bool(value.flags.writeable),
                    }
                }
            return array(value)
        if class_name(value) in BUFFERS:
            if id(value) in buffer_ids:
                return {"buffer_ref": buffer_ids[id(value)]}
            name = "buffer" + str(len(buffers))
            buffer_ids[id(value)] = name
            buffers[name] = {"class": class_name(value), "attributes": {}}
            buffers[name]["attributes"] = {
                key: visit(child) for key, child in vars(value).items()
            }
            return {"buffer_ref": name}
        if isinstance(value, (dict, list, tuple)):
            if id(value) in active:
                raise RepairError("cyclic unregistered mutable container")
            if id(value) in container_ids:
                return {"container_ref": container_ids[id(value)]}
            name = "container" + str(len(containers))
            container_ids[id(value)] = name
            containers[name] = None
            active.add(id(value))
            if isinstance(value, dict):
                if any(type(key) is not str for key in value):
                    raise RepairError("graph mapping keys must be strings")
                tag = "ordered" if isinstance(value, OrderedDict) else "mapping"
                result = {
                    "kind": tag,
                    "items": [[key, visit(child)] for key, child in value.items()],
                }
            else:
                result = {
                    "kind": type(value).__name__,
                    "items": [visit(child) for child in value],
                }
            active.remove(id(value))
            containers[name] = result
            return {"container_ref": name}
        return {"value": encode(value)}

    attributes = {
        name: {
            "class": class_name(obj),
            "attributes": {key: visit(value) for key, value in vars(obj).items()},
        }
        for name, obj in roots.items()
    }
    # Process-local object IDs must never enter portable artifact identities.
    python_tokens = [token for token in storage if storage[token]["kind"] == "python"]
    normalized = {
        token: "python:storage" + str(index)
        for index, token in enumerate(python_tokens)
    }
    for descriptor in arrays.values():
        descriptor["storage"] = normalized.get(
            descriptor["storage"], descriptor["storage"]
        )
    for token in python_tokens:
        record = storage.pop(token)
        record["name"] = normalized[token].split(":", 1)[1]
        storage[normalized[token]] = record
    return {
        "schema_version": "hispa-repair-numerical-graph/v1",
        "roots": attributes,
        "references": {name: class_name(value) for name, value in references.items()},
        "storage": storage,
        "arrays": arrays,
        "buffers": buffers,
        "containers": containers,
    }


def prepare_graph(roots, snapshot, *, references, native_arrays, expected_hash):
    """Validate into a deferred assignment plan; do not modify live objects."""
    if (
        not digest(expected_hash)
        or canonical_json_hash(snapshot) != expected_hash
        or set(snapshot)
        != {
            "schema_version",
            "roots",
            "references",
            "storage",
            "arrays",
            "buffers",
            "containers",
        }
        or snapshot["schema_version"] != "hispa-repair-numerical-graph/v1"
        or set(snapshot["roots"]) != set(roots)
        or snapshot["references"]
        != {name: class_name(value) for name, value in references.items()}
    ):
        raise RepairError("numerical graph identity or checksum differs")
    prepared_storage, prepared_arrays = {}, {}
    for token, record in snapshot["storage"].items():
        if set(record) != {"kind", "name", "payload"}:
            raise RepairError("graph storage fields differ")
        if record["kind"] == "native":
            if (
                record["payload"] is not None
                or record["name"] not in native_arrays
                or token != "native:" + record["name"]
            ):
                raise RepairError("unbound native storage")
            base = native_arrays[record["name"]]
        elif record["kind"] == "python" and token == "python:" + record["name"]:
            base = decode(record["payload"])
        else:
            raise RepairError("unknown graph storage kind")
        if (
            not isinstance(base, np.ndarray)
            or not (base.flags.c_contiguous or base.flags.f_contiguous)
            or base.dtype.kind not in "biuf"
        ):
            raise RepairError("invalid numerical storage")
        prepared_storage[token] = base
    for name, record in snapshot["arrays"].items():
        if (
            set(record)
            != {"storage", "dtype", "shape", "strides", "offset", "writeable"}
            or record["storage"] not in prepared_storage
        ):
            raise RepairError("graph view fields or storage differ")
        base = prepared_storage[record["storage"]]
        shape, offset = record["shape"], record["offset"]
        strides = record["strides"]
        if (
            not isinstance(shape, list)
            or len(shape) > 8
            or any(type(n) is not int or n < 0 or n > MAX_ARRAY_BYTES for n in shape)
            or type(offset) is not int
            or offset < 0
            or offset % base.dtype.itemsize
            or record["dtype"] != base.dtype.str
            or not isinstance(strides, list)
            or len(strides) != len(shape)
            or any(type(s) is not int or s % base.dtype.itemsize for s in strides)
            or type(record["writeable"]) is not bool
        ):
            raise RepairError("graph view exceeds numerical storage")
        if int(np.prod(shape, dtype=object)) * base.dtype.itemsize > MAX_ARRAY_BYTES:
            raise RepairError("logical graph view exceeds codec bounds")
        spans = (
            [(n - 1) * s for n, s in zip(shape, strides)]
            if all(n > 0 for n in shape)
            else []
        )
        low = offset + sum(min(0, span) for span in spans)
        high = (
            offset
            + sum(max(0, span) for span in spans)
            + (base.dtype.itemsize if all(n > 0 for n in shape) else 0)
        )
        if low < 0 or high > base.nbytes:
            raise RepairError("graph strided view exceeds storage")
        prepared_arrays[name] = np.ndarray(
            tuple(shape),
            dtype=base.dtype,
            buffer=base,
            offset=offset,
            strides=tuple(strides),
        )
        prepared_arrays[name].setflags(write=record["writeable"])
    plans, buffer_objects, prepared_containers, prepared_nulls = [], {}, {}, {}
    container_targets, null_descriptors = {}, {}
    active_containers, used_arrays = set(), set()

    def read(record, actual, delta_dimension=None):
        if not isinstance(record, dict) or len(record) != 1:
            raise RepairError("invalid graph node")
        tag, value = next(iter(record.items()))
        if tag in {"root", "reference"}:
            target = roots if tag == "root" else references
            if value not in target or actual is not target[value]:
                raise RepairError("structural graph reference differs")
            return actual
        if tag == "array_ref":
            if value not in prepared_arrays or not isinstance(actual, np.ndarray):
                raise RepairError("array node differs")
            array = prepared_arrays[value]
            used_arrays.add(value)
            null_target = (
                delta_dimension is not None
                and actual.dtype == np.dtype("object")
                and actual.shape == ()
                and actual.item() is None
                and array.shape == (delta_dimension,)
                and array.dtype == np.dtype("float64")
            )
            if not null_target and (
                array.shape != actual.shape or array.dtype != actual.dtype
            ):
                raise RepairError("array type/shape differs")
            return array
        if tag == "null_array":
            null_actual = (
                isinstance(actual, np.ndarray)
                and actual.dtype == np.dtype("object")
                and actual.shape == ()
                and actual.item() is None
            )
            numeric_delta = (
                delta_dimension is not None
                and isinstance(actual, np.ndarray)
                and actual.shape == (delta_dimension,)
                and actual.dtype == np.dtype("float64")
            )
            if (
                not isinstance(value, dict)
                or set(value) != {"id", "writeable"}
                or type(value["writeable"]) is not bool
            ):
                raise RepairError("null buffer sentinel type differs")
            name = value["id"]
            if (
                not isinstance(name, str)
                or not name.startswith("null")
                or not name[4:].isdigit()
                or not (null_actual or numeric_delta)
            ):
                raise RepairError("null buffer sentinel identity differs")
            if name not in prepared_nulls:
                prepared_nulls[name] = np.array(None, dtype=object)
                prepared_nulls[name].setflags(write=value["writeable"])
                null_descriptors[name] = value
            elif null_descriptors[name] != value:
                raise RepairError("null sentinel alias flags contradict")
            return prepared_nulls[name]
        if tag == "buffer_ref":
            if value not in snapshot["buffers"]:
                raise RepairError("missing buffer history")
            descriptor = snapshot["buffers"][value]
            if (
                set(descriptor) != {"class", "attributes"}
                or descriptor["class"] not in BUFFERS
                or descriptor["class"] != class_name(actual)
            ):
                raise RepairError("buffer class differs")
            if value in buffer_objects:
                if actual is not buffer_objects[value]:
                    raise RepairError("buffer alias identity differs")
                return actual
            buffer_objects[value] = actual
            prepare_object(actual, descriptor)
            return actual
        if tag == "container_ref":
            if value not in snapshot["containers"] or value in active_containers:
                raise RepairError("missing or cyclic container node")
            descriptor = snapshot["containers"][value]
            if not isinstance(descriptor, dict) or set(descriptor) != {"kind", "items"}:
                raise RepairError("container node fields differ")
            kind, children = descriptor["kind"], descriptor["items"]
            classes = {
                "mapping": dict,
                "ordered": OrderedDict,
                "list": list,
                "tuple": tuple,
            }
            if (
                kind not in classes
                or type(actual) is not classes[kind]
                or not isinstance(children, list)
            ):
                raise RepairError("container type differs")
            cls = classes[kind]
            if kind in {"mapping", "ordered"}:
                if any(
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or type(pair[0]) is not str
                    for pair in children
                ) or [pair[0] for pair in children] != list(actual):
                    raise RepairError("mapping coverage or order differs")
            elif len(children) != len(actual):
                raise RepairError("sequence shape differs")
            if value in prepared_containers:
                if actual is not container_targets[value]:
                    raise RepairError("shared container alias identity differs")
                return prepared_containers[value]
            container_targets[value] = actual
            active_containers.add(value)
            if kind in {"mapping", "ordered"}:
                result = cls((key, read(child, actual[key])) for key, child in children)
            else:
                result = cls(read(child, old) for child, old in zip(children, actual))
            active_containers.remove(value)
            prepared_containers[value] = result
            return result
        if tag == "value":
            decoded = decode(value)
            if type(decoded) is not type(actual):
                raise RepairError("scalar graph type differs")
            return decoded
        raise RepairError("unknown graph node type")

    def prepare_object(obj, descriptor):
        if (
            set(descriptor) != {"class", "attributes"}
            or descriptor["class"] != class_name(obj)
            or set(descriptor["attributes"]) != set(vars(obj))
        ):
            raise RepairError("object class or field coverage differs")
        values = {
            name: read(
                value,
                vars(obj)[name],
                obj.dim
                if descriptor["class"].endswith("DeltaBuffer")
                and name in {"current", "last"}
                else None,
            )
            for name, value in descriptor["attributes"].items()
        }
        if descriptor["class"] in BUFFERS:
            dimension = values.get("dim")
            if type(dimension) is not int or dimension != obj.dim or dimension < 1:
                raise RepairError("buffer dimension differs")
            if descriptor["class"].endswith("DeltaBuffer"):
                for name in ("current", "last"):
                    history = values[name]
                    sentinel = (
                        isinstance(history, np.ndarray)
                        and history.shape == ()
                        and history.dtype == np.dtype("object")
                        and history.item() is None
                    )
                    if not sentinel and (
                        not isinstance(history, np.ndarray)
                        or history.shape != (dimension,)
                        or history.dtype != np.dtype("float64")
                    ):
                        raise RepairError(
                            "delta buffer history violates declared dimension or dtype"
                        )
            if descriptor["class"].endswith("RingBuffer") and (
                type(values["length"]) is not int
                or values["length"] != obj.length
                or values["length"] < 1
                or type(values["ptr"]) is not int
                or not 0 <= values["ptr"] < values["length"]
                or type(values["_size"]) is not int
                or not 0 <= values["_size"] <= values["length"]
                or not isinstance(values["buf"], np.ndarray)
                or values["buf"].shape != (values["length"], dimension)
                or values["buf"].dtype != np.dtype("float64")
            ):
                raise RepairError("buffer pointer or size is invalid")
        plans.append((obj, values))

    for name, descriptor in snapshot["roots"].items():
        prepare_object(roots[name], descriptor)
    if set(buffer_objects) != set(snapshot["buffers"]):
        raise RepairError("unreferenced buffer payload")
    if set(prepared_containers) != set(snapshot["containers"]) or used_arrays != set(
        snapshot["arrays"]
    ):
        raise RepairError("unreferenced container or array payload")
    if {record["storage"] for record in snapshot["arrays"].values()} != set(
        snapshot["storage"]
    ):
        raise RepairError("unreferenced numerical storage")
    return plans


def apply_prepared_graph(plans):
    """Commit only an already validated plan; adapter must coordinate other state."""
    for obj, values in plans:
        vars(obj).update(values)
