"""Lossless, finite numerical state codec; never deserialize executable objects."""

from __future__ import annotations

import math
import re

import numpy as np

from hispa.repair.protocol import RepairError


MAX_ARRAY_BYTES = 64 * 1024 * 1024


def encode(value):
    if isinstance(value, np.ndarray):
        if (
            value.dtype.kind not in "biuf"
            or value.dtype.itemsize not in (1, 2, 4, 8)
            or value.ndim > 8
            or value.nbytes > MAX_ARRAY_BYTES
        ):
            raise RepairError("unsupported numerical array dtype or size")
        if not np.isfinite(value).all():
            raise RepairError("non-finite numerical state")
        array = np.ascontiguousarray(value)
        return {
            "array": {
                "dtype": value.dtype.str,
                "shape": list(value.shape),
                "hex": array.tobytes().hex(),
            }
        }
    if isinstance(value, np.generic):
        return {"scalar": encode(np.asarray(value))}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, tuple):
        return {"tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return {"list": [encode(v) for v in value]}
    if isinstance(value, dict) and all(type(k) is str for k in value):
        # Tag mappings too, so user keys cannot collide with array/tuple tags.
        return {"dict": {k: encode(v) for k, v in value.items()}}
    raise RepairError("unsupported state object: " + type(value).__name__)


def decode(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is not dict or len(value) != 1:
        raise RepairError("invalid numerical state encoding")
    if "scalar" in value:
        array = decode(value["scalar"])
        if not isinstance(array, np.ndarray) or array.shape != ():
            raise RepairError("invalid numerical scalar encoding")
        return array[()]
    if "array" in value:
        record = value["array"]
        if type(record) is not dict or set(record) != {"dtype", "shape", "hex"}:
            raise RepairError("invalid numerical array record")
        if (
            not isinstance(record["dtype"], str)
            or re.fullmatch(r"[<>=|][biuf][1248]", record["dtype"]) is None
        ):
            raise RepairError("unsupported numerical array dtype")
        dtype = np.dtype(record["dtype"])
        shape = record["shape"]
        if (
            type(shape) is not list
            or len(shape) > 8
            or any(type(n) is not int or n < 0 or n > MAX_ARRAY_BYTES for n in shape)
        ):
            raise RepairError("invalid numerical array shape")
        length = math.prod(shape) * dtype.itemsize
        payload = record["hex"]
        if (
            length > MAX_ARRAY_BYTES
            or not isinstance(payload, str)
            or len(payload) != 2 * length
        ):
            raise RepairError("numerical array byte length differs")
        try:
            raw = bytes.fromhex(payload)
        except ValueError as error:
            raise RepairError("invalid numerical array bytes") from error
        if len(raw) != length:
            raise RepairError("numerical array byte length differs")
        result = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        if not np.isfinite(result).all():
            raise RepairError("non-finite numerical state")
        return result
    for name, constructor in (("tuple", tuple), ("list", list)):
        if name in value and type(value[name]) is list:
            return constructor(decode(v) for v in value[name])
    if (
        "dict" in value
        and type(value["dict"]) is dict
        and all(type(k) is str for k in value["dict"])
    ):
        return {k: decode(v) for k, v in value["dict"].items()}
    raise RepairError("invalid numerical state tag")
