"""Legacy-digest compatibility protects sealed continuation evidence."""
import numpy as np
import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.numerical import encode
from hispa.repair.physics import _model_records_hash


@pytest.mark.parametrize("dtype", [
    "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32",
    "int64", "uint64", "float32", "float64", ">i4", ">f8",
])
@pytest.mark.parametrize("shape", [(), (0,), (3,), (2, 3)])
def test_legacy_digest_for_arrays_scalars_and_empty_shapes(dtype, shape):
    array = np.arange(np.prod(shape), dtype="int64").reshape(shape).astype(dtype)
    records = {
        "model.z": None,
        "model.array": encode(array),
        "options.scalar": encode(np.asarray(1, dtype=dtype)[()]),
        "escaped\nkey": "quoted \" value",
        "model.byte_names": bytes(range(256)).hex(),
    }
    assert _model_records_hash(records) == canonical_json_hash(records)


def test_exact_bits_noncontiguous_views_and_key_order():
    records = {
        "reverse": encode(np.arange(12, dtype=np.float64)[::-2]),
        "transpose": encode(np.arange(12, dtype=np.float64).reshape(3, 4).T),
        "empty": encode(np.zeros((2, 0))),
        "negative_zero": encode(np.asarray(-0.0)),
    }
    assert _model_records_hash(records) == canonical_json_hash(records)
    assert _model_records_hash(dict(reversed(list(records.items())))) == canonical_json_hash(records)
    original = _model_records_hash(records)
    records["negative_zero"] = encode(np.asarray(0.0))
    assert _model_records_hash(records) != original
    assert _model_records_hash(records) == canonical_json_hash(records)
