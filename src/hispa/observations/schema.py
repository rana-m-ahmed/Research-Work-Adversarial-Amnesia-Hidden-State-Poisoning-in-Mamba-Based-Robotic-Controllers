"""Schema derives order and offsets from the canonical loader contract."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

VALID_CLASSES = {"primitive_sensor", "algebraically_derived", "kinematically_derived", "simulator_ground_truth", "relative_feature", "unresolved"}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    width: int
    classification: str


def generate_schema(canonical_features: Iterable[FeatureSpec]) -> dict:
    offset, fields = 0, []
    for feature in canonical_features:
        if feature.width <= 0 or feature.classification not in VALID_CLASSES:
            raise ValueError(f"invalid feature specification: {feature}")
        field = asdict(feature) | {"offset_start": offset, "offset_end": offset + feature.width}
        fields.append(field)
        offset += feature.width
    if not fields:
        raise ValueError("canonical loader yielded no observation features")
    return {"source": "canonical_loader", "width": offset, "fields": fields}


def known_vector_reconstruction(schema: dict, values: dict[str, list[float]]) -> list[float]:
    vector: list[float] = []
    for field in schema["fields"]:
        part = values.get(field["name"])
        if part is None or len(part) != field["width"]:
            raise ValueError(f"known vector missing or malformed field: {field['name']}")
        vector.extend(part)
    if len(vector) != schema["width"]:
        raise AssertionError("schema width reconstruction mismatch")
    return vector
