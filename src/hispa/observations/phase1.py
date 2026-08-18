"""Machine-derived observation contracts and independent reconstruction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.data.phase1 import Phase1DataError, UNRESOLVED


def canonical_loader_spec(path: Path, trajectory_id: str, environment_metadata: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    import h5py  # type: ignore
    declared_order = environment_metadata.get("observation_keys") or environment_metadata.get("obs_keys")
    with h5py.File(path, "r") as handle:
        obs = handle[f"data/{trajectory_id}/obs"]
        stored_order = list(obs.keys())
        if isinstance(declared_order, list) and all(isinstance(key, str) for key in declared_order):
            if set(declared_order) != set(stored_order):
                raise Phase1DataError("declared canonical observation order does not match dataset observation keys")
            order, source = declared_order, "dataset_environment_metadata_observation_keys"
        else:
            # Mirrors the canonical HDF5 loader's direct group-key iteration; no sorting or key names are introduced.
            order, source = stored_order, "hdf5_observation_group_key_iteration"
        fields = [{"identifier": key, "width": int(np.prod(obs[key].shape[1:])), "dtype": str(obs[key].dtype),
                   "source_dataset": f"data/{trajectory_id}/obs/{key}"} for key in order]
        return fields, source


def build_schema(path: Path, trajectory_id: str, dataset_hash: str, environment_metadata: dict[str, Any], expected_dimension: int) -> dict[str, Any]:
    fields, offset = [], 0
    loader_fields, loader_identifier = canonical_loader_spec(path, trajectory_id, environment_metadata)
    for source_field in loader_fields:
        width = source_field["width"]
        field = source_field | {"start_offset": offset, "end_offset": offset + width,
            "normalization_rule": "training_only_zscore", "dependency_classification": "unresolved",
            "raw_unit_interpretation": UNRESOLVED}
        fields.append(field)
        offset += width
    schema = {"schema_version": "phase1/v1", "dataset_hash": dataset_hash,
        "canonical_loader_identifier": loader_identifier, "ordered_keys": [item["identifier"] for item in fields],
        "features": fields, "environment_metadata_hash": hashlib.sha256(json.dumps(environment_metadata, sort_keys=True, default=str).encode()).hexdigest(),
        "final_dimension": offset}
    validate_schema(schema, expected_dimension)
    schema["schema_hash"] = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return schema


def validate_schema(schema: dict[str, Any], expected_dimension: int) -> None:
    offset, seen = 0, set()
    for feature in schema.get("features", []):
        if feature["identifier"] in seen or feature["start_offset"] != offset or feature["end_offset"] <= offset or not feature.get("source_dataset"):
            raise Phase1DataError("invalid observation schema offsets, identifiers, or sources")
        seen.add(feature["identifier"])
        offset = feature["end_offset"]
    if offset != expected_dimension:
        raise Phase1DataError(f"PROTOCOL_MISMATCH: canonical observation dimension is {offset}, expected {expected_dimension}")


def canonical_vector(path: Path, trajectory_id: str, timestep: int, schema: dict[str, Any]) -> np.ndarray:
    import h5py  # type: ignore
    with h5py.File(path, "r") as handle:
        return np.concatenate([np.asarray(handle[f"data/{trajectory_id}/obs/{f['identifier']}"][timestep]).reshape(-1) for f in schema["features"]])


def independent_reconstruction(path: Path, trajectory_id: str, timestep: int, schema: dict[str, Any]) -> dict[str, Any]:
    canonical = canonical_vector(path, trajectory_id, timestep, schema)
    import h5py  # type: ignore
    pieces, source_keys = [], []
    with h5py.File(path, "r") as handle:
        for feature in schema["features"]:
            source = feature["source_dataset"].replace(trajectory_id, trajectory_id)
            pieces.append(np.asarray(handle[source][timestep]).reshape(-1))
            source_keys.extend([feature["identifier"]] * feature["width"])
    reconstructed = np.concatenate(pieces)
    dtype = np.result_type(canonical.dtype, reconstructed.dtype)
    atol = max(10 * np.finfo(dtype).eps if np.issubdtype(dtype, np.floating) else 0.0, 1e-7)
    mismatch = np.flatnonzero(np.abs(canonical - reconstructed) > atol).tolist()
    return {"trajectory_id": trajectory_id, "timestep": timestep,
        "canonical_vector_hash": hashlib.sha256(canonical.tobytes()).hexdigest(), "independent_vector_hash": hashlib.sha256(reconstructed.tobytes()).hexdigest(),
        "maximum_absolute_error": float(np.max(np.abs(canonical - reconstructed))) if canonical.size else 0.0,
        "mismatching_indices": mismatch, "mismatching_source_keys": sorted(set(source_keys[index] for index in mismatch)),
        "atol": atol, "rtol": 0.0, "passed": not mismatch}


def dependency_graph(schema: dict[str, Any]) -> dict[str, Any]:
    records = []
    for feature in schema["features"]:
        records.append({"feature_identifier": feature["identifier"], "classification": "unresolved", "parent_features": [],
                        "derivation_source": UNRESOLVED, "recomputation_function": UNRESOLVED, "physical_unit": UNRESOLVED,
                        "recomputation_available": False, "tm_sensor_attack_eligible": False})
    return {"schema_hash": schema["schema_hash"], "features": records}
