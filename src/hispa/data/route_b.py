"""Pinned Route B source inspection and deterministic 55-D derivation."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from hispa.data.phase1 import streaming_sha256


class RouteBDataError(RuntimeError):
    """Raised when source identity or deterministic derivation fails."""


@dataclass(frozen=True)
class RawCorpus:
    path: Path
    sha256: str
    file_size: int
    environment_metadata: dict[str, Any]
    trajectory_ids: tuple[str, ...]


class ObservationExtractor(Protocol):
    """Minimal real-simulator surface required by the derivation."""

    def observation_from_state(self, state: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]: ...
    def transition_observation(self, state: np.ndarray, action: np.ndarray, model_xml: str | None) -> dict[str, np.ndarray]: ...
    def success(self) -> bool: ...


def acquire_raw_corpus(
    config: dict[str, Any], cache_dir: Path, *, supplied_path: Path | None = None, use_path_env: bool = True,
) -> Path:
    """Resolve a supplied raw file or stream the immutable source into a cache.

    ``use_path_env=False`` is used by self-contained Kaggle notebooks so a
    stale shell variable can never silently replace the locked public corpus.
    """
    supplied = str(supplied_path) if supplied_path is not None else (
        os.environ.get(str(config["path_env"])) if use_path_env else None
    )
    if supplied:
        path = Path(supplied).expanduser().resolve(strict=True)
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / "demo_v15.hdf5"
        if not path.exists():
            temporary = path.with_suffix(".download")
            if temporary.exists():
                temporary.unlink()
            request = urllib.request.Request(str(config["url"]), headers={"User-Agent": "hispa-phase2/1"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
                os.replace(temporary, path)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
    verify_raw_identity(path, config)
    return path


def verify_raw_identity(path: Path, config: dict[str, Any]) -> tuple[str, str]:
    if not path.is_file() or path.stat().st_size != int(config["file_size"]):
        raise RouteBDataError("Route B raw file size does not match the locked corpus")
    first = streaming_sha256(path)
    second = streaming_sha256(path)
    if first != second:
        raise RouteBDataError("Route B raw file changed during double hashing")
    if first != config["sha256"]:
        raise RouteBDataError("Route B raw file hash does not match the locked corpus")
    return first, second


def inspect_raw_corpus(path: Path, config: dict[str, Any]) -> RawCorpus:
    """Inspect the raw state/action corpus without assuming an observation group."""
    import h5py  # type: ignore

    verify_raw_identity(path, config)
    try:
        handle = h5py.File(path, "r")
    except OSError as error:
        raise RouteBDataError("Route B source is not readable HDF5") from error
    with handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group):
            raise RouteBDataError("Route B source has no /data group")
        raw_env = data.attrs.get("env_args")
        if isinstance(raw_env, bytes):
            raw_env = raw_env.decode("utf-8")
        try:
            env = json.loads(raw_env) if isinstance(raw_env, str) else dict(raw_env)
        except (TypeError, ValueError) as error:
            raise RouteBDataError("Route B source env_args is missing or malformed") from error
        ids = tuple(data.keys())
        if len(ids) != int(config["expected_demo_count"]) or len(ids) != len(set(ids)):
            raise RouteBDataError("Route B demonstration inventory differs from the locked corpus")
        for trajectory_id in ids:
            demo = data[trajectory_id]
            actions, states = demo.get("actions"), demo.get("states")
            if actions is None or states is None or actions.ndim != 2 or states.ndim != 2:
                raise RouteBDataError(f"{trajectory_id} lacks two-dimensional actions or states")
            if actions.shape != (states.shape[0], 7) or states.shape[1] != 32 or actions.shape[0] == 0:
                raise RouteBDataError(f"{trajectory_id} violates the locked 7-D action / 32-D state contract")
            if not np.isfinite(np.asarray(actions)).all() or not np.isfinite(np.asarray(states)).all():
                raise RouteBDataError(f"{trajectory_id} contains non-finite raw values")
        embedded = _find_nested(env, "env_version")
        if str(embedded) != str(config["embedded_env_version"]):
            raise RouteBDataError("raw env_version contradiction changed; refusing to rewrite provenance")
    return RawCorpus(path, config["sha256"], path.stat().st_size, env, ids)


def load_feature_spec(schema_path: Path, expected_dimension: int) -> tuple[dict[str, Any], ...]:
    payload = json.loads(schema_path.read_text(encoding="utf-8"))
    features = payload.get("features")
    if not isinstance(features, list) or len(features) != 11:
        raise RouteBDataError("accepted Phase 1 schema does not contain exactly 11 feature families")
    offset, seen, result = 0, set(), []
    for feature in features:
        key = feature.get("identifier")
        width = feature.get("width")
        if not isinstance(key, str) or key in seen or not isinstance(width, int) or width <= 0:
            raise RouteBDataError("accepted schema contains invalid or duplicate feature metadata")
        if feature.get("start_offset") != offset or feature.get("end_offset") != offset + width:
            raise RouteBDataError("accepted schema offsets are not contiguous")
        seen.add(key)
        offset += width
        result.append({"identifier": key, "width": width, "dtype": feature.get("dtype")})
    if offset != expected_dimension or payload.get("final_dimension") != expected_dimension:
        raise RouteBDataError(f"accepted schema is {offset}-D, expected {expected_dimension}-D")
    return tuple(result)


def validate_regenerated_schema(schema: dict[str, Any], feature_spec: tuple[dict[str, Any], ...]) -> None:
    expected_keys = [field["identifier"] for field in feature_spec]
    expected_widths = [field["width"] for field in feature_spec]
    actual_features = schema.get("features", [])
    if schema.get("ordered_keys") != expected_keys or [field.get("width") for field in actual_features] != expected_widths:
        raise RouteBDataError("regenerated Phase 1 schema is permuted or differs from the accepted feature contract")
    if schema.get("final_dimension") != sum(expected_widths):
        raise RouteBDataError("regenerated Phase 1 schema dimension differs from its feature contract")


def summarize_derived_success_labels(path: Path, expected_ids: tuple[str, ...]) -> dict[str, Any]:
    """Validate and summarize provenance-qualified success labels read-only."""
    import h5py  # type: ignore

    labels: list[bool] = []
    recorded: list[bool] = []
    sources: list[str] = []
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if not isinstance(data, h5py.Group) or tuple(data.keys()) != expected_ids:
            raise RouteBDataError("derived success inventory differs from the source trajectory order")
        for trajectory_id in expected_ids:
            attrs = data[trajectory_id].attrs
            required = {"hispa_success_label", "hispa_success_label_source", "hispa_success_label_recorded"}
            if not required.issubset(attrs):
                raise RouteBDataError(f"{trajectory_id} lacks derived success provenance")
            labels.append(bool(attrs["hispa_success_label"]))
            recorded.append(bool(attrs["hispa_success_label_recorded"]))
            sources.append(str(attrs["hispa_success_label_source"]))
    if not all(labels):
        raise RouteBDataError("derived corpus contains a terminal transition that is not successful")
    accepted_pairs = {
        ("source_dones_terminal", True),
        ("success_only_corpus_plus_terminal_transition_detector", False),
    }
    if any(pair not in accepted_pairs for pair in zip(sources, recorded, strict=True)):
        raise RouteBDataError("derived success labels contain inconsistent source provenance")
    return {
        "trajectory_count": len(labels),
        "successful_count": sum(labels),
        "recorded_label_count": sum(recorded),
        "terminal_transition_detector_label_count": len(recorded) - sum(recorded),
        "source_counts": {source: sources.count(source) for source in sorted(set(sources))},
        "all_terminal_transitions_successful": True,
    }


def derive_once(source: RawCorpus, destination: Path, feature_spec: tuple[dict[str, Any], ...],
                extractor: ObservationExtractor, provenance: dict[str, Any]) -> str:
    """Materialize observations in schema order; the extractor must be a real simulator."""
    import h5py  # type: ignore

    if destination.exists():
        raise RouteBDataError(f"refusing to overwrite derived dataset: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source.path, "r") as incoming, h5py.File(destination, "x", libver="earliest", track_order=True) as outgoing:
        for key in sorted(incoming.attrs):
            outgoing.attrs[key] = incoming.attrs[key]
        output_data = outgoing.create_group("data", track_order=True)
        source_data = incoming["data"]
        for key in sorted(source_data.attrs):
            output_data.attrs[key] = source_data.attrs[key]
        output_data.attrs["hispa_route_b_provenance"] = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
        for trajectory_id in source.trajectory_ids:
            source_demo = source_data[trajectory_id]
            output_demo = output_data.create_group(trajectory_id, track_order=True)
            for key in sorted(source_demo.attrs):
                output_demo.attrs[key] = source_demo.attrs[key]
            for dataset_name in ("actions", "states", "rewards", "dones"):
                if dataset_name in source_demo:
                    values = np.asarray(source_demo[dataset_name])
                    output_demo.create_dataset(dataset_name, data=values, dtype=values.dtype, track_times=False)
            states = np.asarray(source_demo["states"])
            model_xml = _model_xml(source_demo)
            observations: dict[str, list[np.ndarray]] = {field["identifier"]: [] for field in feature_spec}
            for timestep, state in enumerate(states):
                runtime_observation = extractor.observation_from_state(
                    state, model_xml if timestep == 0 else None
                )
                if not isinstance(runtime_observation, dict):
                    raise RouteBDataError("real simulator did not return an observation mapping")
                for field in feature_spec:
                    key, width = field["identifier"], field["width"]
                    if key not in runtime_observation:
                        raise RouteBDataError(f"runtime observation is missing declared feature {key}")
                    value = np.asarray(runtime_observation[key]).reshape(-1)
                    if value.size != width or not np.isfinite(value).all():
                        raise RouteBDataError(f"runtime feature {key} violates width or finiteness")
                    observations[key].append(value)
            obs_group = output_demo.create_group("obs", track_order=True)
            next_obs_group = output_demo.create_group("next_obs", track_order=True)
            final_observation = extractor.transition_observation(
                states[-1], np.asarray(source_demo["actions"])[-1], model_xml
            )
            if "dones" in source_demo:
                terminal_values = np.asarray(source_demo["dones"]).reshape(-1)
                if terminal_values.size == 0:
                    raise RouteBDataError(f"{trajectory_id} has an empty source success array")
                success_label = bool(terminal_values[-1])
                success_source = "source_dones_terminal"
                success_recorded = True
            else:
                if provenance.get("source_success_semantics") != (
                    "success_only_corpus_verified_by_terminal_transition"
                ):
                    raise RouteBDataError(f"{trajectory_id} lacks success labels and no locked success semantic applies")
                success_label = bool(extractor.success())
                if not success_label:
                    raise RouteBDataError(
                        f"{trajectory_id} terminal transition fails the success-only corpus contract"
                    )
                success_source = "success_only_corpus_plus_terminal_transition_detector"
                success_recorded = False
            output_demo.attrs["hispa_success_label"] = success_label
            output_demo.attrs["hispa_success_label_source"] = success_source
            output_demo.attrs["hispa_success_label_recorded"] = success_recorded
            for field in feature_spec:
                key = field["identifier"]
                matrix = np.stack(observations[key], axis=0)
                obs_group.create_dataset(key, data=matrix, dtype=matrix.dtype, track_times=False)
                if key not in final_observation:
                    raise RouteBDataError(f"final transition observation is missing declared feature {key}")
                final_value = np.asarray(final_observation[key]).reshape(1, -1)
                if final_value.shape[1] != field["width"] or not np.isfinite(final_value).all():
                    raise RouteBDataError(f"final next-observation feature {key} violates width or finiteness")
                next_matrix = np.concatenate((matrix[1:], final_value.astype(matrix.dtype, copy=False)), axis=0)
                next_obs_group.create_dataset(key, data=next_matrix, dtype=next_matrix.dtype, track_times=False)
            if sum(field["width"] for field in feature_spec) != 55:
                raise RouteBDataError("derived observation width changed during materialization")
        split = provenance.get("split_manifest", {}).get("splits", {})
        if set(split) >= {"train", "validation"}:
            mask = outgoing.create_group("mask", track_order=True)
            string_dtype = h5py.string_dtype(encoding="utf-8")
            mask.create_dataset("train", data=np.asarray(split["train"], dtype=object), dtype=string_dtype, track_times=False)
            mask.create_dataset("valid", data=np.asarray(split["validation"], dtype=object), dtype=string_dtype, track_times=False)
        outgoing.flush()
    return streaming_sha256(destination)


def derive_twice(source: RawCorpus, output_root: Path, feature_spec: tuple[dict[str, Any], ...],
                 extractor_factory: Any, provenance: dict[str, Any]) -> tuple[Path, str]:
    """Require two independent, byte-identical derivations before retaining one."""
    def execute(destination: Path) -> str:
        extractor = extractor_factory()
        try:
            return derive_once(source, destination, feature_spec, extractor, provenance)
        finally:
            close = getattr(extractor, "close", None)
            if callable(close):
                close()

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hispa-route-b-a-", dir=output_root) as first_dir, \
         tempfile.TemporaryDirectory(prefix="hispa-route-b-b-", dir=output_root) as second_dir:
        first = Path(first_dir) / "derived.hdf5"
        second = Path(second_dir) / "derived.hdf5"
        first_hash = execute(first)
        second_hash = execute(second)
        if first_hash != second_hash:
            raise RouteBDataError("independent Route B derivations are not byte-identical")
        retained = output_root / f"route_b_derived_{first_hash[:16]}.hdf5"
        if retained.exists():
            if streaming_sha256(retained) != first_hash:
                raise RouteBDataError("existing derived cache has the expected name but wrong hash")
        else:
            temporary = retained.with_suffix(".tmp")
            shutil.copyfile(first, temporary)
            os.replace(temporary, retained)
        return retained, first_hash


def _model_xml(group: Any) -> str | None:
    value = group.attrs.get("model_file")
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value if isinstance(value, str) else None


def _find_nested(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for nested in value.values():
            found = _find_nested(nested, key)
            if found is not None:
                return found
    return None
