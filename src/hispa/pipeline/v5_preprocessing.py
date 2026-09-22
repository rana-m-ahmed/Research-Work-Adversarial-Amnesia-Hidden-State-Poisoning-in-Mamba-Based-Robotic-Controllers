"""Shared frozen observation preprocessing for V5 G0B-G4."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from hispa.artifacts.records import sha256_file


class V5PreprocessingError(RuntimeError):
    pass


class Normalizer:
    """Exact D1 training-only z-score normalization bound to the schema order."""

    def __init__(self, schema: dict[str, Any], statistics: Path):
        path = statistics.resolve(strict=True)
        if path.is_symlink():
            raise V5PreprocessingError("normalization statistics must not be a symlink")
        with np.load(path) as values:
            means: list[np.ndarray] = []
            scales: list[np.ndarray] = []
            self.keys = tuple(schema.get("ordered_keys", ()))
            features = schema.get("features")
            if not isinstance(features, list) or not self.keys:
                raise V5PreprocessingError("normalization schema is missing or malformed")
            for feature in features:
                key = feature.get("identifier")
                width = feature.get("width")
                mean_key, scale_key = f"{key}__mean", f"{key}__scale"
                if mean_key not in values or scale_key not in values:
                    raise V5PreprocessingError(f"normalization statistics missing {key}")
                mean = np.asarray(values[mean_key], dtype=np.float32).reshape(-1)
                scale = np.asarray(values[scale_key], dtype=np.float32).reshape(-1)
                if (
                    not isinstance(width, int)
                    or mean.size != width
                    or scale.size != width
                    or not np.isfinite(mean).all()
                    or not np.isfinite(scale).all()
                    or np.any(scale <= 0)
                ):
                    raise V5PreprocessingError(f"normalization statistics invalid for {key}")
                means.append(mean)
                scales.append(scale)
        self.mean = np.concatenate(means)
        self.scale = np.concatenate(scales)
        if self.mean.shape != (55,) or self.scale.shape != (55,):
            raise V5PreprocessingError("V5 normalization must be exactly 55-dimensional")

    def matrix(self, value: np.ndarray) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 55 or not np.isfinite(array).all():
            raise V5PreprocessingError("normalization input must be finite [time,55]")
        result = (array - self.mean) / self.scale
        if not np.isfinite(result).all():
            raise V5PreprocessingError("normalized matrix is non-finite")
        return result

    def vector(self, value: np.ndarray) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != (55,) or not np.isfinite(array).all():
            raise V5PreprocessingError("normalization vector must be finite 55-D")
        result = (array - self.mean) / self.scale
        if not np.isfinite(result).all():
            raise V5PreprocessingError("normalized vector is non-finite")
        return result

    def observation(self, observation: Mapping[str, Any]) -> np.ndarray:
        missing = [key for key in self.keys if key not in observation]
        if missing:
            raise V5PreprocessingError("runtime observation misses frozen schema keys")
        raw = np.concatenate(
            [np.asarray(observation[key], dtype=np.float32).reshape(-1) for key in self.keys]
        )
        return self.vector(raw)

    def feature_standardized_support(
        self, *, start: int, end: int, raw_lower: np.ndarray, raw_upper: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= start < end <= 55:
            raise V5PreprocessingError("feature offsets are invalid")
        lower = np.asarray(raw_lower, dtype=np.float32).reshape(-1)
        upper = np.asarray(raw_upper, dtype=np.float32).reshape(-1)
        width = end - start
        if (
            lower.shape != (width,)
            or upper.shape != (width,)
            or not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or np.any(lower > upper)
        ):
            raise V5PreprocessingError("raw feature support is invalid")
        return (
            (lower - self.mean[start:end]) / self.scale[start:end],
            (upper - self.mean[start:end]) / self.scale[start:end],
        )


def require_d1_normalization(d1_run: Path, statistics: Path) -> dict[str, Any]:
    import json

    manifest_path = d1_run.resolve(strict=True) / "normalization_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5PreprocessingError("D1 normalization manifest is missing or malformed") from error
    expected = manifest.get("private_statistics_sha256")
    if (
        manifest.get("training_only") is not True
        or manifest.get("test_values_accessed") is not False
        or not isinstance(expected, str)
        or len(expected) != 64
        or sha256_file(statistics.resolve(strict=True)) != expected
    ):
        raise V5PreprocessingError("normalization statistics differ from D1 training-only custody")
    return manifest
