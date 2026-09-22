from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hispa.pipeline.v5_preprocessing import Normalizer


def _schema() -> dict:
    return {
        "ordered_keys": ["x"],
        "features": [{"identifier": "x", "width": 55}],
    }


def _stats(tmp_path: Path) -> Path:
    path = tmp_path / "norm.npz"
    np.savez(path, x__mean=np.arange(55, dtype=np.float32),
             x__scale=np.full(55, 2.0, dtype=np.float32))
    return path


def test_shared_normalizer_matrix_and_observation_are_identical(tmp_path: Path) -> None:
    normalizer = Normalizer(_schema(), _stats(tmp_path))
    raw = np.arange(55, dtype=np.float32)[None]
    matrix = normalizer.matrix(raw)[0]
    observation = normalizer.observation({"x": raw[0]})
    assert np.array_equal(matrix, observation)
    assert np.array_equal(matrix, np.zeros(55, dtype=np.float32))


def test_shared_normalizer_support_conversion(tmp_path: Path) -> None:
    normalizer = Normalizer(_schema(), _stats(tmp_path))
    lower, upper = normalizer.feature_standardized_support(
        start=0, end=3,
        raw_lower=np.asarray([-2.0, -1.0, 0.0]),
        raw_upper=np.asarray([2.0, 3.0, 4.0]),
    )
    assert np.allclose(lower, [-1.0, -1.0, -1.0])
    assert np.allclose(upper, [1.0, 1.0, 1.0])
