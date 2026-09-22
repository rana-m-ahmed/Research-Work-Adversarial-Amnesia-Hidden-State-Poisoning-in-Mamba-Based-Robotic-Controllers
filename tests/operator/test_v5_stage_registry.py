from __future__ import annotations

import json
from pathlib import Path

import pytest

from hispa.operator.registry import (
    EXPECTED_STAGES,
    StageRegistryError,
    load_stage_registry,
)
from hispa.runtime.v5_determinism import (
    CUBLAS_WORKSPACE_CONFIG,
    PYTHONHASHSEED,
    scientific_child_environment,
)


ROOT = Path(__file__).resolve().parents[2]


def test_stage_registry_is_single_ordered_route_contract() -> None:
    registry = load_stage_registry(ROOT)
    assert tuple(registry) == EXPECTED_STAGES
    assert all(registry[name].implemented for name in ("c0", "c1", "c2", "c3", "d1", "g0a", "g0b", "g1", "g2", "g3", "g4"))
    assert registry["g4"].tests
    assert registry["c0"].required_files == (
        "governance/v5/release_certification_attestation.json",
    )
    assert registry["c3"].successor == "d1"
    assert registry["g4"].successor is None
    for stage, spec in registry.items():
        if spec.implemented:
            assert spec.tests
            assert (ROOT / spec.notebook).is_file()
            assert all((ROOT / path).is_file() for path in spec.tests)


def test_stage_registry_rejects_unknown_fields(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    target = root / "config/v5_stage_registry.json"
    target.parent.mkdir(parents=True)
    payload = json.loads((ROOT / "config/v5_stage_registry.json").read_text(encoding="utf-8"))
    payload["unexpected"] = True
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(StageRegistryError, match="unknown or missing"):
        load_stage_registry(root)


def test_scientific_child_environment_is_exact_and_rejects_conflicts() -> None:
    env = scientific_child_environment({})
    assert env["CUBLAS_WORKSPACE_CONFIG"] == CUBLAS_WORKSPACE_CONFIG
    assert env["PYTHONHASHSEED"] == PYTHONHASHSEED
    with pytest.raises(RuntimeError, match="CUBLAS"):
        scientific_child_environment({"CUBLAS_WORKSPACE_CONFIG": ":16:8"})
    with pytest.raises(RuntimeError, match="PYTHONHASHSEED"):
        scientific_child_environment({"PYTHONHASHSEED": "123"})
