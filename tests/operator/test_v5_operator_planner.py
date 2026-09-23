from __future__ import annotations

import json
from pathlib import Path

import pytest

import hispa.operator.planner as planner
from hispa.operator.planner import OperatorPlanError, plan_next_stage


ROOT = Path(__file__).resolve().parents[2]


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    registry = root / "config/v5_stage_registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(
        (ROOT / "config/v5_stage_registry.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    release = root / "governance/v5/release_certification_attestation.json"
    release.parent.mkdir(parents=True)
    release.write_text("{}\n", encoding="utf-8")
    runtime = root / "governance/v5/execution_runtime_attestation.json"
    runtime.write_text("{}\n", encoding="utf-8")
    return root


def test_operator_rejects_stale_release_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    monkeypatch.setattr(
        planner,
        "validate_v5_authorization",
        lambda _: {"test_access_authorized": False},
    )
    monkeypatch.setattr(
        planner,
        "validate_release_certification_attestation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("stale release")),
    )
    with pytest.raises(OperatorPlanError, match="release-certification attestation"):
        plan_next_stage(root)


def test_operator_rejects_stale_execution_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    monkeypatch.setattr(
        planner,
        "validate_v5_authorization",
        lambda _: {"test_access_authorized": False},
    )
    monkeypatch.setattr(
        planner,
        "validate_release_certification_attestation",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        planner,
        "validate_execution_attestation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("stale runtime")),
    )
    with pytest.raises(OperatorPlanError, match="execution-runtime attestation"):
        plan_next_stage(root)
