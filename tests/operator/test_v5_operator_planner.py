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
    import hispa.governance.v5_inputs as inputs

    root = _root(tmp_path)
    monkeypatch.setattr(inputs, "validate_c1_input_dataset_receipt", lambda *_args: {})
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
    import hispa.governance.v5_inputs as inputs

    root = _root(tmp_path)
    monkeypatch.setattr(inputs, "validate_c1_input_dataset_receipt", lambda *_args: {})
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


def test_operator_c1_ready_requires_semantically_valid_input_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hispa.operator.registry import StageSpec
    import hispa.governance.v5_inputs as inputs

    root = tmp_path / "repo"
    (root / "governance/v5").mkdir(parents=True)
    (root / "governance/v5/release_certification_attestation.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (root / "governance/v5/execution_runtime_attestation.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (root / "governance/v5/c1_input_dataset_receipt.json").write_text(
        "{}\n", encoding="utf-8"
    )
    notebook = root / "notebooks/c1.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("{}\n", encoding="utf-8")

    spec = StageSpec(
        display_name="Collector training",
        cli="hispa.cli.v5_collector train",
        notebook="notebooks/c1.ipynb",
        tests=("tests/x.py",),
        custody_stage="collector_training",
        implemented=True,
        required_files=(
            "governance/v5/execution_runtime_attestation.json",
            "governance/v5/c1_input_dataset_receipt.json",
        ),
        authorization_key="collector_training_authorized",
        successor="c2",
    )
    monkeypatch.setattr(planner, "load_stage_registry", lambda _: {"c1": spec})
    monkeypatch.setattr(
        planner,
        "validate_v5_authorization",
        lambda _: {
            "collector_training_authorized": True,
            "collector_qualification_authorized": False,
            "test_access_authorized": False,
            "protocol_locked": True,
        },
    )
    monkeypatch.setattr(
        planner, "stage_authorization_problems", lambda *_args: []
    )
    monkeypatch.setattr(
        planner,
        "validate_release_certification_attestation",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(planner, "validate_execution_attestation", lambda *_args: {})
    validation_calls = 0

    def validate_receipt(*_args):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 1:
            return {}
        raise RuntimeError("bad C1 receipt")

    monkeypatch.setattr(inputs, "validate_c1_input_dataset_receipt", validate_receipt)

    result = plan_next_stage(root)
    assert result["decision"] == "INVALID_PREREQUISITE"
    assert result["stage"] == "c1"
    assert "locked two-file substrate" in result["reason"]


def test_operator_requires_pre_release_storage_before_release_certification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    release = root / "governance/v5/release_certification_attestation.json"
    release.unlink()
    runtime = root / "governance/v5/execution_runtime_attestation.json"
    runtime.unlink()

    monkeypatch.setattr(
        planner,
        "validate_v5_authorization",
        lambda _: {"test_access_authorized": False},
    )

    result = plan_next_stage(root)
    assert result["decision"] == "PRE_RELEASE_STORAGE_REQUIRED"
    assert result["stage"] == "pre-release-storage"
    assert "storage canary" in result["reason"]
