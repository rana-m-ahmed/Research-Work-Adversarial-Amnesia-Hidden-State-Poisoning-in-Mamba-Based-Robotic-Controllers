from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hispa.artifacts.records import sha256_file
from hispa.operator.context import build_context, validate_context
from hispa.operator.state import (
    OperatorStateError,
    advance_state,
    initialize_state,
    load_state,
)


def _git_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "governance/v5").mkdir(parents=True)
    (root / "config/v5_stage_registry.json").write_text("{}\n", encoding="utf-8")
    (root / "config/route_b").mkdir(parents=True)
    (root / "config/route_b/v5_authorization_state.json").write_text("{}\n", encoding="utf-8")
    for command in (
        ("init",),
        ("config", "user.email", "test@example.invalid"),
        ("config", "user.name", "Test"),
        ("add", "."),
        ("commit", "-m", "fixture"),
    ):
        subprocess.run(["git", *command], cwd=root, check=True, capture_output=True)
    return root


def test_operator_context_binds_commit_registry_authorization_and_inputs(tmp_path: Path) -> None:
    root = _git_repo(tmp_path)
    value = build_context(
        root,
        stage="c1",
        stage_configuration={"seed_count": 2},
        private_input_hashes={"candidate.hdf5": "a" * 64},
    )
    assert len(value["context_hash"]) == 64
    assert value["repository_commit"] == subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    assert validate_context(value)["context_hash"] == value["context_hash"]


def test_operator_state_is_monotonic_and_context_bound(tmp_path: Path) -> None:
    path = tmp_path / "operator_state.json"
    context = "a" * 64
    initialize_state(path, stage="c1", run_id="run-1", context_hash=context)
    advance_state(path, expected_context_hash=context, phase="PREFLIGHT")
    with pytest.raises(OperatorStateError, match="strictly monotonic"):
        advance_state(path, expected_context_hash=context, phase="AUTHORIZED")
    advance_state(path, expected_context_hash=context, phase="INPUTS_RESOLVED")
    advance_state(path, expected_context_hash=context, phase="AUTHORIZED")
    advance_state(path, expected_context_hash=context, phase="EXECUTION_STARTED")
    sealed = advance_state(
        path,
        expected_context_hash=context,
        phase="SCIENCE_SEALED",
        scientific_decision="PASS",
    )
    assert sealed["science_sealed"] is True
    assert load_state(path)["scientific_decision"] == "PASS"
    with pytest.raises(OperatorStateError, match="context differs"):
        advance_state(path, expected_context_hash="b" * 64, phase="PRIVATE_PAYLOAD_SEALED")
