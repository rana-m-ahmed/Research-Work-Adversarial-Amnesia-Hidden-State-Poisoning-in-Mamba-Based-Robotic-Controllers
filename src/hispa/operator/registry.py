"""Validated machine-readable V5 stage registry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REGISTRY_RELATIVE = Path("config/v5_stage_registry.json")
EXPECTED_STAGES = ("c0", "c1", "c2", "c3", "d1", "g0a", "g0b", "g1", "g2", "g3", "g4")

# Exact execution-time authorization boundary for each operator stage.  The
# second field must remain false while the first field is true.  C0 is governed
# by release certification rather than a stage authorization bit.
AUTHORIZATION_REQUIREMENTS: dict[str, tuple[str | None, str | None]] = {
    "c0": (None, None),
    "c1": ("collector_training_authorized", "collector_qualification_authorized"),
    "c2": ("collector_qualification_authorized", "collection_authorized"),
    "c3": ("collection_authorized", "phase1_authorized"),
    "d1": ("phase1_authorized", "parity_authorized"),
    "g0a": ("parity_authorized", "reference_authorized"),
    "g0b": ("reference_authorized", "g0_authorized"),
    "g1": ("g1_authorized", "training_authorized"),
    "g2": ("training_authorized", "history_authorized"),
    "g3": ("history_authorized", "attack_validation_authorized"),
    "g4": ("attack_validation_authorized", "test_access_authorized"),
}


class StageRegistryError(RuntimeError):
    """Raised when the operator-stage registry is missing or malformed."""


@dataclass(frozen=True)
class StageSpec:
    display_name: str
    cli: str
    notebook: str
    tests: tuple[str, ...]
    custody_stage: str | None
    implemented: bool
    required_files: tuple[str, ...]
    authorization_key: str | None
    successor: str | None


def _safe_relative(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise StageRegistryError(f"{label} must be a nonempty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise StageRegistryError(f"{label} escapes the repository")
    return path.as_posix()


def load_stage_registry(root: Path) -> dict[str, StageSpec]:
    path = root.resolve() / REGISTRY_RELATIVE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StageRegistryError("V5 stage registry is missing or malformed") from error
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "stages"}:
        raise StageRegistryError("V5 stage registry has unknown or missing top-level fields")
    if payload.get("schema_version") != "hispa-v5-stage-registry/v1":
        raise StageRegistryError("V5 stage registry schema version changed")
    stages = payload.get("stages")
    if not isinstance(stages, dict) or tuple(stages) != EXPECTED_STAGES:
        raise StageRegistryError("V5 stage registry order or stage inventory changed")
    required = {
        "display_name", "cli", "notebook", "tests", "custody_stage", "implemented",
        "required_files", "authorization_key", "successor",
    }
    result: dict[str, StageSpec] = {}
    for stage in EXPECTED_STAGES:
        item = stages[stage]
        if not isinstance(item, dict) or set(item) != required:
            raise StageRegistryError(f"V5 stage registry record is malformed: {stage}")
        if not isinstance(item["display_name"], str) or not item["display_name"]:
            raise StageRegistryError(f"V5 stage display name is invalid: {stage}")
        if not isinstance(item["cli"], str) or not item["cli"]:
            raise StageRegistryError(f"V5 stage CLI is invalid: {stage}")
        notebook = _safe_relative(item["notebook"], f"{stage} notebook")
        tests = item["tests"]
        files = item["required_files"]
        if not isinstance(tests, list) or any(not isinstance(value, str) for value in tests):
            raise StageRegistryError(f"V5 stage tests are invalid: {stage}")
        if not isinstance(files, list) or any(not isinstance(value, str) for value in files):
            raise StageRegistryError(f"V5 stage required files are invalid: {stage}")
        test_paths = tuple(_safe_relative(value, f"{stage} test") for value in tests)
        required_files = tuple(_safe_relative(value, f"{stage} required file") for value in files)
        custody = item["custody_stage"]
        authorization = item["authorization_key"]
        successor = item["successor"]
        if custody is not None and (not isinstance(custody, str) or not custody):
            raise StageRegistryError(f"V5 custody stage is invalid: {stage}")
        if authorization is not None and (not isinstance(authorization, str) or not authorization.endswith("_authorized")):
            raise StageRegistryError(f"V5 authorization key is invalid: {stage}")
        if successor is not None and successor not in EXPECTED_STAGES:
            raise StageRegistryError(f"V5 successor is invalid: {stage}")
        if type(item["implemented"]) is not bool:
            raise StageRegistryError(f"V5 implemented flag is invalid: {stage}")
        if item["implemented"] and not test_paths:
            raise StageRegistryError(f"implemented V5 stage has no declared tests: {stage}")
        if item["implemented"] and stage != "c0" and custody is None:
            raise StageRegistryError(f"implemented scientific V5 stage has no custody stage: {stage}")
        result[stage] = StageSpec(
            display_name=item["display_name"], cli=item["cli"], notebook=notebook,
            tests=test_paths, custody_stage=custody, implemented=item["implemented"],
            required_files=required_files, authorization_key=authorization, successor=successor,
        )
    for index, stage in enumerate(EXPECTED_STAGES):
        expected_successor = (
            EXPECTED_STAGES[index + 1] if index + 1 < len(EXPECTED_STAGES) else None
        )
        if result[stage].successor != expected_successor:
            raise StageRegistryError(
                f"V5 stage successor chain changed: {stage}"
            )
    return result


def stage_authorization_problems(root: Path, stage: str) -> list[str]:
    """Return execution-blocking authorization defects for one V5 stage."""
    if stage not in AUTHORIZATION_REQUIREMENTS:
        raise StageRegistryError(f"unknown V5 stage: {stage}")
    from hispa.governance.v5_protocol import validate_v5_authorization

    state = validate_v5_authorization(root.resolve())
    problems: list[str] = []
    required_true, required_false = AUTHORIZATION_REQUIREMENTS[stage]
    if required_true is not None and state.get(required_true) is not True:
        problems.append(f"authorization-false:{required_true}")
    if required_false is not None and state.get(required_false) is not False:
        problems.append(f"successor-already-authorized:{required_false}")
    if state.get("test_access_authorized") is not False:
        problems.append("locked-test-access-not-false")
    if state.get("protocol_locked") is not True:
        problems.append("protocol-not-locked")
    return problems
