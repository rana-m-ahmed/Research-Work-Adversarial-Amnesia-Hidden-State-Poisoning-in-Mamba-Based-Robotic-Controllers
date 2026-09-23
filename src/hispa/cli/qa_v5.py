"""Run portable, fail-closed V5 implementation QA for one declared stage."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.operator.registry import load_stage_registry, stage_authorization_problems


ROOT = Path(__file__).resolve().parents[3]
COMMON_TESTS = (
    "tests/governance/test_v5_protocol_lock.py", "tests/governance/test_v5_execution_roadmap.py",
    "tests/prospective/test_v5_collector.py", "tests/prospective/test_v5_notebooks.py",
)


STAGE_REGISTRY = load_stage_registry(ROOT)


def _implementation_defects(root: Path, stage: str) -> list[str]:
    import importlib

    from hispa.governance.v5_delivery import (
        supported_custody_stages,
        supported_evidence_stages,
    )

    spec = load_stage_registry(root)[stage]
    defects: list[str] = []
    if not spec.implemented:
        defects.append("implemented=false")
    if not (root / spec.notebook).is_file():
        defects.append("notebook-missing")
    if not spec.tests:
        defects.append("tests-empty")
    for test_path in spec.tests:
        if not (root / test_path).is_file():
            defects.append(f"test-missing:{test_path}")
    module_name = spec.cli.split()[0]
    try:
        importlib.import_module(module_name)
    except Exception as error:
        defects.append(f"cli-import:{type(error).__name__}")
    if spec.custody_stage is not None:
        if spec.custody_stage not in supported_evidence_stages():
            defects.append("delivery-unsupported")
        if spec.custody_stage not in supported_custody_stages():
            defects.append("custody-unsupported")
    return defects


def full_route_readiness(root: Path) -> tuple[bool, list[str]]:
    """Require complete executable/custody/test shells before C3 authorization."""
    missing: list[str] = []
    for stage in ("d1", "g0a", "g0b", "g1", "g2", "g3", "g4"):
        defects = _implementation_defects(root.resolve(), stage)
        missing.extend(f"{stage}:{item}" for item in defects)
    return not missing, missing


def missing_stage_prerequisites(root: Path, stage: str) -> list[str]:
    """Return immutable/reviewed inputs that must exist before stage QA."""
    spec = load_stage_registry(root.resolve())[stage]
    return [item for item in spec.required_files if not (root / item).is_file()]


def _run(root: Path, *command: str) -> dict[str, object]:
    result = subprocess.run(command, cwd=root, text=True, capture_output=True)
    return {"command": list(command), "returncode": result.returncode,
            "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=tuple(STAGE_REGISTRY), required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    registry = load_stage_registry(root)
    spec = registry[args.stage]
    missing_prerequisites = missing_stage_prerequisites(root, args.stage)
    implementation_defects = _implementation_defects(root, args.stage)
    try:
        authorization_problems = stage_authorization_problems(root, args.stage)
    except Exception as error:
        authorization_problems = [f"authorization-validation:{type(error).__name__}:{error}"]
    contract = {"cli": spec.cli, "notebook": spec.notebook, "custody_stage": spec.custody_stage,
                "notebook_exists": (root / spec.notebook).is_file(), "implemented": spec.implemented,
                "tests": list(spec.tests), "implementation_defects": implementation_defects,
                "required_files": list(spec.required_files),
                "missing_prerequisites": missing_prerequisites,
                "authorization_key": spec.authorization_key,
                "authorization_problems": authorization_problems}
    if implementation_defects:
        emit_cli_result({"decision": "INVALID_NOT_IMPLEMENTED", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": "dedicated V5 workflow, tests, delivery, or custody are incomplete"})
        return 1
    if authorization_problems:
        emit_cli_result({"decision": "INVALID_AUTHORIZATION", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": "stage authorization is not fail-closed for this exact execution"})
        return 1
    if missing_prerequisites:
        emit_cli_result({"decision": "INVALID_PREREQUISITE", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": (
                             "approved no-science release certification is absent; certify and approve before C0"
                             if args.stage == "c0"
                             else "required reviewed predecessor/input artifact is absent; complete provisioning or predecessor custody/audit before this stage"
                         )})
        return 1
    prerequisite_error = None
    try:
        if args.stage == "c0":
            from hispa.governance.v5_release import (
                validate_release_certification_attestation,
            )

            validate_release_certification_attestation(root, require_committed=True)
        else:
            from hispa.governance.v5_protocol import validate_execution_attestation

            validate_execution_attestation(root)
            if args.stage == "c1":
                from hispa.governance.v5_inputs import (
                    validate_c1_input_dataset_receipt,
                )

                validate_c1_input_dataset_receipt(root)
    except Exception as error:
        prerequisite_error = f"{type(error).__name__}: {error}"
    if prerequisite_error:
        emit_cli_result({"decision": "INVALID_PREREQUISITE", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": (
                             "reviewed release certification is malformed or stale"
                             if args.stage == "c0"
                             else "reviewed execution attestation is malformed or stale"
                         ),
                         "detail": prerequisite_error})
        return 1
    temporary = Path(tempfile.mkdtemp(prefix="hispa-v5-qa-"))
    checks = [_run(root, sys.executable, "-m", "hispa.cli.validate_repository"),
              _run(root, sys.executable, "-m", "pytest", "-q", "--basetemp", str(temporary), *spec.tests),
              _run(root, "git", "diff", "--check"),
              _run(root, "git", "rev-parse", "HEAD"),
              _run(root, "git", "rev-parse", "origin/main"),
              _run(root, "git", "status", "--porcelain=v1", "--untracked-files=all")]
    clean = checks[-1]["returncode"] == 0 and not str(checks[-1]["stdout"]).strip()
    aligned = (
        checks[-3]["returncode"] == 0
        and checks[-2]["returncode"] == 0
        and str(checks[-3]["stdout"]).strip() == str(checks[-2]["stdout"]).strip()
    )
    decision = "PASS" if contract["notebook_exists"] and all(item["returncode"] == 0 for item in checks[:-1]) and clean and aligned else "INVALID"
    emit_cli_result({"decision": decision, "scientific_evidence": False, "stage": args.stage,
                     "stage_contract": contract, "clean_worktree": clean,
                     "head_matches_origin_main": aligned,
                     "pytest_basetemp": str(temporary), "checks": checks})
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
