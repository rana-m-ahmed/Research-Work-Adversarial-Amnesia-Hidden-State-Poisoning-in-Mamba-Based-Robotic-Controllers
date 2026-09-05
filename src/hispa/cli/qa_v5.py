"""Run portable, fail-closed V5 implementation QA for one declared stage."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from hispa.cli.result import emit_cli_result


ROOT = Path(__file__).resolve().parents[3]
COMMON_TESTS = (
    "tests/governance/test_v5_protocol_lock.py", "tests/governance/test_v5_execution_roadmap.py",
    "tests/prospective/test_v5_collector.py", "tests/prospective/test_v5_notebooks.py",
)


@dataclass(frozen=True)
class StageSpec:
    cli: str
    notebook: str
    tests: tuple[str, ...]
    custody_stage: str | None
    implemented: bool
    required_files: tuple[str, ...] = ()


EXECUTION_ATTESTATION = "governance/v5/execution_runtime_attestation.json"


STAGE_REGISTRY = {
    "c0": StageSpec("hispa.cli.v5_runtime", "notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb", COMMON_TESTS, None, True),
    "c1": StageSpec("hispa.cli.v5_collector train", "notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb", COMMON_TESTS, "collector_training", True, (EXECUTION_ATTESTATION,)),
    "c2": StageSpec("hispa.cli.v5_collector qualify", "notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb", COMMON_TESTS, "collector_qualification", True, (EXECUTION_ATTESTATION,)),
    "c3": StageSpec("hispa.cli.v5_collector collect", "notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb", COMMON_TESTS, "collection", True, (EXECUTION_ATTESTATION,)),
    # No historical V4/re-pilot command may impersonate a future V5 workflow.
    "d1": StageSpec("hispa.cli.v5_pipeline derive-phase1", "notebooks/prospective/KAGGLE_V5_D1_PHASE1.ipynb", (), "phase1", False),
    "g0a": StageSpec("hispa.cli.v5_pipeline run-parity", "notebooks/prospective/KAGGLE_V5_G0A_PARITY.ipynb", (), "parity", False),
    "g0b": StageSpec("hispa.cli.v5_pipeline run-reference", "notebooks/prospective/KAGGLE_V5_G0B_REFERENCE.ipynb", (), "reference", False),
    "g1": StageSpec("hispa.cli.v5_pipeline run-g1", "notebooks/prospective/KAGGLE_V5_G1_MAMBA_FIDELITY.ipynb", (), "g1", False),
    "g2": StageSpec("hispa.cli.v5_pipeline run-g2", "notebooks/prospective/KAGGLE_V5_G2_MAMBA_COMPETENCE.ipynb", (), "g2", False),
    "g3": StageSpec("hispa.cli.v5_pipeline run-g3", "notebooks/prospective/KAGGLE_V5_G3_HISTORY.ipynb", (), "g3", False),
    "g4": StageSpec("hispa.cli.v5_pipeline run-g4", "notebooks/prospective/KAGGLE_V5_G4_ATTACK.ipynb", (), "g4", False),
}


def full_route_readiness(root: Path) -> tuple[bool, list[str]]:
    """Return whether every post-collection workflow has a dedicated V5 shell."""
    missing = [stage for stage, spec in STAGE_REGISTRY.items()
               if stage in {"d1", "g0a", "g0b", "g1", "g2", "g3", "g4"}
               and (not spec.implemented or not (root / spec.notebook).is_file())]
    return not missing, missing


def missing_stage_prerequisites(root: Path, stage: str) -> list[str]:
    """Return immutable/reviewed inputs that must exist before stage QA."""
    return [item for item in STAGE_REGISTRY[stage].required_files if not (root / item).is_file()]


def _run(root: Path, *command: str) -> dict[str, object]:
    result = subprocess.run(command, cwd=root, text=True, capture_output=True)
    return {"command": list(command), "returncode": result.returncode,
            "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=tuple(STAGE_REGISTRY), required=True)
    args = parser.parse_args(argv)
    root, spec = args.root.resolve(), STAGE_REGISTRY[args.stage]
    missing_prerequisites = missing_stage_prerequisites(root, args.stage)
    contract = {"cli": spec.cli, "notebook": spec.notebook, "custody_stage": spec.custody_stage,
                "notebook_exists": (root / spec.notebook).is_file(), "implemented": spec.implemented,
                "required_files": list(spec.required_files),
                "missing_prerequisites": missing_prerequisites}
    if not spec.implemented:
        emit_cli_result({"decision": "INVALID_NOT_IMPLEMENTED", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": "dedicated V5 workflow and mutation suite are not implemented"})
        return 1
    if missing_prerequisites:
        emit_cli_result({"decision": "INVALID_PREREQUISITE", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": "required reviewed predecessor artifact is absent; run and approve C0 before C1"})
        return 1
    prerequisite_error = None
    if args.stage != "c0":
        try:
            from hispa.governance.v5_protocol import validate_execution_attestation

            validate_execution_attestation(root)
        except Exception as error:
            prerequisite_error = f"{type(error).__name__}: {error}"
    if prerequisite_error:
        emit_cli_result({"decision": "INVALID_PREREQUISITE", "scientific_evidence": False,
                         "stage": args.stage, "stage_contract": contract,
                         "error": "reviewed execution attestation is malformed or stale",
                         "detail": prerequisite_error})
        return 1
    temporary = Path(tempfile.mkdtemp(prefix="hispa-v5-qa-"))
    checks = [_run(root, sys.executable, "-m", "hispa.cli.validate_repository"),
              _run(root, sys.executable, "-m", "pytest", "-q", "--basetemp", str(temporary), *spec.tests),
              _run(root, "git", "diff", "--check"),
              _run(root, "git", "status", "--porcelain=v1", "--untracked-files=all")]
    clean = checks[-1]["returncode"] == 0 and not str(checks[-1]["stdout"]).strip()
    decision = "PASS" if contract["notebook_exists"] and all(item["returncode"] == 0 for item in checks[:-1]) and clean else "INVALID"
    emit_cli_result({"decision": decision, "scientific_evidence": False, "stage": args.stage,
                     "stage_contract": contract, "clean_worktree": clean,
                     "pytest_basetemp": str(temporary), "checks": checks})
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
