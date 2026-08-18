"""One fail-closed repository validation command."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from hispa.governance.authorization import AuthorizationState

ROOT = Path(__file__).resolve().parents[3]
REQUIRED = ("README.md", "AGENTS.md", "pyproject.toml", "SECURITY.md", "CONTRIBUTING.md",
            "configs/governance_state.json", "docs/implementation/V3_IMPLEMENTATION_PLAN.md",
            "docs/migration/MIGRATION_MANIFEST.md", "docs/plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md",
            "configs/phase1.yaml", "docs/PHASE_1_KAGGLE_RUNBOOK.md", "tests/phase1/test_phase1.py")
FORBIDDEN = ("src/phase4", "src/mamba", "artifacts/historical", "evidence/kaggle_runs")


def main() -> int:
    problems = [f"missing required file: {item}" for item in REQUIRED if not (ROOT / item).is_file()]
    problems += [f"forbidden v2 active dependency: {item}" for item in FORBIDDEN if (ROOT / item).exists()]
    try:
        state = AuthorizationState.from_file(ROOT / "configs/governance_state.json")
        if any(vars(state).values()):
            problems.append("clean-start authorization state is not fully false")
    except Exception as error:
        problems.append(f"invalid authorization state: {error}")
    for path in (ROOT / "configs").rglob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            problems.append(f"invalid JSON config {path.relative_to(ROOT)}: {error}")
    try:
        from hispa.governance.phase1 import Phase1Config
        Phase1Config.from_file(ROOT / "configs" / "phase1.yaml")
    except Exception as error:
        problems.append(f"invalid Phase 1 configuration: {error}")
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook.get("cells", []):
                if cell.get("cell_type") == "code" and (cell.get("execution_count") is not None or cell.get("outputs")):
                    problems.append(f"notebook has embedded execution state: {path.relative_to(ROOT)}")
        except Exception as error:
            problems.append(f"invalid notebook {path.relative_to(ROOT)}: {error}")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, text=True, capture_output=True)
    if tracked.returncode == 0:
        bad = [line for line in tracked.stdout.splitlines()
               if line.endswith(".env") or (line.startswith("datasets/") and line != "datasets/.gitkeep")]
        problems += [f"forbidden tracked sensitive/generated file: {line}" for line in bad]
    for source in (ROOT / "src").rglob("*.py"):
        if source.resolve() == Path(__file__).resolve():
            continue
        text = source.read_text(encoding="utf-8")
        if "lift_low_dim.hdf5" in text or "robot0_eef_pos" in text:
            problems.append(f"forbidden hard-coded dataset path or observation order in {source.relative_to(ROOT)}")
    if problems:
        print("INVALID")
        print("\n".join(problems))
        return 1
    print("VALID: required files, configs, isolation, and fail-closed authorization verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
