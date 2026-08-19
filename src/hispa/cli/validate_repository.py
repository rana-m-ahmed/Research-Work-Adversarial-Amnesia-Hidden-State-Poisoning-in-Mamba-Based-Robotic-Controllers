"""One fail-closed repository validation command."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from hispa.governance.authorization import AuthorizationState

ROOT = Path(__file__).resolve().parents[3]
REQUIRED = ("README.md", "AGENTS.md", "pyproject.toml", "SECURITY.md", "CONTRIBUTING.md",
            "configs/governance_state.json", "docs/implementation/V3_IMPLEMENTATION_PLAN.md",
            "docs/migration/MIGRATION_MANIFEST.md", "docs/plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md",
            "configs/phase1.yaml", "docs/PHASE_1_KAGGLE_RUNBOOK.md", "tests/phase1/test_phase1.py",
            "configs/phase2.yaml", "docs/PHASE_2_KAGGLE_RUNBOOK.md", "docs/plans/phases.md",
            "src/hispa/data/route_b.py", "src/hispa/environment/phase2.py", "src/hispa/evaluation/phase2.py",
            "src/hispa/training/reference.py", "src/hispa/artifacts/phase2.py", "src/hispa/artifacts/git_push.py",
            "src/hispa/cli/phase2.py", "tests/phase2/test_phase2_contracts.py")
REQUIRED += (
    "protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md",
    "protocol/v4.0/protocol_lock.json", "protocol/v4.0/protocol_traceability_matrix.csv",
    "protocol/v4.0/open_decisions_resolved.md", "config/route_b/runtime_lock.json",
    "config/route_b/controller_lock.json", "config/route_b/observation_contract_lock.json",
    "config/route_b/collector_lock.json", "config/route_b/collection_protocol_lock.json",
    "config/route_b/seed_namespace_manifest.json", "config/route_b/authorization_state.json",
    "config/route_b/determinism_canary_manifest.json", "config/route_b/reference_lock.json",
    "docs/ROUTE_B_REPILOT_KAGGLE_RUNBOOK.md", "src/hispa/cli/repilot.py", "src/hispa/cli/result.py",
    "src/hispa/cli/bootstrap_collector.py", "src/hispa/training/bootstrap_collector.py",
    "src/hispa/collection/attempt_ledger.py", "src/hispa/collection/trajectory_writer.py",
    "src/hispa/collection/audit.py", "src/hispa/evaluation/repilot.py",
    "src/hispa/training/repilot_reference.py",
)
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
    try:
        from hispa.governance.phase2 import Phase2Config, validate_phase2_prerequisite
        phase2_config = Phase2Config.from_file(ROOT / "configs" / "phase2.yaml")
        validate_phase2_prerequisite(ROOT, phase2_config)
    except Exception as error:
        problems.append(f"invalid Phase 2 configuration or prerequisite: {error}")
    try:
        from hispa.cli.validate_protocol_v4 import validate as validate_v4
        from hispa.cli.validate_collection_infrastructure import validate as validate_collection_infrastructure
        validate_v4(ROOT)
        validate_collection_infrastructure(ROOT)
    except Exception as error:
        problems.append(f"invalid Route B re-pilot protocol or infrastructure: {error}")
    for path in (ROOT / "notebooks").rglob("*.ipynb"):
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook.get("cells", []):
                if cell.get("cell_type") == "code" and (cell.get("execution_count") is not None or cell.get("outputs")):
                    problems.append(f"notebook has embedded execution state: {path.relative_to(ROOT)}")
                if cell.get("cell_type") == "code":
                    source = "".join(cell.get("source", []))
                    try:
                        compile(source, f"{path.name}:cell", "exec")
                    except SyntaxError as error:
                        problems.append(f"notebook code does not compile: {path.relative_to(ROOT)}: {error}")
                    phase2_notebook = path.name in {"01_environment_transition_and_replay.ipynb", "02_reference_policy_qualification.ipynb"}
                    if phase2_notebook and (".require('g0')" in source or '.require("g0")' in source or ".require('g1')" in source or '.require("g1")' in source):
                        problems.append(f"Phase 2 notebook contains a self-blocking authorization check: {path.relative_to(ROOT)}")
        except Exception as error:
            problems.append(f"invalid notebook {path.relative_to(ROOT)}: {error}")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, text=True, capture_output=True)
    if tracked.returncode == 0:
        bad = [line for line in tracked.stdout.splitlines()
               if line.endswith(".env") or line.lower().endswith((".h5", ".hdf5"))
               or (line.startswith("datasets/") and line != "datasets/.gitkeep")]
        problems += [f"forbidden tracked sensitive/generated file: {line}" for line in bad]
    for source in (ROOT / "src").rglob("*.py"):
        if source.resolve() == Path(__file__).resolve():
            continue
        text = source.read_text(encoding="utf-8")
        if "lift_low_dim.hdf5" in text or "robot0_eef_pos" in text:
            problems.append(f"forbidden hard-coded dataset path or observation order in {source.relative_to(ROOT)}")
    mutation_text = (ROOT / "tests/mutation/test_pending_mutation_specifications.py").read_text(encoding="utf-8")
    for activated in ("mock_simulator", "zero_step_rollout", "synthetic_fallback", "observation_permutation",
                      "observation_width_54_or_56", "controller_scaling_change", "gripper_speed_reversion"):
        if f'"{activated}"' in mutation_text:
            problems.append(f"Phase 2 mutation is still marked pending: {activated}")
    if problems:
        print("INVALID")
        print("\n".join(problems))
        return 1
    print("VALID: required files, configs, isolation, and fail-closed authorization verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
