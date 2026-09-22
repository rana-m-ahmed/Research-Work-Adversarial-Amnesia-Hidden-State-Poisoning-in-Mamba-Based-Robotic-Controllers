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
REQUIRED += (
    "src/hispa/cli/collector_forensics.py", "src/hispa/forensics/firewall.py",
    "src/hispa/forensics/validator.py", "src/hispa/forensics/telemetry.py",
    "src/hispa/forensics/rng.py", "src/hispa/forensics/policy.py",
    "src/hispa/forensics/inference.py", "src/hispa/forensics/simulator.py",
    "src/hispa/forensics/hybrid.py", "src/hispa/forensics/mitigation.py",
    "src/hispa/forensics/adjudication.py", "src/hispa/forensics/delivery.py",
    "src/hispa/forensics/prospective.py", "src/hispa/cli/prospective_cohort.py",
    "src/hispa/governance/v5_review.py", "src/hispa/cli/v5_review.py",
    "src/hispa/governance/v5_protocol.py", "src/hispa/cli/v5_protocol.py",
    "src/hispa/cli/v5_runtime.py", "src/hispa/cli/qa_v5.py", "src/hispa/cli/v5_custody.py",
    "src/hispa/governance/v5_delivery.py",
    "src/hispa/artifacts/v5.py", "src/hispa/artifacts/v5_custody.py", "src/hispa/cli/v5_collector.py",
    "src/hispa/training/v5_data.py", "src/hispa/training/v5_collector.py",
    "src/hispa/collection/v5_qualification.py", "src/hispa/collection/v5_collection.py",
    "src/hispa/forensics/candidate.py", "src/hispa/forensics/causal.py",
    "config/route_b/candidate_forensic_input_lock.json", "config/route_b/v5_authorization_state.json",
    "config/route_b/legacy_panda_visual_asset_lock.json", "src/hispa/environment/legacy_assets.py",
    "configs/research_gates.yaml", "src/hispa/mamba_reference/mamba1.py",
    "src/hispa/mamba_reference/fidelity.py", "src/hispa/models/mamba_policy.py",
    "src/hispa/training/mamba.py",
    "src/hispa/carryover/analysis.py", "src/hispa/attacks/g4.py",
    "src/hispa/evaluation/research_gates.py", "src/hispa/cli/research_gates.py",
    "src/hispa/governance/research_gates.py",
    "src/hispa/collection/prospective_policy.py", "src/hispa/training/prospective_collector.py",
    "docs/forensics/FORENSIC_IMPLEMENTATION_PLAN.md",
    "docs/forensics/ROOT_CAUSE_ADJUDICATION_TEMPLATE.md",
    "docs/forensics/COLLECTOR_SELECTION_DECISION_TEMPLATE.md",
    "docs/forensics/KAGGLE_EXECUTION_GUIDE.md", "docs/forensics/ARTIFACT_REQUIREMENTS.md",
    "docs/forensics/PROSPECTIVE_COHORT_DRAFT_HANDOFF.md",
    "schemas/collector_forensics/manifest.schema.json",
    "schemas/collector_forensics/timestep.schema.json",
    "schemas/collector_forensics/adjudication.schema.json",
    "protocol/v5.0-draft/HiSPA_Route_B_RePilot_Protocol_v5.0_DRAFT.md",
    "protocol/v5.0-draft/authorization_state_draft.json",
    "protocol/v5.0-draft/collector_architecture_draft.json",
    "protocol/v5.0-draft/training_contract_draft.json",
    "protocol/v5.0-draft/inference_contract_draft.json",
    "protocol/v5.0-draft/telemetry_contract_draft.json",
    "protocol/v5.0-draft/qualification_contract_draft.json",
    "protocol/v5.0-draft/seed_namespace_draft.json",
    "protocol/v5.0-draft/prospective_cohort_intake_contract_draft.json",
    "protocol/v5.0-draft/review_readiness_contract_draft.json",
    "protocol/v5.0-draft/CANDIDATE_COHORT_REVIEW_RECORD.md",
    "protocol/v5.0-draft/INDEPENDENT_REVIEW_DECISION_RECORD.md",
    "protocol/v5.0-draft/independent_review_checklist.md",
    "scripts/generate_forensic_notebooks.py",
    "scripts/generate_prospective_cohort_notebook.py",
    "scripts/generate_v5_protocol_lock_notebook.py",
    "tests/forensics/test_collector_forensics.py",
    "tests/recovery/test_recovery_strategy.py",
    "tests/governance/test_v5_protocol_lock.py",
    "tests/prospective/test_v5_collector.py",
)
REQUIRED += (
    "notebooks/prospective/KAGGLE_V5_DRAFT_COHORT_INTAKE.ipynb",
    "notebooks/prospective/KAGGLE_V5_PROTOCOL_LOCK.ipynb",
    "notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb",
    "notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb",
    "notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb",
    "notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb",
    "docs/V5_PROSPECTIVE_COLLECTOR_RUNBOOK.md",
    "docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md",
    "docs/governance/ANTIGRAVITY_EXECUTION_HANDOFF_V5.md",
    "scripts/generate_v5_execution_reset_notebooks.py",
    "scripts/v5_mamba_source_install.py",
    "scripts/generate_v5_release_certification_notebook.py",
    "src/hispa/cli/v5_release_certification.py",
    "notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb",
    "tests/operator/test_v5_release_certification.py",
    "src/hispa/governance/v5_release.py",
    "src/hispa/cli/v5_release.py",
    "tests/governance/test_v5_release_certification.py",
)
REQUIRED += tuple(
    f"diagnostics/collector_forensics/bootstrap/{name}.json" for name in (
        "source_inventory", "authority_resolution", "artifact_availability", "expected_hashes",
        "verified_hashes", "hash_verification", "missing_primary_artifacts", "source_conflicts",
    )
)
REQUIRED += tuple(
    f"notebooks/collector_forensics/{name}" for name in (
        "KAGGLE_F00_FORENSIC_PREFLIGHT.ipynb",
        "KAGGLE_F01_STATIC_AND_INFERENCE_FORENSICS.ipynb",
        "KAGGLE_F02_SIMULATOR_FIRST_DIVERGENCE.ipynb",
        "KAGGLE_F03_HYBRID_DATASET_AND_LOSS_AUDIT.ipynb",
        "KAGGLE_F04_MITIGATION_ABLATIONS.ipynb",
        "KAGGLE_F05_FORENSIC_ADJUDICATION.ipynb",
        "KAGGLE_CF03_CANDIDATE_HYBRID_AUDIT.ipynb",
        "KAGGLE_CF04_CAUSAL_ABLATIONS.ipynb",
        "KAGGLE_CF05_REVISION_ADJUDICATION.ipynb",
    )
)
FORBIDDEN = ("src/phase4", "src/mamba", "artifacts/historical", "evidence/kaggle_runs")


def main() -> int:
    problems = [f"missing required file: {item}" for item in REQUIRED if not (ROOT / item).is_file()]
    try:
        from hispa.cli.qa_v5 import _implementation_defects
        from hispa.governance.v5_clarifications import load_v5_clarifications
        from hispa.operator.registry import load_stage_registry

        registry = load_stage_registry(ROOT)
        load_v5_clarifications(ROOT)
        for stage, spec in registry.items():
            if spec.implemented:
                problems.extend(
                    f"V5 registry implementation defect {stage}: {item}"
                    for item in _implementation_defects(ROOT, stage)
                )
    except Exception as error:
        problems.append(f"invalid V5 registry/clarification implementation contract: {error}")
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
        from hispa.governance.research_gates import ResearchGateConfig
        ResearchGateConfig.from_file(ROOT / "configs/research_gates.yaml")
    except Exception as error:
        problems.append(f"invalid G1-G4 research configuration: {error}")
    try:
        from hispa.cli.validate_protocol_v4 import validate as validate_v4
        from hispa.cli.validate_collection_infrastructure import validate as validate_collection_infrastructure
        validate_v4(ROOT)
        validate_collection_infrastructure(ROOT)
    except Exception as error:
        problems.append(f"invalid Route B re-pilot protocol or infrastructure: {error}")
    try:
        from hispa.artifacts.repilot import audit_hash_ledger as audit_scientific_ledger
        from hispa.forensics.firewall import assert_downstream_authorization_fail_closed
        from hispa.governance.v5_protocol import validate_v5_authorization
        assert_downstream_authorization_fail_closed(ROOT)
        validate_v5_authorization(ROOT)
        audit_scientific_ledger(ROOT / "artifacts/collector_qualification/20260819T182222Z")
        v4_decision = json.loads((ROOT / "artifacts/collector_qualification/20260819T182222Z/collector_qualification_decision.json").read_text(encoding="utf-8"))
        if v4_decision.get("decision") != "FAIL" or v4_decision.get("collection_authorized") is not False:
            problems.append("immutable v4 collector decision is not the locked FAIL")
        from hispa.forensics.prospective import validate_v5_draft
        draft = json.loads((ROOT / "protocol/v5.0-draft/authorization_state_draft.json").read_text(encoding="utf-8"))
        if draft.get("status") != "DRAFT_UNAUTHORIZED" or any(
            value is True for key, value in draft.items() if key.endswith("_authorized")
        ):
            problems.append("v5 draft is not explicitly unauthorized and fail-closed")
        validate_v5_draft(ROOT)
    except Exception as error:
        problems.append(f"invalid collector forensic firewall: {error}")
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
        if "lift_low_dim.hdf5" in text:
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
