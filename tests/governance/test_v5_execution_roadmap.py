from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from hispa.cli.qa_v5 import full_route_readiness, missing_stage_prerequisites
from hispa.governance.v5_protocol import EXECUTION_ATTESTATION_RELATIVE
from hispa.governance.v5_release import RELEASE_CERTIFICATION_ATTESTATION_RELATIVE


ROOT = Path(__file__).resolve().parents[2]


def test_pytest_temp_ignore_is_exact_and_does_not_hide_other_untracked_paths(tmp_path: Path) -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".pytest_temp/" in ignore
    assert ".pytest_temp*" not in ignore and "*pytest_temp*" not in ignore


def test_downstream_route_is_implemented_but_d1_remains_execution_blocked() -> None:
    ready, missing = full_route_readiness(ROOT)
    assert ready is True and missing == []
    completed = subprocess.run(
        [sys.executable, "-m", "hispa.cli.qa_v5", "--stage", "d1"],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert completed.returncode == 1
    assert '"decision":"INVALID_AUTHORIZATION"' in completed.stdout
    assert '"implemented":true' in completed.stdout


def test_c0_and_c1_through_c3_require_their_reviewed_attestations(tmp_path: Path) -> None:
    registry = tmp_path / "config/v5_stage_registry.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(
        (ROOT / "config/v5_stage_registry.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    execution = EXECUTION_ATTESTATION_RELATIVE.as_posix()
    release = RELEASE_CERTIFICATION_ATTESTATION_RELATIVE.as_posix()
    assert missing_stage_prerequisites(tmp_path, "c0") == [release]
    assert missing_stage_prerequisites(tmp_path, "c1") == [
        execution,
        "governance/v5/c1_input_dataset_receipt.json",
    ]
    for stage in ("c2", "c3"):
        assert missing_stage_prerequisites(tmp_path, stage) == [execution]
    release_path = tmp_path / release
    release_path.parent.mkdir(parents=True)
    release_path.write_text("{}\n", encoding="utf-8")
    assert missing_stage_prerequisites(tmp_path, "c0") == []
    execution_path = tmp_path / execution
    execution_path.parent.mkdir(parents=True, exist_ok=True)
    execution_path.write_text("{}\n", encoding="utf-8")
    assert missing_stage_prerequisites(tmp_path, "c1") == [
        "governance/v5/c1_input_dataset_receipt.json"
    ]
    c1_receipt = tmp_path / "governance/v5/c1_input_dataset_receipt.json"
    c1_receipt.parent.mkdir(parents=True, exist_ok=True)
    c1_receipt.write_text("{}\n", encoding="utf-8")
    for stage in ("c1", "c2", "c3"):
        assert missing_stage_prerequisites(tmp_path, stage) == []


def test_single_execution_guide_covers_custody_and_terminal_outcomes() -> None:
    guide = (ROOT / "docs/V5_PILOT_EXECUTION_GUIDE.md").read_text(encoding="utf-8")
    for required in (
        "private_dataset_root", "v5_custody record", "CUSTODY_INCOMPLETE",
        "INVALID_NOT_IMPLEMENTED", "first valid terminal gate outcome", "seed 43 stays unopened",
    ):
        assert required in guide


def test_v5_machine_readable_research_boundary_is_fail_closed() -> None:
    gates = json.loads((ROOT / "configs/research_gates.yaml").read_text(encoding="utf-8"))

    assert gates["g2"]["seeds"] == [17, 29]
    assert gates["g2"]["confirmatory_seed"] == 43
    assert gates["g3"]["split"] == "validation"
    assert gates["g4"]["test_access_authorized"] is False


def test_v5_roadmap_resolves_legacy_conflicts_and_covers_all_gates() -> None:
    roadmap = (ROOT / "docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md").read_text(
        encoding="utf-8"
    )
    roadmap_words = " ".join(roadmap.split())
    phases = (ROOT / "docs/plans/phases.md").read_text(encoding="utf-8")
    phases_words = " ".join(phases[:2_000].replace(">", "").split())

    assert "Current V5 execution notice" in phases[:2_000]
    assert "three scientific seeds or opening the locked test" in phases_words
    for stage in ("V5-C1", "V5-C2", "V5-C3", "V5-D1", "V5-G0A", "V5-G0B", "G1", "G2", "G3", "G4"):
        assert stage in roadmap
    assert "seed 43 remains unopened" in roadmap_words
    assert "Locked-test access remains false" in roadmap_words
    assert "release certification" in roadmap_words.lower()
    assert "implemented, unauthorized" in roadmap


def test_v5_roadmap_requires_durable_private_handoffs() -> None:
    roadmap = (ROOT / "docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md").read_text(
        encoding="utf-8"
    )
    runbook = (ROOT / "docs/V5_PROSPECTIVE_COLLECTOR_RUNBOOK.md").read_text(
        encoding="utf-8"
    )

    roadmap_plain = " ".join(roadmap.replace("**", "").split())
    for required in (
        "private Kaggle Dataset",
        "executed notebook",
        "SHA-256",
        "cannot recreate missing private bytes",
        "public evidence commit",
    ):
        assert required in roadmap_plain
    assert "both retained attempts" in runbook
    assert "CRC-test" in runbook
    assert "Dataset slug/version is never operator-typed" in runbook
    assert "Never substitute" in runbook
    assert "KAGGLE_V5_STORAGE_CANARY.ipynb" in runbook
    assert "KAGGLE_V5_CUSTODY_COMPLETION.ipynb" in runbook
    assert "finalize-c0-a" in runbook
    assert "finalize-c0-review" in runbook
    assert "storage_run_id" in runbook


def test_pre_v5_runbooks_are_marked_historical() -> None:
    notices = {
        "docs/PHASE_1_KAGGLE_RUNBOOK.md": "Historical workflow notice",
        "docs/PHASE_2_KAGGLE_RUNBOOK.md": "Historical workflow notice",
        "docs/ROUTE_B_REPILOT_KAGGLE_RUNBOOK.md": "Immutable V4 historical workflow",
    }
    for relative, notice in notices.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert notice in text[:1_000]
        assert "V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md" in text[:1_000]


def test_antigravity_handoff_and_agent_contract_are_execution_fail_closed() -> None:
    handoff = (ROOT / "docs/governance/ANTIGRAVITY_EXECUTION_HANDOFF_V5.md").read_text(
        encoding="utf-8"
    )
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    authorization = json.loads(
        (ROOT / "config/route_b/v5_authorization_state.json").read_text(encoding="utf-8")
    )

    assert authorization["collector_training_authorized"] is True
    for key, value in authorization.items():
        if key.endswith("_authorized") and key != "collector_training_authorized":
            assert value is False
    for required in (
        "hispa-robotics-v3",
        "Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git",
        "ResearchWork-on-Mamba-HSPA-Robotics",
        "KAGGLE_V5_COLLECTOR_TRAINING.ipynb",
        "collector_training_derived.hdf5",
        "6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa",
        "bootstrap_training_manifest.json",
        "dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493",
        "private Kaggle Dataset",
        "Do not advance the gate",
    ):
        assert required in handoff
    for required in (
        "Antigravity V5 execution contract",
        "collector_training_authorized",
        "KAGGLE_V5_COLLECTOR_TRAINING.ipynb",
        "Do not grant the next gate",
        "ANTIGRAVITY_EXECUTION_HANDOFF_V5.md",
    ):
        assert required in agents
