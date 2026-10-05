from __future__ import annotations

import json
from pathlib import Path

import pytest

from hispa.cli.qa_v5 import full_route_readiness, missing_stage_prerequisites
from hispa.governance.v5_protocol import EXECUTION_ATTESTATION_RELATIVE
from hispa.governance.v5_release import RELEASE_CERTIFICATION_ATTESTATION_RELATIVE


ROOT = Path(__file__).resolve().parents[2]


def test_pytest_temp_ignore_is_exact_and_does_not_hide_other_untracked_paths(tmp_path: Path) -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".pytest_temp/" in ignore
    assert ".pytest_temp*" not in ignore and "*pytest_temp*" not in ignore


def test_downstream_route_is_implemented_and_unauthorized_d1_is_blocked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import hispa.cli.qa_v5 as qa
    import hispa.governance.v5_protocol as protocol

    ready, missing = full_route_readiness(ROOT)
    assert ready is True and missing == []
    # Use an explicitly unauthorized fixture, independent of pilot progress.
    # Calling real D1 QA from this common test after D1 authorization would
    # recursively invoke the same test selection.
    state = json.loads((ROOT / "config/route_b/v5_authorization_state.json").read_text())
    for key in state:
        if key.endswith("_authorized"):
            state[key] = False
    state["collector_training_authorized"] = True
    monkeypatch.setattr(protocol, "validate_v5_authorization", lambda _: state)
    monkeypatch.setattr(qa, "_run", lambda *args: pytest.fail("unauthorized D1 started a QA child"))
    assert qa.main(["--root", str(ROOT), "--stage", "d1"]) == 1
    output = capsys.readouterr().out
    assert '"decision":"INVALID_AUTHORIZATION"' in output
    assert '"implemented":true' in output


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

    # Validate the hash-bound stage chain instead of assuming a C1-only snapshot.
    # The canonical validator rejects unsupported flags, missing prerequisite
    # evidence/custody and any locked-test authorization at every stage.
    from hispa.governance.v5_protocol import validate_v5_authorization

    assert validate_v5_authorization(ROOT) == authorization
    assert authorization["collector_training_authorized"] is True
    assert authorization["test_access_authorized"] is False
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
