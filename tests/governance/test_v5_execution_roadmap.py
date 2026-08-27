from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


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
    assert "not execution-ready" in roadmap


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
    assert "private Dataset slug/version" in runbook
    assert "Never substitute" in runbook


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
