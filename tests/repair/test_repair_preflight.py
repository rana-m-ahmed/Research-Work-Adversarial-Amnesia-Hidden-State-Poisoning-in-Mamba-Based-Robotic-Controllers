from pathlib import Path

import pytest

from hispa.repair.preflight import preflight_stage
from hispa.repair.protocol import RepairError


def test_draft_stops_before_runtime_or_approval_access(monkeypatch):
    import hispa.repair.preflight as module

    def forbidden(*args):
        raise AssertionError("access reached after draft protocol")

    monkeypatch.setattr(module, "audit_approval_file", forbidden)
    monkeypatch.setattr(module, "_attest_payload", forbidden)
    root = Path(__file__).resolve().parents[2]
    with pytest.raises(RepairError, match="incomplete"):
        preflight_stage(
            root,
            root / "protocol/collector-repair/repair-20261008-protocol.json",
            "training",
        )


def test_unknown_stage_stops_before_any_file_read(tmp_path):
    with pytest.raises(RepairError, match="unknown"):
        preflight_stage(tmp_path, tmp_path / "does-not-exist", "c3")
