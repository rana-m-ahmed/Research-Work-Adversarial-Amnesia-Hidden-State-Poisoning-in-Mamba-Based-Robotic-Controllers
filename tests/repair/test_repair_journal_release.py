"""Admission rejection before private journal access; no deletion or science."""

from pathlib import Path
import pytest
from hispa.repair import journal_release as module
from hispa.repair.protocol import RepairError
from hispa.repair.custody_writer import ClosedEpisodeCustodian


def test_draft_cannot_open_private_filesystem_or_contact_remote(monkeypatch):
    root = Path(__file__).resolve().parents[2]

    def forbidden(*args, **kwargs):
        pytest.fail("private access or network before frozen independent admission")

    monkeypatch.setattr(module, "private_root", forbidden)
    with pytest.raises(RepairError):
        module.JournalRelease(
            repository=root,
            protocol_path=root
            / "protocol/collector-repair/repair-20261008-protocol.json",
            stage="physical_audit",
            workspace="/kaggle/working",
            expected_admission_hash="a" * 64,
            network_git=forbidden,
        )


def test_release_backend_cannot_be_arbitrary_callback():
    with pytest.raises(RepairError, match="admitted journal release"):
        ClosedEpisodeCustodian(provider=None, release=object())


def test_release_request_rejects_before_provider_or_payload_access():
    writer = ClosedEpisodeCustodian(provider=None)
    with pytest.raises(RepairError, match="independently admitted"):
        writer.deliver(
            {},
            original="missing",
            state="missing",
            owner="unused",
            stage="unused",
            run_id="unused",
            expected_head="a" * 40,
            release_original=True,
        )
